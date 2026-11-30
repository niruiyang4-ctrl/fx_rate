"""Performance, OOS, robustness, regression, and event-study exports."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
import yaml

from src.backtest.metrics import performance_table
from src.backtest.run_backtest import build_monthly_returns, evaluate_models

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def chronological_periods(dates: pd.Series, train_frac: float, valid_frac: float) -> dict:
    unique = pd.Series(pd.to_datetime(dates).sort_values().unique())
    n = len(unique)
    train_end = max(1, int(np.floor(n * train_frac)))
    valid_end = max(train_end + 1, int(np.floor(n * (train_frac + valid_frac))))
    valid_end = min(valid_end, n)
    return {
        "development": set(unique.iloc[:train_end]),
        "validation": set(unique.iloc[train_end:valid_end]),
        "holdout": set(unique.iloc[valid_end:]),
    }


def build_oos_table(
    monthly: pd.DataFrame,
    trades: pd.DataFrame,
    train_frac: float,
    valid_frac: float,
) -> pd.DataFrame:
    rows = []
    for sample, period_dates in chronological_periods(
        monthly["date"], train_frac, valid_frac
    ).items():
        m = monthly[pd.to_datetime(monthly["date"]).isin(period_dates)]
        t = trades[pd.to_datetime(trades["date"]).isin(period_dates)]
        if not m.empty:
            rows.append(performance_table(m, t, sample=sample))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_walk_forward(
    monthly: pd.DataFrame,
    trades: pd.DataFrame,
    initial_train_frac: float,
    test_months: int = 12,
) -> pd.DataFrame:
    """Expanding training window with non-overlapping chronological test folds.

    Strategy parameters are pre-registered rather than fitted; the expanding
    train boundary is still recorded so every fold is auditable.
    """
    dates = pd.Series(pd.to_datetime(monthly["date"]).sort_values().unique())
    train_end_idx = max(1, int(np.floor(len(dates) * initial_train_frac)))
    rows: list[pd.DataFrame] = []
    fold = 1
    for start in range(train_end_idx, len(dates), test_months):
        test_dates = dates.iloc[start : start + test_months]
        if test_dates.empty:
            continue
        train_end = dates.iloc[start - 1]
        m = monthly[pd.to_datetime(monthly["date"]).isin(set(test_dates))]
        t = trades[pd.to_datetime(trades["date"]).isin(set(test_dates))]
        perf = performance_table(m, t, sample=f"walk_forward_{fold}")
        perf.insert(1, "train_end", train_end)
        perf.insert(2, "test_start", test_dates.iloc[0])
        perf.insert(3, "test_end", test_dates.iloc[-1])
        rows.append(perf)
        fold += 1
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def build_cost_robustness(
    panel: pd.DataFrame,
    settings: dict,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for fixed_cost in settings["costs"]["cost_scenarios_bps"]:
        evaluation = evaluate_models(panel, settings, slippage_bps=0.0)
        active = evaluation["trade_side"] != 0
        evaluation["cost_bps"] = np.where(active, float(fixed_cost), 0.0)
        evaluation["net_pnl"] = (
            evaluation["gross_pnl"] - evaluation["cost_bps"] / 10_000.0
        )
        monthly = build_monthly_returns(evaluation)
        perf = performance_table(
            monthly,
            evaluation.loc[active],
            sample=f"fixed_cost_{fixed_cost}bps",
        )
        perf.insert(1, "robustness_type", "fixed_all_in_cost")
        perf.insert(2, "fixed_all_in_cost_bps", float(fixed_cost))
        perf.insert(3, "position_threshold", np.nan)
        perf.insert(4, "flow_threshold", np.nan)
        rows.append(perf)
    return pd.concat(rows, ignore_index=True)


def build_threshold_robustness(panel: pd.DataFrame, settings: dict) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for theta_p in (1.0, 1.5, 2.0):
        for theta_f in (0.5, 1.0, 1.5):
            scenario = copy.deepcopy(settings)
            scenario["signals"]["position_threshold"] = theta_p
            scenario["signals"]["flow_threshold"] = theta_f
            evaluation = evaluate_models(panel, scenario)
            monthly = build_monthly_returns(evaluation)
            perf = performance_table(
                monthly,
                evaluation.loc[evaluation["trade_side"] != 0],
                sample=f"threshold_p{theta_p}_f{theta_f}",
            )
            perf.insert(1, "robustness_type", "signal_thresholds")
            perf.insert(2, "fixed_all_in_cost_bps", np.nan)
            perf.insert(3, "position_threshold", theta_p)
            perf.insert(4, "flow_threshold", theta_f)
            rows.append(perf)
    return pd.concat(rows, ignore_index=True)


def _hac_regression(
    data: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    test_name: str,
    maxlags: int,
) -> list[dict]:
    sample = data[[y_col] + x_cols].dropna()
    if len(sample) <= len(x_cols) + 2:
        return []
    x = sm.add_constant(sample[x_cols], has_constant="add")
    result = sm.OLS(sample[y_col], x).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    return [
        {
            "test": test_name,
            "horizon": int(y_col.removeprefix("usd_fwd_").removesuffix("d")),
            "term": term,
            "coefficient": float(result.params[term]),
            "newey_west_t": float(result.tvalues[term]),
            "p_value": float(result.pvalues[term]),
            "r_squared": float(result.rsquared),
            "n": int(result.nobs),
        }
        for term in result.params.index
    ]


def build_regressions(panel: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    eligible = panel.loc[panel["analysis_eligible"].astype(bool)].copy()
    # One basket observation per signal month avoids duplicating common signals
    # once for every pair.
    agg_spec = {
        "usd_position_z": "first",
        "usd_flow_z": "first",
        **{f"usd_fwd_{h}d": "mean" for h in horizons},
    }
    monthly = eligible.groupby("date", as_index=False).agg(agg_spec)
    monthly["flow_x_position"] = monthly["usd_flow_z"] * monthly["usd_position_z"]
    monthly["abs_position"] = monthly["usd_position_z"].abs()
    monthly["flow_x_abs_position"] = monthly["usd_flow_z"] * monthly["abs_position"]

    rows: list[dict] = []
    for horizon in horizons:
        y = f"usd_fwd_{horizon}d"
        rows += _hac_regression(monthly, y, ["usd_flow_z"], "flow_predictability", horizon)
        rows += _hac_regression(
            monthly,
            y,
            ["usd_flow_z", "usd_position_z", "flow_x_position"],
            "positioning_interaction",
            horizon,
        )
        rows += _hac_regression(
            monthly,
            y,
            ["usd_flow_z", "abs_position", "flow_x_abs_position"],
            "crowding_magnitude_interaction",
            horizon,
        )
    return pd.DataFrame(rows)


def build_event_study(panel: pd.DataFrame, settings: dict) -> pd.DataFrame:
    eligible = panel.loc[panel["analysis_eligible"].astype(bool)].copy()
    horizons = [int(h) for h in settings["signals"]["horizons"]]
    monthly = eligible.groupby("date", as_index=False).agg(
        {
            "usd_position_z": "first",
            "usd_flow_z": "first",
            **{f"usd_fwd_{h}d": "mean" for h in horizons},
        }
    )
    tp = float(settings["signals"]["position_threshold"])
    tf = float(settings["signals"]["flow_threshold"])
    pos = monthly["usd_position_z"]
    flow = monthly["usd_flow_z"]
    conditions = [
        (pos >= tp) & (flow <= -tf),
        (pos <= -tp) & (flow >= tf),
        ((pos >= tp) & (flow >= tf)) | ((pos <= -tp) & (flow <= -tf)),
    ]
    labels = [
        "crowded_usd_long_plus_usd_selling",
        "crowded_usd_short_plus_usd_buying",
        "aligned_positioning_and_flow",
    ]
    monthly["event_group"] = np.select(conditions, labels, default="neutral_or_mixed")

    rows: list[dict] = []
    for group_name, group in monthly.groupby("event_group"):
        for horizon in horizons:
            r = group[f"usd_fwd_{horizon}d"].dropna()
            n = len(r)
            sem = st.sem(r) if n > 1 else np.nan
            ci = st.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
            rows.append(
                {
                    "event_group": group_name,
                    "horizon": horizon,
                    "n": n,
                    "mean": r.mean(),
                    "median": r.median(),
                    "hit_rate_usd_up": (r > 0).mean() if n else np.nan,
                    "t_stat": r.mean() / sem if n > 1 and sem > 0 else np.nan,
                    "ci_95_low": r.mean() - ci if n > 1 else np.nan,
                    "ci_95_high": r.mean() + ci if n > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def run() -> dict[str, Path]:
    settings = load_settings()
    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(ROOT / "data" / "processed" / "fx_backtest_event_panel.csv")
    monthly = pd.read_csv(tables / "monthly_returns.csv", parse_dates=["date"])
    trades = pd.read_csv(tables / "trade_ledger.csv", parse_dates=["date"])

    outputs: dict[str, tuple[pd.DataFrame, str]] = {}
    outputs["performance"] = (
        performance_table(monthly, trades),
        "strategy_performance.csv",
    )
    outputs["oos"] = (
        build_oos_table(
            monthly,
            trades,
            float(settings["validation"]["train_frac"]),
            float(settings["validation"]["valid_frac"]),
        ),
        "oos_performance.csv",
    )
    outputs["walk_forward"] = (
        build_walk_forward(
            monthly,
            trades,
            float(settings["validation"]["train_frac"]),
        ),
        "walk_forward_performance.csv",
    )
    outputs["robustness"] = (
        pd.concat(
            [
                build_cost_robustness(panel, settings),
                build_threshold_robustness(panel, settings),
            ],
            ignore_index=True,
        ),
        "robustness_results.csv",
    )
    outputs["regressions"] = (
        build_regressions(panel, [int(h) for h in settings["signals"]["horizons"]]),
        "regression_results.csv",
    )
    outputs["event_study"] = (
        build_event_study(panel, settings),
        "event_study_results.csv",
    )
    outputs["drawdown"] = (
        monthly[["date", "model", "horizon", "equity", "drawdown"]],
        "drawdown_series.csv",
    )

    paths: dict[str, Path] = {}
    for key, (frame, filename) in outputs.items():
        path = tables / filename
        frame.to_csv(path, index=False)
        paths[key] = path
        logger.info("Wrote %s (%d rows)", path, len(frame))
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
