"""Second-round signal research: currency-level positioning and timing checks.

Every study here is exploratory and kept out of the four pre-registered
benchmark outputs.  Full-sample p-values are Holm-adjusted across every
candidate in this module so the number of variants tried stays visible.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import yaml

from src.backtest.execution import bps_to_return
from src.backtest.metrics import performance_table
from src.backtest.run_backtest import build_monthly_returns, evaluate_models
from src.features.event_panel import add_execution_fields, build_event_panel
from src.features.month_end_flow import (
    build_flow_panel,
    load_cross_asset,
    load_fx_common_calendar,
)
from src.features.positioning import rolling_percentile, rolling_z

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

RANK_COUNT = 2
SPLITS = ("development", "validation", "holdout")


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def currency_positioning(pos: pd.DataFrame, window: int) -> pd.DataFrame:
    """USD-signed leveraged-fund and asset-manager positioning per currency.

    Rolling statistics run on each currency's own weekly history, so every
    row only uses releases up to and including its own report.
    """
    p = pos.copy()
    p["report_date"] = pd.to_datetime(p["report_date"])
    p["available_date"] = pd.to_datetime(p["available_date"])
    p["usd_lm_pct_oi"] = -p["net_lm_pct_oi"]
    p["usd_am_pct_oi"] = -p["net_am_pct_oi"]
    frames: list[pd.DataFrame] = []
    for currency, g in p.sort_values("report_date").groupby("currency"):
        g = g.copy()
        g["pair_position_z"] = rolling_z(g["usd_lm_pct_oi"], window)
        g["pair_position_percentile"] = rolling_percentile(g["usd_lm_pct_oi"], window)
        g["pair_position_chg_4w"] = g["usd_lm_pct_oi"].diff(4)
        g["pair_am_z"] = rolling_z(g["usd_am_pct_oi"], window)
        frames.append(
            g[
                [
                    "currency",
                    "report_date",
                    "available_date",
                    "usd_lm_pct_oi",
                    "pair_position_z",
                    "pair_position_percentile",
                    "pair_position_chg_4w",
                    "pair_am_z",
                ]
            ]
        )
    return pd.concat(frames, ignore_index=True)


def load_fx_events_base(path: Path | None = None) -> pd.DataFrame:
    fx = pd.read_csv(path or ROOT / "data" / "processed" / "fx_daily_g10_features.csv")
    fx["date"] = pd.to_datetime(fx["date"].astype(str), format="%Y%m%d")
    # Support bool/0-1/true-false encodings used across FX feature builds.
    flag = fx["usd_is_base"].astype(str).str.lower().str.strip()
    usd_is_base = flag.isin(["true", "1", "1.0", "yes"])
    fx["currency"] = np.where(usd_is_base, fx["quote_currency"], fx["base_currency"])
    return add_execution_fields(fx, (1, 3, 5))


def attach_pair_positioning(events: pd.DataFrame, cpos: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for currency, g in events.groupby("currency", sort=False):
        right = (
            cpos[cpos["currency"] == currency]
            .drop(columns=["currency"])
            .sort_values("available_date")
        )
        frames.append(
            pd.merge_asof(
                g.sort_values("date"),
                right,
                left_on="date",
                right_on="available_date",
                direction="backward",
            )
        )
    out = pd.concat(frames, ignore_index=True)
    if (out["available_date"] > out["date"]).fillna(False).any():
        raise AssertionError("lookahead: currency positioning released after signal date")
    return out


def attach_basket_positioning(events: pd.DataFrame, basket: pd.DataFrame) -> pd.DataFrame:
    right = basket[["available_date", "usd_position_z"]].copy()
    right["available_date"] = pd.to_datetime(right["available_date"])
    right = right.rename(columns={"available_date": "basket_available_date"})
    out = pd.merge_asof(
        events.sort_values("date"),
        right.sort_values("basket_available_date"),
        left_on="date",
        right_on="basket_available_date",
        direction="backward",
    )
    if (out["basket_available_date"] > out["date"]).fillna(False).any():
        raise AssertionError("lookahead: basket positioning released after signal date")
    return out


def month_end_events(
    fx: pd.DataFrame,
    flow: pd.DataFrame,
    cpos: pd.DataFrame,
    basket: pd.DataFrame,
) -> pd.DataFrame:
    flow = flow.copy()
    flow["signal_date"] = pd.to_datetime(flow["signal_date"])
    events = fx.merge(
        flow[["signal_date", "flow_proxy_z"]],
        left_on="date",
        right_on="signal_date",
        how="inner",
    ).rename(columns={"flow_proxy_z": "usd_flow_z"})
    events = attach_pair_positioning(events, cpos)
    events = attach_basket_positioning(events, basket)
    events["event_key"] = events["signal_date"]
    return events


def weekly_events(fx: pd.DataFrame, cpos: pd.DataFrame) -> pd.DataFrame:
    """One event per pair on the first FX trading day on/after each release."""
    releases = pd.DataFrame(
        {"release_date": pd.DatetimeIndex(cpos["available_date"].unique()).sort_values()}
    )
    frames: list[pd.DataFrame] = []
    for _, g in fx.groupby("pair", sort=False):
        matched = pd.merge_asof(
            releases,
            g.sort_values("date"),
            left_on="release_date",
            right_on="date",
            direction="forward",
        ).dropna(subset=["date"])
        matched = matched.drop_duplicates(subset=["date"], keep="last")
        frames.append(matched)
    events = pd.concat(frames, ignore_index=True)
    events = attach_pair_positioning(events, cpos)
    events["event_key"] = events["release_date"]
    events["usd_flow_z"] = np.nan
    return events


def cross_sectional_rank(events: pd.DataFrame, column: str, count: int = RANK_COUNT) -> pd.Series:
    """Short USD against the most USD-crowded currencies, long against the least."""
    side = pd.Series(0.0, index=events.index)
    for _, g in events.groupby("event_key"):
        z = g[column].dropna()
        if len(z) < 2 * count:
            continue
        ordered = z.sort_values()
        side.loc[ordered.index[:count]] = 1.0
        side.loc[ordered.index[-count:]] = -1.0
    return side


def candidate_exposures(events: pd.DataFrame, settings: dict, study: str) -> dict[str, pd.Series]:
    cfg = settings["signals"]
    theta_p = float(cfg["position_threshold"])
    theta_f = float(cfg["flow_threshold"])
    z = pd.to_numeric(events["pair_position_z"], errors="coerce")
    pct = pd.to_numeric(events["pair_position_percentile"], errors="coerce")
    am = pd.to_numeric(events["pair_am_z"], errors="coerce")

    def zeros() -> pd.Series:
        return pd.Series(0.0, index=events.index)

    contrarian = zeros()
    contrarian.loc[z >= theta_p] = -1.0
    contrarian.loc[z <= -theta_p] = 1.0

    tail = zeros()
    tail.loc[pct >= 0.90] = -1.0
    tail.loc[pct <= 0.10] = 1.0

    lm_am = contrarian.where((z * am) < 0, 0.0)

    out = {
        "pair_positioning_contrarian": contrarian,
        "pair_percentile_tail": tail,
        "pair_lm_vs_am_divergence": lm_am,
        "pair_cross_sectional_rank": cross_sectional_rank(events, "pair_position_z"),
    }
    if study == "month_end":
        basket = pd.to_numeric(events["usd_position_z"], errors="coerce")
        basket_side = zeros()
        basket_side.loc[basket >= theta_p] = -1.0
        basket_side.loc[basket <= -theta_p] = 1.0
        out["basket_positioning_reference"] = basket_side

        flow = pd.to_numeric(events["usd_flow_z"], errors="coerce")
        confirmed = contrarian.where(contrarian * flow >= theta_f, 0.0)
        out["pair_positioning_flow_confirmed"] = confirmed.fillna(0.0)
    return out


def evaluate_exposures(
    events: pd.DataFrame,
    exposures: dict[str, pd.Series],
    horizons: list[int],
    slippage_bps: float,
    study: str,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for model, exposure in exposures.items():
        for horizon in horizons:
            out = events[
                [
                    "event_key",
                    "date",
                    "pair",
                    "entry_spread_bps",
                    f"exit_spread_bps_{horizon}d",
                    f"usd_fwd_{horizon}d",
                ]
            ].rename(
                columns={
                    f"exit_spread_bps_{horizon}d": "exit_spread_bps",
                    f"usd_fwd_{horizon}d": "usd_forward_return",
                }
            )
            out = out.assign(
                study=study,
                model=model,
                horizon=horizon,
                trade_side=exposure.to_numpy(dtype=float),
            )
            out = out[out["usd_forward_return"].notna()]
            unit_cost = (out["entry_spread_bps"] + out["exit_spread_bps"]) / 2.0 + slippage_bps
            out["cost_bps"] = unit_cost * out["trade_side"].abs()
            out["gross_pnl"] = out["trade_side"] * out["usd_forward_return"]
            out["net_pnl"] = out["gross_pnl"] - out["cost_bps"].map(bps_to_return)
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def period_returns(evaluations: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight pairs per event, counting inactive pairs as zero return."""
    return (
        evaluations.groupby(["study", "model", "horizon", "event_key"], as_index=False)
        .agg(
            net_return=("net_pnl", "mean"),
            trades=("trade_side", lambda s: int((s != 0).sum())),
        )
        .sort_values(["study", "model", "horizon", "event_key"])
    )


def _first_active_period(group: pd.DataFrame) -> pd.DataFrame:
    active = group.index[group["trades"] > 0]
    return group.loc[active[0]:] if len(active) else group.iloc[0:0]


def summarize_returns(returns: pd.Series, periods_per_year: float) -> dict:
    r = returns.dropna()
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return {"periods": n, "total_return": np.nan, "sharpe": np.nan, "t_stat": np.nan,
                "p_value": np.nan, "max_drawdown": np.nan}
    equity = (1.0 + r).cumprod()
    peak = np.maximum.accumulate(np.r_[1.0, equity.to_numpy()])[1:]
    t_stat = r.mean() / (r.std(ddof=1) / np.sqrt(n))
    return {
        "periods": n,
        "total_return": float(equity.iloc[-1] - 1.0),
        "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year)),
        "t_stat": float(t_stat),
        "p_value": float(2.0 * st.t.sf(abs(t_stat), n - 1)),
        "max_drawdown": float((equity.to_numpy() / peak - 1.0).min()),
    }


def holm_adjust(p_values: pd.Series) -> pd.Series:
    p = p_values.dropna().sort_values()
    m = len(p)
    adjusted = pd.Series(np.nan, index=p_values.index)
    running = 0.0
    for rank, (idx, value) in enumerate(p.items()):
        running = max(running, min(1.0, (m - rank) * value))
        adjusted.loc[idx] = running
    return adjusted


def summarize_candidates(
    evaluations: pd.DataFrame,
    settings: dict,
) -> pd.DataFrame:
    periods = period_returns(evaluations)
    trades = evaluations[evaluations["trade_side"] != 0]
    train = float(settings["validation"]["train_frac"])
    valid = float(settings["validation"]["valid_frac"])
    rows: list[dict] = []
    for (study, model, horizon), g in periods.groupby(["study", "model", "horizon"]):
        g = _first_active_period(g.reset_index(drop=True))
        if g.empty:
            continue
        ppy = 12.0 if study == "month_end" else 52.0
        keys = pd.Series(g["event_key"].sort_values().unique())
        n = len(keys)
        cut1, cut2 = int(np.floor(n * train)), int(np.floor(n * (train + valid)))
        split_keys = {
            "development": set(keys.iloc[:cut1]),
            "validation": set(keys.iloc[cut1:cut2]),
            "holdout": set(keys.iloc[cut2:]),
        }
        t = trades[
            (trades["study"] == study)
            & (trades["model"] == model)
            & (trades["horizon"] == horizon)
            & (trades["event_key"] >= g["event_key"].min())
        ]
        row = {
            "study": study,
            "model": model,
            "horizon": int(horizon),
            "start": g["event_key"].min(),
            "end": g["event_key"].max(),
            **summarize_returns(g["net_return"], ppy),
            "trades": int(len(t)),
            "trade_win_rate": float((t["net_pnl"] > 0).mean()) if len(t) else np.nan,
        }
        for split, split_set in split_keys.items():
            part = g[g["event_key"].isin(split_set)]
            row[f"{split}_sharpe"] = summarize_returns(part["net_return"], ppy)["sharpe"]
            row[f"{split}_total_return"] = summarize_returns(part["net_return"], ppy)[
                "total_return"
            ]
        row["positive_in_all_splits"] = all(
            pd.notna(row[f"{s}_total_return"]) and row[f"{s}_total_return"] > 0 for s in SPLITS
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    out["holm_p_value"] = holm_adjust(out["p_value"])
    out["n_candidates_tested"] = int(out["p_value"].notna().sum())
    out["research_status"] = "exploratory_not_model_selection"
    return out.sort_values(["study", "horizon", "sharpe"], ascending=[True, True, False])


def offset_panels(offsets: range = range(3, 9)) -> pd.DataFrame:
    """Benchmark event panels rebuilt for each month-end signal day."""
    processed = ROOT / "data" / "processed"
    cross = load_cross_asset()
    calendar = load_fx_common_calendar()
    fx = pd.read_csv(processed / "fx_daily_g10_features.csv")
    basket = pd.read_csv(processed / "cftc_positioning_weekly.csv")
    frames: list[pd.DataFrame] = []
    for offset in offsets:
        flow = build_flow_panel(cross, signal_offset=offset, common_calendar=calendar)
        frames.append(build_event_panel(fx, flow, basket).assign(signal_offset=offset))
    return pd.concat(frames, ignore_index=True)


def offset_sensitivity(panels: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Re-run the unchanged benchmark models with different month-end signal days."""
    rows: list[pd.DataFrame] = []
    for offset, panel in panels.groupby("signal_offset"):
        evaluation = evaluate_models(panel, settings)
        monthly = build_monthly_returns(evaluation)
        perf = performance_table(
            monthly,
            evaluation[evaluation["trade_side"] != 0],
            sample=f"offset_T-{offset}",
        )
        perf.insert(1, "signal_offset", int(offset))
        rows.append(perf)
    return pd.concat(rows, ignore_index=True)


def run() -> dict[str, Path]:
    settings = load_settings()
    window = int(settings["signals"]["z_window_weeks"])
    slippage = float(settings["costs"]["slippage_bps"])
    processed = ROOT / "data" / "processed"

    pos = pd.read_csv(processed / "cftc_positioning_currency_combined.csv")
    cpos = currency_positioning(pos, window)
    fx = load_fx_events_base()
    flow = pd.read_csv(processed / "month_end_flow.csv")
    basket = pd.read_csv(processed / "cftc_positioning_weekly.csv")

    monthly_events = month_end_events(fx, flow, cpos, basket)
    weekly = weekly_events(fx, cpos)
    evaluations = pd.concat(
        [
            evaluate_exposures(
                monthly_events,
                candidate_exposures(monthly_events, settings, "month_end"),
                [int(h) for h in settings["signals"]["horizons"]],
                slippage,
                "month_end",
            ),
            evaluate_exposures(
                weekly,
                candidate_exposures(weekly, settings, "weekly"),
                [5],
                slippage,
                "weekly",
            ),
        ],
        ignore_index=True,
    )
    summary = summarize_candidates(evaluations, settings)
    panels = offset_panels()
    panels.to_csv(processed / "fx_event_panel_offsets.csv", index=False)
    offsets = offset_sensitivity(panels, settings)

    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": tables / "signal_research_summary.csv",
        "ledger": tables / "signal_research_ledger.csv",
        "offsets": tables / "signal_offset_sensitivity.csv",
    }
    summary.to_csv(paths["summary"], index=False)
    evaluations[evaluations["trade_side"] != 0].to_csv(paths["ledger"], index=False)
    offsets.to_csv(paths["offsets"], index=False)
    for path in paths.values():
        logger.info("Wrote %s", path)
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
