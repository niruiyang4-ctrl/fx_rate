"""Relative-value / portfolio positioning research.

Core question: can positioning differences across currencies build a more
stable FX portfolio than the absolute USD-basket contrarian?

Exploratory only — does not replace the four pre-registered benchmarks.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest.execution import bps_to_return
from src.backtest.positioning_research import month_end_signal_dates
from src.backtest.signal_research import (
    attach_basket_positioning,
    attach_pair_positioning,
    currency_positioning,
    holm_adjust,
    load_fx_events_base,
    summarize_returns,
)

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

SPLITS = ("development", "validation", "holdout")
RANK_LEGS = 2


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_month_end_panel(
    fx: pd.DataFrame,
    cpos: pd.DataFrame,
    basket: pd.DataFrame,
    offset: int = 5,
) -> pd.DataFrame:
    """T-offset month-end events with currency + basket positioning (PIT)."""
    signals = month_end_signal_dates(fx, offset=offset)
    events = fx[fx["date"].isin(signals)].copy()
    events["event_key"] = events["date"]
    events = attach_pair_positioning(events, cpos)
    events = attach_basket_positioning(events, basket)
    events = events.dropna(subset=["pair_position_z", "usd_position_z", "usd_fwd_5d"])
    events["residual_z"] = (
        pd.to_numeric(events["pair_position_z"], errors="coerce")
        - pd.to_numeric(events["usd_position_z"], errors="coerce")
    )
    return events


def _zeros(index: pd.Index) -> pd.Series:
    return pd.Series(0.0, index=index, dtype=float)


def _normalize_gross(weights: pd.Series) -> pd.Series:
    """Unit gross exposure; keep dollar neutrality of the raw weights."""
    gross = float(weights.abs().sum())
    if gross <= 0:
        return weights
    return weights / gross


def weights_usd_basket_absolute(
    events: pd.DataFrame, threshold: float = 1.5
) -> pd.Series:
    """Equal-weight directional USD basket fade when |z| >= threshold."""
    w = _zeros(events.index)
    basket = pd.to_numeric(events["usd_position_z"], errors="coerce")
    for _, g in events.groupby("event_key"):
        z = basket.loc[g.index]
        z0 = z.dropna()
        if z0.empty or abs(float(z0.iloc[0])) < threshold:
            continue
        side = -float(np.sign(z0.iloc[0]))
        w.loc[g.index] = side / len(g)
    return w


def weights_currency_rank(
    events: pd.DataFrame,
    column: str = "pair_position_z",
    count: int = RANK_LEGS,
) -> pd.Series:
    """Market-neutral: long least-USD-crowded / short most-USD-crowded."""
    w = _zeros(events.index)
    for _, g in events.groupby("event_key"):
        z = pd.to_numeric(g[column], errors="coerce").dropna()
        if len(z) < 2 * count:
            continue
        ordered = z.sort_values()
        long_idx = ordered.index[:count]
        short_idx = ordered.index[-count:]
        raw = _zeros(g.index)
        raw.loc[long_idx] = 1.0
        raw.loc[short_idx] = -1.0
        w.loc[g.index] = _normalize_gross(raw)
    return w


def weights_relative_divergence(
    events: pd.DataFrame,
    column: str = "residual_z",
    threshold: float = 1.0,
) -> pd.Series:
    """Fade idiosyncratic crowding vs basket; dollar-neutral across active legs."""
    w = _zeros(events.index)
    for _, g in events.groupby("event_key"):
        resid = pd.to_numeric(g[column], errors="coerce")
        active = resid.abs() >= threshold
        if int(active.sum()) < 2:
            continue
        raw = _zeros(g.index)
        signed = -np.sign(resid.loc[active])
        signed = signed - signed.mean()
        raw.loc[active] = signed.to_numpy(dtype=float)
        if float(raw.abs().sum()) <= 0:
            continue
        w.loc[g.index] = _normalize_gross(raw)
    return w


def weights_g10_rotation(
    events: pd.DataFrame,
    column: str = "pair_position_z",
) -> pd.Series:
    """Continuous dollar-neutral rotation from cross-sectional ranks."""
    w = _zeros(events.index)
    for _, g in events.groupby("event_key"):
        z = pd.to_numeric(g[column], errors="coerce")
        valid = z.dropna()
        if len(valid) < 3:
            continue
        ranks = valid.rank(method="average")
        score = ranks.mean() - ranks
        raw = _zeros(g.index)
        raw.loc[score.index] = score.to_numpy(dtype=float)
        raw = raw - raw.mean()
        if float(raw.abs().sum()) <= 0:
            continue
        w.loc[g.index] = _normalize_gross(raw)
    return w

def candidate_weights(
    events: pd.DataFrame, theta_p: float = 1.5
) -> dict[str, pd.Series]:
    return {
        "usd_basket_absolute": weights_usd_basket_absolute(events, threshold=theta_p),
        "currency_rank_ls": weights_currency_rank(events, "pair_position_z", RANK_LEGS),
        "relative_divergence": weights_relative_divergence(
            events, "residual_z", threshold=1.0
        ),
        "g10_rotation": weights_g10_rotation(events, "pair_position_z"),
        "currency_rank_ls_k3": weights_currency_rank(events, "pair_position_z", 3),
        "relative_divergence_0_5": weights_relative_divergence(
            events, "residual_z", threshold=0.5
        ),
        "g10_rotation_residual": weights_g10_rotation(events, "residual_z"),
    }


def evaluate_weights(
    events: pd.DataFrame,
    weight_map: dict[str, pd.Series],
    horizons: list[int],
    slippage_bps: float,
) -> pd.DataFrame:
    """Portfolio-weighted PnL: sum(w * usd_fwd) minus unit-gross costs."""
    rows: list[pd.DataFrame] = []
    for model, weights in weight_map.items():
        for h in horizons:
            out = events[
                [
                    "event_key",
                    "date",
                    "pair",
                    "currency",
                    "entry_spread_bps",
                    f"exit_spread_bps_{h}d",
                    f"usd_fwd_{h}d",
                    "pair_position_z",
                    "usd_position_z",
                    "residual_z",
                ]
            ].rename(
                columns={
                    f"exit_spread_bps_{h}d": "exit_spread_bps",
                    f"usd_fwd_{h}d": "usd_forward_return",
                }
            )
            out = out.assign(model=model, horizon=h, weight=weights.to_numpy(dtype=float))
            out = out[out["usd_forward_return"].notna()]
            unit = (out["entry_spread_bps"] + out["exit_spread_bps"]) / 2.0 + slippage_bps
            out["cost_bps"] = unit * out["weight"].abs()
            out["gross_pnl"] = out["weight"] * out["usd_forward_return"]
            out["net_pnl"] = out["gross_pnl"] - out["cost_bps"].map(bps_to_return)
            out["trade_side"] = np.sign(out["weight"])
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def portfolio_periods(evaluations: pd.DataFrame) -> pd.DataFrame:
    """One portfolio return per event (weights already unit-gross when active)."""
    return (
        evaluations.groupby(["model", "horizon", "event_key"], as_index=False)
        .agg(
            net_return=("net_pnl", "sum"),
            gross_return=("gross_pnl", "sum"),
            cost_return=("cost_bps", lambda s: bps_to_return(float(s.sum()))),
            gross_exposure=("weight", lambda s: float(np.abs(s).sum())),
            net_exposure=("weight", "sum"),
            n_legs=("weight", lambda s: int((np.abs(s) > 1e-12).sum())),
        )
        .sort_values(["model", "horizon", "event_key"])
    )


def turnover_series(evaluations: pd.DataFrame, model: str, horizon: int) -> float:
    """Average one-way turnover of portfolio weights across consecutive events."""
    sub = evaluations[
        (evaluations["model"] == model) & (evaluations["horizon"] == horizon)
    ][["event_key", "pair", "weight"]].copy()
    if sub.empty:
        return float("nan")
    wide = sub.pivot_table(
        index="event_key", columns="pair", values="weight", aggfunc="sum"
    )
    wide = wide.sort_index().fillna(0.0)
    if len(wide) < 2:
        return 0.0
    diffs = wide.diff().iloc[1:].abs().sum(axis=1)
    return float(0.5 * diffs.mean())


def calmar_from_returns(returns: pd.Series, periods_per_year: float = 12.0) -> float:
    r = returns.dropna()
    if len(r) < 3:
        return float("nan")
    equity = (1.0 + r).cumprod()
    years = len(r) / periods_per_year
    if years <= 0 or equity.iloc[-1] <= 0:
        return float("nan")
    cagr = float(equity.iloc[-1] ** (1.0 / years) - 1.0)
    peak = np.maximum.accumulate(np.r_[1.0, equity.to_numpy()])[1:]
    mdd = float((equity.to_numpy() / peak - 1.0).min())
    if not np.isfinite(mdd) or mdd >= 0:
        return float("nan")
    return cagr / abs(mdd)

def summarize_portfolios(
    evaluations: pd.DataFrame,
    settings: dict,
    periods_per_year: float = 12.0,
) -> pd.DataFrame:
    periods = portfolio_periods(evaluations)
    train = float(settings["validation"]["train_frac"])
    valid = float(settings["validation"]["valid_frac"])
    rows: list[dict] = []
    for (model, horizon), g in periods.groupby(["model", "horizon"]):
        g = g.sort_values("event_key").reset_index(drop=True)
        keys = pd.Series(g["event_key"].sort_values().unique())
        n = len(keys)
        cut1 = int(np.floor(n * train))
        cut2 = int(np.floor(n * (train + valid)))
        split_keys = {
            "development": set(keys.iloc[:cut1]),
            "validation": set(keys.iloc[cut1:cut2]),
            "holdout": set(keys.iloc[cut2:]),
        }
        stats = summarize_returns(g["net_return"], periods_per_year)
        mdd = stats["max_drawdown"]
        total = stats["total_return"]
        row = {
            "model": model,
            "horizon": int(horizon),
            "start": g["event_key"].min(),
            "end": g["event_key"].max(),
            **stats,
            "calmar": calmar_from_returns(g["net_return"], periods_per_year),
            "return_over_dd": (
                float(total / abs(mdd))
                if pd.notna(total) and pd.notna(mdd) and mdd < 0
                else np.nan
            ),
            "avg_gross_exposure": float(g["gross_exposure"].mean()),
            "avg_abs_net_exposure": float(g["net_exposure"].abs().mean()),
            "avg_n_legs": float(g["n_legs"].mean()),
            "turnover": turnover_series(evaluations, model, int(horizon)),
            "active_periods": int((g["gross_exposure"] > 1e-12).sum()),
            "trades": int(
                (
                    (evaluations["model"] == model)
                    & (evaluations["horizon"] == horizon)
                    & (evaluations["weight"].abs() > 1e-12)
                ).sum()
            ),
        }
        for split, keyset in split_keys.items():
            part = g[g["event_key"].isin(keyset)]
            s = summarize_returns(part["net_return"], periods_per_year)
            row[f"{split}_sharpe"] = s["sharpe"]
            row[f"{split}_total_return"] = s["total_return"]
            row[f"{split}_max_drawdown"] = s["max_drawdown"]
        row["positive_in_all_splits"] = all(
            pd.notna(row[f"{s}_total_return"]) and row[f"{s}_total_return"] > 0
            for s in SPLITS
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    out["holm_p_value"] = holm_adjust(out["p_value"])
    out["n_candidates_tested"] = int(out["p_value"].notna().sum())
    out["research_status"] = "exploratory_relative_positioning"
    return out.sort_values(["horizon", "sharpe"], ascending=[True, False])


def improvement_verdict(summary: pd.DataFrame) -> dict:
    """Push gate vs absolute USD basket on the shared sample (5d primary)."""
    five = summary[summary["horizon"] == 5].copy()
    if five.empty or "usd_basket_absolute" not in set(five["model"]):
        return {
            "baseline_5d_sharpe": None,
            "n_candidates_beating_gate": 0,
            "best_candidate": None,
            "push_recommended": False,
            "reason": "missing baseline or empty summary",
        }
    baseline = five[five["model"] == "usd_basket_absolute"].iloc[0]
    candidates = five[five["model"] != "usd_basket_absolute"]

    sharpe_gate = candidates[
        (candidates["sharpe"] > baseline["sharpe"])
        & (candidates["positive_in_all_splits"])
        & (candidates["holm_p_value"] < 0.10)
    ]
    dd_gate = candidates[
        (candidates["max_drawdown"] > baseline["max_drawdown"])
        & (candidates["sharpe"] >= 0.9 * baseline["sharpe"])
        & (candidates["positive_in_all_splits"])
    ]
    if len(dd_gate) and pd.notna(baseline["max_drawdown"]) and baseline["max_drawdown"] < 0:
        dd_gate = dd_gate[dd_gate["max_drawdown"] >= 0.8 * baseline["max_drawdown"]]

    beaters = pd.concat([sharpe_gate, dd_gate]).drop_duplicates(subset=["model"])
    best = None
    if len(beaters):
        best = beaters.sort_values("sharpe", ascending=False).iloc[0]

    return {
        "baseline_5d_sharpe": float(baseline["sharpe"]),
        "baseline_5d_max_drawdown": (
            float(baseline["max_drawdown"])
            if pd.notna(baseline["max_drawdown"])
            else None
        ),
        "baseline_positive_in_all_splits": bool(baseline["positive_in_all_splits"]),
        "n_candidates_beating_gate": int(len(beaters)),
        "best_candidate": None if best is None else str(best["model"]),
        "best_candidate_sharpe": None if best is None else float(best["sharpe"]),
        "best_candidate_max_drawdown": (
            None
            if best is None or pd.isna(best["max_drawdown"])
            else float(best["max_drawdown"])
        ),
        "push_recommended": bool(len(beaters)),
        "reason": (
            "relative/portfolio candidate beats absolute basket gate"
            if len(beaters)
            else "no relative candidate clearly improves vs absolute basket"
        ),
    }


def neutrality_report(evaluations: pd.DataFrame) -> pd.DataFrame:
    """Average |net exposure| for relative strategies (should be ~0)."""
    periods = portfolio_periods(evaluations)
    rows = []
    for model, g in periods.groupby("model"):
        active = g[g["gross_exposure"] > 1e-12]
        rows.append(
            {
                "model": model,
                "avg_net_exposure_active": (
                    float(active["net_exposure"].mean()) if len(active) else np.nan
                ),
                "max_abs_net_exposure_active": (
                    float(active["net_exposure"].abs().max()) if len(active) else np.nan
                ),
                "avg_gross_exposure": float(g["gross_exposure"].mean()),
            }
        )
    return pd.DataFrame(rows)

def run() -> dict[str, Path]:
    settings = load_settings()
    processed = ROOT / "data" / "processed"
    window = int(settings["signals"]["z_window_weeks"])
    theta_p = float(settings["signals"]["position_threshold"])
    offset = int(settings["signals"]["primary_offset_from_month_end"])
    horizons = [int(h) for h in settings["signals"]["horizons"]]
    slippage = float(settings["costs"]["slippage_bps"])

    pos = pd.read_csv(processed / "cftc_positioning_currency_combined.csv")
    cpos = currency_positioning(pos, window)
    basket = pd.read_csv(
        processed / "cftc_positioning_weekly.csv",
        parse_dates=["available_date"],
    )
    structure_path = processed / "cftc_positioning_structure_weekly.csv"
    if structure_path.exists():
        structure = pd.read_csv(structure_path, parse_dates=["available_date"])
        if "usd_position_z" in structure.columns:
            basket = structure

    fx = load_fx_events_base()
    events = build_month_end_panel(fx, cpos, basket, offset=offset)
    weight_map = candidate_weights(events, theta_p=theta_p)
    evaluations = evaluate_weights(events, weight_map, horizons, slippage)
    summary = summarize_portfolios(evaluations, settings)
    neutrality = neutrality_report(evaluations)
    verdict = improvement_verdict(summary)

    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary": tables / "relative_positioning_summary.csv",
        "ledger": tables / "relative_positioning_ledger.csv",
        "neutrality": tables / "relative_positioning_neutrality.csv",
        "comparison": tables / "relative_positioning_comparison_5d.csv",
        "verdict": tables / "relative_positioning_verdict.json",
    }
    summary.to_csv(paths["summary"], index=False)
    evaluations[evaluations["weight"].abs() > 1e-12].to_csv(paths["ledger"], index=False)
    neutrality.to_csv(paths["neutrality"], index=False)

    compare_cols = [
        "model",
        "horizon",
        "periods",
        "sharpe",
        "max_drawdown",
        "calmar",
        "return_over_dd",
        "total_return",
        "trades",
        "turnover",
        "avg_gross_exposure",
        "avg_abs_net_exposure",
        "development_sharpe",
        "validation_sharpe",
        "holdout_sharpe",
        "positive_in_all_splits",
        "holm_p_value",
        "p_value",
    ]
    primary = [
        "usd_basket_absolute",
        "currency_rank_ls",
        "relative_divergence",
        "g10_rotation",
    ]
    comparison = summary[
        (summary["horizon"] == 5) & (summary["model"].isin(primary))
    ][compare_cols].sort_values("sharpe", ascending=False)
    comparison.to_csv(paths["comparison"], index=False)
    paths["verdict"].write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    for path in paths.values():
        logger.info("Wrote %s", path)
    logger.info("Relative positioning verdict: %s", verdict)
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
