"""Research 1 — Positioning Signal Enhancement.

Core question: do extreme crowded positions predict better than ordinary
positions?  Exploratory only; does not replace the four pre-registered models.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import yaml

from src.backtest.execution import bps_to_return
from src.backtest.signal_research import holm_adjust, load_fx_events_base, summarize_returns
from src.features.positioning_structure import run as build_structure

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

SPLITS = ("development", "validation", "holdout")


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def attach_structure(events: pd.DataFrame, structure: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "available_date",
        "usd_position_ratio",
        "usd_net_over_gross",
        "usd_long_share",
        "usd_gross_over_oi",
        "usd_position_z",
        "usd_position_percentile",
        "usd_net_gross_z",
        "usd_net_gross_percentile",
        "usd_gross_oi_z",
        "usd_position_chg_1w",
        "usd_position_chg_4w",
        "usd_position_accel_1w",
        "usd_position_chg_1w_z",
        "usd_position_accel_1w_z",
        "abs_position_z",
        "abs_position_percentile_dist",
    ]
    right = structure[keep].copy()
    right["available_date"] = pd.to_datetime(right["available_date"])
    right = right.rename(columns={"available_date": "pos_available_date"})
    out = pd.merge_asof(
        events.sort_values("date"),
        right.sort_values("pos_available_date"),
        left_on="date",
        right_on="pos_available_date",
        direction="backward",
    )
    if (out["pos_available_date"] > out["date"]).fillna(False).any():
        raise AssertionError("lookahead: structure positioning after signal date")
    return out


def month_end_signal_dates(fx: pd.DataFrame, offset: int = 5) -> pd.DatetimeIndex:
    cal = (
        fx.dropna(subset=["mid_close"])
        .pivot_table(index="date", columns="pair", values="mid_close", aggfunc="last")
        .dropna(how="any")
        .index
    )
    rows = []
    df = pd.DataFrame({"date": pd.DatetimeIndex(cal)})
    df["ym"] = df["date"].dt.to_period("M")
    for _, g in df.groupby("ym"):
        g = g.sort_values("date")
        if len(g) >= offset:
            rows.append(g.iloc[-offset]["date"])
    return pd.DatetimeIndex(rows)


def build_month_end_events(
    fx: pd.DataFrame,
    structure: pd.DataFrame,
    offset: int = 5,
) -> pd.DataFrame:
    signals = month_end_signal_dates(fx, offset=offset)
    events = fx[fx["date"].isin(signals)].copy()
    events["event_key"] = events["date"]
    events = attach_structure(events, structure)
    events = events.dropna(subset=["usd_position_z", "usd_fwd_5d"])
    return events


def crowding_bucket(abs_z: pd.Series) -> pd.Series:
    out = pd.Series("ordinary", index=abs_z.index, dtype=object)
    out = out.mask(abs_z >= 1.0, "crowded")
    out = out.mask(abs_z >= 1.5, "extreme")
    out = out.mask(abs_z.isna(), np.nan)
    return out


def bucket_event_study(events: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    monthly = events.groupby("event_key", as_index=False).agg(
        {
            "usd_position_z": "first",
            "abs_position_z": "first",
            **{f"usd_fwd_{h}d": "mean" for h in horizons},
        }
    )
    monthly["bucket"] = crowding_bucket(monthly["abs_position_z"])
    for h in horizons:
        monthly[f"fade_pnl_{h}d"] = -np.sign(monthly["usd_position_z"]) * monthly[
            f"usd_fwd_{h}d"
        ]

    rows: list[dict] = []
    for bucket, g in monthly.dropna(subset=["bucket"]).groupby("bucket"):
        for h in horizons:
            r = g[f"fade_pnl_{h}d"].dropna()
            n = len(r)
            sem = st.sem(r) if n > 1 else np.nan
            rows.append(
                {
                    "bucket": bucket,
                    "horizon": h,
                    "n": n,
                    "mean_fade_return": float(r.mean()) if n else np.nan,
                    "median_fade_return": float(r.median()) if n else np.nan,
                    "hit_rate": float((r > 0).mean()) if n else np.nan,
                    "t_stat": float(r.mean() / sem) if n > 1 and sem > 0 else np.nan,
                    "p_value": (
                        float(2 * st.t.sf(abs(r.mean() / sem), n - 1))
                        if n > 1 and sem > 0
                        else np.nan
                    ),
                }
            )
    for h in horizons:
        ext = monthly.loc[monthly["bucket"] == "extreme", f"fade_pnl_{h}d"].dropna()
        ord_ = monthly.loc[monthly["bucket"] == "ordinary", f"fade_pnl_{h}d"].dropna()
        if len(ext) > 1 and len(ord_) > 1:
            t = st.ttest_ind(ext, ord_, equal_var=False)
            rows.append(
                {
                    "bucket": "extreme_minus_ordinary",
                    "horizon": h,
                    "n": int(len(ext) + len(ord_)),
                    "mean_fade_return": float(ext.mean() - ord_.mean()),
                    "median_fade_return": float(ext.median() - ord_.median()),
                    "hit_rate": np.nan,
                    "t_stat": float(t.statistic),
                    "p_value": float(t.pvalue),
                }
            )
    return pd.DataFrame(rows)


def candidate_sides(events: pd.DataFrame, theta_p: float = 1.5) -> dict[str, pd.Series]:
    z = pd.to_numeric(events["usd_position_z"], errors="coerce")
    pct = pd.to_numeric(events["usd_position_percentile"], errors="coerce")
    ng = pd.to_numeric(events["usd_net_gross_z"], errors="coerce")
    chg = pd.to_numeric(events["usd_position_chg_1w"], errors="coerce")
    chg4 = pd.to_numeric(events["usd_position_chg_4w"], errors="coerce")
    accel = pd.to_numeric(events["usd_position_accel_1w"], errors="coerce")
    abs_z = z.abs()

    def zeros() -> pd.Series:
        return pd.Series(0.0, index=events.index)

    def contrarian(signal: pd.Series, threshold: float) -> pd.Series:
        out = zeros()
        out = out.mask(signal >= threshold, -1.0)
        out = out.mask(signal <= -threshold, 1.0)
        return out.fillna(0.0)

    baseline = contrarian(z, theta_p)

    extreme_only = zeros()
    extreme_only = extreme_only.mask(abs_z >= 2.0, -np.sign(z)).fillna(0.0)

    percentile_tail = zeros()
    percentile_tail = percentile_tail.mask(pct >= 0.90, -1.0)
    percentile_tail = percentile_tail.mask(pct <= 0.10, 1.0)

    percentile_05 = zeros()
    percentile_05 = percentile_05.mask(pct >= 0.95, -1.0)
    percentile_05 = percentile_05.mask(pct <= 0.05, 1.0)

    change_confirmed = baseline.where((z * chg4) > 0, 0.0).fillna(0.0)
    accel_confirmed = baseline.where((z * accel) > 0, 0.0).fillna(0.0)
    weekly_extension = baseline.where((z * chg) > 0, 0.0).fillna(0.0)
    net_gross = contrarian(ng, theta_p)

    intensity = zeros()
    active = abs_z >= theta_p
    intensity.loc[active] = (
        -np.sign(z.loc[active]) * ((abs_z.loc[active] - theta_p) / 1.0)
    ).clip(-1.5, 1.5)

    ordinary_only = zeros()
    ordinary_mask = (abs_z >= 0.5) & (abs_z < 1.0)
    ordinary_only.loc[ordinary_mask] = -np.sign(z.loc[ordinary_mask])

    crowded_band = zeros()
    crowded_mask = (abs_z >= 1.0) & (abs_z < 1.5)
    crowded_band.loc[crowded_mask] = -np.sign(z.loc[crowded_mask])

    return {
        "baseline_z_1_5": baseline,
        "extreme_z_2_0": extreme_only,
        "percentile_10_90": percentile_tail.fillna(0.0),
        "percentile_05_95": percentile_05.fillna(0.0),
        "change4w_confirmed": change_confirmed,
        "weekly_extension": weekly_extension,
        "accel_confirmed": accel_confirmed,
        "net_over_gross_z": net_gross,
        "intensity_scaled": intensity.fillna(0.0),
        "ordinary_band_0_5_1_0": ordinary_only.fillna(0.0),
        "crowded_band_1_0_1_5": crowded_band.fillna(0.0),
    }


def evaluate_sides(
    events: pd.DataFrame,
    sides: dict[str, pd.Series],
    horizons: list[int],
    slippage_bps: float,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for model, side in sides.items():
        for h in horizons:
            out = events[
                [
                    "event_key",
                    "date",
                    "pair",
                    "entry_spread_bps",
                    f"exit_spread_bps_{h}d",
                    f"usd_fwd_{h}d",
                ]
            ].rename(
                columns={
                    f"exit_spread_bps_{h}d": "exit_spread_bps",
                    f"usd_fwd_{h}d": "usd_forward_return",
                }
            )
            out = out.assign(
                model=model,
                horizon=h,
                trade_side=side.to_numpy(dtype=float),
            )
            out = out[out["usd_forward_return"].notna()]
            unit = (out["entry_spread_bps"] + out["exit_spread_bps"]) / 2.0 + slippage_bps
            out["cost_bps"] = unit * out["trade_side"].abs()
            out["gross_pnl"] = out["trade_side"] * out["usd_forward_return"]
            out["net_pnl"] = out["gross_pnl"] - out["cost_bps"].map(bps_to_return)
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def summarize_strategies(evaluations: pd.DataFrame, settings: dict) -> pd.DataFrame:
    periods = (
        evaluations.groupby(["model", "horizon", "event_key"], as_index=False)
        .agg(
            net_return=("net_pnl", "mean"),
            trades=("trade_side", lambda s: int((s != 0).sum())),
        )
        .sort_values(["model", "horizon", "event_key"])
    )
    train = float(settings["validation"]["train_frac"])
    valid = float(settings["validation"]["valid_frac"])
    active_trades = evaluations[evaluations["trade_side"] != 0]
    rows: list[dict] = []
    for (model, horizon), g in periods.groupby(["model", "horizon"]):
        keys = pd.Series(g["event_key"].sort_values().unique())
        n = len(keys)
        cut1 = int(np.floor(n * train))
        cut2 = int(np.floor(n * (train + valid)))
        split_keys = {
            "development": set(keys.iloc[:cut1]),
            "validation": set(keys.iloc[cut1:cut2]),
            "holdout": set(keys.iloc[cut2:]),
        }
        t = active_trades[
            (active_trades["model"] == model) & (active_trades["horizon"] == horizon)
        ]
        row = {
            "model": model,
            "horizon": int(horizon),
            "start": g["event_key"].min(),
            "end": g["event_key"].max(),
            **summarize_returns(g["net_return"], 12.0),
            "trades": int(len(t)),
            "trade_win_rate": float((t["net_pnl"] > 0).mean()) if len(t) else np.nan,
        }
        for split, keyset in split_keys.items():
            part = g[g["event_key"].isin(keyset)]
            stats = summarize_returns(part["net_return"], 12.0)
            row[f"{split}_sharpe"] = stats["sharpe"]
            row[f"{split}_total_return"] = stats["total_return"]
        row["positive_in_all_splits"] = all(
            pd.notna(row[f"{s}_total_return"]) and row[f"{s}_total_return"] > 0
            for s in SPLITS
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    out["holm_p_value"] = holm_adjust(out["p_value"])
    out["n_candidates_tested"] = int(out["p_value"].notna().sum())
    out["research_status"] = "exploratory_research_1_positioning"
    return out.sort_values(["horizon", "sharpe"], ascending=[True, False])


def improvement_verdict(summary: pd.DataFrame, event_study: pd.DataFrame) -> dict:
    five = summary[summary["horizon"] == 5].copy()
    baseline = five[five["model"] == "baseline_z_1_5"].iloc[0]
    candidates = five[five["model"] != "baseline_z_1_5"]
    better = candidates[
        (candidates["sharpe"] > baseline["sharpe"])
        & (candidates["positive_in_all_splits"])
        & (candidates["holm_p_value"] < 0.10)
    ]
    contrast = event_study[
        (event_study["bucket"] == "extreme_minus_ordinary") & (event_study["horizon"] == 5)
    ]
    contrast_ok = (
        bool(len(contrast))
        and float(contrast.iloc[0]["mean_fade_return"]) > 0
        and float(contrast.iloc[0]["p_value"]) < 0.10
    )
    return {
        "baseline_5d_sharpe": float(baseline["sharpe"]),
        "n_candidates_beating_gate": int(len(better)),
        "best_candidate": better.iloc[0]["model"] if len(better) else None,
        "best_candidate_sharpe": float(better.iloc[0]["sharpe"]) if len(better) else None,
        "extreme_vs_ordinary_significant": contrast_ok,
        "push_recommended": bool(len(better) or contrast_ok),
    }


def run() -> dict[str, Path]:
    settings = load_settings()
    structure_path = ROOT / "data" / "processed" / "cftc_positioning_structure_weekly.csv"
    if not structure_path.exists():
        build_structure()
    structure = pd.read_csv(structure_path, parse_dates=["available_date"])
    fx = load_fx_events_base()
    offset = int(settings["signals"]["primary_offset_from_month_end"])
    events = build_month_end_events(fx, structure, offset=offset)
    horizons = [int(h) for h in settings["signals"]["horizons"]]
    slippage = float(settings["costs"]["slippage_bps"])
    theta_p = float(settings["signals"]["position_threshold"])

    event_study = bucket_event_study(events, horizons)
    sides = candidate_sides(events, theta_p=theta_p)
    evaluations = evaluate_sides(events, sides, horizons, slippage)
    summary = summarize_strategies(evaluations, settings)
    verdict = improvement_verdict(summary, event_study)

    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    paths = {
        "event_study": tables / "positioning_research_event_study.csv",
        "summary": tables / "positioning_research_summary.csv",
        "ledger": tables / "positioning_research_ledger.csv",
        "verdict": tables / "positioning_research_verdict.json",
    }
    event_study.to_csv(paths["event_study"], index=False)
    summary.to_csv(paths["summary"], index=False)
    evaluations[evaluations["trade_side"] != 0].to_csv(paths["ledger"], index=False)
    paths["verdict"].write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    for path in paths.values():
        logger.info("Wrote %s", path)
    logger.info("Research 1 verdict: %s", verdict)
    return paths


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
