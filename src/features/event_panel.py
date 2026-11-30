"""Build the point-in-time monthly FX event panel used by every model."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def add_execution_fields(fx: pd.DataFrame, horizons: tuple[int, ...] = (1, 3, 5)) -> pd.DataFrame:
    """Attach next-open entry and h-th-close exit dates/spreads by pair."""
    frames: list[pd.DataFrame] = []
    for _, group in fx.sort_values(["pair", "date"]).groupby("pair", sort=False):
        g = group.copy()
        g["entry_date"] = g["date"].shift(-1)
        g["entry_spread_bps"] = g["spread_bps_open"].shift(-1)
        for horizon in horizons:
            g[f"exit_date_{horizon}d"] = g["date"].shift(-horizon)
            g[f"exit_spread_bps_{horizon}d"] = g["spread_bps_close"].shift(-horizon)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def compute_usd_mtd(fx: pd.DataFrame, signal_dates: pd.Series) -> pd.DataFrame:
    """Equal-weight mean pair USD MTD log return through each signal date."""
    rows: list[dict] = []
    for signal_date in pd.to_datetime(signal_dates).drop_duplicates().sort_values():
        month_start = signal_date.to_period("M").start_time
        sample = fx[(fx["date"] >= month_start) & (fx["date"] <= signal_date)]
        by_pair = sample.groupby("pair")["usd_logret_1d"].sum(min_count=1)
        rows.append(
            {
                "signal_date": signal_date,
                "usd_mtd_return": by_pair.mean() if not by_pair.empty else np.nan,
            }
        )
    return pd.DataFrame(rows)


def asof_positioning(flow: pd.DataFrame, positioning: pd.DataFrame) -> pd.DataFrame:
    """Join only positioning observations already available on signal_date."""
    left = flow.sort_values("signal_date").copy()
    right = positioning.sort_values("available_date").copy()
    joined = pd.merge_asof(
        left,
        right,
        left_on="signal_date",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    )
    invalid = joined["available_date"] > joined["signal_date"]
    if invalid.fillna(False).any():
        raise AssertionError("lookahead: positioning availability exceeds signal date")
    return joined


def build_event_panel(
    fx: pd.DataFrame,
    flow: pd.DataFrame,
    positioning: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 3, 5),
) -> pd.DataFrame:
    fx = fx.copy()
    flow = flow.copy()
    positioning = positioning.copy()
    fx["date"] = pd.to_datetime(fx["date"].astype(str), format="%Y%m%d")
    flow["signal_date"] = pd.to_datetime(flow["signal_date"])
    positioning["available_date"] = pd.to_datetime(positioning["available_date"])

    fx = add_execution_fields(fx, horizons)
    usd_mtd = compute_usd_mtd(fx, flow["signal_date"])
    flow = flow.drop(columns=["usd_mtd_return"], errors="ignore").merge(
        usd_mtd, on="signal_date", how="left", validate="one_to_one"
    )
    monthly = asof_positioning(flow, positioning)

    events = fx.merge(
        monthly,
        left_on="date",
        right_on="signal_date",
        how="inner",
        validate="many_to_one",
    )
    events["phase"] = "pre_month_end"
    events["quarter_end"] = events["signal_date"].dt.month.isin([3, 6, 9, 12])
    events["macro_event"] = ""
    events["asset_manager_z"] = np.nan
    events["flow_estimate_usd_bn"] = np.nan
    events["source"] = (
        "Tushare FXCM | CFTC TFF "
        + events["basket_method"].fillna("unknown").astype(str)
        + " | "
        + events["flow_source"].fillna("unknown").astype(str)
    )
    events["usd_position_z"] = events["usd_position_z"].astype(float)
    events["usd_flow_z"] = events["flow_proxy_z"].astype(float)
    events["analysis_eligible"] = (
        events["usd_position_z"].notna()
        & events["usd_flow_z"].notna()
        & events[[f"usd_fwd_{h}d" for h in horizons]].notna().all(axis=1)
    )

    base_cols = [
        "date",
        "pair",
        "usd_position_z",
        "usd_position_percentile",
        "usd_position_chg_1w",
        "usd_position_chg_4w",
        "usd_flow_z",
        "phase",
        "macro_event",
        "quarter_end",
        "asset_manager_z",
        "flow_estimate_usd_bn",
        "source",
        "available_date",
        "report_date",
        "publication_date",
        "usd_position_ratio",
        "usd_mtd_return",
        "flow_proxy_raw",
        "flow_proxy_percentile",
        "entry_date",
        "entry_spread_bps",
        "analysis_eligible",
    ]
    for horizon in horizons:
        base_cols.extend(
            [
                f"usd_fwd_{horizon}d",
                f"exit_date_{horizon}d",
                f"exit_spread_bps_{horizon}d",
            ]
        )
    panel = events[base_cols].sort_values(["date", "pair"]).reset_index(drop=True)
    return panel


def run() -> Path:
    processed = ROOT / "data" / "processed"
    fx = pd.read_csv(processed / "fx_daily_g10_features.csv")
    flow = pd.read_csv(processed / "month_end_flow.csv")
    positioning = pd.read_csv(processed / "cftc_positioning_weekly.csv")
    panel = build_event_panel(fx, flow, positioning)
    out = processed / "fx_backtest_event_panel.csv"
    panel.to_csv(out, index=False)
    logger.info(
        "Wrote %s (%d rows, %d eligible)",
        out,
        len(panel),
        int(panel["analysis_eligible"].sum()),
    )
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
