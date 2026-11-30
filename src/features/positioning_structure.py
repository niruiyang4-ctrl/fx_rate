"""USD-basket positioning structure features for Research 1.

Extends the Combined TFF notional basket with gross long/short, OI-normalized
ratios, rolling percentiles / Z-scores, weekly changes, and acceleration.
All rolling statistics use only prior history within each series.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.positioning import (
    attach_usd_fx,
    enrich_positions,
    load_fx_mids,
    load_settings,
    rolling_percentile,
    rolling_z,
)

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def build_structure_basket(pos: pd.DataFrame) -> pd.DataFrame:
    """One row per release: USD-signed LM gross/net notionals and OI ratios."""
    tmp = pos.dropna(subset=["usd_per_fc", "contract_size", "open_interest"]).copy()
    size = tmp["contract_size"].astype(float) * tmp["usd_per_fc"].astype(float)
    # Long FC futures => short USD; short FC futures => long USD.
    tmp["usd_gross_long_notional"] = tmp["lm_short"].astype(float) * size
    tmp["usd_gross_short_notional"] = tmp["lm_long"].astype(float) * size
    tmp["usd_net_notional"] = tmp["usd_gross_long_notional"] - tmp["usd_gross_short_notional"]
    tmp["oi_notional_usd"] = tmp["open_interest"].astype(float) * size

    g = (
        tmp.groupby(
            ["report_date", "publication_date", "available_date", "available_timestamp"],
            as_index=False,
        )
        .agg(
            usd_gross_long_notional=("usd_gross_long_notional", "sum"),
            usd_gross_short_notional=("usd_gross_short_notional", "sum"),
            usd_net_notional=("usd_net_notional", "sum"),
            oi_notional_usd=("oi_notional_usd", "sum"),
            n_currencies=("currency", "nunique"),
            currencies=("currency", lambda s: ",".join(sorted(s.unique()))),
        )
    )
    gross = g["usd_gross_long_notional"] + g["usd_gross_short_notional"]
    g["usd_gross_notional"] = gross
    g["usd_position_ratio"] = g["usd_net_notional"] / g["oi_notional_usd"].replace(0, np.nan)
    g["usd_net_over_gross"] = g["usd_net_notional"] / gross.replace(0, np.nan)
    g["usd_long_share"] = g["usd_gross_long_notional"] / gross.replace(0, np.nan)
    g["usd_short_share"] = g["usd_gross_short_notional"] / gross.replace(0, np.nan)
    g["usd_gross_over_oi"] = gross / g["oi_notional_usd"].replace(0, np.nan)
    g["basket_method"] = "notional_structure"
    return g.sort_values("available_date").reset_index(drop=True)


def add_structure_transforms(basket: pd.DataFrame, window: int = 156) -> pd.DataFrame:
    out = basket.copy()
    ratio = out["usd_position_ratio"]
    net_gross = out["usd_net_over_gross"]

    out["usd_position_z"] = rolling_z(ratio, window)
    out["usd_position_percentile"] = rolling_percentile(ratio, window)
    out["usd_net_gross_z"] = rolling_z(net_gross, window)
    out["usd_net_gross_percentile"] = rolling_percentile(net_gross, window)
    out["usd_gross_oi_z"] = rolling_z(out["usd_gross_over_oi"], window)
    out["usd_gross_oi_percentile"] = rolling_percentile(out["usd_gross_over_oi"], window)

    out["usd_position_chg_1w"] = ratio.diff(1)
    out["usd_position_chg_4w"] = ratio.diff(4)
    out["usd_position_accel_1w"] = out["usd_position_chg_1w"].diff(1)
    out["usd_position_chg_1w_z"] = rolling_z(out["usd_position_chg_1w"], window)
    out["usd_position_accel_1w_z"] = rolling_z(out["usd_position_accel_1w"], window)
    out["usd_position_chg_1w_percentile"] = rolling_percentile(
        out["usd_position_chg_1w"], window
    )

    out["abs_position_z"] = out["usd_position_z"].abs()
    out["abs_position_percentile_dist"] = (out["usd_position_percentile"] - 0.5).abs()
    out["z_window_weeks"] = window
    return out


def run(z_window: int | None = None) -> Path:
    settings = load_settings()
    window = z_window or int(settings["signals"]["z_window_weeks"])
    raw_path = ROOT / "data" / "raw" / "cftc" / "cftc_tff_combined_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}; run python -m src.data.fetch_cftc")

    pos = pd.read_csv(
        raw_path,
        parse_dates=[
            "report_date",
            "publication_date",
            "available_date",
            "available_timestamp",
        ],
    )
    fx_path = ROOT / "data" / "processed" / "fx_daily_g10_features.csv"
    if not fx_path.exists():
        raise FileNotFoundError(f"Missing {fx_path}; run FX feature build first")
    pos = attach_usd_fx(pos, load_fx_mids(fx_path))
    pos = enrich_positions(pos)

    basket = add_structure_transforms(build_structure_basket(pos), window=window)
    out = ROOT / "data" / "processed" / "cftc_positioning_structure_weekly.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    basket.to_csv(out, index=False)
    logger.info(
        "Wrote %s (%d rows, first=%s last=%s)",
        out,
        len(basket),
        basket["available_date"].min() if len(basket) else None,
        basket["available_date"].max() if len(basket) else None,
    )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Build positioning structure features")
    p.add_argument("--z-window", type=int, default=None)
    args = p.parse_args()
    run(z_window=args.z_window)


if __name__ == "__main__":
    main()
