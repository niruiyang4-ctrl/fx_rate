"""Build USD positioning basket from CFTC TFF (point-in-time, no lookahead)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_fx_mids(fx_features_path: Path) -> pd.DataFrame:
    fx = pd.read_csv(fx_features_path)
    fx["date"] = pd.to_datetime(fx["date"].astype(str))
    # mid_close by pair
    wide = fx.pivot_table(index="date", columns="pair", values="mid_close", aggfunc="last")
    return wide.sort_index()


def usd_per_fc(pair_mids: pd.Series, direction: str) -> pd.Series:
    if direction == "direct":
        return pair_mids.astype(float)
    if direction == "invert":
        return 1.0 / pair_mids.astype(float).replace(0, np.nan)
    raise ValueError(f"unknown usd_conversion_direction={direction}")


def attach_usd_fx(pos: pd.DataFrame, fx_mids: pd.DataFrame) -> pd.DataFrame:
    """As-of join FX mid on available_date using last known FX <= available_date."""
    rows: list[pd.DataFrame] = []
    for currency, g in pos.groupby("currency", sort=False):
        g = g.sort_values("available_date").copy()
        pair = g["usd_conversion_pair"].iloc[0]
        direction = g["usd_conversion_direction"].iloc[0]
        if pair not in fx_mids.columns:
            logger.warning("FX pair %s missing for %s — leaving usd_per_fc as NA", pair, currency)
            g["usd_per_fc"] = np.nan
            rows.append(g)
            continue
        px = fx_mids[[pair]].rename(columns={pair: "px"}).dropna().sort_index()
        # merge_asof: FX known by available_date
        left = g.copy()
        left = pd.merge_asof(
            left.sort_values("available_date"),
            px.reset_index().rename(columns={"date": "available_date"}),
            on="available_date",
            direction="backward",
        )
        left["usd_per_fc"] = usd_per_fc(left["px"], direction)
        left = left.drop(columns=["px"])
        rows.append(left)
    return pd.concat(rows, ignore_index=True)


def enrich_positions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["net_lm"] = out["lm_long"] - out["lm_short"]
    out["net_am"] = out["am_long"] - out["am_short"]
    out["net_lm_pct_oi"] = out["net_lm"] / out["open_interest"].replace(0, np.nan)
    out["net_am_pct_oi"] = out["net_am"] / out["open_interest"].replace(0, np.nan)
    # Long FC futures => short USD
    out["usd_net_contracts"] = -out["net_lm"]
    out["usd_net_notional"] = (
        out["usd_net_contracts"] * out["contract_size"].astype(float) * out["usd_per_fc"]
    )
    out["oi_notional_usd"] = (
        out["open_interest"].astype(float) * out["contract_size"].astype(float) * out["usd_per_fc"]
    )
    return out


def build_usd_basket(pos: pd.DataFrame) -> pd.DataFrame:
    """One row per available_date: notional-weighted USD position ratio (needs FX)."""
    g = (
        pos.dropna(subset=["usd_net_notional", "oi_notional_usd"])
        .groupby(["report_date", "publication_date", "available_date", "available_timestamp"], as_index=False)
        .agg(
            usd_net_notional=("usd_net_notional", "sum"),
            oi_notional_usd=("oi_notional_usd", "sum"),
            n_currencies=("currency", "nunique"),
            currencies=("currency", lambda s: ",".join(sorted(s.unique()))),
        )
    )
    g["usd_position_ratio"] = g["usd_net_notional"] / g["oi_notional_usd"].replace(0, np.nan)
    g["basket_method"] = "notional"
    g = g.sort_values("available_date").reset_index(drop=True)
    return g


def build_equal_weight_netpct_basket(pos: pd.DataFrame) -> pd.DataFrame:
    """Robustness / FX-free basket: equal-weight mean of USD-signed NetPctOI.

    USD-signed NetPctOI = -net_lm_pct_oi  (long FC => short USD).
    Used when FX mids are incomplete so notional cannot be formed yet.
    """
    tmp = pos.copy()
    tmp["usd_net_pct_oi"] = -tmp["net_lm_pct_oi"]
    g = (
        tmp.dropna(subset=["usd_net_pct_oi"])
        .groupby(["report_date", "publication_date", "available_date", "available_timestamp"], as_index=False)
        .agg(
            usd_position_ratio=("usd_net_pct_oi", "mean"),
            n_currencies=("currency", "nunique"),
            currencies=("currency", lambda s: ",".join(sorted(s.unique()))),
        )
    )
    g["usd_net_notional"] = np.nan
    g["oi_notional_usd"] = np.nan
    g["basket_method"] = "equal_weight_netpct_oi"
    return g.sort_values("available_date").reset_index(drop=True)


def rolling_z(series: pd.Series, window: int) -> pd.Series:
    mu = series.rolling(window, min_periods=window).mean()
    sd = series.rolling(window, min_periods=window).std(ddof=0)
    return (series - mu) / sd.replace(0, np.nan)


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    def _pct(x: np.ndarray) -> float:
        if len(x) < window:
            return np.nan
        return float((x[:-1] < x[-1]).mean()) if len(x) > 1 else np.nan

    return series.rolling(window, min_periods=window).apply(_pct, raw=True)


def add_z_scores(basket: pd.DataFrame, window: int = 156) -> pd.DataFrame:
    out = basket.copy()
    out["usd_position_z"] = rolling_z(out["usd_position_ratio"], window)
    out["usd_position_percentile"] = rolling_percentile(out["usd_position_ratio"], window)
    out["usd_position_chg_1w"] = out["usd_position_ratio"].diff(1)
    out["usd_position_chg_4w"] = out["usd_position_ratio"].diff(4)
    out["z_window_weeks"] = window
    return out


def run(
    universe: str = "combined",
    fx_features: Path | None = None,
    z_window: int | None = None,
) -> Path:
    settings = load_settings()
    window = z_window or int(settings["signals"]["z_window_weeks"])
    raw_path = ROOT / "data" / "raw" / "cftc" / f"cftc_tff_{universe}_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing {raw_path}; run python -m src.data.fetch_cftc")

    pos = pd.read_csv(raw_path, parse_dates=["report_date", "publication_date", "available_date", "available_timestamp"])
    fx_path = fx_features or ROOT / "data" / "processed" / "fx_daily_g10_features.csv"
    if fx_path.exists():
        fx_mids = load_fx_mids(fx_path)
        pos = attach_usd_fx(pos, fx_mids)
    else:
        logger.warning("FX features missing (%s); usd_per_fc will be NA", fx_path)
        pos["usd_per_fc"] = np.nan

    pos = enrich_positions(pos)
    currency_out = ROOT / "data" / "processed" / f"cftc_positioning_currency_{universe}.csv"
    currency_out.parent.mkdir(parents=True, exist_ok=True)
    pos.to_csv(currency_out, index=False)

    notional = build_usd_basket(pos)
    if notional.empty or notional["usd_position_ratio"].notna().sum() < window:
        logger.warning(
            "Notional basket thin/empty (FX coverage?). Falling back to equal-weight NetPctOI basket."
        )
        basket = build_equal_weight_netpct_basket(pos)
    else:
        basket = notional
    basket = add_z_scores(basket, window=window)

    # Spec primary filename for Combined
    if universe == "combined":
        out = ROOT / "data" / "processed" / "cftc_positioning_weekly.csv"
    else:
        out = ROOT / "data" / "processed" / f"cftc_positioning_weekly_{universe}.csv"
    basket.to_csv(out, index=False)
    logger.info(
        "Wrote %s (%d rows, method=%s)",
        out,
        len(basket),
        basket["basket_method"].iloc[0] if len(basket) else None,
    )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--universe", choices=["combined", "futures_only"], default="combined")
    p.add_argument("--z-window", type=int, default=None)
    args = p.parse_args()
    run(universe=args.universe, z_window=args.z_window)


if __name__ == "__main__":
    main()
