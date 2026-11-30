"""USD-signed FX mid returns and forward returns."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_settings(path: Path | None = None) -> dict:
    settings_path = path or ROOT / "config" / "settings.yaml"
    with open(settings_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_universe(path: Path | None = None) -> pd.DataFrame:
    uni_path = path or ROOT / "config" / "g10_universe.csv"
    return pd.read_csv(uni_path)


def pair_from_ts_code(ts_code: str) -> str:
    return str(ts_code).replace(".FXCM", "").upper()


def valid_fx_trading_dates(trade_date: pd.Series) -> pd.Series:
    """Keep Monday-Friday FX bars; FXCM can publish weekend-labelled bars."""
    dates = pd.to_datetime(trade_date.astype(str), format="%Y%m%d", errors="coerce")
    return dates.notna() & (dates.dt.day_of_week < 5)


def valid_fx_ohlc(df: pd.DataFrame) -> pd.Series:
    """Validate positive, non-crossed Bid/Ask OHLC bars."""
    mask = pd.Series(True, index=df.index)
    for side in ("bid", "ask"):
        cols = [f"{side}_{x}" for x in ("open", "close", "high", "low")]
        mask &= df[cols].notna().all(axis=1) & (df[cols] > 0).all(axis=1)
        mask &= df[f"{side}_high"] >= df[[f"{side}_open", f"{side}_close"]].max(axis=1)
        mask &= df[f"{side}_low"] <= df[[f"{side}_open", f"{side}_close"]].min(axis=1)
        mask &= df[f"{side}_low"] <= df[f"{side}_high"]
    for suffix in ("open", "close", "high", "low"):
        mask &= df[f"bid_{suffix}"] <= df[f"ask_{suffix}"]
    return mask


def mid_price(bid: pd.Series, ask: pd.Series) -> pd.Series:
    return (bid.astype(float) + ask.astype(float)) / 2.0


def spread_bps(bid: pd.Series, ask: pd.Series, mid: pd.Series) -> pd.Series:
    return 1e4 * (ask.astype(float) - bid.astype(float)) / mid.replace(0, np.nan)


def usd_log_return(mid: pd.Series, usd_sign: int) -> pd.Series:
    """Positive return = USD appreciation."""
    return usd_sign * np.log(mid / mid.shift(1))


def forward_usd_return(
    mid_close: pd.Series,
    mid_open: pd.Series,
    usd_sign: int,
    horizon: int,
) -> pd.Series:
    """
    Signal at close t; entry next open (t+1); exit close of t+h.
    USDForwardRet_{t,h} = s_USD * log(MidClose_{t+h} / MidOpen_{t+1})
    """
    entry = mid_open.shift(-1)
    exit_px = mid_close.shift(-horizon)
    return usd_sign * np.log(exit_px / entry)


def build_fx_features(raw: pd.DataFrame, universe: pd.DataFrame | None = None) -> pd.DataFrame:
    uni = universe if universe is not None else load_universe()
    sign_map = {
        str(r.pair).upper(): int(r.usd_sign)
        for r in uni.itertuples(index=False)
    }
    meta = {
        str(r.pair).upper(): (
            str(r.base_currency),
            str(r.quote_currency),
            int(r.usd_is_base),
        )
        for r in uni.itertuples(index=False)
    }

    df = raw.copy()
    df["pair"] = df["ts_code"].map(pair_from_ts_code)
    df["trade_date"] = df["trade_date"].astype(str).str.replace(r"\.0$", "", regex=True)
    df = df.loc[valid_fx_trading_dates(df["trade_date"])].copy()
    df = df.loc[valid_fx_ohlc(df)].copy()
    df = df.sort_values(["pair", "trade_date"]).reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    for pair, g in df.groupby("pair", sort=False):
        g = g.copy()
        if pair not in sign_map:
            continue
        s = sign_map[pair]
        base, quote, usd_is_base = meta[pair]

        g["mid_open"] = mid_price(g["bid_open"], g["ask_open"])
        g["mid_close"] = mid_price(g["bid_close"], g["ask_close"])
        g["spread_bps_open"] = spread_bps(g["bid_open"], g["ask_open"], g["mid_open"])
        g["spread_bps_close"] = spread_bps(g["bid_close"], g["ask_close"], g["mid_close"])
        g["usd_logret_1d"] = usd_log_return(g["mid_close"], s)
        g["usd_fwd_1d"] = forward_usd_return(g["mid_close"], g["mid_open"], s, 1)
        g["usd_fwd_3d"] = forward_usd_return(g["mid_close"], g["mid_open"], s, 3)
        g["usd_fwd_5d"] = forward_usd_return(g["mid_close"], g["mid_open"], s, 5)

        out = pd.DataFrame(
            {
                "date": g["trade_date"].values,
                "pair": pair,
                "base_currency": base,
                "quote_currency": quote,
                "usd_is_base": usd_is_base,
                "mid_open": g["mid_open"].values,
                "mid_close": g["mid_close"].values,
                "spread_bps_open": g["spread_bps_open"].values,
                "spread_bps_close": g["spread_bps_close"].values,
                "usd_logret_1d": g["usd_logret_1d"].values,
                "usd_fwd_1d": g["usd_fwd_1d"].values,
                "usd_fwd_3d": g["usd_fwd_3d"].values,
                "usd_fwd_5d": g["usd_fwd_5d"].values,
            }
        )
        frames.append(out)

    if not frames:
        return pd.DataFrame(
            columns=[
                "date",
                "pair",
                "base_currency",
                "quote_currency",
                "usd_is_base",
                "mid_open",
                "mid_close",
                "spread_bps_open",
                "spread_bps_close",
                "usd_logret_1d",
                "usd_fwd_1d",
                "usd_fwd_3d",
                "usd_fwd_5d",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def run_feature_pipeline(
    raw_path: Path | None = None,
    out_path: Path | None = None,
) -> Path:
    settings = load_settings()
    raw_file = raw_path or ROOT / "data" / "raw" / "fx" / "fx_daily_g10_raw.csv"
    if not raw_file.exists():
        raise FileNotFoundError(
            f"Missing raw FX file: {raw_file}. Run: python -m src.data.fetch_tushare_fx"
        )
    raw = pd.read_csv(raw_file)
    features = build_fx_features(raw)
    dest = out_path or ROOT / settings["paths"]["processed"] / "fx_daily_g10_features.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(dest, index=False)
    return dest


if __name__ == "__main__":
    path = run_feature_pipeline()
    print(f"Wrote features -> {path}")
