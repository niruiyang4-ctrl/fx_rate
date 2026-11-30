"""Month-end Flow Proxy from relative US vs ex-US MTD returns (point-in-time)."""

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


def load_cross_asset(path: Path | None = None) -> pd.DataFrame:
    p = path or ROOT / "data" / "raw" / "cross_asset" / "cross_asset_daily.csv"
    df = pd.read_csv(p, parse_dates=["date"])
    return df.sort_values(["role", "date"])


def mtd_return(prices: pd.Series, signal_date: pd.Timestamp) -> float:
    """Log MTD return from the prior month-end close through signal_date.

    Using the first current-month close as the denominator would omit the
    first trading day's return, so the baseline is the last observation
    strictly before the first calendar day of the signal month.
    """
    prices = prices.dropna().sort_index()
    available = prices.index[prices.index <= signal_date]
    if len(available) == 0:
        return np.nan
    asof_date = available[-1]
    month_start = asof_date.to_period("M").start_time
    baseline = prices.loc[prices.index < month_start]
    if baseline.empty:
        return np.nan
    return float(np.log(prices.loc[asof_date] / baseline.iloc[-1]))


def fifth_last_trading_days(calendar: pd.DatetimeIndex, offset: int = 5) -> pd.DataFrame:
    """For each month, pick the offset-th last date present in calendar."""
    cal = pd.DatetimeIndex(sorted(calendar.unique()))
    rows = []
    df = pd.DataFrame({"date": cal})
    df["ym"] = df["date"].dt.to_period("M")
    for ym, g in df.groupby("ym"):
        g = g.sort_values("date")
        if len(g) < offset:
            continue
        sig = g.iloc[-offset]["date"]
        rows.append({"month": str(ym), "signal_date": sig})
    return pd.DataFrame(rows)


def rolling_z_expanding_prior(series: pd.Series, min_periods: int = 36) -> pd.Series:
    """Z-score using only prior history (shift 1), expanding window."""
    prior = series.shift(1)
    mu = prior.expanding(min_periods=min_periods).mean()
    sd = prior.expanding(min_periods=min_periods).std(ddof=0)
    return (series - mu) / sd.replace(0, np.nan)


def build_flow_panel(
    cross: pd.DataFrame,
    signal_offset: int = 5,
    require_all_four: bool = True,
    common_calendar: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    wide = (
        cross.dropna(subset=["adj_close"])
        .pivot_table(index="date", columns="role", values="adj_close", aggfunc="last")
        .sort_index()
    )
    needed = ["us_equity", "exus_equity", "us_bond", "exus_bond"]
    for c in needed:
        if c not in wide.columns:
            wide[c] = np.nan

    # Common calendar = intersection of non-null dates across required series
    if require_all_four:
        cal = wide.dropna(subset=needed).index
    else:
        cal = wide.dropna(how="all").index
    if common_calendar is not None:
        fx_cal = pd.DatetimeIndex(common_calendar).normalize().unique()
        cal = cal.intersection(fx_cal)

    signals = fifth_last_trading_days(cal, offset=signal_offset)
    sources = sorted(cross["source"].dropna().astype(str).unique())
    flow_source = ",".join(sources) if sources else "unknown"
    rows: list[dict] = []
    for _, s in signals.iterrows():
        d = pd.Timestamp(s["signal_date"])
        us_eq = mtd_return(wide["us_equity"].dropna(), d)
        ex_eq = mtd_return(wide["exus_equity"].dropna(), d)
        us_bd = mtd_return(wide["us_bond"].dropna(), d)
        ex_bd = mtd_return(wide["exus_bond"].dropna(), d)
        rel_eq = us_eq - ex_eq if pd.notna(us_eq) and pd.notna(ex_eq) else np.nan
        rel_bd = us_bd - ex_bd if pd.notna(us_bd) and pd.notna(ex_bd) else np.nan
        rows.append(
            {
                "month": s["month"],
                "signal_date": d,
                "us_equity_mtd_return": us_eq,
                "exus_equity_mtd_return": ex_eq,
                "us_bond_mtd_return": us_bd,
                "exus_bond_mtd_return": ex_bd,
                "relative_equity_mtd": rel_eq,
                "relative_bond_mtd": rel_bd,
                # usd_mtd_return left for later FX join; keep separate control
                "usd_mtd_return": np.nan,
                "flow_source": flow_source,
            }
        )

    if not rows:
        raise RuntimeError(
            "No month-end signal dates found. Check cross-asset data and FX calendar coverage."
        )
    panel = pd.DataFrame(rows).sort_values("signal_date").reset_index(drop=True)
    # Pre-registered: FlowProxy = -0.5 ZEq - 0.5 ZBond  (positive => USD buying)
    panel["z_eq"] = rolling_z_expanding_prior(panel["relative_equity_mtd"])
    panel["z_bond"] = rolling_z_expanding_prior(panel["relative_bond_mtd"])
    panel["flow_proxy_raw"] = -0.5 * panel["z_eq"] - 0.5 * panel["z_bond"]
    panel["flow_proxy_z"] = rolling_z_expanding_prior(panel["flow_proxy_raw"], min_periods=24)

    def _pct(series: pd.Series) -> pd.Series:
        out = []
        for i in range(len(series)):
            hist = series.iloc[:i]
            v = series.iloc[i]
            if len(hist) < 24 or pd.isna(v):
                out.append(np.nan)
            else:
                out.append(float((hist < v).mean()))
        return pd.Series(out, index=series.index)

    panel["flow_proxy_percentile"] = _pct(panel["flow_proxy_raw"])
    return panel


def load_fx_common_calendar(path: Path | None = None) -> pd.DatetimeIndex:
    """Dates with a valid mid close for every pair in the current FX universe."""
    p = path or ROOT / "data" / "processed" / "fx_daily_g10_features.csv"
    fx = pd.read_csv(p, usecols=["date", "pair", "mid_close"])
    fx["date"] = pd.to_datetime(fx["date"].astype(str))
    wide = fx.pivot_table(index="date", columns="pair", values="mid_close", aggfunc="last")
    return pd.DatetimeIndex(wide.dropna(how="any").index)


def run(signal_offset: int | None = None) -> Path:
    settings = load_settings()
    offset = signal_offset or int(settings["signals"]["primary_offset_from_month_end"])
    with open(ROOT / "config" / "cross_asset_proxies.yaml", encoding="utf-8") as f:
        proxy_cfg = yaml.safe_load(f)
    require_all = bool(proxy_cfg.get("policy", {}).get("require_all_four_for_flow", True))

    cross = load_cross_asset()
    fx_calendar = load_fx_common_calendar()
    panel = build_flow_panel(
        cross,
        signal_offset=offset,
        require_all_four=require_all,
        common_calendar=fx_calendar,
    )
    out = ROOT / "data" / "processed" / "month_end_flow.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out, index=False)
    logger.info("Wrote %s (%d months)", out, len(panel))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--signal-offset", type=int, default=None)
    args = p.parse_args()
    run(signal_offset=args.signal_offset)


if __name__ == "__main__":
    main()
