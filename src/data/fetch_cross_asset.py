"""Download cross-asset proxies for month-end Flow Proxy.

Provider choice (documented, no silent swaps):
- Yahoo / yfinance: blocked from mainland China (403 / timeout in probe).
- Tushare us_daily: rate-limited (1/min) and returned empty for SPY.* in probe.
- Primary: Eastmoney US kline API (fqt=1 forward-adjusted close), works in CN.

Missing observations stay NA (never filled with 0).
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

EASTMONEY_KLINE = "https://push2his.eastmoney.com/api/qt/stock/kline/get"

# Verified 2026-11-30 via live probe (scripts / manual).
DEFAULT_SECIDS = {
    "SPY": "107.SPY",
    "ACWX": "105.ACWX",
    "VEU": "107.VEU",
    "EFA": "107.EFA",
    "AGG": "107.AGG",
    "BNDX": "105.BNDX",
}


def load_proxy_config() -> dict:
    with open(ROOT / "config" / "cross_asset_proxies.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_eastmoney(ticker: str, secid: str, limit: int = 10000) -> pd.DataFrame:
    params = {
        "secid": secid,
        "fields1": "f1,f2,f3,f4,f5,f6",
        # date, open, close, high, low, volume, amount, amp, pct, change, turnover
        "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
        "klt": "101",  # daily
        "fqt": "1",  # forward adjusted
        "end": "20500101",
        "lmt": str(limit),
    }
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://quote.eastmoney.com/",
    }
    r = requests.get(EASTMONEY_KLINE, params=params, headers=headers, timeout=60)
    r.raise_for_status()
    payload = r.json()
    klines = (payload.get("data") or {}).get("klines") or []
    if not klines:
        return pd.DataFrame(columns=["date", "ticker", "adj_close", "close", "source"])

    rows = []
    for line in klines:
        parts = line.split(",")
        rows.append(
            {
                "date": parts[0],
                "open": float(parts[1]),
                "close": float(parts[2]),
                "high": float(parts[3]),
                "low": float(parts[4]),
            }
        )
    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["ticker"] = ticker
    # fqt=1 close is forward-adjusted; treat as total-return proxy field
    out["adj_close"] = out["close"]
    out["source"] = "eastmoney_fqt1"
    out["secid"] = secid
    return out[["date", "ticker", "adj_close", "close", "source", "secid"]].sort_values("date")


def resolve_ticker(role_cfg: dict) -> list[str]:
    return [role_cfg["ticker"]] + list(role_cfg.get("fallback") or [])


def run_download(start: str = "2010-01-01", end: str = "2026-11-30") -> Path:
    cfg = load_proxy_config()
    out_dir = ROOT / "data" / "raw" / "cross_asset"
    out_dir.mkdir(parents=True, exist_ok=True)

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)

    frames: list[pd.DataFrame] = []
    coverage_rows: list[dict] = []

    for role, role_cfg in cfg["proxies"].items():
        tried = resolve_ticker(role_cfg)
        chosen = None
        df = pd.DataFrame()
        for t in tried:
            secid = DEFAULT_SECIDS.get(t)
            if not secid:
                logger.warning("No Eastmoney secid mapping for %s", t)
                continue
            logger.info("Downloading %s (%s) for role=%s", t, secid, role)
            df = download_eastmoney(t, secid)
            time.sleep(0.4)
            if df.empty:
                logger.warning("%s empty for role=%s", t, role)
                continue
            df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)]
            if df.empty:
                logger.warning("%s has no rows in [%s, %s]", t, start, end)
                continue
            chosen = t
            break

        if chosen is None:
            coverage_rows.append(
                {
                    "role": role,
                    "ticker": tried[0],
                    "ok": False,
                    "rows": 0,
                    "first_date": None,
                    "last_date": None,
                    "note": f"all tried empty: {tried}",
                }
            )
            continue

        path = out_dir / f"{chosen}_daily.csv"
        df.to_csv(path, index=False)
        frames.append(df.assign(role=role))
        coverage_rows.append(
            {
                "role": role,
                "ticker": chosen,
                "ok": True,
                "rows": len(df),
                "first_date": str(df["date"].min().date()),
                "last_date": str(df["date"].max().date()),
                "note": "source=eastmoney_fqt1; yahoo blocked in CN; tushare us_daily unusable in probe",
            }
        )

    cov = pd.DataFrame(coverage_rows)
    cov.to_csv(out_dir / "cross_asset_coverage.csv", index=False)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
    else:
        combined = pd.DataFrame(
            columns=["date", "ticker", "adj_close", "close", "source", "secid", "role"]
        )
    combined_path = out_dir / "cross_asset_daily.csv"
    combined.to_csv(combined_path, index=False)

    (out_dir / "SOURCE.md").write_text(
        "# Cross-asset source\n\n"
        "- Provider: **Eastmoney** US daily kline (`fqt=1` forward-adjusted close)\n"
        "- Why not Yahoo: blocked from mainland China (403 / timeout)\n"
        "- Why not Tushare: `us_daily` empty / 1 req/min in probe\n"
        "- Policy: missing values remain NA; never filled with 0\n"
        f"- Secid map: `{DEFAULT_SECIDS}`\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s (%d rows)", combined_path, len(combined))
    return combined_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2010-01-01")
    p.add_argument("--end", default="2026-11-30")
    args = p.parse_args()
    run_download(start=args.start, end=args.end)


if __name__ == "__main__":
    main()
