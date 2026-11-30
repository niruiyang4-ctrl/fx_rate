"""Probe whether Tushare can supply Flow Proxy ETF proxies."""

from __future__ import annotations

import os
from pathlib import Path

import tushare as ts
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = ["SPY", "ACWX", "VEU", "AGG", "BNDX", "IEFA", "EFA", "LQD", "TLT"]


def main() -> None:
    load_dotenv(ROOT / ".env")
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token:
        raise SystemExit("missing TUSHARE_TOKEN")
    pro = ts.pro_api(token)

    # Try US ETF daily if available
    apis = []
    for name in ["us_daily", "us_adj_daily", "fund_daily", "etf_daily", "index_global"]:
        if hasattr(pro, name):
            apis.append(name)
    print("candidate attrs present:", apis)

    for ticker in CANDIDATES:
        for api_name in ["us_daily", "us_adj_daily"]:
            if not hasattr(pro, api_name):
                continue
            fn = getattr(pro, api_name)
            try:
                df = fn(ts_code=f"{ticker}.P", start_date="20240101", end_date="20240201")
                print(api_name, ticker, "P", None if df is None else df.shape, list(df.columns)[:8] if df is not None and not df.empty else None)
            except Exception as e:
                print(api_name, ticker, "P ERR", type(e).__name__, str(e)[:120])
            try:
                df = fn(ts_code=ticker, start_date="20240101", end_date="20240201")
                print(api_name, ticker, "bare", None if df is None else df.shape)
            except Exception as e:
                print(api_name, ticker, "bare ERR", type(e).__name__, str(e)[:120])


if __name__ == "__main__":
    main()
