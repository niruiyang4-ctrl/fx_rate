"""Download FXCM FX spot from Tushare Pro (fx_obasic + fx_daily)."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import tushare as ts
import yaml
from dotenv import load_dotenv
import os

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

REQUIRED_DAILY_COLS = [
    "ts_code",
    "trade_date",
    "bid_open",
    "bid_close",
    "bid_high",
    "bid_low",
    "ask_open",
    "ask_close",
    "ask_high",
    "ask_low",
    "tick_qty",
    "exchange",
]


def load_settings(path: Path | None = None) -> dict:
    settings_path = path or ROOT / "config" / "settings.yaml"
    with open(settings_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_pro_api() -> ts.pro_api:
    load_dotenv(ROOT / ".env")
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token or token == "your_tushare_pro_token_here":
        raise RuntimeError(
            "TUSHARE_TOKEN missing. Copy .env.example to .env and set your token."
        )
    return ts.pro_api(token)


def strip_fxcm_suffix(ts_code: str) -> str:
    return ts_code.replace(".FXCM", "")


def discover_fx_universe(pro: ts.pro_api, exchange: str = "FXCM", classify: str = "FX") -> pd.DataFrame:
    df = pro.fx_obasic(exchange=exchange, classify=classify)
    if df is None or df.empty:
        raise RuntimeError("fx_obasic returned no rows")
    df = df.copy()
    df["pair"] = df["ts_code"].map(strip_fxcm_suffix)
    return df


def year_chunks(start: str, end: str) -> list[tuple[str, str]]:
    """Split [start, end] into calendar-year inclusive chunks (YYYYMMDD)."""
    y0, y1 = int(start[:4]), int(end[:4])
    chunks: list[tuple[str, str]] = []
    for y in range(y0, y1 + 1):
        s = f"{y}0101" if y > y0 else start
        e = f"{y}1231" if y < y1 else end
        if s <= e:
            chunks.append((s, e))
    return chunks


def fetch_fx_daily_chunk(
    pro: ts.pro_api,
    ts_code: str,
    start_date: str,
    end_date: str,
    sleep_s: float = 0.35,
) -> pd.DataFrame:
    fields = ",".join(REQUIRED_DAILY_COLS)
    df = pro.fx_daily(
        ts_code=ts_code,
        start_date=start_date,
        end_date=end_date,
        fields=fields,
    )
    time.sleep(sleep_s)
    if df is None or df.empty:
        return pd.DataFrame(columns=REQUIRED_DAILY_COLS)
    return df


def download_pair(
    pro: ts.pro_api,
    ts_code: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for s, e in year_chunks(start_date, end_date):
        chunk = fetch_fx_daily_chunk(pro, ts_code, s, e)
        if not chunk.empty:
            frames.append(chunk)
            logger.info("%s %s-%s -> %d rows", ts_code, s, e, len(chunk))
        else:
            logger.info("%s %s-%s -> empty", ts_code, s, e)
    if not frames:
        return pd.DataFrame(columns=REQUIRED_DAILY_COLS)
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=["ts_code", "trade_date"]).sort_values(
        ["ts_code", "trade_date"]
    )
    return out.reset_index(drop=True)


def select_g10_codes(
    basic: pd.DataFrame,
    preferred_pairs: Iterable[str],
) -> pd.DataFrame:
    preferred = {p.upper() for p in preferred_pairs}
    matched = basic[basic["pair"].str.upper().isin(preferred)].copy()
    return matched.sort_values("pair")


def coverage_report(df: pd.DataFrame, pair: str) -> dict:
    if df.empty:
        return {
            "pair": pair,
            "rows": 0,
            "first_date": None,
            "last_date": None,
        }
    return {
        "pair": pair,
        "rows": int(len(df)),
        "first_date": str(df["trade_date"].min()),
        "last_date": str(df["trade_date"].max()),
    }


def merge_fx_frames(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Merge incremental downloads, preferring newly downloaded rows."""
    frames = [x.copy() for x in (existing, new) if x is not None and not x.empty]
    if not frames:
        return pd.DataFrame(columns=REQUIRED_DAILY_COLS)
    out = pd.concat(frames, ignore_index=True)
    out["ts_code"] = out["ts_code"].astype(str)
    out["trade_date"] = out["trade_date"].astype(str).str.replace(r"\.0$", "", regex=True)
    return (
        out.drop_duplicates(subset=["ts_code", "trade_date"], keep="last")
        .sort_values(["ts_code", "trade_date"])
        .reset_index(drop=True)
    )


def run_download(
    start_date: str | None = None,
    end_date: str | None = None,
    pairs: list[str] | None = None,
    merge_existing: bool = True,
) -> Path:
    settings = load_settings()
    ts_cfg = settings["tushare"]
    start = start_date or ts_cfg["start_date"]
    end = end_date or ts_cfg["end_date"]
    preferred = pairs or settings["universe"]["preferred_pairs"]

    out_dir = ROOT / settings["paths"]["raw_fx"]
    out_dir.mkdir(parents=True, exist_ok=True)

    pro = get_pro_api()
    basic = discover_fx_universe(pro, ts_cfg["exchange"], ts_cfg["classify"])
    basic_path = out_dir / "fx_obasic_fxcm.csv"
    basic.to_csv(basic_path, index=False)
    logger.info("Saved universe discovery -> %s (%d symbols)", basic_path, len(basic))

    selected = select_g10_codes(basic, preferred)
    if selected.empty:
        raise RuntimeError(
            f"No preferred G10 pairs found in fx_obasic. Available: {sorted(basic['pair'].unique())}"
        )

    selected_path = out_dir / "g10_selected_from_obasic.csv"
    selected.to_csv(selected_path, index=False)

    all_frames: list[pd.DataFrame] = []
    coverage_rows: list[dict] = []

    for _, row in selected.iterrows():
        ts_code = row["ts_code"]
        pair = row["pair"]
        # Prefer .FXCM suffix codes when present; fall back to bare code.
        codes_to_try = [ts_code]
        bare = strip_fxcm_suffix(ts_code)
        if bare != ts_code:
            codes_to_try.append(bare)

        pair_df = pd.DataFrame(columns=REQUIRED_DAILY_COLS)
        for code in codes_to_try:
            pair_df = download_pair(pro, code, start, end)
            if not pair_df.empty:
                break

        pair_path = out_dir / f"fx_daily_{pair}.csv"
        if merge_existing and pair_path.exists():
            existing_pair = pd.read_csv(pair_path, dtype={"trade_date": str})
            pair_df = merge_fx_frames(existing_pair, pair_df)
        pair_df.to_csv(pair_path, index=False)
        cov = coverage_report(pair_df, pair)
        coverage_rows.append(cov)
        logger.info("Coverage %s: %s", pair, cov)
        if not pair_df.empty:
            all_frames.append(pair_df)

    coverage = pd.DataFrame(coverage_rows)
    coverage_path = out_dir / "fx_coverage_report.csv"
    coverage.to_csv(coverage_path, index=False)

    combined_path = ROOT / "data" / "raw" / "fx" / "fx_daily_g10_raw.csv"
    new_combined = (
        pd.concat(all_frames, ignore_index=True)
        if all_frames
        else pd.DataFrame(columns=REQUIRED_DAILY_COLS)
    )
    if merge_existing and combined_path.exists():
        existing_combined = pd.read_csv(combined_path, dtype={"trade_date": str})
        combined = merge_fx_frames(existing_combined, new_combined)
    else:
        combined = merge_fx_frames(pd.DataFrame(), new_combined)

    # Also write under processed-adjacent raw path expected by the spec
    combined.to_csv(combined_path, index=False)
    # Spec path alias
    spec_alias = ROOT / "data" / "raw" / "fx_daily_g10_raw.csv"
    spec_alias.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(spec_alias, index=False)

    logger.info("Wrote combined raw FX -> %s (%d rows)", combined_path, len(combined))
    return combined_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    parser = argparse.ArgumentParser(description="Download G10 FX daily from Tushare")
    parser.add_argument("--start", default=None, help="YYYYMMDD")
    parser.add_argument("--end", default=None, help="YYYYMMDD")
    parser.add_argument(
        "--pairs",
        nargs="*",
        default=None,
        help="Optional subset e.g. EURUSD USDJPY",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace stored raw data instead of incrementally merging it",
    )
    args = parser.parse_args()
    run_download(
        start_date=args.start,
        end_date=args.end,
        pairs=args.pairs,
        merge_existing=not args.replace,
    )


if __name__ == "__main__":
    main()
