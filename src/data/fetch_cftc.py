"""Download CFTC TFF FX positioning (official Socrata endpoint).

Avoidances baked in:
- Only mapped CME FX majors (no SEK/NOK fabrication).
- Combined and FutOnly stored separately.
- LM and AM kept as separate columns.
- Publication lag fields stored; never treat report_date as known same day.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd
import requests
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

ROOT = Path(__file__).resolve().parents[2]
# Separate Socrata datasets — Combined and FutOnly are NOT the same view.
URL_COMBINED = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"
URL_FUTONLY = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
logger = logging.getLogger(__name__)
US_BUSINESS_DAY = CustomBusinessDay(calendar=USFederalHolidayCalendar())

KEEP_FIELDS = [
    "report_date_as_yyyy_mm_dd",
    "contract_market_name",
    "cftc_contract_market_code",
    "commodity_name",
    "commodity_subgroup_name",
    "futonly_or_combined",
    "open_interest_all",
    "lev_money_positions_long",
    "lev_money_positions_short",
    "asset_mgr_positions_long",
    "asset_mgr_positions_short",
    "contract_units",
    "market_and_exchange_names",
]


def load_contract_map(path: Path | None = None) -> pd.DataFrame:
    p = path or ROOT / "config" / "cftc_contract_map.csv"
    m = pd.read_csv(p, dtype={"cftc_contract_market_code": str})
    m["cftc_contract_market_code"] = m["cftc_contract_market_code"].str.zfill(6)
    return m


def _soql_in(codes: list[str]) -> str:
    return ",".join(f"'{c}'" for c in codes)


def fetch_mapped_rows(
    codes: list[str],
    url: str,
    label: str,
    page_size: int = 5000,
    sleep_s: float = 0.25,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    offset = 0
    where = f"cftc_contract_market_code in ({_soql_in(codes)})"
    while True:
        params = {
            "$limit": page_size,
            "$offset": offset,
            "$where": where,
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$select": ",".join(KEEP_FIELDS),
        }
        r = requests.get(url, params=params, timeout=120)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        frames.append(pd.DataFrame(batch))
        logger.info("CFTC %s offset=%d got=%d", label, offset, len(batch))
        if len(batch) < page_size:
            break
        offset += page_size
        time.sleep(sleep_s)
    if not frames:
        return pd.DataFrame(columns=KEEP_FIELDS)
    out = pd.concat(frames, ignore_index=True)
    # Force edition label from dataset identity (do not trust mixed views).
    out["futonly_or_combined"] = "Combined" if label == "combined" else "FutOnly"
    out["dataset_id"] = "yw9f-hn96" if label == "combined" else "gpe5-46if"
    return out


def normalize_raw(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["cftc_contract_market_code"] = out["cftc_contract_market_code"].astype(str).str.zfill(6)
    out["report_date"] = pd.to_datetime(out["report_date_as_yyyy_mm_dd"]).dt.normalize()
    # Official schedule: Tuesday report, Friday release (~3 calendar days).
    # Without a historical release timestamp feed, mark the date as assumed and
    # wait until the next US business day before allowing the observation.
    out["publication_date"] = out["report_date"] + pd.Timedelta(days=3)
    out["publication_date_assumed"] = True
    out["available_date"] = out["publication_date"].map(lambda d: d + US_BUSINESS_DAY)
    out["available_timestamp"] = out["available_date"] + pd.Timedelta(hours=0)

    num_cols = [
        "open_interest_all",
        "lev_money_positions_long",
        "lev_money_positions_short",
        "asset_mgr_positions_long",
        "asset_mgr_positions_short",
    ]
    for c in num_cols:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    out = out.rename(
        columns={
            "lev_money_positions_long": "lm_long",
            "lev_money_positions_short": "lm_short",
            "asset_mgr_positions_long": "am_long",
            "asset_mgr_positions_short": "am_short",
            "open_interest_all": "open_interest",
        }
    )
    return out


def split_and_save(raw: pd.DataFrame, out_dir: Path, contract_map: pd.DataFrame) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = raw.merge(
        contract_map[
            [
                "cftc_contract_market_code",
                "currency",
                "contract_size",
                "contract_size_currency",
                "usd_conversion_pair",
                "usd_conversion_direction",
            ]
        ],
        on="cftc_contract_market_code",
        how="inner",
    )

    paths: dict[str, Path] = {}
    for label, key in [("combined", "Combined"), ("futures_only", "FutOnly")]:
        # API historically uses Combined / FutOnly; tolerate case variants.
        part = merged[merged["futonly_or_combined"].astype(str).str.lower() == key.lower()].copy()
        if part.empty:
            # Some vintages use "Futures Only"
            if key == "FutOnly":
                part = merged[
                    merged["futonly_or_combined"].astype(str).str.contains("fut", case=False, na=False)
                    & ~merged["futonly_or_combined"].astype(str).str.contains("comb", case=False, na=False)
                ].copy()
        path = out_dir / f"cftc_tff_{label}_raw.csv"
        part.to_csv(path, index=False)
        paths[label] = path
        logger.info(
            "%s rows=%d currencies=%s date=%s..%s",
            label,
            len(part),
            sorted(part["currency"].dropna().unique()) if not part.empty else [],
            part["report_date"].min() if not part.empty else None,
            part["report_date"].max() if not part.empty else None,
        )

    cov = (
        merged.groupby(["currency", "cftc_contract_market_code", "futonly_or_combined"], dropna=False)
        .agg(
            rows=("report_date", "size"),
            first_report=("report_date", "min"),
            last_report=("report_date", "max"),
        )
        .reset_index()
    )
    cov_path = out_dir / "cftc_coverage_report.csv"
    cov.to_csv(cov_path, index=False)
    paths["coverage"] = cov_path

    # Explicit note: SEK/NOK absent by design
    note = out_dir / "cftc_universe_notes.txt"
    note.write_text(
        "Mapped currencies: EUR,JPY,GBP,CHF,CAD,AUD,NZD.\n"
        "SEK/NOK: not present as standard CME FX majors in CFTC TFF CURRENCY "
        "subgroup for this mapping — intentionally excluded (no fabricated coverage).\n"
        "Cross-rate contracts (e.g. EURO FX/JPY XRATE) excluded.\n"
        "Datasets: Combined=yw9f-hn96, FuturesOnly=gpe5-46if (separate endpoints).\n"
        "Publication lag: publication_date = report_date + 3d (assumed); "
        "available_date = next US federal business day (conservative).\n",
        encoding="utf-8",
    )
    paths["notes"] = note
    return paths


def run_download() -> dict[str, Path]:
    out_dir = ROOT / "data" / "raw" / "cftc"
    contract_map = load_contract_map()
    codes = contract_map["cftc_contract_market_code"].tolist()

    combined = fetch_mapped_rows(codes, URL_COMBINED, "combined")
    futonly = fetch_mapped_rows(codes, URL_FUTONLY, "futures_only")
    if combined.empty and futonly.empty:
        raise RuntimeError("CFTC download returned no rows for mapped codes")

    raw = pd.concat([combined, futonly], ignore_index=True)
    norm = normalize_raw(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_all = out_dir / "cftc_tff_mapped_all.csv"
    norm.to_csv(raw_all, index=False)
    paths = split_and_save(norm, out_dir, contract_map)
    paths["all"] = raw_all
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Download CFTC TFF for mapped FX contracts")
    parser.parse_args()
    paths = run_download()
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
