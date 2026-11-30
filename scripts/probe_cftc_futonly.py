"""Confirm FutOnly vs Combined coverage for mapped FX codes."""

from __future__ import annotations

import requests
import pandas as pd

URL = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"
CODES = ["099741", "097741", "096742", "092741", "090741", "232741", "112741"]


def main() -> None:
    # SoQL IN clause
    in_list = ",".join(f"'{c}'" for c in CODES)
    params = {
        "$limit": 5000,
        "$where": f"cftc_contract_market_code in ({in_list})",
        "$order": "report_date_as_yyyy_mm_dd DESC",
    }
    r = requests.get(URL, params=params, timeout=120)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    print("rows", len(df))
    print(df.groupby(["cftc_contract_market_code", "contract_market_name", "futonly_or_combined"]).size())
    print("date range", df["report_date_as_yyyy_mm_dd"].min(), "->", df["report_date_as_yyyy_mm_dd"].max())
    print(df["futonly_or_combined"].value_counts())


if __name__ == "__main__":
    main()
