"""One-off probe: CFTC TFF FX-related contracts (do not invent mappings)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import requests

URL = "https://publicreporting.cftc.gov/resource/yw9f-hn96.json"
OUT = Path(__file__).resolve().parents[1] / "data" / "interim" / "cftc_probe"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # Pull a large recent slice of FINANCIAL INSTRUMENTS / CURRENCIES subgroup.
    # Paginate to discover unique FX markets.
    rows: list[dict] = []
    offset = 0
    page = 5000
    while offset < 40000:
        params = {
            "$limit": page,
            "$offset": offset,
            "$order": "report_date_as_yyyy_mm_dd DESC",
            "$where": "commodity_group_name = 'FINANCIAL INSTRUMENTS'",
        }
        r = requests.get(URL, params=params, timeout=120)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        print(f"offset={offset} got={len(batch)} total={len(rows)}")
        if len(batch) < page:
            break
        offset += page

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "financial_instruments_sample.csv", index=False)
    print("columns:", list(df.columns))
    print("subgroup counts:\n", df["commodity_subgroup_name"].value_counts().head(20))

    # Focus on currency-like names
    mask = (
        df["commodity_subgroup_name"].fillna("").str.contains("CURREN", case=False)
        | df["commodity_name"].fillna("").str.contains(
            "EURO|YEN|POUND|FRANC|DOLLAR|PESO|KRONA|CROWN|AUSTRAL|NZ|CANAD|SWISS|STERLING",
            case=False,
            regex=True,
        )
        | df["contract_market_name"].fillna("").str.contains(
            "EURO|YEN|POUND|FRANC|CAD|AUD|NZD|CHF|GBP|JPY|SEK|NOK|MXN",
            case=False,
            regex=True,
        )
    )
    fx = df.loc[mask].copy()
    print("fx-like rows", len(fx))

    keys = [
        "contract_market_name",
        "cftc_contract_market_code",
        "commodity_name",
        "commodity_subgroup_name",
        "contract_units",
        "market_and_exchange_names",
    ]
    uniq = (
        fx[keys]
        .drop_duplicates()
        .sort_values(["commodity_subgroup_name", "contract_market_name"])
    )
    uniq.to_csv(OUT / "fx_like_contracts_unique.csv", index=False)
    print(uniq.to_string(index=False))

    # Latest report date coverage by market × futonly_or_combined
    if not fx.empty:
        latest = fx["report_date_as_yyyy_mm_dd"].max()
        print("latest report_date in sample", latest)
        snap = fx[fx["report_date_as_yyyy_mm_dd"] == latest]
        pivot = (
            snap.groupby(["contract_market_name", "cftc_contract_market_code", "futonly_or_combined"])
            .size()
            .reset_index(name="n")
        )
        pivot.to_csv(OUT / "latest_fx_combined_vs_fo.csv", index=False)
        print(pivot.to_string(index=False))

        # Show actual LM/AM field values for one row
        sample = snap.iloc[0].to_dict()
        keep = {
            k: sample.get(k)
            for k in [
                "report_date_as_yyyy_mm_dd",
                "contract_market_name",
                "cftc_contract_market_code",
                "futonly_or_combined",
                "open_interest_all",
                "lev_money_positions_long",
                "lev_money_positions_short",
                "asset_mgr_positions_long",
                "asset_mgr_positions_short",
                "contract_units",
            ]
        }
        print("sample row:", json.dumps(keep, indent=2, default=str))


if __name__ == "__main__":
    main()
