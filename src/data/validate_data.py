"""FX data-quality checks (no lookahead claims for spot layer)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def validate_fx_raw(df: pd.DataFrame) -> pd.DataFrame:
    issues: list[dict] = []

    if df.empty:
        return pd.DataFrame([{"check": "non_empty", "ok": False, "detail": "empty frame"}])

    dup = df.duplicated(subset=["ts_code", "trade_date"]).sum()
    issues.append({"check": "unique_pair_date", "ok": dup == 0, "detail": f"duplicates={dup}"})

    bid_cols = ["bid_open", "bid_close", "bid_high", "bid_low"]
    ask_cols = ["ask_open", "ask_close", "ask_high", "ask_low"]
    for b, a in zip(bid_cols, ask_cols):
        if b in df.columns and a in df.columns:
            bad = (df[b] > df[a]).sum()
            issues.append({"check": f"bid_le_ask_{b}", "ok": bad == 0, "detail": f"violations={bad}"})

    price_cols = bid_cols + ask_cols
    for c in price_cols:
        if c in df.columns:
            bad = (df[c] <= 0).sum()
            issues.append({"check": f"positive_{c}", "ok": bad == 0, "detail": f"non_positive={bad}"})

    issues.append(
        {
            "check": "tick_qty_not_volume",
            "ok": True,
            "detail": "tick_qty is quote count, not traded volume",
        }
    )
    return pd.DataFrame(issues)


def main() -> None:
    raw_path = ROOT / "data" / "raw" / "fx" / "fx_daily_g10_raw.csv"
    if not raw_path.exists():
        raise SystemExit(f"Missing {raw_path}")
    report = validate_fx_raw(pd.read_csv(raw_path))
    out = ROOT / "outputs" / "tables" / "data_quality_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print(report.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
