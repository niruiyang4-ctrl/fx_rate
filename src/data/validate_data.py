"""FX data-quality checks (no lookahead claims for spot layer)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def validate_fx_raw(df: pd.DataFrame) -> pd.DataFrame:
    issues: list[dict] = []

    if df.empty:
        return pd.DataFrame(
            [{"layer": "fx", "check": "non_empty", "ok": False, "severity": "error", "detail": "empty frame"}]
        )

    def add(check: str, ok: bool, detail: str, severity: str = "error") -> None:
        issues.append(
            {
                "layer": "fx",
                "check": check,
                "ok": bool(ok),
                "severity": severity,
                "detail": detail,
            }
        )

    dup = df.duplicated(subset=["ts_code", "trade_date"]).sum()
    add("unique_pair_date", dup == 0, f"duplicates={dup}")

    bid_cols = ["bid_open", "bid_close", "bid_high", "bid_low"]
    ask_cols = ["ask_open", "ask_close", "ask_high", "ask_low"]
    missing_cols = [c for c in bid_cols + ask_cols if c not in df.columns]
    add("required_price_columns", not missing_cols, f"missing={missing_cols}")

    for b, a in zip(bid_cols, ask_cols):
        if b in df.columns and a in df.columns:
            bad = (df[b] > df[a]).sum()
            add(f"bid_le_ask_{b}", bad == 0, f"violations={bad}")

    price_cols = bid_cols + ask_cols
    for c in price_cols:
        if c in df.columns:
            missing = df[c].isna().sum()
            add(f"non_missing_{c}", missing == 0, f"missing={missing}")
            bad = (df[c] <= 0).sum()
            add(f"positive_{c}", bad == 0, f"non_positive={bad}")

    for side in ("bid", "ask"):
        required = [f"{side}_{x}" for x in ("open", "close", "high", "low")]
        if all(c in df.columns for c in required):
            high_bad = (
                df[f"{side}_high"]
                < df[[f"{side}_open", f"{side}_close"]].max(axis=1)
            ).sum()
            low_bad = (
                df[f"{side}_low"]
                > df[[f"{side}_open", f"{side}_close"]].min(axis=1)
            ).sum()
            range_bad = (df[f"{side}_low"] > df[f"{side}_high"]).sum()
            add(f"{side}_high_ge_open_close", high_bad == 0, f"violations={high_bad}")
            add(f"{side}_low_le_open_close", low_bad == 0, f"violations={low_bad}")
            add(f"{side}_low_le_high", range_bad == 0, f"violations={range_bad}")

    dates = pd.to_datetime(df["trade_date"].astype(str), format="%Y%m%d", errors="coerce")
    invalid_dates = dates.isna().sum()
    add("valid_trade_date", invalid_dates == 0, f"invalid={invalid_dates}")
    weekend = (dates.dt.day_of_week >= 5).sum()
    add(
        "weekend_labelled_bars",
        weekend == 0,
        f"rows={weekend}; excluded from derived FX features",
        severity="warning",
    )

    mid_close = (df["bid_close"] + df["ask_close"]) / 2.0
    log_jump = (
        pd.DataFrame({"pair": df["ts_code"], "mid": mid_close})
        .groupby("pair")["mid"]
        .transform(lambda s: (s / s.shift(1)).abs())
    )
    extreme = ((log_jump > 1.25) | (log_jump < 0.8)).sum()
    add("extreme_close_jump_20pct", extreme == 0, f"rows={extreme}", severity="warning")

    add(
        "tick_qty_not_volume",
        True,
        "tick_qty is quote count, not traded volume",
        severity="info",
    )
    return pd.DataFrame(issues)


def validate_cftc(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    def add(check: str, ok: bool, detail: str, severity: str = "error") -> None:
        rows.append(
            {
                "layer": "cftc",
                "check": check,
                "ok": bool(ok),
                "severity": severity,
                "detail": detail,
            }
        )

    if df.empty:
        add("non_empty", False, "empty frame")
        return pd.DataFrame(rows)
    dup = df.duplicated(["currency", "report_date"]).sum()
    add("unique_currency_report_date", dup == 0, f"duplicates={dup}")
    bad_oi = (pd.to_numeric(df["open_interest"], errors="coerce") <= 0).sum()
    add("positive_open_interest", bad_oi == 0, f"violations={bad_oi}")
    report = pd.to_datetime(df["report_date"])
    publication = pd.to_datetime(df["publication_date"])
    available = pd.to_datetime(df["available_date"])
    add(
        "publication_after_report",
        bool((publication > report).all()),
        f"violations={(publication <= report).sum()}",
    )
    add(
        "available_after_publication",
        bool((available > publication).all()),
        f"violations={(available <= publication).sum()}",
    )
    weekends = (available.dt.day_of_week >= 5).sum()
    add("available_on_business_day", weekends == 0, f"weekend_rows={weekends}")
    return pd.DataFrame(rows)


def validate_fx_features(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    def add(check: str, ok: bool, detail: str, severity: str = "error") -> None:
        rows.append(
            {
                "layer": "fx_features",
                "check": check,
                "ok": bool(ok),
                "severity": severity,
                "detail": detail,
            }
        )

    if df.empty:
        add("non_empty", False, "empty frame")
        return pd.DataFrame(rows)
    dup = df.duplicated(["pair", "date"]).sum()
    add("unique_pair_date", dup == 0, f"duplicates={dup}")
    dates = pd.to_datetime(df["date"].astype(str), format="%Y%m%d", errors="coerce")
    weekends = (dates.dt.day_of_week >= 5).sum()
    add("weekday_only", weekends == 0, f"weekend_rows={weekends}")
    bad_spreads = (
        (pd.to_numeric(df["spread_bps_open"], errors="coerce") < 0)
        | (pd.to_numeric(df["spread_bps_close"], errors="coerce") < 0)
    ).sum()
    add("non_negative_spreads", bad_spreads == 0, f"violations={bad_spreads}")
    bad_mid = (
        (pd.to_numeric(df["mid_open"], errors="coerce") <= 0)
        | (pd.to_numeric(df["mid_close"], errors="coerce") <= 0)
    ).sum()
    add("positive_mid_prices", bad_mid == 0, f"violations={bad_mid}")
    add(
        "pair_coverage",
        df["pair"].nunique() > 0,
        f"pairs={df['pair'].nunique()}; rows={len(df)}",
        severity="info",
    )
    return pd.DataFrame(rows)


def validate_flow(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    def add(check: str, ok: bool, detail: str, severity: str = "error") -> None:
        rows.append(
            {
                "layer": "flow",
                "check": check,
                "ok": bool(ok),
                "severity": severity,
                "detail": detail,
            }
        )

    if df.empty:
        add("non_empty", False, "empty frame")
        return pd.DataFrame(rows)
    dup = df.duplicated(["month"]).sum()
    add("one_signal_per_month", dup == 0, f"duplicates={dup}")
    future_source = df["flow_source"].astype(str).str.contains("yfinance", case=False).sum()
    add("source_metadata_current", future_source == 0, f"stale_yfinance_labels={future_source}")
    inputs = [
        "us_equity_mtd_return",
        "exus_equity_mtd_return",
        "us_bond_mtd_return",
        "exus_bond_mtd_return",
    ]
    partial = df[inputs].isna().any(axis=1) & df["flow_proxy_raw"].notna()
    add("no_flow_from_partial_inputs", not partial.any(), f"violations={partial.sum()}")
    return pd.DataFrame(rows)


def main() -> None:
    raw_path = ROOT / "data" / "raw" / "fx" / "fx_daily_g10_raw.csv"
    if not raw_path.exists():
        raise SystemExit(f"Missing {raw_path}")
    reports = [validate_fx_raw(pd.read_csv(raw_path))]
    fx_features_path = ROOT / "data" / "processed" / "fx_daily_g10_features.csv"
    if fx_features_path.exists():
        reports.append(validate_fx_features(pd.read_csv(fx_features_path)))
    cftc_path = ROOT / "data" / "processed" / "cftc_positioning_currency_combined.csv"
    if cftc_path.exists():
        reports.append(validate_cftc(pd.read_csv(cftc_path)))
    flow_path = ROOT / "data" / "processed" / "month_end_flow.csv"
    if flow_path.exists():
        reports.append(validate_flow(pd.read_csv(flow_path)))
    report = pd.concat(reports, ignore_index=True)
    out = ROOT / "outputs" / "tables" / "data_quality_report.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print(report.to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
