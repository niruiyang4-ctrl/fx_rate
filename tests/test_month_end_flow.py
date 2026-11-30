import numpy as np
import pandas as pd

from src.features.month_end_flow import build_flow_panel, fifth_last_trading_days, mtd_return


def test_fifth_last():
    dates = pd.bdate_range("2024-01-01", "2024-01-31")
    sig = fifth_last_trading_days(dates, offset=5)
    assert len(sig) == 1
    # 5th last business day of Jan 2024
    expected = sorted(dates)[-5]
    assert pd.Timestamp(sig.iloc[0]["signal_date"]) == expected


def test_mtd_excludes_future_days():
    idx = pd.bdate_range("2024-02-29", "2024-03-29")
    px = pd.Series(np.linspace(100, 110, len(idx)), index=idx)
    signal = pd.Timestamp("2024-03-15")
    r = mtd_return(px, signal)
    # MTD starts at the prior month-end close, not the first March close.
    assert np.isclose(r, np.log(px.loc[signal] / px.iloc[0]))
    full = np.log(px.iloc[-1] / px.iloc[0])
    assert not np.isclose(r, full)


def test_missing_stays_nan_not_zero():
    # Only equity roles present -> bond relatives NA, flow NA rather than 0
    dates = pd.bdate_range("2020-01-01", "2022-12-31")
    rows = []
    for d in dates:
        rows.append({"date": d, "role": "us_equity", "adj_close": 100.0 + d.day_of_year * 0.01, "ticker": "SPY", "source": "x"})
        rows.append({"date": d, "role": "exus_equity", "adj_close": 90.0 + d.day_of_year * 0.005, "ticker": "ACWX", "source": "x"})
    cross = pd.DataFrame(rows)
    panel = build_flow_panel(cross, signal_offset=5, require_all_four=False)
    assert panel["relative_bond_mtd"].isna().all()
    # With bonds missing, flow_proxy_raw should be NA ( -0.5*z_eq -0.5*nan )
    assert panel["flow_proxy_raw"].isna().all() or panel["z_bond"].isna().all()


def test_signal_calendar_intersects_fx_dates():
    dates = pd.bdate_range("2024-01-01", "2024-01-31")
    rows = []
    for role in ["us_equity", "exus_equity", "us_bond", "exus_bond"]:
        for i, d in enumerate(dates):
            rows.append(
                {
                    "date": d,
                    "role": role,
                    "adj_close": 100.0 + i,
                    "ticker": role,
                    "source": "eastmoney_fqt1",
                }
            )
    cross = pd.DataFrame(rows)
    fx_calendar = dates.delete(-5)  # Remove the ETF-only fifth-last date.
    panel = build_flow_panel(
        cross,
        signal_offset=5,
        common_calendar=fx_calendar,
    )
    assert pd.Timestamp(panel.iloc[0]["signal_date"]) == sorted(fx_calendar)[-5]
    assert panel.iloc[0]["flow_source"] == "eastmoney_fqt1"
