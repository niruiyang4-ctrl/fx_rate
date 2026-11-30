"""USD sign convention: positive return = USD appreciation."""

import numpy as np
import pandas as pd

from src.features.fx_returns import build_fx_features, forward_usd_return, usd_log_return


def _raw_pair(ts_code: str, bids: list[float], asks: list[float] | None = None) -> pd.DataFrame:
    asks = asks or bids
    n = len(bids)
    dates = [f"2024010{i+1}" for i in range(n)]
    return pd.DataFrame(
        {
            "ts_code": [ts_code] * n,
            "trade_date": dates,
            "bid_open": bids,
            "bid_close": bids,
            "bid_high": bids,
            "bid_low": bids,
            "ask_open": asks,
            "ask_close": asks,
            "ask_high": asks,
            "ask_low": asks,
            "tick_qty": [100] * n,
            "exchange": ["FXCM"] * n,
        }
    )


def test_usdjpy_up_is_positive_usd():
    # USDJPY rises -> USD appreciation -> positive usd_logret
    raw = _raw_pair("USDJPY.FXCM", [100.0, 101.0])
    feat = build_fx_features(raw)
    r = feat.loc[feat["date"] == "20240102", "usd_logret_1d"].iloc[0]
    assert r > 0
    assert np.isclose(r, np.log(101 / 100))


def test_eurusd_down_is_positive_usd():
    # EURUSD falls -> USD appreciation -> positive usd_logret
    raw = _raw_pair("EURUSD.FXCM", [1.10, 1.09])
    feat = build_fx_features(raw)
    r = feat.loc[feat["date"] == "20240102", "usd_logret_1d"].iloc[0]
    assert r > 0
    assert np.isclose(r, -np.log(1.09 / 1.10))


def test_forward_return_entry_next_open():
    mid_close = pd.Series([1.0, 1.0, 1.02, 1.03, 1.04])
    mid_open = pd.Series([1.0, 1.01, 1.015, 1.025, 1.035])
    # At t=0: entry open t+1=1.01, exit close t+1=1.0 -> negative for USD-base
    fwd = forward_usd_return(mid_close, mid_open, usd_sign=1, horizon=1)
    assert np.isclose(fwd.iloc[0], np.log(1.0 / 1.01))


def test_usd_log_return_helper():
    mid = pd.Series([110.0, 111.1])
    assert np.isclose(usd_log_return(mid, 1).iloc[1], np.log(111.1 / 110.0))
    assert np.isclose(usd_log_return(mid, -1).iloc[1], -np.log(111.1 / 110.0))
