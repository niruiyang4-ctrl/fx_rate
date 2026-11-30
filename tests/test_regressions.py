import numpy as np
import pandas as pd

from src.backtest.signals import signal_combined
from src.data.fetch_cftc import normalize_raw
from src.data.fetch_tushare_fx import merge_fx_frames
from src.features.fx_returns import build_fx_features, valid_fx_ohlc


def test_combined_signal_treats_missing_inputs_as_no_trade():
    position = pd.Series([2.0, np.nan, -2.0])
    flow = pd.Series([-1.0, 1.0, np.nan])
    signal = signal_combined(position, flow, w_p=0.5, w_f=0.5, theta_c=0.5)
    assert signal.tolist() == [-1, 0, 0]


def test_cftc_availability_is_next_us_business_day():
    raw = pd.DataFrame(
        {
            "cftc_contract_market_code": ["099741"],
            "report_date_as_yyyy_mm_dd": ["2024-01-02"],
            "open_interest_all": ["100"],
            "lev_money_positions_long": ["20"],
            "lev_money_positions_short": ["10"],
            "asset_mgr_positions_long": ["30"],
            "asset_mgr_positions_short": ["5"],
        }
    )
    out = normalize_raw(raw)
    assert out.loc[0, "publication_date"] == pd.Timestamp("2024-01-05")
    assert out.loc[0, "available_date"] == pd.Timestamp("2024-01-08")
    assert out.loc[0, "available_date"].day_of_week == 0


def test_weekend_fx_bars_are_excluded_before_forward_returns():
    raw = pd.DataFrame(
        {
            "ts_code": ["EURUSD.FXCM"] * 4,
            "trade_date": ["20240105", "20240106", "20240107", "20240108"],
            "bid_open": [1.10, 1.11, 1.12, 1.09],
            "bid_close": [1.10, 1.11, 1.12, 1.09],
            "bid_high": [1.10, 1.11, 1.12, 1.09],
            "bid_low": [1.10, 1.11, 1.12, 1.09],
            "ask_open": [1.10, 1.11, 1.12, 1.09],
            "ask_close": [1.10, 1.11, 1.12, 1.09],
            "ask_high": [1.10, 1.11, 1.12, 1.09],
            "ask_low": [1.10, 1.11, 1.12, 1.09],
            "tick_qty": [1, 1, 1, 1],
            "exchange": ["FXCM"] * 4,
        }
    )
    out = build_fx_features(raw)
    assert out["date"].tolist() == ["20240105", "20240108"]
    # Friday's next valid observation is Monday, not Saturday.
    assert np.isclose(out.loc[0, "usd_fwd_1d"], -np.log(1.09 / 1.09))


def test_incremental_fx_merge_preserves_old_pairs_and_prefers_new_rows():
    old = pd.DataFrame(
        {
            "ts_code": ["EURUSD.FXCM", "USDJPY.FXCM"],
            "trade_date": ["20240102", "20240102"],
            "bid_close": [1.1, 140.0],
        }
    )
    new = pd.DataFrame(
        {
            "ts_code": ["EURUSD.FXCM"],
            "trade_date": ["20240102"],
            "bid_close": [1.2],
        }
    )
    out = merge_fx_frames(old, new)
    assert set(out["ts_code"]) == {"EURUSD.FXCM", "USDJPY.FXCM"}
    assert out.loc[out["ts_code"] == "EURUSD.FXCM", "bid_close"].iloc[0] == 1.2


def test_invalid_or_crossed_ohlc_is_rejected():
    bars = pd.DataFrame(
        {
            "bid_open": [1.0, 1.2],
            "bid_close": [1.1, 1.1],
            "bid_high": [1.1, 1.2],
            "bid_low": [1.0, 1.1],
            "ask_open": [1.01, 1.19],  # second row is crossed
            "ask_close": [1.11, 1.11],
            "ask_high": [1.11, 1.20],
            "ask_low": [1.01, 1.10],
        }
    )
    assert valid_fx_ohlc(bars).tolist() == [True, False]
