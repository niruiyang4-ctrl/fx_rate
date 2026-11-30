import numpy as np
import pandas as pd

from src.backtest.run_backtest import build_monthly_returns, evaluate_models
from src.backtest.signal_research import (
    attach_pair_positioning,
    cross_sectional_rank,
    currency_positioning,
    holm_adjust,
)
from src.backtest.signal_enhancements import (
    candidate_signals,
    evaluate_candidates,
)
from src.backtest.metrics import max_drawdown
from src.features.event_panel import asof_positioning


def _settings():
    return {
        "signals": {
            "horizons": [1],
            "position_threshold": 1.5,
            "flow_threshold": 1.0,
            "combined_threshold": 1.0,
            "combined_weights": {"position": 0.5, "flow": 0.5},
        },
        "costs": {"slippage_bps": 2.0},
    }


def test_positioning_asof_never_uses_future_release():
    flow = pd.DataFrame(
        {
            "signal_date": pd.to_datetime(["2024-01-15", "2024-01-22"]),
            "flow_proxy_z": [1.0, -1.0],
        }
    )
    positioning = pd.DataFrame(
        {
            "available_date": pd.to_datetime(["2024-01-08", "2024-01-16"]),
            "usd_position_z": [0.5, 2.0],
        }
    )
    joined = asof_positioning(flow, positioning)
    assert joined["usd_position_z"].tolist() == [0.5, 2.0]
    assert (joined["available_date"] <= joined["signal_date"]).all()


def test_stage3_cost_and_equal_weight_reconcile():
    panel = pd.DataFrame(
        {
            "date": ["2024-01-22", "2024-01-22"],
            "pair": ["EURUSD", "USDJPY"],
            "usd_position_z": [0.0, 0.0],
            "usd_flow_z": [2.0, 2.0],
            "entry_date": ["2024-01-23", "2024-01-23"],
            "entry_spread_bps": [2.0, 4.0],
            "exit_date_1d": ["2024-01-23", "2024-01-23"],
            "exit_spread_bps_1d": [2.0, 4.0],
            "usd_fwd_1d": [0.01, -0.002],
            "analysis_eligible": [True, True],
        }
    )
    evaluation = evaluate_models(panel, _settings())
    flow = evaluation[evaluation["model"] == "flow_only"]
    assert flow["trade_side"].tolist() == [1, 1]
    assert np.allclose(flow["cost_bps"], [4.0, 6.0])
    assert np.allclose(flow["net_pnl"], [0.0096, -0.0026])

    monthly = build_monthly_returns(evaluation)
    flow_month = monthly[monthly["model"] == "flow_only"].iloc[0]
    assert np.isclose(flow_month["net_return"], (0.0096 - 0.0026) / 2)
    assert flow_month["pair_count"] == 2


def test_drawdown_includes_initial_equity_peak():
    equity = pd.Series([90.0, 95.0, 85.0])
    assert np.isclose(max_drawdown(equity), -0.15)


def test_candidate_signals_are_separate_and_mechanically_defined():
    panel = pd.DataFrame(
        {
            "usd_position_z": [2.0, -2.0, 0.2],
            "usd_position_percentile": [0.95, 0.05, 0.50],
            "usd_position_chg_4w": [0.2, -0.2, 0.1],
            "usd_flow_z": [-1.0, 1.0, 1.0],
            "quarter_end": [True, False, True],
        }
    )
    signals = candidate_signals(panel, _settings())
    assert signals["position_change_confirmed"].tolist() == [-1.0, 1.0, 0.0]
    assert signals["position_percentile_tail"].tolist() == [-1.0, 1.0, 0.0]
    assert signals["quarter_end_combined"].tolist() == [-1.0, 0.0, 0.0]


def test_continuous_candidate_cost_scales_with_exposure():
    panel = pd.DataFrame(
        {
            "date": ["2024-03-22"],
            "pair": ["EURUSD"],
            "usd_position_z": [1.0],
            "usd_position_percentile": [0.7],
            "usd_position_chg_4w": [0.1],
            "usd_flow_z": [0.0],
            "quarter_end": [True],
            "entry_date": ["2024-03-25"],
            "entry_spread_bps": [2.0],
            "exit_date_1d": ["2024-03-25"],
            "exit_spread_bps_1d": [2.0],
            "usd_fwd_1d": [0.01],
            "analysis_eligible": [True],
        }
    )
    result = evaluate_candidates(panel, _settings())
    row = result[result["model"] == "position_continuous"].iloc[0]
    assert np.isclose(row["trade_side"], -0.5)
    assert np.isclose(row["cost_bps"], 2.0)
    assert np.isclose(row["net_pnl"], -0.0052)


def test_currency_positioning_is_usd_signed_and_per_currency():
    pos = pd.DataFrame(
        {
            "currency": ["EUR"] * 3 + ["JPY"] * 3,
            "report_date": ["2024-01-02", "2024-01-09", "2024-01-16"] * 2,
            "available_date": ["2024-01-08", "2024-01-16", "2024-01-22"] * 2,
            "net_lm_pct_oi": [0.1, 0.2, 0.3, -0.1, -0.2, -0.6],
            "net_am_pct_oi": [0.0, 0.1, 0.2, 0.0, 0.1, 0.2],
        }
    )
    out = currency_positioning(pos, window=3)
    eur = out[out["currency"] == "EUR"]
    jpy = out[out["currency"] == "JPY"]
    assert eur["usd_lm_pct_oi"].tolist() == [-0.1, -0.2, -0.3]
    assert eur["pair_position_z"].iloc[-1] < 0
    assert jpy["pair_position_z"].iloc[-1] > 0
    assert eur["pair_position_z"].iloc[:2].isna().all()


def test_pair_positioning_waits_for_release():
    events = pd.DataFrame(
        {
            "currency": ["EUR", "EUR"],
            "date": pd.to_datetime(["2024-01-12", "2024-01-16"]),
        }
    )
    cpos = pd.DataFrame(
        {
            "currency": ["EUR", "EUR"],
            "available_date": pd.to_datetime(["2024-01-08", "2024-01-16"]),
            "pair_position_z": [0.5, 2.0],
        }
    )
    out = attach_pair_positioning(events, cpos).sort_values("date")
    assert out["pair_position_z"].tolist() == [0.5, 2.0]
    assert (out["available_date"] <= out["date"]).all()


def test_cross_sectional_rank_trades_against_extremes():
    events = pd.DataFrame(
        {
            "event_key": ["2024-01-22"] * 5,
            "pair_position_z": [2.0, 1.0, 0.0, -1.0, -2.0],
        }
    )
    side = cross_sectional_rank(events, "pair_position_z", count=2)
    assert side.tolist() == [-1.0, -1.0, 0.0, 1.0, 1.0]


def test_holm_adjustment_is_monotone_and_capped():
    adjusted = holm_adjust(pd.Series([0.01, 0.04, 0.03, np.nan]))
    assert np.allclose(adjusted.iloc[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted.iloc[3])
