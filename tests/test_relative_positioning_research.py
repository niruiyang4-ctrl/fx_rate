"""Unit tests for relative-value positioning portfolio research."""

import numpy as np
import pandas as pd

from src.backtest.relative_positioning_research import (
    weights_currency_rank,
    weights_g10_rotation,
    weights_relative_divergence,
    weights_usd_basket_absolute,
)
from src.backtest.signal_research import attach_pair_positioning


def _toy_events() -> pd.DataFrame:
    rows = [
        ("EURUSD", "EUR", -1.5),
        ("GBPUSD", "GBP", -0.8),
        ("AUDUSD", "AUD", -0.2),
        ("NZDUSD", "NZD", 0.1),
        ("USDCAD", "CAD", 0.5),
        ("USDCHF", "CHF", 1.0),
        ("USDJPY", "JPY", 1.8),
    ]
    event = pd.Timestamp("2024-01-25")
    return pd.DataFrame(
        {
            "event_key": [event] * len(rows),
            "date": [event] * len(rows),
            "pair": [r[0] for r in rows],
            "currency": [r[1] for r in rows],
            "pair_position_z": [r[2] for r in rows],
            "usd_position_z": [1.6] * len(rows),
            "residual_z": [r[2] - 1.6 for r in rows],
            "usd_fwd_5d": [0.01] * len(rows),
            "entry_spread_bps": [5.0] * len(rows),
            "exit_spread_bps_5d": [5.0] * len(rows),
        }
    )


def test_currency_rank_is_dollar_neutral_and_unit_gross():
    events = _toy_events()
    w = weights_currency_rank(events, "pair_position_z", count=2)
    assert np.isclose(w.sum(), 0.0, atol=1e-12)
    assert np.isclose(w.abs().sum(), 1.0, atol=1e-12)
    by_pair = dict(zip(events["pair"], w))
    assert by_pair["EURUSD"] > 0 and by_pair["GBPUSD"] > 0
    assert by_pair["USDJPY"] < 0 and by_pair["USDCHF"] < 0


def test_g10_rotation_is_dollar_neutral_and_contrarian_on_usd_crowding():
    events = _toy_events()
    w = weights_g10_rotation(events, "pair_position_z")
    assert np.isclose(w.sum(), 0.0, atol=1e-12)
    assert np.isclose(w.abs().sum(), 1.0, atol=1e-12)
    by_pair = dict(zip(events["pair"], w))
    assert by_pair["EURUSD"] > by_pair["USDJPY"]
    assert by_pair["EURUSD"] > 0
    assert by_pair["USDJPY"] < 0


def test_relative_divergence_fades_idiosyncratic_usd_crowding():
    events = _toy_events().copy()
    events.loc[events["pair"] == "EURUSD", "residual_z"] = -2.0
    events.loc[events["pair"] == "USDJPY", "residual_z"] = 2.0
    events.loc[~events["pair"].isin(["EURUSD", "USDJPY"]), "residual_z"] = 0.0
    w = weights_relative_divergence(events, "residual_z", threshold=1.0)
    by_pair = dict(zip(events["pair"], w))
    assert by_pair["EURUSD"] > 0
    assert by_pair["USDJPY"] < 0
    assert np.isclose(w.sum(), 0.0, atol=1e-12)


def test_usd_basket_absolute_sign_is_contrarian():
    events = _toy_events()
    w = weights_usd_basket_absolute(events, threshold=1.5)
    assert (w < 0).all()
    assert np.isclose(w.abs().sum(), 1.0, atol=1e-12)


def test_attach_pair_positioning_never_uses_future_release():
    events = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-12", "2024-01-22"]),
            "pair": ["EURUSD", "EURUSD"],
            "currency": ["EUR", "EUR"],
        }
    )
    cpos = pd.DataFrame(
        {
            "currency": ["EUR", "EUR"],
            "report_date": pd.to_datetime(["2024-01-02", "2024-01-09"]),
            "available_date": pd.to_datetime(["2024-01-08", "2024-01-16"]),
            "usd_lm_pct_oi": [0.1, 0.2],
            "pair_position_z": [0.5, 2.0],
            "pair_position_percentile": [0.6, 0.95],
            "pair_position_chg_4w": [0.01, 0.02],
            "pair_am_z": [0.0, 0.1],
        }
    )
    out = attach_pair_positioning(events, cpos).sort_values("date")
    assert out["pair_position_z"].tolist() == [0.5, 2.0]
    assert (out["available_date"] <= out["date"]).all()


def test_long_fc_position_is_negative_usd_signed_input_to_rank():
    net_lm_pct_oi = 0.25
    usd_lm_pct_oi = -net_lm_pct_oi
    assert usd_lm_pct_oi < 0
    events = _toy_events()
    events.loc[events["pair"] == "EURUSD", "pair_position_z"] = usd_lm_pct_oi
    w = weights_currency_rank(events, "pair_position_z", count=2)
    assert w.loc[events["pair"] == "EURUSD"].iloc[0] > 0


def test_load_fx_events_base_maps_usd_base_pairs_to_quote_currency():
    from src.backtest.signal_research import load_fx_events_base
    fx = load_fx_events_base()
    mapping = (
        fx[["pair", "currency"]]
        .drop_duplicates()
        .set_index("pair")["currency"]
        .to_dict()
    )
    assert mapping["EURUSD"] == "EUR"
    assert mapping["USDJPY"] == "JPY"
    assert mapping["USDCAD"] == "CAD"
    assert mapping["USDCHF"] == "CHF"
