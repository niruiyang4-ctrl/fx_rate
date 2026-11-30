import numpy as np
import pandas as pd

from src.backtest.positioning_research import attach_structure, crowding_bucket
from src.features.positioning_structure import add_structure_transforms, build_structure_basket


def test_crowding_buckets_match_research_thresholds():
    abs_z = pd.Series([0.4, 1.2, 1.5, 2.1, np.nan])
    out = crowding_bucket(abs_z)
    assert out.iloc[:4].tolist() == ["ordinary", "crowded", "extreme", "extreme"]
    assert pd.isna(out.iloc[4])


def test_structure_basket_usd_sign_from_lm_sides():
    pos = pd.DataFrame(
        {
            "report_date": ["2024-01-02", "2024-01-02"],
            "publication_date": ["2024-01-05", "2024-01-05"],
            "available_date": ["2024-01-08", "2024-01-08"],
            "available_timestamp": ["2024-01-08", "2024-01-08"],
            "currency": ["EUR", "JPY"],
            "lm_long": [10.0, 0.0],
            "lm_short": [0.0, 20.0],
            "open_interest": [100.0, 100.0],
            "contract_size": [1.0, 1.0],
            "usd_per_fc": [1.0, 1.0],
        }
    )
    basket = build_structure_basket(pos)
    # EUR long FC => USD short; JPY short FC => USD long.
    assert np.isclose(basket.loc[0, "usd_gross_short_notional"], 10.0)
    assert np.isclose(basket.loc[0, "usd_gross_long_notional"], 20.0)
    assert np.isclose(basket.loc[0, "usd_net_notional"], 10.0)
    assert np.isclose(basket.loc[0, "usd_net_over_gross"], 10.0 / 30.0)


def test_structure_transforms_include_accel_and_percentile():
    basket = pd.DataFrame(
        {
            "usd_position_ratio": np.linspace(-0.2, 0.2, 160),
            "usd_net_over_gross": np.linspace(-0.3, 0.3, 160),
            "usd_gross_over_oi": np.linspace(0.4, 0.8, 160),
        }
    )
    out = add_structure_transforms(basket, window=156)
    assert out["usd_position_percentile"].notna().sum() >= 1
    assert out["usd_position_accel_1w"].notna().sum() >= 1
    assert out["abs_position_z"].iloc[-1] >= 0


def test_structure_attach_never_uses_future_release():
    events = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-12", "2024-01-22"]),
            "pair": ["EURUSD", "EURUSD"],
        }
    )
    structure = pd.DataFrame(
        {
            "available_date": pd.to_datetime(["2024-01-08", "2024-01-16"]),
            "usd_position_ratio": [0.1, 0.2],
            "usd_net_over_gross": [0.1, 0.2],
            "usd_long_share": [0.55, 0.6],
            "usd_gross_over_oi": [0.5, 0.5],
            "usd_position_z": [0.5, 2.0],
            "usd_position_percentile": [0.6, 0.95],
            "usd_net_gross_z": [0.4, 1.8],
            "usd_net_gross_percentile": [0.55, 0.9],
            "usd_gross_oi_z": [0.0, 0.1],
            "usd_position_chg_1w": [0.01, 0.02],
            "usd_position_chg_4w": [0.02, 0.03],
            "usd_position_accel_1w": [0.0, 0.01],
            "usd_position_chg_1w_z": [0.1, 0.2],
            "usd_position_accel_1w_z": [0.0, 0.1],
            "abs_position_z": [0.5, 2.0],
            "abs_position_percentile_dist": [0.1, 0.45],
        }
    )
    out = attach_structure(events, structure).sort_values("date")
    assert out["usd_position_z"].tolist() == [0.5, 2.0]
    assert (out["pos_available_date"] <= out["date"]).all()
