import numpy as np

from src.backtest.execution import bps_to_return, net_pnl, round_trip_cost_bps


def test_cost_not_double_full_spread():
    entry, exit_, slip = 2.0, 2.0, 1.0
    cost = round_trip_cost_bps(entry, exit_, slip)
    assert np.isclose(cost, 3.0)
    assert cost < entry + exit_ + slip  # not full spread both sides + slip


def test_bps_are_converted_before_deducting_from_return():
    assert np.isclose(bps_to_return(3.0), 0.0003)
    assert np.isclose(net_pnl(0.01, 3.0), 0.0097)
