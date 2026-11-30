import numpy as np


def round_trip_cost_bps(spread_entry: float, spread_exit: float, slippage: float) -> float:
    """Mid-to-mid approx: half entry + half exit spread + slippage."""
    return (spread_entry + spread_exit) / 2.0 + slippage


def test_cost_not_double_full_spread():
    entry, exit_, slip = 2.0, 2.0, 1.0
    cost = round_trip_cost_bps(entry, exit_, slip)
    assert np.isclose(cost, 3.0)
    assert cost < entry + exit_ + slip  # not full spread both sides + slip
