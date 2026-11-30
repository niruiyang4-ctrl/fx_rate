"""Execution and transaction-cost helpers."""

from __future__ import annotations


def round_trip_cost_bps(spread_entry: float, spread_exit: float, slippage_bps: float) -> float:
    """Mid-to-mid approx: half entry + half exit quoted spread + slippage."""
    return (spread_entry + spread_exit) / 2.0 + slippage_bps


def net_pnl(gross: float, cost: float) -> float:
    return gross - cost
