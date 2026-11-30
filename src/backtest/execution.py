"""Execution and transaction-cost helpers."""

from __future__ import annotations


def round_trip_cost_bps(spread_entry: float, spread_exit: float, slippage_bps: float) -> float:
    """Mid-to-mid approx: half entry + half exit quoted spread + slippage."""
    return (spread_entry + spread_exit) / 2.0 + slippage_bps


def bps_to_return(cost_bps: float) -> float:
    """Convert basis points to decimal return units."""
    return cost_bps / 10_000.0


def net_pnl(gross_return: float, cost_bps: float) -> float:
    """Deduct a basis-point cost from a decimal gross return."""
    return gross_return - bps_to_return(cost_bps)
