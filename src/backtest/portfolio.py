"""Equal-weight G10 portfolio construction (stage 2+)."""

from __future__ import annotations

import pandas as pd


def equal_weight_returns(pair_returns: pd.DataFrame) -> pd.Series:
    """Equal-weight across available pairs; do not fill missing with zero."""
    return pair_returns.mean(axis=1, skipna=True)
