"""Performance metrics (stage 2+)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe_monthly(monthly_returns: pd.Series) -> float:
    r = monthly_returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12))


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())
