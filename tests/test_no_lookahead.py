import numpy as np
import pandas as pd

from src.features.fx_returns import forward_usd_return


def test_forward_return_nan_at_tail():
    mid_close = pd.Series([1.0, 1.01, 1.02])
    mid_open = pd.Series([1.0, 1.005, 1.015])
    fwd5 = forward_usd_return(mid_close, mid_open, usd_sign=1, horizon=5)
    assert fwd5.isna().all()


def test_signal_cannot_use_same_bar_exit():
    # Entry is shift(-1) open, so index t never uses close[t] as entry.
    mid_close = pd.Series([2.0, 2.1, 2.2])
    mid_open = pd.Series([1.9, 2.05, 2.15])
    fwd1 = forward_usd_return(mid_close, mid_open, usd_sign=1, horizon=1)
    assert not np.isclose(fwd1.iloc[0], np.log(mid_close.iloc[0] / mid_open.iloc[0]))
