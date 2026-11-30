import numpy as np
import pandas as pd

from src.features.fx_returns import forward_usd_return


def test_horizon_uses_trading_observations_not_calendar():
    mid_close = pd.Series([10.0, 10.1, 10.2, 10.3, 10.5])
    mid_open = pd.Series([10.0, 10.05, 10.15, 10.25, 10.4])
    fwd3 = forward_usd_return(mid_close, mid_open, usd_sign=1, horizon=3)
    # t=0: entry open[1]=10.05, exit close[3]=10.3
    assert np.isclose(fwd3.iloc[0], np.log(10.3 / 10.05))
