"""Four benchmark signal models (stage 2+).

Model 1 Positioning Only | Model 2 Flow Only |
Model 3 Combined Score | Model 4 Positioning × Flow Divergence
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def signal_positioning_only(position_z: pd.Series, theta_p: float) -> pd.Series:
    out = pd.Series(0, index=position_z.index, dtype=int)
    out = out.mask(position_z >= theta_p, -1)
    out = out.mask(position_z <= -theta_p, 1)
    return out.fillna(0).astype(int)


def signal_flow_only(flow_z: pd.Series, theta_f: float) -> pd.Series:
    out = pd.Series(0, index=flow_z.index, dtype=int)
    out = out.mask(flow_z >= theta_f, 1)
    out = out.mask(flow_z <= -theta_f, -1)
    return out.fillna(0).astype(int)


def signal_combined(
    position_z: pd.Series,
    flow_z: pd.Series,
    w_p: float,
    w_f: float,
    theta_c: float,
) -> pd.Series:
    score = -w_p * position_z + w_f * flow_z
    out = pd.Series(0, index=score.index, dtype=int)
    trade = score.notna() & (score.abs() >= theta_c)
    out.loc[trade] = np.sign(score.loc[trade]).astype(int)
    return out


def signal_divergence(
    position_z: pd.Series,
    flow_z: pd.Series,
    theta_p: float,
    theta_f: float,
) -> pd.Series:
    out = pd.Series(0, index=position_z.index, dtype=int)
    long_usd = (position_z <= -theta_p) & (flow_z >= theta_f)
    short_usd = (position_z >= theta_p) & (flow_z <= -theta_f)
    out = out.mask(long_usd, 1)
    out = out.mask(short_usd, -1)
    return out.fillna(0).astype(int)
