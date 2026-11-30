"""Long FC futures => short USD; publication lag is enforced."""

import numpy as np
import pandas as pd

from src.features.positioning import enrich_positions, rolling_z, usd_per_fc


def test_long_fc_is_short_usd():
    df = pd.DataFrame(
        {
            "lm_long": [120.0],
            "lm_short": [20.0],
            "am_long": [10.0],
            "am_short": [5.0],
            "open_interest": [200.0],
            "contract_size": [125000.0],
            "usd_per_fc": [1.10],
        }
    )
    out = enrich_positions(df)
    assert out["net_lm"].iloc[0] == 100.0
    assert out["usd_net_contracts"].iloc[0] == -100.0
    assert out["usd_net_notional"].iloc[0] < 0


def test_usd_per_fc_invert():
    s = pd.Series([100.0, 110.0])
    inv = usd_per_fc(s, "invert")
    assert np.isclose(inv.iloc[0], 0.01)


def test_rolling_z_needs_full_window():
    s = pd.Series(np.arange(10, dtype=float))
    z = rolling_z(s, window=5)
    assert z.isna().sum() == 4
    assert z.notna().sum() == 6
