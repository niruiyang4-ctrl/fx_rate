import copy
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.backtest.analysis import build_oos_table
from src.backtest.metrics import performance_table
from src.backtest.run_backtest import build_monthly_returns, evaluate_models
from src.reports.build_dashboard import interactive_payload

ENGINE = Path(__file__).resolve().parents[1] / "src" / "reports" / "terminal_engine.js"
NODE = shutil.which("node")


def _settings():
    return {
        "signals": {
            "horizons": [1, 3, 5],
            "primary_offset_from_month_end": 5,
            "position_threshold": 1.5,
            "flow_threshold": 1.0,
            "combined_threshold": 1.0,
            "combined_weights": {"position": 0.5, "flow": 0.5},
        },
        "costs": {"slippage_bps": 2.0},
        "validation": {"train_frac": 0.65, "valid_frac": 0.15},
    }


def _panel(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-24", periods=40, freq="MS") + pd.Timedelta(days=23)
    pairs = ["EURUSD", "USDJPY", "AUDUSD"]
    rows = []
    for d in dates:
        pz = round(float(rng.normal(0, 1.5)), 8)
        fz = round(float(rng.normal(0, 1.2)), 8)
        for pair in pairs:
            row = {
                "date": d.strftime("%Y-%m-%d"),
                "pair": pair,
                "usd_position_z": pz,
                "usd_flow_z": fz,
                "entry_date": d.strftime("%Y-%m-%d"),
                "entry_spread_bps": round(float(rng.uniform(0.5, 4)), 6),
                "analysis_eligible": True,
                "signal_offset": 5,
            }
            for h in (1, 3, 5):
                row[f"exit_date_{h}d"] = row["entry_date"]
                row[f"exit_spread_bps_{h}d"] = round(float(rng.uniform(0.5, 4)), 6)
                row[f"usd_fwd_{h}d"] = round(float(rng.normal(0, 0.006)), 10)
            rows.append(row)
    panel = pd.DataFrame(rows)
    panel.loc[4, "entry_spread_bps"] = np.nan
    return panel


def _run_engine(payload: dict, params: dict, workdir: Path) -> dict:
    script = (
        ENGINE.read_text(encoding="utf-8")
        + "\nconst out = FXEngine.run("
        + json.dumps(payload)
        + ","
        + json.dumps(params)
        + ");\n"
        + "const slim = {}; for (const [m, r] of Object.entries(out)) "
        + "{ slim[m] = {full: r.full, holdout: r.splits.holdout}; }\n"
        + "console.log(JSON.stringify(slim));"
    )
    path = workdir / "engine_check.js"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [NODE, str(path)], capture_output=True, text=True, check=True, timeout=60
    )
    return json.loads(proc.stdout)


def _close(a, b) -> bool:
    if a is None or (isinstance(a, float) and np.isnan(a)):
        return b is None or (isinstance(b, float) and np.isnan(b))
    return b is not None and np.isclose(a, b, rtol=1e-9, atol=1e-12)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"position_threshold": 0.8, "flow_threshold": 0.5, "slippage": 0.5, "horizon": 3},
        {"combined_threshold": 0.4, "w_p": 0.8, "w_f": 0.2, "horizon": 1},
    ],
)
def test_browser_engine_matches_python_pipeline(overrides, tmp_path):
    settings = copy.deepcopy(_settings())
    sig = settings["signals"]
    sig["position_threshold"] = overrides.get("position_threshold", sig["position_threshold"])
    sig["flow_threshold"] = overrides.get("flow_threshold", sig["flow_threshold"])
    sig["combined_threshold"] = overrides.get("combined_threshold", sig["combined_threshold"])
    sig["combined_weights"] = {
        "position": overrides.get("w_p", 0.5),
        "flow": overrides.get("w_f", 0.5),
    }
    settings["costs"]["slippage_bps"] = overrides.get("slippage", 2.0)
    horizon = overrides.get("horizon", 5)

    panel = _panel()
    evaluation = evaluate_models(panel, settings)
    monthly = build_monthly_returns(evaluation)
    trades = evaluation[evaluation["trade_side"] != 0]
    expected = performance_table(monthly, trades)
    expected = expected[expected["horizon"] == horizon].set_index("model")
    oos = build_oos_table(monthly, trades, 0.65, 0.15)
    holdout = oos[(oos["sample"] == "holdout") & (oos["horizon"] == horizon)].set_index("model")

    payload = interactive_payload(panel, settings)
    params = {**payload["defaults"], "horizon": horizon}
    result = _run_engine(payload, params, tmp_path)

    for model, row in expected.iterrows():
        got = result[model]["full"]
        assert _close(row["total_return"], got["totalReturn"]), model
        assert _close(row["sharpe"], got["sharpe"]), model
        assert _close(row["max_drawdown"], got["maxDrawdown"]), model
        assert _close(row["win_rate"], got["winRate"]), model
        assert int(row["number_of_trades"]) == got["trades"], model
        assert _close(holdout.loc[model, "sharpe"], result[model]["holdout"]["sharpe"]), model
