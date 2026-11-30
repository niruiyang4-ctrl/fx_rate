"""Exploratory signal-strengthening candidates.

The four pre-registered models remain unchanged.  This module evaluates
mechanically specified extensions in a separate output so exploratory results
cannot silently replace the benchmark research.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest.analysis import chronological_periods
from src.backtest.execution import bps_to_return
from src.backtest.metrics import performance_table
from src.backtest.run_backtest import build_monthly_returns
from src.backtest.signals import signal_combined

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def candidate_signals(panel: pd.DataFrame, settings: dict) -> dict[str, pd.Series]:
    """Return fixed-form candidate exposures in USD direction.

    Continuous signals are capped at one unit.  Costs are scaled by absolute
    exposure in ``evaluate_candidates``.
    """
    cfg = settings["signals"]
    position = pd.to_numeric(panel["usd_position_z"], errors="coerce")
    percentile = pd.to_numeric(
        panel["usd_position_percentile"], errors="coerce"
    )
    change_4w = pd.to_numeric(panel["usd_position_chg_4w"], errors="coerce")
    flow = pd.to_numeric(panel["usd_flow_z"], errors="coerce")
    theta_p = float(cfg["position_threshold"])
    theta_c = float(cfg.get("combined_threshold", 1.0))
    weights = cfg["combined_weights"]

    change_confirmed = pd.Series(0.0, index=panel.index)
    continuing_extreme = (
        (position.abs() >= theta_p)
        & change_4w.notna()
        & ((position * change_4w) > 0)
    )
    change_confirmed.loc[continuing_extreme] = -np.sign(
        position.loc[continuing_extreme]
    )

    percentile_tail = pd.Series(0.0, index=panel.index)
    percentile_tail.loc[percentile <= 0.10] = 1.0
    percentile_tail.loc[percentile >= 0.90] = -1.0

    continuous_positioning = (-position / 2.0).clip(-1.0, 1.0).fillna(0.0)

    opposite = (position * flow) < 0
    continuous_divergence = (
        ((flow - position) / 4.0).clip(-1.0, 1.0).where(opposite, 0.0).fillna(0.0)
    )

    combined = signal_combined(
        position,
        flow,
        float(weights["position"]),
        float(weights["flow"]),
        theta_c,
    ).astype(float)
    quarter_end_combined = combined.where(panel["quarter_end"].astype(bool), 0.0)

    return {
        "position_change_confirmed": change_confirmed,
        "position_percentile_tail": percentile_tail,
        "position_continuous": continuous_positioning,
        "divergence_continuous": continuous_divergence,
        "quarter_end_combined": quarter_end_combined,
    }


def evaluate_candidates(panel: pd.DataFrame, settings: dict) -> pd.DataFrame:
    data = panel.loc[panel["analysis_eligible"].astype(bool)].copy()
    data["date"] = pd.to_datetime(data["date"])
    horizons = [int(h) for h in settings["signals"]["horizons"]]
    slippage = float(settings["costs"]["slippage_bps"])
    signals = candidate_signals(data, settings)
    rows: list[pd.DataFrame] = []

    for model, exposure in signals.items():
        for horizon in horizons:
            out = data[
                [
                    "date",
                    "pair",
                    "entry_date",
                    "entry_spread_bps",
                    f"exit_date_{horizon}d",
                    f"exit_spread_bps_{horizon}d",
                    f"usd_fwd_{horizon}d",
                ]
            ].copy()
            out = out.rename(
                columns={
                    f"exit_date_{horizon}d": "exit_date",
                    f"exit_spread_bps_{horizon}d": "exit_spread_bps",
                    f"usd_fwd_{horizon}d": "usd_forward_return",
                }
            )
            out["model"] = model
            out["horizon"] = horizon
            out["trade_side"] = exposure.to_numpy(dtype=float)
            unit_cost = (
                (out["entry_spread_bps"] + out["exit_spread_bps"]) / 2.0
                + slippage
            )
            out["cost_bps"] = unit_cost * out["trade_side"].abs()
            out["gross_pnl"] = out["trade_side"] * out["usd_forward_return"]
            out["net_pnl"] = out["gross_pnl"] - out["cost_bps"].map(bps_to_return)
            rows.append(out)

    return pd.concat(rows, ignore_index=True).sort_values(
        ["date", "model", "horizon", "pair"]
    )


def candidate_performance(
    evaluations: pd.DataFrame,
    settings: dict,
) -> pd.DataFrame:
    monthly = build_monthly_returns(evaluations)
    active = evaluations[evaluations["trade_side"] != 0]
    tables = [performance_table(monthly, active, sample="full_exploratory")]
    periods = chronological_periods(
        monthly["date"],
        float(settings["validation"]["train_frac"]),
        float(settings["validation"]["valid_frac"]),
    )
    for sample, dates in periods.items():
        sample_name = (
            "legacy_holdout_diagnostic" if sample == "holdout" else sample
        )
        m = monthly[pd.to_datetime(monthly["date"]).isin(dates)]
        t = active[pd.to_datetime(active["date"]).isin(dates)]
        tables.append(performance_table(m, t, sample=sample_name))
    result = pd.concat(tables, ignore_index=True)
    result.insert(1, "research_status", "exploratory_not_model_selection")
    return result


def run() -> dict[str, Path]:
    settings = load_settings()
    panel = pd.read_csv(ROOT / "data" / "processed" / "fx_backtest_event_panel.csv")
    evaluations = evaluate_candidates(panel, settings)
    performance = candidate_performance(evaluations, settings)
    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ledger_path = tables / "signal_enhancement_ledger.csv"
    performance_path = tables / "signal_enhancement_candidates.csv"
    evaluations.loc[evaluations["trade_side"] != 0].to_csv(ledger_path, index=False)
    performance.to_csv(performance_path, index=False)
    logger.info("Wrote %s and %s", ledger_path, performance_path)
    return {"ledger": ledger_path, "performance": performance_path}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
