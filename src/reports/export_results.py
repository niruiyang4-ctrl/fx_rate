"""Run Stage 3 end-to-end, reconcile outputs, and write a reproducibility manifest."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.analysis import run as run_analysis
from src.backtest.run_backtest import run as run_backtest
from src.backtest.signal_enhancements import run as run_signal_enhancements
from src.backtest.signal_research import run as run_signal_research
from src.features.event_panel import run as run_event_panel
from src.reports.build_dashboard import build_dashboard

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

REQUIRED = [
    "outputs/tables/strategy_performance.csv",
    "outputs/tables/monthly_returns.csv",
    "outputs/tables/trade_ledger.csv",
    "outputs/tables/drawdown_series.csv",
    "outputs/tables/oos_performance.csv",
    "outputs/tables/walk_forward_performance.csv",
    "outputs/tables/robustness_results.csv",
    "outputs/tables/regression_results.csv",
    "outputs/tables/event_study_results.csv",
    "outputs/tables/signal_enhancement_candidates.csv",
    "outputs/tables/signal_enhancement_ledger.csv",
    "outputs/tables/signal_research_summary.csv",
    "outputs/tables/signal_research_ledger.csv",
    "outputs/tables/signal_offset_sensitivity.csv",
    "outputs/tables/data_quality_report.csv",
    "data/processed/fx_backtest_event_panel.csv",
    "outputs/fx_quant_backtesting_terminal.html",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reconcile() -> dict:
    missing = [rel for rel in REQUIRED if not (ROOT / rel).exists()]
    if missing:
        raise AssertionError(f"Missing required outputs: {missing}")

    panel = pd.read_csv(ROOT / "data/processed/fx_backtest_event_panel.csv")
    eligible = panel[panel["analysis_eligible"].astype(bool)]
    if eligible.empty:
        raise AssertionError("event panel has no eligible observations")
    if (
        pd.to_datetime(eligible["available_date"]) > pd.to_datetime(eligible["date"])
    ).any():
        raise AssertionError("positioning lookahead detected")

    monthly = pd.read_csv(ROOT / "outputs/tables/monthly_returns.csv")
    combos = monthly[["model", "horizon"]].drop_duplicates()
    if len(combos) != 12:
        raise AssertionError(f"expected 12 model/horizon combinations, found {len(combos)}")
    for _, group in monthly.groupby(["model", "horizon"]):
        expected = 100.0 * (1.0 + group["net_return"].fillna(0.0)).cumprod()
        if not np.allclose(expected, group["equity"], rtol=1e-10, atol=1e-10):
            raise AssertionError("monthly equity does not reconcile to net returns")

    trades = pd.read_csv(ROOT / "outputs/tables/trade_ledger.csv")
    expected_net = trades["gross_pnl"] - trades["cost_bps"] / 10_000.0
    if not np.allclose(expected_net, trades["net_pnl"], equal_nan=True):
        raise AssertionError("trade net P&L does not reconcile to gross minus cost")

    return {
        "eligible_pair_events": int(len(eligible)),
        "signal_months": int(eligible["date"].nunique()),
        "pairs": int(eligible["pair"].nunique()),
        "trades": int(len(trades)),
        "model_horizon_combinations": int(len(combos)),
    }


def run() -> dict:
    run_event_panel()
    run_backtest()
    run_analysis()
    run_signal_enhancements()
    run_signal_research()
    build_dashboard()
    summary = reconcile()

    inputs = [
        ROOT / "data/processed/fx_daily_g10_features.csv",
        ROOT / "data/processed/cftc_positioning_weekly.csv",
        ROOT / "data/processed/month_end_flow.csv",
        ROOT / "config/settings.yaml",
    ]
    manifest = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "summary": summary,
        "input_sha256": {str(p.relative_to(ROOT)): _sha256(p) for p in inputs},
        "output_sha256": {
            rel: _sha256(ROOT / rel) for rel in REQUIRED if (ROOT / rel).is_file()
        },
    }
    manifest_path = ROOT / "outputs/tables/run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Stage 3 reconciled: %s", summary)
    return manifest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
