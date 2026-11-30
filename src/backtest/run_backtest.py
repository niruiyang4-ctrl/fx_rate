"""Run the four benchmark strategies on one shared event-panel sample."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.backtest.execution import bps_to_return
from src.backtest.signals import (
    signal_combined,
    signal_divergence,
    signal_flow_only,
    signal_positioning_only,
)

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger(__name__)

MODELS = ("positioning_only", "flow_only", "combined", "divergence")


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def model_signals(panel: pd.DataFrame, settings: dict) -> dict[str, pd.Series]:
    cfg = settings["signals"]
    position = panel["usd_position_z"]
    flow = panel["usd_flow_z"]
    theta_p = float(cfg["position_threshold"])
    theta_f = float(cfg["flow_threshold"])
    weights = cfg["combined_weights"]
    theta_c = float(cfg.get("combined_threshold", 1.0))
    return {
        "positioning_only": signal_positioning_only(position, theta_p),
        "flow_only": signal_flow_only(flow, theta_f),
        "combined": signal_combined(
            position,
            flow,
            float(weights["position"]),
            float(weights["flow"]),
            theta_c,
        ),
        "divergence": signal_divergence(position, flow, theta_p, theta_f),
    }


def evaluate_models(
    panel: pd.DataFrame,
    settings: dict,
    slippage_bps: float | None = None,
) -> pd.DataFrame:
    """Long-form pair × month × model × horizon evaluation rows."""
    data = panel.loc[panel["analysis_eligible"].astype(bool)].copy()
    data["date"] = pd.to_datetime(data["date"])
    slips = float(settings["costs"]["slippage_bps"] if slippage_bps is None else slippage_bps)
    horizons = tuple(int(h) for h in settings["signals"]["horizons"])
    signals = model_signals(data, settings)
    rows: list[pd.DataFrame] = []

    for model, signal in signals.items():
        for horizon in horizons:
            out = data[
                [
                    "date",
                    "pair",
                    "usd_position_z",
                    "usd_flow_z",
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
            out["trade_side"] = signal.to_numpy(dtype=int)
            active = out["trade_side"] != 0
            quoted_cost = (
                (out["entry_spread_bps"] + out["exit_spread_bps"]) / 2.0 + slips
            )
            out["cost_bps"] = np.where(active, quoted_cost, 0.0)
            out["gross_pnl"] = out["trade_side"] * out["usd_forward_return"]
            out["net_pnl"] = out["gross_pnl"] - out["cost_bps"].map(bps_to_return)
            rows.append(out)

    return pd.concat(rows, ignore_index=True).sort_values(
        ["date", "model", "horizon", "pair"]
    )


def build_monthly_returns(evaluations: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight available pairs; zero signals remain zero-return months."""

    def summarize(group: pd.DataFrame) -> pd.Series:
        valid = group.dropna(subset=["net_pnl"])
        active = valid[valid["trade_side"] != 0]
        return pd.Series(
            {
                "gross_return": valid["gross_pnl"].mean(),
                "net_return": valid["net_pnl"].mean(),
                "pair_count": valid["pair"].nunique(),
                "trade_count": len(active),
                "average_cost_bps": active["cost_bps"].mean() if len(active) else 0.0,
                "average_abs_exposure": valid["trade_side"].abs().mean(),
                "currency_coverage": ",".join(sorted(valid["pair"].unique())),
            }
        )

    monthly = (
        evaluations.groupby(["date", "model", "horizon"], sort=True)
        .apply(summarize, include_groups=False)
        .reset_index()
    )
    monthly = monthly.sort_values(["model", "horizon", "date"]).reset_index(drop=True)
    monthly["equity"] = monthly.groupby(["model", "horizon"])["net_return"].transform(
        lambda r: 100.0 * (1.0 + r.fillna(0.0)).cumprod()
    )

    def drawdown(equity: pd.Series) -> pd.Series:
        peak = np.maximum.accumulate(np.r_[100.0, equity.to_numpy(dtype=float)])[1:]
        return pd.Series(equity.to_numpy(dtype=float) / peak - 1.0, index=equity.index)

    monthly["drawdown"] = monthly.groupby(["model", "horizon"])["equity"].transform(
        drawdown
    )
    return monthly


def run() -> tuple[Path, Path]:
    settings = load_settings()
    panel_path = ROOT / "data" / "processed" / "fx_backtest_event_panel.csv"
    panel = pd.read_csv(panel_path)
    evaluations = evaluate_models(panel, settings)
    monthly = build_monthly_returns(evaluations)

    tables = ROOT / "outputs" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    ledger_path = tables / "trade_ledger.csv"
    monthly_path = tables / "monthly_returns.csv"
    evaluations.loc[evaluations["trade_side"] != 0].to_csv(ledger_path, index=False)
    monthly.to_csv(monthly_path, index=False)
    logger.info(
        "Wrote %s (%d trades) and %s (%d model-months)",
        ledger_path,
        int((evaluations["trade_side"] != 0).sum()),
        monthly_path,
        len(monthly),
    )
    return ledger_path, monthly_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
