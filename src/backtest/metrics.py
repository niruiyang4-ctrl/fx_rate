"""Performance metrics (stage 2+)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sharpe_monthly(monthly_returns: pd.Series) -> float:
    r = monthly_returns.dropna()
    if len(r) < 2 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(12))


def max_drawdown(equity: pd.Series, initial_equity: float = 100.0) -> float:
    peak = pd.Series(
        np.maximum.accumulate(np.r_[initial_equity, equity.to_numpy(dtype=float)])[1:],
        index=equity.index,
    )
    dd = equity / peak - 1.0
    return float(dd.min())


def sortino_monthly(monthly_returns: pd.Series) -> float:
    r = monthly_returns.dropna()
    downside = r[r < 0]
    if len(r) < 2 or len(downside) < 2 or downside.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / downside.std(ddof=1) * np.sqrt(12))


def performance_row(
    monthly: pd.DataFrame,
    trades: pd.DataFrame,
    model: str,
    horizon: int,
    sample: str = "full",
) -> dict:
    m = monthly.sort_values("date").copy()
    r = m["net_return"].dropna()
    n_months = len(r)
    years = n_months / 12.0
    equity = 100.0 * (1.0 + r).cumprod()
    total_return = float(equity.iloc[-1] / 100.0 - 1.0) if len(equity) else np.nan
    cagr = (
        float((equity.iloc[-1] / 100.0) ** (1.0 / years) - 1.0)
        if len(equity) and years > 0 and equity.iloc[-1] > 0
        else np.nan
    )
    mdd = max_drawdown(equity) if len(equity) else np.nan
    active_months = int((m["trade_count"] > 0).sum()) if "trade_count" in m else 0

    t = trades.copy()
    pnl = t["net_pnl"].dropna() if "net_pnl" in t else pd.Series(dtype=float)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    profit_factor = (
        float(wins.sum() / abs(losses.sum()))
        if len(losses) and losses.sum() != 0
        else np.nan
    )
    return {
        "sample": sample,
        "model": model,
        "horizon": int(horizon),
        "start_date": m["date"].min() if len(m) else None,
        "end_date": m["date"].max() if len(m) else None,
        "months": n_months,
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe_monthly(r),
        "sortino": sortino_monthly(r),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if pd.notna(cagr) and pd.notna(mdd) and mdd < 0 else np.nan,
        "win_rate": float((pnl > 0).mean()) if len(pnl) else np.nan,
        "profit_factor": profit_factor,
        "average_trade": float(pnl.mean()) if len(pnl) else np.nan,
        "median_trade": float(pnl.median()) if len(pnl) else np.nan,
        "number_of_trades": int(len(pnl)),
        "average_exposure": (
            float(m["average_abs_exposure"].mean())
            if "average_abs_exposure" in m and len(m)
            else np.nan
        ),
        "annualized_turnover": 2.0 * active_months / years if years > 0 else np.nan,
    }


def performance_table(
    monthly_returns: pd.DataFrame,
    trade_ledger: pd.DataFrame,
    sample: str = "full",
) -> pd.DataFrame:
    rows: list[dict] = []
    for (model, horizon), monthly in monthly_returns.groupby(["model", "horizon"]):
        trades = trade_ledger[
            (trade_ledger["model"] == model) & (trade_ledger["horizon"] == horizon)
        ]
        rows.append(performance_row(monthly, trades, model, int(horizon), sample=sample))
    return pd.DataFrame(rows)
