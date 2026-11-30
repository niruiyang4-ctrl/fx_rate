"""Shared Tushare Pro client helpers for the MCP server."""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import tushare as ts
from dotenv import load_dotenv

logger = logging.getLogger("tushare_mcp")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAX_ROWS = 200
_MIN_INTERVAL_S = 0.35
_last_call_ts = 0.0
_pro: Any | None = None


def _project_dotenv() -> Path:
    return ROOT / ".env"


def get_token() -> str:
    load_dotenv(_project_dotenv())
    token = os.getenv("TUSHARE_TOKEN", "").strip()
    if not token or token == "your_tushare_pro_token_here":
        raise RuntimeError(
            "TUSHARE_TOKEN missing. Set it in the project .env or MCP server env."
        )
    return token


def get_pro() -> Any:
    global _pro
    if _pro is None:
        _pro = ts.pro_api(get_token())
    return _pro


def throttle() -> None:
    """Simple client-side spacing between Tushare calls."""
    global _last_call_ts
    now = time.monotonic()
    wait = _MIN_INTERVAL_S - (now - _last_call_ts)
    if wait > 0:
        time.sleep(wait)
    _last_call_ts = time.monotonic()


def df_to_payload(
    df: pd.DataFrame | None,
    *,
    max_rows: int = DEFAULT_MAX_ROWS,
    note: str | None = None,
) -> str:
    """Serialize a DataFrame to a compact JSON string for MCP tool results."""
    if df is None:
        payload: dict[str, Any] = {
            "ok": True,
            "rows": 0,
            "columns": [],
            "data": [],
            "truncated": False,
            "note": note or "API returned None",
        }
        return json.dumps(payload, ensure_ascii=False, default=str)

    total = int(len(df))
    capped = max(1, int(max_rows))
    truncated = total > capped
    view = df.head(capped) if truncated else df
    # Prefer records JSON; replace NaN with None for valid JSON.
    records = json.loads(view.to_json(orient="records", date_format="iso", force_ascii=False))
    payload = {
        "ok": True,
        "rows": total,
        "returned": len(records),
        "truncated": truncated,
        "columns": list(df.columns.astype(str)),
        "data": records,
    }
    if note:
        payload["note"] = note
    if truncated:
        payload["hint"] = (
            f"Showing first {capped} of {total} rows. "
            "Narrow date/code filters or raise max_rows."
        )
    return json.dumps(payload, ensure_ascii=False, default=str)


def call_api(method: str, **kwargs: Any) -> pd.DataFrame:
    """Call a Tushare Pro method with throttling and empty-frame normalization."""
    pro = get_pro()
    if not hasattr(pro, method):
        raise AttributeError(f"Tushare Pro has no method '{method}'")

    # Drop empty optional kwargs so Tushare defaults apply.
    clean = {k: v for k, v in kwargs.items() if v is not None and v != ""}
    throttle()
    logger.info("tushare.%s(%s)", method, {k: clean[k] for k in list(clean)[:8]})
    df = getattr(pro, method)(**clean)
    if df is None:
        return pd.DataFrame()
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected DataFrame from {method}, got {type(df)}")
    return df
