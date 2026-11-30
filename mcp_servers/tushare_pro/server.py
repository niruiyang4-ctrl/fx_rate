"""Tushare Pro MCP server (stdio).

Exposes curated Tushare Pro endpoints as MCP tools for Cursor and other hosts.
Token: set TUSHARE_TOKEN in env or project .env — never hardcode.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

# Cursor MCP often launches without project cwd; ensure package imports work.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mcp.server import MCPServer

from mcp_servers.tushare_pro.client import call_api, df_to_payload, get_token

# stdio MCP: all logs must go to stderr
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("tushare_mcp")

mcp = MCPServer(
    "tushare-pro",
    instructions=(
        "Tushare Pro market-data tools. Prefer narrow filters (ts_code + date range). "
        "Results are truncated by default (max_rows). FX tools use FXCM codes like EURUSD.FXCM. "
        "Some endpoints are rate-limited by Tushare membership tier."
    ),
)


def _err(exc: BaseException) -> str:
    import json

    return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


@mcp.tool()
def tushare_ping() -> str:
    """Verify TUSHARE_TOKEN is configured and the Pro API client initializes."""
    try:
        token = get_token()
        # Touch client without a billed heavy call when possible.
        from mcp_servers.tushare_pro.client import get_pro

        get_pro()
        masked = f"{token[:4]}...{token[-4:]}" if len(token) > 10 else "(set)"
        return (
            '{"ok": true, "message": "Tushare Pro client ready", '
            f'"token_preview": "{masked}"}}'
        )
    except Exception as exc:  # noqa: BLE001 — surface to MCP host
        return _err(exc)


@mcp.tool()
def fx_obasic(
    exchange: str = "FXCM",
    classify: str = "FX",
    max_rows: int = 500,
) -> str:
    """List FX basic info / universe (Tushare fx_obasic). Default exchange=FXCM, classify=FX."""
    try:
        df = call_api("fx_obasic", exchange=exchange, classify=classify)
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def fx_daily(
    ts_code: str,
    start_date: str = "",
    end_date: str = "",
    exchange: str = "",
    max_rows: int = 200,
) -> str:
    """FX daily bid/ask OHLC (Tushare fx_daily). ts_code e.g. EURUSD.FXCM. Dates YYYYMMDD."""
    try:
        df = call_api(
            "fx_daily",
            ts_code=ts_code,
            start_date=start_date or None,
            end_date=end_date or None,
            exchange=exchange or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def trade_cal(
    exchange: str = "SSE",
    start_date: str = "",
    end_date: str = "",
    is_open: str = "",
    max_rows: int = 400,
) -> str:
    """Exchange trade calendar (Tushare trade_cal). exchange: SSE/SZSE/CFFEX/... Dates YYYYMMDD."""
    try:
        df = call_api(
            "trade_cal",
            exchange=exchange,
            start_date=start_date or None,
            end_date=end_date or None,
            is_open=is_open or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def stock_basic(
    exchange: str = "",
    list_status: str = "L",
    market: str = "",
    max_rows: int = 200,
) -> str:
    """A-share basic list (Tushare stock_basic). list_status L=listed, D=delisted, P=paused."""
    try:
        df = call_api(
            "stock_basic",
            exchange=exchange or None,
            list_status=list_status or None,
            market=market or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def daily(
    ts_code: str = "",
    trade_date: str = "",
    start_date: str = "",
    end_date: str = "",
    max_rows: int = 200,
) -> str:
    """A-share daily OHLCV (Tushare daily). Prefer ts_code + date range, or a single trade_date."""
    try:
        df = call_api(
            "daily",
            ts_code=ts_code or None,
            trade_date=trade_date or None,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def daily_basic(
    ts_code: str = "",
    trade_date: str = "",
    start_date: str = "",
    end_date: str = "",
    max_rows: int = 200,
) -> str:
    """Daily valuation metrics PE/PB/turnover (Tushare daily_basic)."""
    try:
        df = call_api(
            "daily_basic",
            ts_code=ts_code or None,
            trade_date=trade_date or None,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def index_daily(
    ts_code: str,
    start_date: str = "",
    end_date: str = "",
    max_rows: int = 200,
) -> str:
    """Index daily bars (Tushare index_daily). e.g. 000300.SH, 399006.SZ."""
    try:
        df = call_api(
            "index_daily",
            ts_code=ts_code,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def fund_basic(
    market: str = "E",
    status: str = "L",
    max_rows: int = 200,
) -> str:
    """Fund / ETF list (Tushare fund_basic). market E=CN, O=overseas; status L=listed."""
    try:
        df = call_api("fund_basic", market=market or None, status=status or None)
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def fund_daily(
    ts_code: str = "",
    trade_date: str = "",
    start_date: str = "",
    end_date: str = "",
    max_rows: int = 200,
) -> str:
    """Fund / ETF daily bars (Tushare fund_daily)."""
    try:
        df = call_api(
            "fund_daily",
            ts_code=ts_code or None,
            trade_date=trade_date or None,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def fut_basic(
    exchange: str = "",
    fut_type: str = "",
    max_rows: int = 200,
) -> str:
    """Futures contract basic info (Tushare fut_basic). exchange e.g. CFFEX/DCE/CZCE/SHFE/INE."""
    try:
        df = call_api(
            "fut_basic",
            exchange=exchange or None,
            fut_type=fut_type or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def fut_daily(
    ts_code: str = "",
    trade_date: str = "",
    start_date: str = "",
    end_date: str = "",
    exchange: str = "",
    max_rows: int = 200,
) -> str:
    """Futures daily bars (Tushare fut_daily)."""
    try:
        df = call_api(
            "fut_daily",
            ts_code=ts_code or None,
            trade_date=trade_date or None,
            start_date=start_date or None,
            end_date=end_date or None,
            exchange=exchange or None,
        )
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def us_daily(
    ts_code: str = "",
    trade_date: str = "",
    start_date: str = "",
    end_date: str = "",
    max_rows: int = 100,
) -> str:
    """US equity daily (Tushare us_daily). Often rate-limited / empty depending on tier."""
    try:
        df = call_api(
            "us_daily",
            ts_code=ts_code or None,
            trade_date=trade_date or None,
            start_date=start_date or None,
            end_date=end_date or None,
        )
        return df_to_payload(
            df,
            max_rows=max_rows,
            note="us_daily may be empty or heavily rate-limited on some accounts",
        )
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


@mcp.tool()
def tushare_query(
    api_name: str,
    params_json: str = "{}",
    max_rows: int = 100,
) -> str:
    """Call any Tushare Pro method by name. params_json is a JSON object of kwargs.

    Example: api_name=fx_daily, params_json={"ts_code":"EURUSD.FXCM","start_date":"20240101","end_date":"20240131"}
    Prefer dedicated tools when available. Respect your account rate limits.
    """
    import json

    try:
        params: dict[str, Any] = json.loads(params_json) if params_json else {}
        if not isinstance(params, dict):
            raise TypeError("params_json must be a JSON object")
        # Safety: block obviously dangerous names if any ever appear
        blocked = {"__class__", "eval", "exec"}
        if api_name in blocked or not api_name.replace("_", "").isalnum():
            raise ValueError(f"Invalid api_name: {api_name!r}")
        df = call_api(api_name, **params)
        return df_to_payload(df, max_rows=max_rows)
    except Exception as exc:  # noqa: BLE001
        return _err(exc)


def main() -> None:
    logger.info("Starting Tushare Pro MCP server (stdio)")
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
