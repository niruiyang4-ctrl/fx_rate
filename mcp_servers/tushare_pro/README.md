# Tushare Pro MCP Server

stdio MCP server wrapping curated [Tushare Pro](https://tushare.pro) APIs for Cursor.

## Tools

| Tool | API |
|------|-----|
| `tushare_ping` | token / client check |
| `fx_obasic` | FX universe |
| `fx_daily` | FX daily bid/ask |
| `trade_cal` | trade calendar |
| `stock_basic` / `daily` / `daily_basic` | A-share |
| `index_daily` | index bars |
| `fund_basic` / `fund_daily` | funds / ETF |
| `fut_basic` / `fut_daily` | futures |
| `us_daily` | US equities (often limited) |
| `tushare_query` | escape hatch for any Pro method |

Results are JSON and **truncated** by `max_rows` (default 200).

## Token

Set `TUSHARE_TOKEN` in project `.env` or in the MCP `env` block. Never commit the token.

## Run locally

```powershell
.\.venv\Scripts\Activate.ps1
python -m mcp_servers.tushare_pro
```

(stdio — waits for an MCP host; use Cursor or `mcp dev`.)

## Cursor config

Already wired in `%USERPROFILE%\.cursor\mcp.json` as `tushare-pro`. Restart Cursor MCP or reload window after changing config.
