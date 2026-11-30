# FX Quant Research

Reproducible G10 FX research pipeline: **speculative positioning × month-end flows**.

Full research protocol: [`FX_Quant_Research_Reproducibility_Spec.md`](FX_Quant_Research_Reproducibility_Spec.md).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env and set TUSHARE_TOKEN
```

Never commit `.env`. The token stays local.

## Stage 1 — Tushare FX spot

```powershell
# Incremental by default; use --replace only for an intentional clean rebuild.
python -m src.data.fetch_tushare_fx
python -m src.features.fx_returns
python -m src.data.validate_data
pytest -q
```

## Stage 2 — CFTC positioning + Flow Proxy

Designed to avoid common pitfalls:

- Contract map verified against CME sizes; **no SEK/NOK fabrication**
- **Combined** (`yw9f-hn96`) and **FutOnly** (`gpe5-46if`) are separate downloads
- Publication lag: assumed Friday release, usable on the **next US business day**
- Cross-asset via **Eastmoney** (Yahoo blocked in CN; Tushare `us_daily` empty / rate-limited); documented in `data/raw/cross_asset/SOURCE.md`
- Failed cross-asset refreshes use verified cache and never overwrite combined data with an empty file
- Missing ETF days stay **NA** (never filled with 0)
- MTD returns use the prior month-end close and T-5 uses the FX × ETF common calendar
- Weekend-labelled and invalid Bid/Ask/OHLC FX bars are excluded from derived features

```powershell
# CFTC TFF for mapped FX majors
python -m src.data.fetch_cftc

# ETF proxies for Flow Proxy (SPY / ACWX / AGG / BNDX via Eastmoney)
python -m src.data.fetch_cross_asset

# USD positioning basket + rolling Z (needs FX features for notional)
python -m src.features.positioning --universe combined
python -m src.features.positioning --universe futures_only

# Month-end Flow Proxy at T-5
python -m src.features.month_end_flow
```

Outputs:

- `config/cftc_contract_map.csv` — verified CME FX majors only
- `data/raw/cftc/cftc_tff_combined_raw.csv`
- `data/raw/cftc/cftc_tff_futures_only_raw.csv`
- `data/processed/cftc_positioning_weekly.csv`
- `data/raw/cross_asset/cross_asset_daily.csv`
- `data/processed/month_end_flow.csv`

## Sign convention

**Positive return / positive `usd_position_z` / positive flow ⇒ USD long / USD buying pressure.**

Long foreign-currency futures ⇒ **short USD** before basket aggregation.

## Stage 3 — event panel, backtest, OOS, dashboard

```powershell
# Runs event panel → four models → OOS/walk-forward → statistics → HTML,
# then reconciles every required output and writes SHA-256 hashes.
python -m src.reports.export_results
```

Implemented:

- One point-in-time pair × month event panel on the shared eligible sample
- Positioning Only, Flow Only, Combined, and Divergence models
- 1/3/5-day next-open-to-future-close execution
- Quoted-spread + slippage costs, plus 1/2/5/10 bps robustness
- Chronological development / validation / final holdout and expanding walk-forward
- Threshold sensitivity, Newey–West regressions, and divergence event study
- Reconciled CSV outputs and standalone dashboard:
  [`outputs/fx_quant_backtesting_terminal.html`](outputs/fx_quant_backtesting_terminal.html)

The dashboard reports results as research evidence, including null/negative
outcomes; it does not select a winning model from the final holdout.

## Exploratory signal enhancements

The export also evaluates five mechanically specified candidates without
changing the four pre-registered benchmarks:

- crowded positioning with a confirming four-week position change
- rolling 10/90 positioning-percentile tails
- capped continuous positioning exposure
- continuous positioning/flow divergence
- quarter-end-only combined signals

Results are written to
`outputs/tables/signal_enhancement_candidates.csv` and displayed separately in
the dashboard. They are labelled exploratory; the legacy holdout has already
been observed and is not treated as fresh confirmation data.

A second exploratory study (`src/backtest/signal_research.py`) tests:

- currency-level CFTC positioning (each pair uses its own currency's
  leveraged-fund Z-score instead of the shared USD basket), from 2013
- the same rules on every weekly CFTC release, not only month-end
- cross-sectional ranking and leveraged-fund vs asset-manager divergence
- the unchanged USD-basket rule on the longer sample that does not need flow
- signal-day sensitivity of the four benchmarks (T-3 to T-8)

Every candidate's p-value is Holm-adjusted for the number of variants tried.

## Research 1 — Positioning Signal Enhancement

Focused study of CFTC positioning structure itself
(`src/features/positioning_structure.py`, `src/backtest/positioning_research.py`):

- Net / gross long / gross short USD notionals and OI normalization
- Rolling percentiles and Z-scores
- Weekly change and change acceleration
- Extreme vs ordinary crowding event study (`|z|<1`, `1–1.5`, `≥1.5`)

Core result on the longer positioning-only sample (~130 month-ends):
extreme crowding fade returns are significantly higher than ordinary
(`extreme_minus_ordinary` 5-day p≈0.0045). No alternative trading rule beat the
pre-registered `|z|≥1.5` baseline after Holm adjustment.

Outputs: `positioning_research_event_study.csv`,
`positioning_research_summary.csv`, `positioning_research_verdict.json`.

## Interactive parameter lab

The dashboard embeds the eligible event panels for signal days T-3 to T-8 and
recomputes the four benchmark models in the browser
(`src/reports/terminal_engine.js`). Adjustable: signal day, holding period,
positioning / flow / combined thresholds, combined weights, slippage, and the
pair set. Each run shows full-sample metrics plus development / validation /
holdout Sharpe. Changing any parameter turns on an in-sample warning and a
count of combinations tried in the session.

`tests/test_terminal_engine.py` runs the JavaScript engine under Node and
requires it to match the Python pipeline exactly (skipped if `node` is absent).
Outputs: `signal_research_summary.csv`, `signal_research_ledger.csv`,
`signal_offset_sensitivity.csv`.

## Tushare Pro MCP

Local stdio MCP server under `mcp_servers/tushare_pro` for Cursor.

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# TUSHARE_TOKEN already in .env
python -m mcp_servers.tushare_pro   # stdio; normally launched by Cursor
```

Cursor config (`%USERPROFILE%\.cursor\mcp.json`) entry `tushare-pro` points at this venv.
Reload MCP / restart Cursor after install. Details: [`mcp_servers/tushare_pro/README.md`](mcp_servers/tushare_pro/README.md).

## GitHub

https://github.com/niruiyang4-ctrl/fx_rate (private)
