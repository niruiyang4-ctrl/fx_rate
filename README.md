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
# Discover FXCM pairs + download G10 daily bid/ask
python -m src.data.fetch_tushare_fx

# Optional date / pair filters
python -m src.data.fetch_tushare_fx --start 20240101 --end 20241130 --pairs EURUSD USDJPY

# Build USD-signed returns + forward returns
python -m src.features.fx_returns

# Data quality report
python -m src.data.validate_data

# Unit tests
pytest -q
```

Outputs:

- `data/raw/fx/fx_obasic_fxcm.csv` — universe discovery
- `data/raw/fx/fx_daily_g10_raw.csv` — raw bid/ask OHLC
- `data/raw/fx/fx_coverage_report.csv` — per-pair coverage
- `data/processed/fx_daily_g10_features.csv` — mid prices + USD returns

## Sign convention

**Positive return always means USD appreciation.**

| Pair   | USD role | Rising pair → |
|--------|----------|---------------|
| USDJPY | base     | USD up (+)    |
| EURUSD | quote    | USD down (−)  |

## Stage 2+ (stubs)

- CFTC TFF positioning — `src/data/fetch_cftc.py`
- Cross-asset Flow Proxy inputs — `src/data/fetch_cross_asset.py`
- Four benchmark strategies, OOS, dashboard — see the Spec

## GitHub

Repo target: [niruiyang4-ctrl](https://github.com/niruiyang4-ctrl)
