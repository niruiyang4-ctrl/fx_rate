# FX Quant Research & Backtesting Platform

## Reproducible Research Specification --- Speculative Positioning × Month-end Flows

**Version:** 1.0\
**As-of date:** 2026-11-30\
**Objective:** Build a reproducible G10 FX research pipeline with
auditable data, point-in-time signals, transaction-cost-aware backtests,
out-of-sample validation, and an HTML results dashboard.

------------------------------------------------------------------------

## 0. Research questions

The project tests four hypotheses:

1.  **Flow predictability:** Does month-end rebalancing pressure predict
    short-horizon USD FX returns?
2.  **Positioning amplification:** Does crowded speculative positioning
    change the price impact of month-end flows?
3.  **Divergence / unwind:** When positioning is crowded but marginal
    flow points the other way, does the crowded position unwind?
4.  **Tradability:** Do these effects survive realistic costs and
    chronological out-of-sample tests?

The objective is not to prove Model 4 works. A null or negative result
is a valid research outcome.

## 1. Universe and sign conventions

### 1.1 Target G10 universe

  Currency   FX pair   USD position
  ---------- --------- --------------
  EUR        EURUSD    USD is quote
  JPY        USDJPY    USD is base
  GBP        GBPUSD    USD is quote
  CHF        USDCHF    USD is base
  CAD        USDCAD    USD is base
  AUD        AUDUSD    USD is quote
  NZD        NZDUSD    USD is quote
  SEK        USDSEK    USD is base
  NOK        USDNOK    USD is base

The actual universe is the intersection of pairs returned by Tushare
`fx_obasic`, pairs with adequate daily history, and pairs with valid
return calculations. CFTC positioning coverage is a separate universe.
Do not fabricate missing SEK/NOK positioning.

### 1.2 Universal USD return convention

**Positive return always means USD appreciation.**

Let:

\[ Mid_t=(BidClose_t+AskClose_t)/2 \]

\[ s\_{USD}=
```{=tex}
\begin{cases}
+1,& USD\text{ is the pair's base currency}\\
-1,& USD\text{ is the pair's quote currency}
\end{cases}
```
\]

\[ r\^{USD}*t=s*{USD}`\log`{=tex}(Mid_t/Mid\_{t-1}) \]

Examples: USDJPY rising is positive USD return; EURUSD falling is
positive USD return. Never mix raw pair returns without this sign
conversion.

------------------------------------------------------------------------

## 2. Data sources and separation of responsibilities

  -----------------------------------------------------------------------
  Layer             Data              Primary source    Use
  ----------------- ----------------- ----------------- -----------------
  FX spot           Bid/Ask OHLC      Tushare Pro       FX returns,
                                      `fx_obasic`,      forward returns,
                                      `fx_daily`        spread

  Positioning       TFF Combined:     Official CFTC TFF Crowding and
                    Leveraged Money,                    positioning
                    Asset Manager                       

  Robustness        TFF Futures Only  Official CFTC TFF Compare reporting
  positioning                                           universes

  Cross-asset       US / ex-US        Tushare if        Flow Proxy
  returns           equities and      available;        
                    bonds             otherwise         
                                      documented        
                                      external source   

  Event calendar    CPI, FOMC, NFP,   Official          Exclusions and
                    quarter-end       calendars /       event analysis
                                      verified calendar 
                                      file              

  Optional          Bank / BNY        Licensed research Validate
  benchmark         month-end flow    if available      self-built proxy
                    estimates                           
  -----------------------------------------------------------------------

**Important distinctions**

-   Tushare FXCM `tick_qty` is a quote/tick count, not reliable traded
    volume or institutional order flow.
-   Tushare domestic futures `fut_holding` is not CFTC Leveraged Money
    positioning.
-   FXCM daily bars are not intraday WMR fixing prices.
-   A self-built Flow Proxy is estimated rebalancing pressure, not
    observed institutional orders.

### 2.1 Tushare FX data

Use:

-   `fx_obasic`: discover available FX pairs.
-   `fx_daily`: daily bid/ask OHLC and tick quantity.

Expected fields (verify against the live API schema):

``` text
ts_code, trade_date,
bid_open, bid_close, bid_high, bid_low,
ask_open, ask_close, ask_high, ask_low,
tick_qty, exchange
```

Initial query intent:

``` text
exchange = FXCM
classify = FX
start_date = 20100101
end_date = 20261130
```

Do not hard-code a pair before confirming it is returned by `fx_obasic`.
Download by pair × calendar year to respect per-request row limits.
Record the actual first date, last date and row count for every pair.

The existing companion script `tushare_g10_fx_download.py` downloads FX
spot only. It does not download CFTC positioning or cross-asset data.

### 2.2 CFTC TFF positioning

Primary series:

-   Futures-and-Options Combined = primary.
-   Futures Only = robustness check.
-   Leveraged Money = core speculative cohort.
-   Asset Manager = auxiliary institutional cohort.

Official Socrata endpoint:

``` text
https://publicreporting.cftc.gov/resource/yw9f-hn96.json
```

First inspect the dataset metadata and a sample row. Confirm exact field
names, contract names, codes, units and historical coverage before bulk
download. Candidate fields include:

``` text
report_date_as_yyyy_mm_dd
contract_market_name
cftc_contract_market_code
open_interest_all
lev_money_positions_long
lev_money_positions_short
asset_mgr_positions_long
asset_mgr_positions_short
futonly_or_combined
commodity_name
commodity_subgroup_name
```

Create `config/cftc_contract_map.csv` with:

``` text
cftc_contract_market_code,contract_market_name,currency,
contract_size,contract_size_currency,usd_conversion_pair,
usd_conversion_direction,verified_source,verified_date
```

Verify contract sizes from exchange specifications. Never add raw
contract counts across currencies.

### 2.3 Cross-asset inputs

Create monthly-to-date inputs known as of each signal date:

``` text
us_equity_mtd_return
exus_equity_mtd_return
us_bond_mtd_return
exus_bond_mtd_return
usd_mtd_return
```

Possible ETF proxies, subject to actual data-source coverage:

  Exposure       Example
  -------------- ------------
  US Equity      SPY
  ex-US Equity   ACWX / VEU
  US Bonds       AGG
  ex-US Bonds    BNDX

Use adjusted prices or total-return indices where possible. If Tushare
does not support a proxy, use a documented alternative provider and
record source, ticker, currency and adjustment methodology. Never
silently replace missing data with zero.

Keep USD MTD return as a separate predictor / control in the first
version. Do not automatically include it in the Flow Proxy, which could
double-count price information.

------------------------------------------------------------------------

## 3. Positioning construction

### 3.1 Currency-level net positions

\[ NetLM\_{c,t}=LMLong\_{c,t}-LMShort\_{c,t} \]

\[ NetAM\_{c,t}=AMLong\_{c,t}-AMShort\_{c,t} \]

\[ NetPctOI\_{c,t}=NetLM\_{c,t}/OI\_{c,t} \]

Asset Manager is calculated separately.

### 3.2 Convert foreign-currency futures into USD direction

A long foreign-currency futures position generally represents long
foreign currency / short USD. Therefore:

\[ USDNetContracts\_{c,t}=-(LMLong\_{c,t}-LMShort\_{c,t}) \]

For a notional basket:

\[ USDNetNotional\_{c,t}
=USDNetContracts\_{c,t}`\times `{=tex}ContractSize_c
`\times `{=tex}USDPerForeignCurrency\_{c,t} \]

For EUR/GBP/AUD/NZD, USD per foreign currency is generally obtained from
EURUSD/GBPUSD/AUDUSD/NZDUSD. For JPY/CHF/CAD, invert
USDJPY/USDCHF/USDCAD. Validate each contract's quote convention.

Do not sum raw contract counts.

### 3.3 USD positioning basket

Primary notional-weighted version:

\[ USDPosRatio_t= `\frac{\sum_c USDNetNotional_{c,t}}`{=tex}
{`\sum`{=tex}*c
OI*{c,t}`\times `{=tex}ContractSize_c`\times `{=tex}USDPerForeignCurrency\_{c,t}}
\]

Keep a second standardized basket as robustness: standardize each
currency's `NetPctOI` first, then aggregate using pre-declared equal,
inverse-volatility or notional weights.

### 3.4 Rolling standardization

\[ Z\^{156}*t=(X_t-`\mu`{=tex}*{156,t})/`\sigma`{=tex}\_{156,t} \]

Also calculate rolling percentile, 1-week change and 4-week change. Use
only observations available by time t. Require a full 156-week history
for the primary series; use 104/208 weeks only as robustness checks. Do
not use full-sample means or standard deviations.

### 3.5 CFTC publication lag

CFTC report date is not the same as publication date. Store:

``` text
report_date
publication_date
available_timestamp
```

At signal time, use only the latest report already published. If
historical publication timestamps cannot be established, conservatively
make a report usable only on the next trading day after its publication
date. Never treat Tuesday's reported position as known on Tuesday.

------------------------------------------------------------------------

## 4. Month-end Flow Proxy

### 4.1 Economic intuition

A global portfolio with target weights may rebalance after relative
asset performance changes its weights. If US assets outperform ex-US
assets, the portfolio may sell some US assets and buy overseas assets;
this can imply USD selling. The reverse may imply USD buying.

This is a hypothesis, not a universal accounting identity. Investor
domicile, hedge ratios, liability currency and target weights matter.
Validate the sign against external flow estimates if available.

### 4.2 Relative MTD returns

At signal date t:

\[ RelEq_t=R\^{MTD}*{US,Equity,t}-R\^{MTD}*{exUS,Equity,t} \]

\[ RelBond_t=R\^{MTD}*{US,Bond,t}-R\^{MTD}*{exUS,Bond,t} \]

Standardize each component using only prior history:

\[ ZEq_t=ZScore(RelEq_t),`\quad `{=tex}ZBond_t=ZScore(RelBond_t) \]

### 4.3 Primary proxy

Pre-register the initial weights:

\[ FlowProxy_t=-0.5ZEq_t-0.5ZBond_t \]

Under this convention:

-   Positive Flow Proxy = expected USD buying pressure.
-   Negative Flow Proxy = expected USD selling pressure.

This sign is a testable assumption. Robustness must include the opposite
sign, alternative asset proxies and different weights. Do not select the
sign using the final holdout.

Calculate:

``` text
flow_proxy_raw
flow_proxy_z
flow_proxy_percentile
relative_equity_mtd
relative_bond_mtd
usd_mtd_return
```

`usd_mtd_return` remains a separate predictor / control in v1.

------------------------------------------------------------------------

## 5. Event date and signal timing

### 5.1 Primary signal date

Use the **5th-last common trading day of each month** as the primary
signal date.

For each month:

1.  Identify dates with valid FX and cross-asset observations.
2.  Select the 5th-last common trading day.
3.  Calculate MTD returns only through that date.
4.  Join the latest CFTC report already public at that time.
5.  Calculate positioning and flow Z-scores.
6.  Generate one signal per pair per month.

Robustness dates: T-3, T-2 and last trading day. Never use the final
full-month return to form a pre-month-end signal.

### 5.2 Event phases

For daily analysis use:

``` text
pre_month_end
month_end
post_month_end
```

Daily FXCM data cannot identify exact WMR fixing-window price impact.
Exact Fix analysis requires timestamped intraday data, timezone /
daylight-saving handling and a defined pre-Fix / Fix / post-Fix window.

------------------------------------------------------------------------

## 6. Four benchmark strategies

Use these conventions:

``` text
position_z > 0  = crowded USD long
position_z < 0  = crowded USD short
flow_z > 0      = expected USD buying pressure
flow_z < 0      = expected USD selling pressure
trade_side = +1 = long USD
trade_side = -1 = short USD
```

### Model 1 --- Positioning Only

Contrarian to crowded positioning:

\[ Signal\^{Pos}\_t=
```{=tex}
\begin{cases}
-1,&PositionZ_t\geq\theta_p\\
+1,&PositionZ_t\leq-\theta_p\\
0,&otherwise
\end{cases}
```
\]

### Model 2 --- Flow Only

Follow expected rebalancing pressure:

\[ Signal\^{Flow}\_t=
```{=tex}
\begin{cases}
+1,&FlowZ_t\geq\theta_f\\
-1,&FlowZ_t\leq-\theta_f\\
0,&otherwise
\end{cases}
```
\]

### Model 3 --- Combined Score

\[ Score_t=-w_pPositionZ_t+w_fFlowZ_t \]

\[ Signal\^{Combined}\_t=sign(Score_t)
`\quad`{=tex}`\text{if }`{=tex}\|Score_t\|`\geq`{=tex}`\theta`{=tex}\_c
\]

Initial weights: `w_p = 0.5`, `w_f = 0.5`. Both inputs must be
standardized first.

### Model 4 --- Positioning × Flow Divergence

Trade only when positioning is crowded and Flow points in the opposite
USD direction:

\[ Signal\^{Div}\_t=
```{=tex}
\begin{cases}
+1,&PositionZ_t\leq-\theta_p,\ FlowZ_t\geq\theta_f\\
-1,&PositionZ_t\geq\theta_p,\ FlowZ_t\leq-\theta_f\\
0,&otherwise
\end{cases}
```
\]

  Positioning         Flow          Trade
  ------------------- ------------- ---------------------
  Crowded USD Long    USD Selling   Short USD
  Crowded USD Short   USD Buying    Long USD
  Crowded USD Long    USD Buying    No divergence trade
  Crowded USD Short   USD Selling   No divergence trade

Model 4 is the main hypothesis, not a presumed winner.

------------------------------------------------------------------------

## 7. Forward returns, execution and portfolio

### 7.1 Execution convention

-   Signal: after close on date t.
-   Entry: next valid trading day's open.
-   Exit: close of the h-th future trading day.
-   Horizons: 1, 3 and 5 trading days.

\[ USDForwardRet\_{t,h} =s\_{USD}`\log`{=tex}`\left`{=tex}(
`\frac{MidClose_{t+h}}{MidOpen_{t+1}}`{=tex} `\right`{=tex}) \]

Here h counts future valid trading observations, not calendar days.

### 7.2 Net P&L

\[ GrossPnL=Signal`\times `{=tex}USDForwardRet \]

For mid-price execution, approximate round-trip spread cost:

\[ CostBps`\approx`{=tex}
(SpreadBps\_{entry}+SpreadBps\_{exit})/2+SlippageBps \]

\[ NetPnL=GrossPnL-Cost \]

`ask-bid` is the full quoted spread. Do not subtract the full spread at
both entry and exit when using mid-to-mid returns. For a more exact
version, simulate the relevant bid / ask execution prices directly.

### 7.3 Portfolio

V1: equal-weight valid G10 pairs per signal month, renormalizing weights
over available pairs. Do not fill missing pair returns with zero. Report
pair count and currency coverage each month.

Robustness: inverse-volatility weights, risk-parity weights,
leave-one-currency-out and a basket restricted to currencies with CFTC
coverage.

------------------------------------------------------------------------

## 8. Statistical tests

Run in this order.

### Test 1 --- Flow predictability

\[
R\^{USD}\_{t,t+h}=`\alpha`{=tex}+`\beta`{=tex}\_1FlowZ_t+`\epsilon`{=tex}\_t
\]

Report beta, Newey-West t-stat, p-value, R-squared, N and year-by-year
results.

### Test 2 --- Positioning amplification

\[ R\^{USD}\_{t,t+h}=`\alpha`{=tex}+`\beta`{=tex}\_1FlowZ_t+
`\beta`{=tex}\_2PositionZ_t+
`\beta`{=tex}\_3(FlowZ_t`\times `{=tex}PositionZ_t)+`\epsilon`{=tex}\_t
\]

Also test crowding magnitude:

\[ R\^{USD}\_{t,t+h}=`\alpha`{=tex}+`\beta`{=tex}\_1FlowZ_t+
`\beta`{=tex}\_2\|PositionZ_t\|+
`\beta`{=tex}\_3(FlowZ_t`\times`{=tex}\|PositionZ_t\|)+`\epsilon`{=tex}\_t
\]

Interpret coefficients using the stated sign conventions; do not infer
economics from coefficient sign alone.

### Test 3 --- Divergence event study

Compare:

-   crowded USD long + USD selling;
-   crowded USD short + USD buying;
-   aligned positioning / flow;
-   neutral / mixed.

Report mean, median, hit rate, confidence intervals, t-statistics and
observation counts for 1D / 3D / 5D returns.

### Test 4 --- Tradable backtest

Compare all four models using the same dates, horizon, costs and
portfolio construction.

------------------------------------------------------------------------

## 9. Metrics and validation

Required performance metrics:

-   Total Return and CAGR;
-   Annualized Sharpe (monthly mean / monthly standard deviation × √12);
-   Sortino;
-   Maximum Drawdown;
-   Calmar;
-   Win Rate;
-   Profit Factor;
-   Average / Median Trade;
-   Turnover and average exposure;
-   Number of trades.

Build equity from monthly net portfolio returns:

\[
Equity_t=Equity\_{t-1}(1+PortfolioReturn_t),`\quad `{=tex}Equity_0=100
\]

### OOS

Never random-shuffle time-series observations.

-   Development: earliest 60--70% of dates.
-   Validation: next 10--20%.
-   Final holdout: latest 20%.
-   Also run expanding-window walk-forward tests.

Thresholds, standardization, weights and any fitted model parameters
must be estimated using training data only.

### Parameter sensitivity

``` text
Position threshold: 1.0 / 1.5 / 2.0
Flow threshold:     0.5 / 1.0 / 1.5
Z-score window:     104 / 156 / 208 weeks
Horizon:            1 / 3 / 5 trading days
Signal date:        T-5 / T-3 / T-2
Transaction cost:   1 / 2 / 5 / 10 bps
```

Further robustness:

-   Combined vs Futures Only;
-   Leveraged Money vs Asset Manager;
-   alternative basket weights;
-   exclude NFP / CPI / FOMC;
-   quarter-end vs non-quarter-end;
-   alternative Flow Proxy sign;
-   alternative ETF proxies;
-   leave-one-currency-out;
-   multiple-testing adjustment such as FDR.

------------------------------------------------------------------------

## 10. Data quality and no-lookahead tests

### FX

-   No duplicate pair-date keys.
-   Bid ≤ Ask; prices positive.
-   Coverage and missing dates by pair.
-   Correct USD sign conversion.
-   Forward returns begin after signal time.
-   No invalid jumps or stale prices.
-   `tick_qty` is not treated as traded volume.

### CFTC

-   Combined and Futures Only remain separate.
-   Leveraged Money and Asset Manager remain separate.
-   Contract mapping and contract size verified.
-   Open interest positive.
-   Report date and publication date separate.
-   No use of unpublished positions.
-   Currency-to-USD conversion direction validated.

### Flow

-   MTD starts from the first valid trading day of the month.
-   Only data available by signal date is used.
-   Adjusted / total-return methodology is consistent.
-   Missing data is not silently set to zero.
-   Proxy is not labelled actual order flow.

### Backtest

-   Signal at t, entry no earlier than t+1.
-   Cost deducted once.
-   No full-sample normalization.
-   No random train/test split.
-   Same sample for model comparisons.
-   Excluded rows and reasons are logged.

------------------------------------------------------------------------

## 11. Final dataset schema

### Raw FX

`data/raw/fx_daily_g10_raw.csv`

``` text
ts_code,trade_date,bid_open,bid_close,bid_high,bid_low,
ask_open,ask_close,ask_high,ask_low,tick_qty,exchange
```

### FX features

`data/processed/fx_daily_g10_features.csv`

``` text
date,pair,base_currency,quote_currency,
mid_open,mid_close,spread_bps_open,spread_bps_close,
usd_logret_1d,usd_fwd_1d,usd_fwd_3d,usd_fwd_5d
```

### Positioning

`data/processed/cftc_positioning_weekly.csv`

``` text
report_date,publication_date,available_timestamp,currency,
contract_market_name,contract_market_code,open_interest,
lm_long,lm_short,am_long,am_short,net_lm,net_am,
net_lm_pct_oi,net_am_pct_oi,usd_net_notional,
usd_position_ratio,usd_position_z_156,usd_position_percentile_156
```

### Flow

`data/processed/month_end_flow.csv`

``` text
month,signal_date,us_equity_mtd_return,exus_equity_mtd_return,
us_bond_mtd_return,exus_bond_mtd_return,relative_equity_mtd,
relative_bond_mtd,usd_mtd_return,flow_proxy_raw,flow_proxy_z,
flow_proxy_percentile,flow_source
```

### Final event panel --- HTML input

`data/processed/fx_backtest_event_panel.csv`

``` text
date,pair,usd_position_z,usd_flow_z,
usd_fwd_1d,usd_fwd_3d,usd_fwd_5d,
phase,macro_event,quarter_end,asset_manager_z,
flow_estimate_usd_bn,source
```

One row = one pair × one monthly signal event. Keep these field names
compatible with the current HTML dashboard.

------------------------------------------------------------------------

## 12. Local project structure

``` text
fx_quant_research/
├── README.md
├── requirements.txt
├── .env
├── .gitignore
├── config/
│   ├── settings.yaml
│   ├── g10_universe.csv
│   └── cftc_contract_map.csv
├── data/
│   ├── raw/{fx,cftc,cross_asset,event_calendar}/
│   ├── interim/
│   └── processed/
├── src/
│   ├── data/{fetch_tushare_fx,fetch_cftc,fetch_cross_asset,validate_data}.py
│   ├── features/{fx_returns,positioning,month_end_flow,event_panel}.py
│   ├── backtest/{signals,execution,portfolio,metrics,event_study,walk_forward}.py
│   └── reports/{export_results,build_dashboard}.py
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_positioning.ipynb
│   ├── 03_flow_proxy.ipynb
│   └── 04_strategy_analysis.ipynb
├── outputs/{tables,figures,logs}/
└── tests/
    ├── test_fx_sign_convention.py
    ├── test_forward_returns.py
    ├── test_no_lookahead.py
    └── test_transaction_costs.py
```

### Environment

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

Install:

``` bash
pip install pandas numpy requests tushare scipy statsmodels \
            scikit-learn matplotlib pyarrow python-dotenv pyyaml pytest
```

Store credentials locally:

``` text
TUSHARE_TOKEN=your_token_here
```

Read the token from an environment variable or `.env`; never hard-code
it, print it, commit it to Git or embed it in HTML.

`.gitignore`:

``` text
.env
.venv/
__pycache__/
*.pyc
data/raw/
```

------------------------------------------------------------------------

## 13. Execution sequence

Do not skip the audit steps.

1.  **Universe discovery:** call `fx_obasic`, save returned FXCM symbols
    and verify pair conventions.
2.  **FX download:** call `fx_daily` by pair and calendar-year chunks;
    save raw bid / ask data and coverage.
3.  **CFTC download:** inspect metadata; download TFF Combined; map
    contracts; store publication dates. Download Futures Only
    separately.
4.  **Cross-asset download:** fetch US / ex-US equity and bond
    total-return proxies; validate coverage and adjustment methodology.
5.  **Feature engineering:** build USD-signed returns, positioning
    basket, rolling Z-scores, MTD Flow Proxy and event calendar.
6.  **Event panel:** one signal per pair per month at T-5; calculate 1D
    / 3D / 5D future returns.
7.  **Backtest:** run the four models under identical sample, cost and
    portfolio rules.
8.  **Validation:** run chronological holdout, walk-forward, parameter
    and cost sensitivity.
9.  **Export:** produce the event panel, trade ledger, monthly returns,
    metrics, robustness tables and data-quality report.
10. **Dashboard:** import the event panel into
    `fx_quant_backtesting_terminal.html`.

------------------------------------------------------------------------

## 14. Required deliverables and acceptance criteria

A run is not complete merely because the script exits without an error.

Required outputs:

``` text
outputs/tables/strategy_performance.csv
outputs/tables/monthly_returns.csv
outputs/tables/trade_ledger.csv
outputs/tables/drawdown_series.csv
outputs/tables/oos_performance.csv
outputs/tables/robustness_results.csv
outputs/tables/data_quality_report.csv
data/processed/fx_backtest_event_panel.csv
outputs/fx_quant_backtesting_terminal.html
```

Before marking a run as a formal backtest, verify:

-   [ ] Tushare token read locally, never embedded in source.
-   [ ] Actual FX pairs and coverage saved.
-   [ ] Bid / Ask / Mid calculations tested.
-   [ ] EURUSD and USDJPY sign examples pass unit tests.
-   [ ] CFTC Combined / Futures Only are separate.
-   [ ] CFTC publication lag is handled.
-   [ ] Contract sizes and USD conversion are verified.
-   [ ] Position and Flow Z-scores are point-in-time.
-   [ ] MTD inputs do not include future dates.
-   [ ] Forward returns start after signal time.
-   [ ] Transaction costs are deducted once.
-   [ ] All four strategies use the same sample.
-   [ ] OOS period was not used for parameter selection.
-   [ ] Dashboard metrics reconcile to CSV outputs.

The final report must answer:

1.  Does Flow Only predict USD returns?
2.  Does positioning condition the impact of Flow?
3.  Does Divergence outperform Positioning Only and Flow Only?
4.  Is performance broad across currencies or concentrated in one pair?
5.  Does the edge survive costs and macro-event exclusions?
6.  Does it survive out-of-sample and walk-forward tests?
7.  Is it robust to proxy, threshold and sample choices?

If Model 4 fails these tests, report that result honestly. The purpose
is to identify a repeatable market effect, not to validate a preselected
strategy.

------------------------------------------------------------------------

## Appendix A --- Sign convention quick reference

  -----------------------------------------------------------------------
  Variable                            Positive means
  ----------------------------------- -----------------------------------
  `usd_position_z`                    Crowded USD speculative long

  `usd_flow_z`                        Expected USD buying pressure

  `usd_fwd_h`                         USD appreciation over forward
                                      horizon

  `trade_side = +1`                   Long USD

  `trade_side = -1`                   Short USD

  `flow_proxy_raw > 0`                USD buying pressure under the
                                      stated proxy hypothesis

  `net_lm > 0`                        Leveraged Money net long
                                      foreign-currency futures
  -----------------------------------------------------------------------

The last two rows have different economic directions: a net long
foreign-currency futures position usually means short USD. Convert its
sign before adding it to the USD basket.

## Appendix B --- First-stage scope

First produce a reliable dataset for the pairs and dates actually
supported by Tushare. Then add CFTC positioning and cross-asset inputs.
Do not claim a full 2010--2026 G10 backtest until coverage reports
demonstrate that the required observations exist.
