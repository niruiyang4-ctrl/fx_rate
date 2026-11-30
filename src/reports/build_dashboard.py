"""Build a standalone HTML dashboard from audited CSV outputs."""

from __future__ import annotations

import html
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
REPORTS = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)

COLORS = {
    "positioning_only": "#60a5fa",
    "flow_only": "#34d399",
    "combined": "#f59e0b",
    "divergence": "#f472b6",
}


def _fmt(value: object, percent: bool = False) -> str:
    if value is None or pd.isna(value):
        return "—"
    if isinstance(value, (float, np.floating)):
        return f"{value:.2%}" if percent else f"{value:.3f}"
    return html.escape(str(value))


def _table(frame: pd.DataFrame, columns: list[tuple[str, str, bool]]) -> str:
    head = "".join(f"<th>{html.escape(label)}</th>" for _, label, _ in columns)
    body = []
    for _, row in frame.iterrows():
        cells = "".join(
            f"<td>{_fmt(row.get(column), percent)}</td>"
            for column, _, percent in columns
        )
        body.append(f"<tr>{cells}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def _line_chart(
    monthly: pd.DataFrame,
    value_col: str,
    horizon: int = 5,
    width: int = 960,
    height: int = 320,
) -> str:
    data = monthly[monthly["horizon"] == horizon].copy()
    if data.empty:
        return "<p>No chart data.</p>"
    pad = 42
    dates = sorted(pd.to_datetime(data["date"]).unique())
    date_to_x = {
        d: pad + i * (width - 2 * pad) / max(1, len(dates) - 1)
        for i, d in enumerate(dates)
    }
    values = pd.to_numeric(data[value_col], errors="coerce")
    ymin, ymax = float(values.min()), float(values.max())
    if ymin == ymax:
        ymin, ymax = ymin - 1.0, ymax + 1.0

    def y(value: float) -> float:
        return height - pad - (value - ymin) * (height - 2 * pad) / (ymax - ymin)

    paths = []
    legend = []
    for i, (model, group) in enumerate(data.groupby("model")):
        group = group.sort_values("date").dropna(subset=[value_col])
        points = " ".join(
            f"{date_to_x[pd.Timestamp(row.date)]:.1f},{y(float(getattr(row, value_col))):.1f}"
            for row in group.itertuples()
        )
        color = COLORS.get(model, "#d1d5db")
        paths.append(
            f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2.2' />"
        )
        legend.append(
            f"<span><i style='background:{color}'></i>{html.escape(model)}</span>"
        )
    zero_line = ""
    if ymin <= 0 <= ymax:
        zero_line = (
            f"<line x1='{pad}' y1='{y(0):.1f}' x2='{width-pad}' y2='{y(0):.1f}' "
            "stroke='#475569' stroke-dasharray='4 4' />"
        )
    svg = (
        f"<svg viewBox='0 0 {width} {height}' role='img'>"
        f"<line x1='{pad}' y1='{pad}' x2='{pad}' y2='{height-pad}' stroke='#475569'/>"
        f"<line x1='{pad}' y1='{height-pad}' x2='{width-pad}' y2='{height-pad}' stroke='#475569'/>"
        f"{zero_line}{''.join(paths)}"
        f"<text x='8' y='{pad}' fill='#94a3b8' font-size='12'>{ymax:.2f}</text>"
        f"<text x='8' y='{height-pad}' fill='#94a3b8' font-size='12'>{ymin:.2f}</text>"
        "</svg>"
    )
    return f"<div class='legend'>{''.join(legend)}</div>{svg}"


def _column(values: pd.Series, digits: int) -> list:
    return [None if pd.isna(v) else round(float(v), digits) for v in values]


def interactive_payload(panels: pd.DataFrame, settings: dict) -> dict:
    """Columnar eligible event data plus pre-registered defaults for the browser lab."""
    horizons = [int(h) for h in settings["signals"]["horizons"]]
    data = panels[panels["analysis_eligible"].astype(bool)].copy()
    data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")
    dates = sorted(data["date"].unique())
    pairs = sorted(data["pair"].unique())
    date_index = {d: i for i, d in enumerate(dates)}
    pair_index = {p: i for i, p in enumerate(pairs)}

    offsets: dict[str, dict] = {}
    for offset, g in data.groupby("signal_offset"):
        g = g.sort_values(["date", "pair"])
        offsets[str(int(offset))] = {
            "d": [date_index[d] for d in g["date"]],
            "p": [pair_index[p] for p in g["pair"]],
            "pz": _column(g["usd_position_z"], 8),
            "fz": _column(g["usd_flow_z"], 8),
            "es": _column(g["entry_spread_bps"], 6),
            "xs": {str(h): _column(g[f"exit_spread_bps_{h}d"], 6) for h in horizons},
            "f": {str(h): _column(g[f"usd_fwd_{h}d"], 10) for h in horizons},
        }

    cfg = settings["signals"]
    return {
        "dates": dates,
        "pairs": pairs,
        "offsets": offsets,
        "trainFrac": float(settings["validation"]["train_frac"]),
        "validFrac": float(settings["validation"]["valid_frac"]),
        "defaults": {
            "offset": int(cfg["primary_offset_from_month_end"]),
            "horizon": 5,
            "thetaP": float(cfg["position_threshold"]),
            "thetaF": float(cfg["flow_threshold"]),
            "thetaC": float(cfg.get("combined_threshold", 1.0)),
            "wP": float(cfg["combined_weights"]["position"]),
            "wF": float(cfg["combined_weights"]["flow"]),
            "slippage": float(settings["costs"]["slippage_bps"]),
            "pairs": pairs,
        },
    }


def _interactive_lab_html(settings: dict) -> str:
    panels = pd.read_csv(ROOT / "data" / "processed" / "fx_event_panel_offsets.csv")
    payload = json.dumps(interactive_payload(panels, settings), separators=(",", ":"))
    payload = payload.replace("</", "<\\/")
    engine = (REPORTS / "terminal_engine.js").read_text(encoding="utf-8")
    ui = (REPORTS / "terminal_ui.js").read_text(encoding="utf-8")
    return (
        "<div class='panel full'><h2>Interactive parameter lab</h2>"
        "<p class='sub'>Recomputes the four benchmark models in the browser from the "
        "embedded point-in-time event panel, net of quoted spreads and slippage. "
        "Defaults are the pre-registered settings.</p><div id='lab'></div></div>"
        f"<script>window.FX_PAYLOAD={payload};</script>"
        f"<script>{engine}</script><script>{ui}</script>"
    )


def build_dashboard() -> Path:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    lab_html = _interactive_lab_html(settings)
    tables = ROOT / "outputs" / "tables"
    performance = pd.read_csv(tables / "strategy_performance.csv")
    monthly = pd.read_csv(tables / "monthly_returns.csv", parse_dates=["date"])
    oos = pd.read_csv(tables / "oos_performance.csv")
    regressions = pd.read_csv(tables / "regression_results.csv")
    event_study = pd.read_csv(tables / "event_study_results.csv")
    enhancements = pd.read_csv(tables / "signal_enhancement_candidates.csv")
    research = pd.read_csv(tables / "signal_research_summary.csv")
    offsets = pd.read_csv(tables / "signal_offset_sensitivity.csv")
    quality = pd.read_csv(tables / "data_quality_report.csv")
    panel = pd.read_csv(ROOT / "data" / "processed" / "fx_backtest_event_panel.csv")

    primary = performance[performance["horizon"] == 5].sort_values(
        "sharpe", ascending=False
    )
    eligible = int(panel["analysis_eligible"].astype(bool).sum())
    months = panel.loc[panel["analysis_eligible"].astype(bool), "date"].nunique()
    pairs = panel["pair"].nunique()
    quality_errors = quality[
        (~quality["ok"].astype(bool)) & (quality["severity"] == "error")
    ]

    perf_table = _table(
        primary,
        [
            ("model", "Model", False),
            ("total_return", "Total return", True),
            ("cagr", "CAGR", True),
            ("sharpe", "Sharpe", False),
            ("sortino", "Sortino", False),
            ("max_drawdown", "Max DD", True),
            ("win_rate", "Trade win rate", True),
            ("number_of_trades", "Trades", False),
        ],
    )
    holdout = oos[(oos["sample"] == "holdout") & (oos["horizon"] == 5)]
    oos_table = _table(
        holdout,
        [
            ("model", "Model", False),
            ("start_date", "Start", False),
            ("end_date", "End", False),
            ("total_return", "Total return", True),
            ("sharpe", "Sharpe", False),
            ("max_drawdown", "Max DD", True),
            ("number_of_trades", "Trades", False),
        ],
    )
    flow_reg = regressions[
        (regressions["test"] == "flow_predictability")
        & (regressions["term"] == "usd_flow_z")
    ]
    reg_table = _table(
        flow_reg,
        [
            ("horizon", "Horizon", False),
            ("coefficient", "Flow beta", False),
            ("newey_west_t", "NW t-stat", False),
            ("p_value", "p-value", False),
            ("r_squared", "R²", False),
            ("n", "N", False),
        ],
    )
    event_table = _table(
        event_study[event_study["horizon"] == 5],
        [
            ("event_group", "Event group", False),
            ("n", "N", False),
            ("mean", "Mean USD return", True),
            ("median", "Median", True),
            ("hit_rate_usd_up", "USD-up hit rate", True),
            ("t_stat", "t-stat", False),
        ],
    )
    enhancement_table = _table(
        enhancements[
            (enhancements["horizon"] == 5)
            & enhancements["sample"].isin(
                ["full_exploratory", "validation", "legacy_holdout_diagnostic"]
            )
        ].sort_values(["sample", "sharpe"], ascending=[True, False]),
        [
            ("sample", "Sample", False),
            ("model", "Candidate", False),
            ("total_return", "Total return", True),
            ("sharpe", "Sharpe", False),
            ("max_drawdown", "Max DD", True),
            ("number_of_trades", "Trades", False),
        ],
    )
    research_table = _table(
        research[research["horizon"] == 5].sort_values(
            ["study", "sharpe"], ascending=[True, False]
        ),
        [
            ("study", "Study", False),
            ("model", "Candidate", False),
            ("start", "Start", False),
            ("periods", "Periods", False),
            ("total_return", "Total return", True),
            ("sharpe", "Sharpe", False),
            ("holm_p_value", "Holm p", False),
            ("trades", "Trades", False),
            ("development_sharpe", "Dev Sharpe", False),
            ("validation_sharpe", "Valid Sharpe", False),
            ("holdout_sharpe", "Holdout Sharpe", False),
        ],
    )
    offset_pivot = (
        offsets[offsets["horizon"] == 5]
        .pivot(index="model", columns="signal_offset", values="sharpe")
        .rename(columns=lambda k: f"T-{k}")
        .reset_index()
    )
    offset_table = _table(
        offset_pivot,
        [("model", "Model (5-day Sharpe)", False)]
        + [(c, c, False) for c in offset_pivot.columns if c != "model"],
    )

    warning_html = (
        "<div class='alert danger'>Raw-data errors remain in the audit. Derived features "
        "exclude invalid/weekend FX bars; inspect data_quality_report.csv.</div>"
        if len(quality_errors)
        else "<div class='alert ok'>No unresolved error-level checks in the audited layers.</div>"
    )
    generated = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FX Quant Backtesting Terminal</title>
<style>
:root{{--bg:#07111f;--panel:#0f1d2e;--panel2:#13243a;--text:#e5edf7;--muted:#91a4ba;--line:#24364d;--accent:#38bdf8}}
*{{box-sizing:border-box}} body{{margin:0;background:linear-gradient(145deg,#07111f,#0a1728 55%,#07111f);color:var(--text);font:14px Inter,Segoe UI,Arial,sans-serif}}
.wrap{{max-width:1240px;margin:auto;padding:28px}} h1{{font-size:28px;margin:0}} h2{{font-size:17px;margin:0 0 15px}} .sub{{color:var(--muted);margin:7px 0 24px}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}} .card,.panel{{background:rgba(15,29,46,.92);border:1px solid var(--line);border-radius:12px;padding:17px;box-shadow:0 12px 30px #0003}}
.card b{{display:block;font-size:25px;margin-top:8px;color:#f8fafc}} .card span{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.08em}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:14px 0}} .panel.full{{grid-column:1/-1}}
table{{border-collapse:collapse;width:100%;font-size:12px}} th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}} th:first-child,td:first-child{{text-align:left}} th{{color:#9fb2c8;font-weight:600;background:#102035;position:sticky;top:0}}
.table-wrap{{overflow:auto;max-height:430px}} svg{{width:100%;height:auto;background:#0a1728;border-radius:8px}} .legend{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:8px;color:var(--muted)}} .legend i{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}}
.alert{{padding:11px 14px;border-radius:8px;margin:14px 0}} .danger{{background:#451a1a;color:#fecaca;border:1px solid #7f1d1d}} .ok{{background:#052e24;color:#a7f3d0;border:1px solid #065f46}}
.tag{{color:#7dd3fc;background:#0c4a6e;padding:4px 8px;border-radius:999px;font-size:11px}} footer{{color:var(--muted);margin:25px 0 10px;font-size:12px}}
.lab-controls{{display:flex;flex-direction:column;gap:12px;margin-bottom:6px}} .lab-row{{display:flex;gap:16px;flex-wrap:wrap;align-items:center}}
.lab-grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px 18px}} .lab-field{{display:flex;flex-direction:column;gap:5px;color:var(--muted);font-size:12px}} .lab-field b{{color:#f8fafc}}
.lab-field select{{background:#0a1728;color:var(--text);border:1px solid var(--line);border-radius:6px;padding:6px 8px;min-width:120px}} input[type=range]{{accent-color:var(--accent);width:100%}}
.lab-pairs{{color:var(--muted);font-size:12px}} .lab-check{{color:var(--text)}} .lab-reset{{align-self:flex-start;background:#0c4a6e;color:#e0f2fe;border:1px solid #0369a1;border-radius:6px;padding:7px 12px;cursor:pointer}}
@media(max-width:800px){{.cards,.grid,.lab-grid{{grid-template-columns:1fr}}.panel.full{{grid-column:auto}}}}
</style></head><body><main class="wrap">
<div><span class="tag">RESEARCH • NOT INVESTMENT ADVICE</span><h1>FX Quant Backtesting Terminal</h1>
<p class="sub">Speculative positioning × month-end flows · Point-in-time signals · Net of quoted spreads and slippage · Generated {generated}</p></div>
{warning_html}
<section class="cards">
<div class="card"><span>Eligible pair-events</span><b>{eligible:,}</b></div>
<div class="card"><span>Signal months</span><b>{months}</b></div>
<div class="card"><span>FX pairs</span><b>{pairs}</b></div>
<div class="card"><span>Raw audit errors</span><b>{len(quality_errors)}</b></div>
</section>
<section class="grid">
{lab_html}
<div class="panel full"><h2>5-day strategy performance (pre-registered)</h2>{perf_table}</div>
<div class="panel full"><h2>5-day equity curves (start = 100)</h2>{_line_chart(monthly, "equity", 5)}</div>
<div class="panel full"><h2>5-day drawdowns</h2>{_line_chart(monthly, "drawdown", 5)}</div>
<div class="panel"><h2>Final chronological holdout</h2>{oos_table}</div>
<div class="panel"><h2>Flow predictability (Newey–West)</h2>{reg_table}</div>
<div class="panel full"><h2>Divergence event study — 5 day</h2>{event_table}</div>
<div class="panel full"><h2>Exploratory signal enhancements — 5 day</h2>
<p class="sub">Diagnostic only: these candidates do not replace the four pre-registered benchmarks. The legacy holdout was already observed in prior research and is not a fresh confirmation sample.</p>
{enhancement_table}</div>
<div class="panel full"><h2>Currency-level and weekly positioning research - 5 day</h2>
<p class="sub">Exploratory. Holm p adjusts every candidate in this study for multiple testing. Basket reference is the unchanged USD-basket contrarian rule on the longer sample that does not require the flow proxy.</p>
{research_table}</div>
<div class="panel full"><h2>Signal-day sensitivity - benchmark models</h2>
<p class="sub">The four pre-registered models re-run with signals on the k-th last trading day; T-5 is the pre-registered choice.</p>
{offset_table}</div>
</section>
<footer>Source: Tushare FXCM, official CFTC TFF, Eastmoney adjusted-price proxies. CFTC historical release timestamps are conservatively approximated. Full results are in outputs/tables.</footer>
</main></body></html>"""

    out = ROOT / "outputs" / "fx_quant_backtesting_terminal.html"
    out.write_text(page, encoding="utf-8")
    logger.info("Wrote %s", out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_dashboard()
