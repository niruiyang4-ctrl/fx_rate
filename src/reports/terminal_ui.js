(function () {
  "use strict";

  const payload = window.FX_PAYLOAD;
  const defaults = payload.defaults;
  const COLORS = {
    positioning_only: "#60a5fa",
    flow_only: "#34d399",
    combined: "#f59e0b",
    divergence: "#f472b6",
  };
  const tried = new Set();
  const lab = document.getElementById("lab");

  const sliders = [
    ["thetaP", "Positioning threshold θp", 0.25, 3, 0.05],
    ["thetaF", "Flow threshold θf", 0.25, 3, 0.05],
    ["thetaC", "Combined threshold θc", 0.1, 3, 0.05],
    ["wP", "Combined weight: positioning", 0, 1, 0.05],
    ["wF", "Combined weight: flow", 0, 1, 0.05],
    ["slippage", "Slippage (bps)", 0, 10, 0.5],
  ];

  function fmtPct(x) {
    return Number.isFinite(x) ? (x * 100).toFixed(2) + "%" : "—";
  }

  function fmtNum(x) {
    return Number.isFinite(x) ? x.toFixed(3) : "—";
  }

  function el(tag, attrs, html) {
    const e = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => e.setAttribute(k, v));
    if (html !== undefined) e.innerHTML = html;
    return e;
  }

  function buildControls() {
    const form = el("div", { class: "lab-controls" });

    const offsetSel = el("select", { id: "ctl-offset" });
    Object.keys(payload.offsets)
      .map(Number)
      .sort((a, b) => b - a)
      .forEach((k) => offsetSel.appendChild(el("option", { value: k }, "T-" + k)));
    const horizonSel = el("select", { id: "ctl-horizon" });
    [1, 3, 5].forEach((h) => horizonSel.appendChild(el("option", { value: h }, h + " day")));

    const selects = el("div", { class: "lab-row" });
    const wrapSel = (label, node) => {
      const w = el("label", { class: "lab-field" }, "<span>" + label + "</span>");
      w.appendChild(node);
      return w;
    };
    selects.appendChild(wrapSel("Signal day", offsetSel));
    selects.appendChild(wrapSel("Holding period", horizonSel));
    form.appendChild(selects);

    const grid = el("div", { class: "lab-grid" });
    sliders.forEach(([key, label, min, max, step]) => {
      const w = el("label", { class: "lab-field" });
      w.innerHTML =
        "<span>" + label + ' <b id="val-' + key + '"></b></span>' +
        '<input type="range" id="ctl-' + key + '" min="' + min + '" max="' + max +
        '" step="' + step + '">';
      grid.appendChild(w);
    });
    form.appendChild(grid);

    const pairBox = el("div", { class: "lab-row lab-pairs" }, "<span>Pairs</span>");
    payload.pairs.forEach((p) => {
      const w = el("label", { class: "lab-check" });
      w.innerHTML = '<input type="checkbox" class="ctl-pair" value="' + p + '" checked> ' + p;
      pairBox.appendChild(w);
    });
    form.appendChild(pairBox);

    const reset = el("button", { type: "button", class: "lab-reset" }, "Reset to pre-registered");
    reset.addEventListener("click", () => {
      applyParams(defaults);
      update();
    });
    form.appendChild(reset);

    lab.appendChild(form);
    lab.appendChild(el("div", { id: "lab-status" }));
    lab.appendChild(el("div", { id: "lab-table" }));
    lab.appendChild(el("div", { id: "lab-chart" }));

    form.querySelectorAll("input,select").forEach((n) => n.addEventListener("input", update));
  }

  function applyParams(p) {
    document.getElementById("ctl-offset").value = p.offset;
    document.getElementById("ctl-horizon").value = p.horizon;
    sliders.forEach(([key]) => {
      document.getElementById("ctl-" + key).value = p[key];
    });
    document.querySelectorAll(".ctl-pair").forEach((c) => {
      c.checked = p.pairs.includes(c.value);
    });
  }

  function readParams() {
    const p = {
      offset: Number(document.getElementById("ctl-offset").value),
      horizon: Number(document.getElementById("ctl-horizon").value),
      pairs: Array.from(document.querySelectorAll(".ctl-pair:checked")).map((c) => c.value),
    };
    sliders.forEach(([key]) => {
      p[key] = Number(document.getElementById("ctl-" + key).value);
      document.getElementById("val-" + key).textContent = p[key].toFixed(2);
    });
    return p;
  }

  function isDefault(p) {
    return (
      p.offset === defaults.offset &&
      p.horizon === defaults.horizon &&
      sliders.every(([key]) => Math.abs(p[key] - defaults[key]) < 1e-9) &&
      p.pairs.length === defaults.pairs.length
    );
  }

  function renderStatus(p) {
    tried.add(JSON.stringify(p));
    const status = document.getElementById("lab-status");
    if (isDefault(p)) {
      status.className = "alert ok";
      status.textContent =
        "Pre-registered parameters. These numbers match the audited tables below.";
    } else {
      status.className = "alert danger";
      status.textContent =
        "Parameters changed from the pre-registered set: results are in-sample. " +
        "You have tried " + tried.size + " parameter combinations in this session; " +
        "picking the best one inflates its Sharpe. Judge a change by the " +
        "validation and holdout columns, not the full-sample Sharpe.";
    }
  }

  function renderTable(result) {
    const head =
      "<tr><th>Model</th><th>Total return</th><th>CAGR</th><th>Sharpe</th><th>Max DD</th>" +
      "<th>Win rate</th><th>Trades</th><th>Dev Sharpe</th><th>Valid Sharpe</th>" +
      "<th>Holdout Sharpe</th><th>Holdout return</th></tr>";
    const rows = FXEngine.MODELS.map((m) => {
      const r = result[m];
      return (
        "<tr><td>" + m + "</td><td>" + fmtPct(r.full.totalReturn) + "</td><td>" +
        fmtPct(r.full.cagr) + "</td><td>" + fmtNum(r.full.sharpe) + "</td><td>" +
        fmtPct(r.full.maxDrawdown) + "</td><td>" + fmtPct(r.full.winRate) + "</td><td>" +
        r.full.trades + "</td><td>" + fmtNum(r.splits.development.sharpe) + "</td><td>" +
        fmtNum(r.splits.validation.sharpe) + "</td><td>" + fmtNum(r.splits.holdout.sharpe) +
        "</td><td>" + fmtPct(r.splits.holdout.totalReturn) + "</td></tr>"
      );
    }).join("");
    document.getElementById("lab-table").innerHTML =
      "<div class='table-wrap'><table><thead>" + head + "</thead><tbody>" + rows +
      "</tbody></table></div>";
  }

  function renderChart(result) {
    const width = 960;
    const height = 320;
    const pad = 42;
    const dates = Array.from(
      new Set(FXEngine.MODELS.flatMap((m) => result[m].monthly.map((x) => x.date)))
    ).sort();
    if (!dates.length) {
      document.getElementById("lab-chart").innerHTML = "<p>No observations for this selection.</p>";
      return;
    }
    const xOf = new Map(
      dates.map((d, i) => [d, pad + (i * (width - 2 * pad)) / Math.max(1, dates.length - 1)])
    );
    const values = FXEngine.MODELS.flatMap((m) => result[m].monthly.map((x) => x.equity));
    let ymin = Math.min(...values, 100);
    let ymax = Math.max(...values, 100);
    if (ymin === ymax) {
      ymin -= 1;
      ymax += 1;
    }
    const y = (v) => height - pad - ((v - ymin) * (height - 2 * pad)) / (ymax - ymin);
    const lines = FXEngine.MODELS.map((m) => {
      const pts = result[m].monthly
        .map((x) => xOf.get(x.date).toFixed(1) + "," + y(x.equity).toFixed(1))
        .join(" ");
      return "<polyline points='" + pts + "' fill='none' stroke='" + COLORS[m] +
        "' stroke-width='2.2' />";
    }).join("");
    const legend = FXEngine.MODELS.map(
      (m) => "<span><i style='background:" + COLORS[m] + "'></i>" + m + "</span>"
    ).join("");
    document.getElementById("lab-chart").innerHTML =
      "<div class='legend'>" + legend + "</div>" +
      "<svg viewBox='0 0 " + width + " " + height + "' role='img'>" +
      "<line x1='" + pad + "' y1='" + y(100).toFixed(1) + "' x2='" + (width - pad) +
      "' y2='" + y(100).toFixed(1) + "' stroke='#475569' stroke-dasharray='4 4'/>" +
      lines +
      "<text x='8' y='" + pad + "' fill='#94a3b8' font-size='12'>" + ymax.toFixed(2) + "</text>" +
      "<text x='8' y='" + (height - pad) + "' fill='#94a3b8' font-size='12'>" +
      ymin.toFixed(2) + "</text>" +
      "<text x='" + pad + "' y='" + (height - 12) + "' fill='#94a3b8' font-size='12'>" +
      dates[0] + "</text>" +
      "<text x='" + (width - pad - 70) + "' y='" + (height - 12) +
      "' fill='#94a3b8' font-size='12'>" + dates[dates.length - 1] + "</text></svg>";
  }

  function update() {
    const p = readParams();
    renderStatus(p);
    if (!p.pairs.length) {
      document.getElementById("lab-table").innerHTML = "<p>Select at least one pair.</p>";
      document.getElementById("lab-chart").innerHTML = "";
      return;
    }
    const result = FXEngine.run(payload, p);
    renderTable(result);
    renderChart(result);
  }

  buildControls();
  applyParams(defaults);
  update();
})();
