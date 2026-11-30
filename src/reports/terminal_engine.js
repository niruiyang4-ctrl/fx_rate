// Browser port of run_backtest.evaluate_models / build_monthly_returns /
// metrics.performance_row.  tests/test_terminal_engine.py checks parity with
// the Python pipeline, so any change here must keep those numbers identical.
(function (root) {
  "use strict";

  const MODELS = ["positioning_only", "flow_only", "combined", "divergence"];

  function isNum(x) {
    return x !== null && x !== undefined && !Number.isNaN(x);
  }

  // Python applies the masks in sequence, so the later mask wins on overlap.
  function side(model, pz, fz, p) {
    switch (model) {
      case "positioning_only":
        if (!isNum(pz)) return 0;
        if (pz <= -p.thetaP) return 1;
        if (pz >= p.thetaP) return -1;
        return 0;
      case "flow_only":
        if (!isNum(fz)) return 0;
        if (fz <= -p.thetaF) return -1;
        if (fz >= p.thetaF) return 1;
        return 0;
      case "combined": {
        if (!isNum(pz) || !isNum(fz)) return 0;
        const score = -p.wP * pz + p.wF * fz;
        return Math.abs(score) >= p.thetaC ? Math.sign(score) : 0;
      }
      case "divergence":
        if (!isNum(pz) || !isNum(fz)) return 0;
        if (pz >= p.thetaP && fz <= -p.thetaF) return -1;
        if (pz <= -p.thetaP && fz >= p.thetaF) return 1;
        return 0;
      default:
        throw new Error("unknown model " + model);
    }
  }

  function mean(xs) {
    return xs.reduce((a, b) => a + b, 0) / xs.length;
  }

  function stdSample(xs) {
    const m = mean(xs);
    return Math.sqrt(xs.reduce((a, b) => a + (b - m) * (b - m), 0) / (xs.length - 1));
  }

  function metrics(monthly, trades) {
    const r = monthly.map((m) => m.ret).filter(isNum);
    const n = r.length;
    const years = n / 12;
    let eq = 1;
    let peak = 1;
    let mdd = 0;
    for (const x of r) {
      eq *= 1 + x;
      peak = Math.max(peak, eq);
      mdd = Math.min(mdd, eq / peak - 1);
    }
    const sd = n >= 2 ? stdSample(r) : NaN;
    const pnl = trades.map((t) => t.net).filter(isNum);
    return {
      months: n,
      totalReturn: n ? eq - 1 : NaN,
      cagr: n && years > 0 && eq > 0 ? Math.pow(eq, 1 / years) - 1 : NaN,
      sharpe: n >= 2 && sd > 0 ? (mean(r) / sd) * Math.sqrt(12) : NaN,
      maxDrawdown: n ? mdd : NaN,
      winRate: pnl.length ? pnl.filter((x) => x > 0).length / pnl.length : NaN,
      trades: pnl.length,
    };
  }

  function splitDates(dates, trainFrac, validFrac) {
    const n = dates.length;
    const trainEnd = Math.max(1, Math.floor(n * trainFrac));
    let validEnd = Math.max(trainEnd + 1, Math.floor(n * (trainFrac + validFrac)));
    validEnd = Math.min(validEnd, n);
    return {
      development: new Set(dates.slice(0, trainEnd)),
      validation: new Set(dates.slice(trainEnd, validEnd)),
      holdout: new Set(dates.slice(validEnd)),
    };
  }

  function run(payload, params) {
    const panel = payload.offsets[String(params.offset)];
    const h = String(params.horizon);
    const pairs = new Set(params.pairs);
    const fwd = panel.f[h];
    const exitSpread = panel.xs[h];
    const result = {};

    for (const model of MODELS) {
      const byDate = new Map();
      const trades = [];
      for (let i = 0; i < panel.d.length; i++) {
        const pair = payload.pairs[panel.p[i]];
        if (!pairs.has(pair)) continue;
        const date = payload.dates[panel.d[i]];
        const s = side(model, panel.pz[i], panel.fz[i], params);
        let net = null;
        if (isNum(fwd[i])) {
          if (s === 0) {
            net = 0;
          } else if (isNum(panel.es[i]) && isNum(exitSpread[i])) {
            const costBps = (panel.es[i] + exitSpread[i]) / 2 + params.slippage;
            net = s * fwd[i] - costBps / 10000;
          }
        }
        if (s !== 0) trades.push({ date, net });
        if (!byDate.has(date)) byDate.set(date, []);
        byDate.get(date).push(net);
      }

      const dates = Array.from(byDate.keys()).sort();
      const monthly = dates.map((date) => {
        const nets = byDate.get(date).filter(isNum);
        return { date, ret: nets.length ? mean(nets) : null };
      });
      let eq = 100;
      let peak = 100;
      for (const m of monthly) {
        eq *= 1 + (isNum(m.ret) ? m.ret : 0);
        peak = Math.max(peak, eq);
        m.equity = eq;
        m.drawdown = eq / peak - 1;
      }

      const splits = splitDates(dates, payload.trainFrac, payload.validFrac);
      const splitMetrics = {};
      for (const [name, set] of Object.entries(splits)) {
        splitMetrics[name] = metrics(
          monthly.filter((m) => set.has(m.date)),
          trades.filter((t) => set.has(t.date))
        );
      }
      result[model] = { monthly, full: metrics(monthly, trades), splits: splitMetrics };
    }
    return result;
  }

  root.FXEngine = { MODELS, run, side };
})(typeof globalThis !== "undefined" ? globalThis : this);
