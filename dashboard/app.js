// Policy dashboard. Data: GET /api/runs (dashboard/serve.py re-reads evals/ on every request).
// Routes (URL hash): #/progress, #/run/<name>/<tab>. No dependencies; charts are hand-drawn SVG.
"use strict";

const state = { data: null, split: load("split") || "dev", sig: "", updated: null, lossLog: true };
const $main = document.getElementById("main");
const $side = document.getElementById("sidebar");

function load(k) { try { return localStorage.getItem("dash." + k); } catch { return null; } }
function save(k, v) { try { localStorage.setItem("dash." + k, v); } catch { /* private mode */ } }
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

// ---------- colors (match model_testing/evaluate.py's SERIES where they overlap) ----------
const END_COLORS = { lap_finished: "#1baf7a", lap_incomplete: "#8e6bd8", time_limit: "#eda100", stalled: "#e87ba4", off_playfield: "#d64545" };
const OUTCOME_COLORS = { left: "#2a78d6", right: "#5fb3c9", hit: "#d64545", off_road: "#eda100", not_reached: "#9aa0aa" };
const END_LABELS = { lap_finished: "lap finished", lap_incomplete: "lap incomplete", time_limit: "time limit", stalled: "stalled", off_playfield: "off playfield" };

// ---------- number formatting ----------
function fmt(def, v) {
  if (v == null || Number.isNaN(v)) return "–";
  switch (def.fmt) {
    case "pct": return (v * 100).toFixed(1) + "%";
    case "int": return Math.round(v).toLocaleString();
    case "num3": return v.toFixed(3);
    case "num4": return v.toFixed(4);
    default: return v.toFixed(2);
  }
}
function fmtDelta(def, d) {
  if (def.fmt === "pct") return (d >= 0 ? "+" : "−") + Math.abs(d * 100).toFixed(1) + " pp";
  if (def.fmt === "int") return (d >= 0 ? "+" : "−") + Math.abs(Math.round(d)).toLocaleString();
  const digits = { num3: 3, num4: 4 }[def.fmt] || 2;
  return (d >= 0 ? "+" : "−") + Math.abs(d).toFixed(digits);
}
function sci(v) {
  if (v == null) return "–";
  if (v === 0) return "0";
  const a = Math.abs(v);
  return a < 1e-3 || a >= 1e5 ? v.toExponential(2).replace("e", "e") : +v.toPrecision(3) + "";
}
function short(v) {
  const a = Math.abs(v);
  if (a === 0) return "0";
  if (a >= 1e6) return +(v / 1e6).toFixed(a >= 1e7 ? 0 : 1) + "M";
  if (a >= 1e3) return +(v / 1e3).toFixed(a >= 1e4 ? 0 : 1) + "k";
  if (a < 1e-3) return v.toExponential(0);
  return +v.toPrecision(3) + "";
}
const params = (n) => n == null ? "?" : n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? (n / 1e3).toFixed(1) + "k" : String(n);
const dateStr = (iso) => iso ? new Date(iso).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : "";
const dateTime = (iso) => iso ? new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) : "";

// better: is `v` an improvement over `ref`? (+1 better, -1 worse, 0 same)
function verdict(def, v, ref, human) {
  if (v == null || ref == null) return 0;
  let gain;
  if (def.better === "up") gain = v - ref;
  else if (def.better === "down") gain = ref - v;
  else if (human != null) gain = Math.abs(ref - human) - Math.abs(v - human);
  else return 0;
  const eps = 1e-9 + Math.abs(ref) * 0.002;
  return gain > eps ? 1 : gain < -eps ? -1 : 0;
}
const dirLabel = (def) => def.better === "up" ? "↑ better" : def.better === "down" ? "↓ better" : "≈ human";

// HG-DAgger data in a training sidecar (models/train.py --extra-data), as a suffix; "" for none.
const dagger = (t) => t?.extra_episodes
  ? ` (incl. ${t.extra_frames.toLocaleString()} human-steered frames from ${t.extra_episodes} DAgger episodes)` : "";

// Not an eval metric (no CI): the demo frames each policy learned from, from its training sidecar.
const TRAIN_DATA = {
  key: "train_frames", label: "Training data", better: "up", dir: "↑ more", fmt: "int", tab: "training",
  desc: "Demo frames (one per step) the policy was trained on; held-out episodes excluded.",
  get: (r) => r.training?.train_frames != null ? { mean: r.training.train_frames, n: r.training.train_episodes } : null,
  tipOf: (r, x) => `${x.mean.toLocaleString()} frames from ${x.n} episodes` + dagger(r.training),
};

// ---------- data helpers ----------
const runs = () => state.data?.runs || [];
const human = () => [...runs()].reverse().find((r) => r.kind === "human");
const models = (split = state.split) => runs().filter((r) => r.kind === "model" && r.split === split);
const metricDefs = () => state.data?.metrics || [];
const mval = (run, key) => run?.metrics?.[key]?.mean ?? null;
function prevOf(run) {
  const list = models(run.split);
  const i = list.findIndex((r) => r.name === run.name);
  return i > 0 ? list[i - 1] : null;
}
const iterOf = (run) => models(run.split).findIndex((r) => r.name === run.name) + 1;

// ---------- SVG helpers ----------
function scale(d0, d1, r0, r1) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  return (v) => r0 + (v - d0) * k;
}
function ticks(min, max, n = 4) {
  if (!(max > min)) return [min];
  const raw = (max - min) / n, mag = 10 ** Math.floor(Math.log10(raw)), e = raw / mag;
  const step = (e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) out.push(+v.toPrecision(12));
  return out;
}
function logTicks(min, max) {
  const out = [];
  for (let p = Math.floor(Math.log10(min)); p <= Math.ceil(Math.log10(max)); p++)
    for (const m of [1, 2, 5]) { const v = m * 10 ** p; if (v >= min * 0.999 && v <= max * 1.001) out.push(v); }
  return out.length >= 2 ? out : [min, max];
}
function pad(lo, hi, f = 0.08) {
  if (lo === hi) { const d = Math.abs(lo) * 0.1 || 1; return [lo - d, hi + d]; }
  const d = (hi - lo) * f;
  return [lo - d, hi + d];
}

// A line chart: series = [{name, color, points: [[x, y, tip]], dash}]
function lineChart({ series, w = 560, h = 240, log = false, xLabel = "", yFmt = short, xTicks }) {
  const m = { l: 52, r: 14, t: 12, b: 34 };
  const pts = series.flatMap((s) => s.points).filter((p) => p[1] != null && (!log || p[1] > 0));
  if (!pts.length) return `<div class="empty">No data</div>`;
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  const tf = log ? Math.log10 : (v) => v;
  if (log) { y0 /= 1.25; y1 *= 1.25; } else [y0, y1] = pad(y0, y1);
  const X = scale(Math.min(...xs), Math.max(...xs), m.l, w - m.r);
  const Yt = scale(tf(y0), tf(y1), h - m.b, m.t), Y = (v) => Yt(tf(v));
  const yt = log ? logTicks(y0, y1) : ticks(y0, y1, 4);
  const xt = xTicks || ticks(Math.min(...xs), Math.max(...xs), Math.min(8, xs.length)).filter(Number.isInteger);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img">`;
  for (const v of yt) s += `<line class="gridl" x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 6}" y="${Y(v) + 3.5}" text-anchor="end">${yFmt(v)}</text>`;
  for (const v of xt) s += `<text x="${X(v)}" y="${h - m.b + 16}" text-anchor="middle">${v}</text>`;
  if (xLabel) s += `<text x="${(m.l + w - m.r) / 2}" y="${h - 4}" text-anchor="middle">${esc(xLabel)}</text>`;
  for (const ser of series) {
    const p = ser.points.filter((q) => q[1] != null && (!log || q[1] > 0));
    if (!p.length) continue;
    s += `<polyline fill="none" stroke="${ser.color}" stroke-width="2" ${ser.dash ? 'stroke-dasharray="5 4"' : ""} points="${p.map((q) => `${X(q[0])},${Y(q[1])}`).join(" ")}"/>`;
    for (const q of p) s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="3.2" fill="${ser.color}" stroke="${css("--panel")}" stroke-width="1.5" data-tip="${esc(q[2] || `${ser.name}: ${yFmt(q[1])}`)}"/>`;
  }
  return s + `</svg>`;
}

// Histogram(s) on shared bins: bars for the first series, outlines for the rest.
function histChart({ edges, series, w = 560, h = 200, xFmt = (v) => v, band }) {
  const m = { l: 40, r: 10, t: 10, b: 28 };
  const X = scale(edges[0], edges[edges.length - 1], m.l, w - m.r);
  const ymax = Math.max(...series.flatMap((s) => s.values), 1e-9) * 1.08;
  const Y = scale(0, ymax, h - m.b, m.t);
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}" role="img">`;
  if (band) s += `<rect x="${X(band[0])}" y="${m.t}" width="${X(band[1]) - X(band[0])}" height="${h - m.b - m.t}" fill="${OUTCOME_COLORS.hit}" opacity="0.08"/><text x="${X(0)}" y="${m.t + 10}" text-anchor="middle">${esc(band[2] || "")}</text>`;
  for (const v of ticks(0, ymax, 3)) s += `<line class="gridl" x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 6}" y="${Y(v) + 3.5}" text-anchor="end">${Math.round(v * 100)}%</text>`;
  for (const v of ticks(edges[0], edges[edges.length - 1], 8)) s += `<text x="${X(v)}" y="${h - m.b + 15}" text-anchor="middle">${xFmt(v)}</text>`;
  series.forEach((ser, k) => {
    if (k === 0) {
      ser.values.forEach((v, i) => {
        if (!v) return;
        s += `<rect x="${X(edges[i]) + 0.5}" y="${Y(v)}" width="${Math.max(0.5, X(edges[i + 1]) - X(edges[i]) - 1)}" height="${Y(0) - Y(v)}" fill="${ser.color}" opacity="0.85" data-tip="${esc(`${ser.name}\n${edges[i].toFixed(2)} to ${edges[i + 1].toFixed(2)}: ${(v * 100).toFixed(1)}%`)}"/>`;
      });
    } else {
      let d = `M${X(edges[0])},${Y(0)}`;
      ser.values.forEach((v, i) => { d += ` L${X(edges[i])},${Y(v)} L${X(edges[i + 1])},${Y(v)}`; });
      d += ` L${X(edges[edges.length - 1])},${Y(0)}`;
      s += `<path d="${d}" fill="none" stroke="${ser.color}" stroke-width="1.8" stroke-linejoin="round"/>`;
    }
  });
  s += `<line class="axis" x1="${m.l}" x2="${w - m.r}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  return s + `</svg>`;
}
function binValues(values, edges) {
  const counts = new Array(edges.length - 1).fill(0);
  for (const v of values) {
    if (v < edges[0] || v > edges[edges.length - 1]) continue;
    const i = Math.min(counts.length - 1, Math.floor((v - edges[0]) / (edges[1] - edges[0])));
    counts[i]++;
  }
  const n = values.length || 1;
  return counts.map((c) => c / n);
}

// One metric across iterations: mean + 95% CI per model run, human band.
// def.get (optional) reads a value {mean, low?, high?, n} from something other than run.metrics.
function progressChart(def, list, hum) {
  const w = 300, h = 150, m = { l: 44, r: 10, t: 10, b: 24 };
  const get = def.get || ((r) => r.metrics?.[def.key]);
  const ms = list.map(get).filter(Boolean);
  const hm = def.get ? null : hum?.metrics?.[def.key];
  const vals = [...ms.flatMap((x) => [x.low, x.high, x.mean]), ...(hm ? [hm.low, hm.high, hm.mean] : [])].filter((v) => v != null);
  if (!vals.length) return `<div class="empty">No data</div>`;
  let [y0, y1] = pad(Math.min(...vals), Math.max(...vals), 0.1);
  const X = scale(-0.5, Math.max(list.length, 1) - 0.5, m.l, w - m.r);
  const Y = scale(y0, y1, h - m.b, m.t);
  const yf = (v) => def.fmt === "pct" ? Math.round(v * 100) + "%" : short(v);
  const acc = css("--accent"), hc = css("--human");
  let s = `<svg class="chart" viewBox="0 0 ${w} ${h}">`;
  for (const v of ticks(y0, y1, 3)) s += `<line class="gridl" x1="${m.l}" x2="${w - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l - 6}" y="${Y(v) + 3.5}" text-anchor="end">${yf(v)}</text>`;
  if (hm) {
    s += `<rect x="${m.l}" width="${w - m.r - m.l}" y="${Y(hm.high)}" height="${Math.max(1, Y(hm.low) - Y(hm.high))}" fill="${hc}" opacity="0.12"/>`;
    s += `<line x1="${m.l}" x2="${w - m.r}" y1="${Y(hm.mean)}" y2="${Y(hm.mean)}" stroke="${hc}" stroke-width="1.5" stroke-dasharray="5 4" data-tip="human: ${fmt(def, hm.mean)}"/>`;
  }
  const pts = list.map((r, i) => [i, get(r)]).filter((p) => p[1]);
  if (pts.length > 1) s += `<polyline fill="none" stroke="${acc}" stroke-width="1.6" opacity="0.6" points="${pts.map(([i, x]) => `${X(i)},${Y(x.mean)}`).join(" ")}"/>`;
  for (const [i, x] of pts) {
    const r = list[i];
    if (x.low != null && x.high != null) s += `<line x1="${X(i)}" x2="${X(i)}" y1="${Y(x.low)}" y2="${Y(x.high)}" stroke="${acc}" stroke-width="2" opacity="0.45"/>`;
    const tip = def.tipOf ? def.tipOf(r, x) : `${fmt(def, x.mean)}  (95% CI ${fmt(def, x.low)} – ${fmt(def, x.high)}, n=${x.n})`;
    s += `<a href="#/run/${encodeURIComponent(r.name)}/${def.tab || "evaluation"}"><circle cx="${X(i)}" cy="${Y(x.mean)}" r="4.5" fill="${acc}" stroke="${css("--panel")}" stroke-width="2" data-tip="${esc(`#${i + 1} ${r.name}\n${tip}`)}"/></a>`;
  }
  list.forEach((r, i) => { s += `<text x="${X(i)}" y="${h - m.b + 15}" text-anchor="middle">#${i + 1}</text>`; });
  return s + `</svg>`;
}

// Mean ± CI of this run vs previous and human, on one small track.
function ciStrip(def, cur, prev, hum) {
  const w = 220, h = 26;
  const vals = [cur, prev, hum].filter(Boolean).flatMap((x) => [x.low, x.high, x.mean]).filter((v) => v != null);
  if (!vals.length) return "";
  const [d0, d1] = pad(Math.min(...vals), Math.max(...vals), 0.06);
  const X = scale(d0, d1, 6, w - 6);
  const hc = css("--human"), acc = css("--accent");
  let s = `<svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;margin-top:6px"><line x1="6" x2="${w - 6}" y1="13" y2="13" class="axis" stroke-width="2"/>`;
  if (hum) s += `<rect x="${X(hum.low ?? hum.mean)}" y="7" width="${Math.max(2, X(hum.high ?? hum.mean) - X(hum.low ?? hum.mean))}" height="12" rx="3" fill="${hc}" opacity="0.25"/><line x1="${X(hum.mean)}" x2="${X(hum.mean)}" y1="4" y2="22" stroke="${hc}" stroke-width="2" data-tip="human ${fmt(def, hum.mean)}"/>`;
  if (prev) s += `<circle cx="${X(prev.mean)}" cy="13" r="3.5" fill="none" stroke="${css("--faint")}" stroke-width="1.5" data-tip="previous ${fmt(def, prev.mean)}"/>`;
  if (cur.low != null && cur.high != null) s += `<rect x="${X(cur.low)}" y="10" width="${Math.max(2, X(cur.high) - X(cur.low))}" height="6" rx="3" fill="${acc}" opacity="0.35"/>`;
  s += `<circle cx="${X(cur.mean)}" cy="13" r="4.5" fill="${acc}" data-tip="this run ${fmt(def, cur.mean)} (95% CI ${fmt(def, cur.low)} – ${fmt(def, cur.high)})"/>`;
  return s + `</svg>`;
}

function stackBar(counts, colors, labels = {}) {
  const entries = Object.entries(counts).filter(([, v]) => v > 0);
  const total = entries.reduce((a, [, v]) => a + v, 0) || 1;
  return `<div class="stack">${entries.map(([k, v]) => `<div style="width:${(v / total) * 100}%;background:${colors[k] || "#999"}" data-tip="${esc(`${labels[k] || k}: ${v} (${Math.round((v / total) * 100)}%)`)}"></div>`).join("")}</div>
  <div class="legend">${entries.map(([k, v]) => `<span style="--c:${colors[k] || "#999"}">${esc(labels[k] || k.replace("_", " "))}<b>${v}</b></span>`).join("")}</div>`;
}

// ---------- sidebar ----------
function renderSidebar(route) {
  const list = models(), hum = human();
  const hasTest = models("test").length > 0;
  const item = (r, i) => {
    const v = mval(r, "tiles_frac");
    const on = route.run === r.name ? "on" : "";
    return `<a class="${on} ${r.kind === "human" ? "human" : ""}" href="#/run/${encodeURIComponent(r.name)}/${route.run === r.name ? route.tab : "overview"}">
      <span class="t">${i != null ? `<i>#${i + 1}</i>` : ""}${esc(r.name)}</span>
      <span class="v num" data-tip="track covered">${v == null ? "" : Math.round(v * 100) + "%"}</span>
      <span class="s">${esc(r.kind === "human" ? `${r.policy.episodes} demos re-driven` : r.note || dateStr(r.created))}</span>
      <span class="minibar"><div style="width:${(v || 0) * 100}%"></div></span>
    </a>`;
  };
  const st = state.data?.status;
  $side.innerHTML = `
    <div class="brand"><b>Policy dashboard</b><span>CarRacing · imitation learning</span></div>
    <div class="seg" role="tablist" aria-label="Evaluation split">
      <button data-split="dev" class="${state.split === "dev" ? "on" : ""}">Dev seeds</button>
      <button data-split="test" class="${state.split === "test" ? "on" : ""}" ${hasTest ? "" : "disabled title='No test-split runs yet'"}>Test seeds</button>
    </div>
    <div><div class="navlabel">Overview</div><nav class="nav">
      <a class="${route.view === "progress" ? "on" : ""}" href="#/progress"><span class="t">Progress</span><span class="s">All iterations at a glance</span></a>
    </nav></div>
    <div><div class="navlabel">Iterations</div><nav class="nav">
      ${list.length ? list.map((r, i) => item(r, i)).join("") : `<div class="empty" style="padding:4px 8px">No ${state.split} runs yet</div>`}
    </nav></div>
    ${hum ? `<div><div class="navlabel">Baseline</div><nav class="nav">${item(hum, null)}</nav></div>` : ""}
    <div class="sidefoot">
      ${st?.recording ? `<span class="rec">● ${esc(st.recording)}</span>` : ""}
      ${(state.data?.warnings || []).map((w) => `<span class="warn" title="${esc(w)}">⚠ ${esc(w.split(":")[0])}: unreadable run</span>`).join("")}
      <span>Updated ${state.updated ? state.updated.toLocaleTimeString() : "–"} · reads <code>evals/</code></span>
    </div>`;
  $side.querySelectorAll("[data-split]").forEach((b) => b.addEventListener("click", () => {
    state.split = b.dataset.split; save("split", state.split);
    location.hash = "#/progress"; render();
  }));
}

// ---------- progress view ----------
function viewProgress() {
  const list = models(), hum = human(), defs = metricDefs();
  if (!list.length) {
    return `<div class="head"><div><h1>Progress</h1><div class="sub">${state.split} split</div></div></div>
      <div class="notice">No model runs on the ${state.split} split yet. Evaluate one with
      <code>.venv/bin/python -m model_testing.evaluate rollout &lt;checkpoint&gt;</code>, then refresh this page.</div>`;
  }
  const last = list[list.length - 1];
  const headline = ["tiles_frac", "hit_rate", "first_offroad_step"].map((k) => {
    const d = defs.find((x) => x.key === k);
    return `<b>${fmt(d, mval(last, k))}</b> ${d.label.toLowerCase()}${hum ? ` <span class="hum">(human ${fmt(d, mval(hum, k))})</span>` : ""}`;
  }).join(" · ");
  const best = {};
  for (const d of defs) {
    let b = null;
    for (const r of list) { const v = mval(r, d.key); if (v != null && (b == null || verdict(d, v, mval(b, d.key), mval(hum, d.key)) > 0)) b = r; }
    best[d.key] = list.length > 1 ? b?.name : null;
  }
  const rows = [...list.map((r, i) => ({ r, label: `#${i + 1} ${r.name}` })), ...(hum ? [{ r: hum, label: "human baseline" }] : [])];
  return `
    <div class="head"><div>
      <h1>Progress <span class="iter">${list.length} iteration${list.length > 1 ? "s" : ""} · ${state.split} split</span></h1>
      <div class="sub">Each dot is one policy's mean over its evaluation episodes; whiskers are 95% confidence intervals. Dashed line and shaded band: the human demos.</div>
    </div></div>
    <p class="headline">Latest, <a href="#/run/${encodeURIComponent(last.name)}/overview"><b>#${list.length} ${esc(last.name)}</b></a>: ${headline}</p>
    <div class="grid g3">
      ${[TRAIN_DATA, ...defs].map((d) => `<div class="card">
        <div class="cardhead"><h3>${esc(d.label)}</h3><span class="dir">${d.dir || dirLabel(d)}</span></div>
        <p class="hint">${esc(d.desc)}</p>
        ${progressChart(d, list, hum)}
      </div>`).join("")}
    </div>
    <div class="section-title">All runs</div>
    <div class="card tablewrap" style="padding:6px 8px">
      <table class="t"><thead><tr><th>Policy</th><th>Params</th><th title="${esc(TRAIN_DATA.desc)}">Train frames</th><th>Test loss</th>${defs.map((d) => `<th title="${esc(d.desc)}">${esc(d.label)}</th>`).join("")}</tr></thead>
      <tbody>${rows.map(({ r, label }) => `<tr class="link ${r.kind === "human" ? "human" : ""}" data-href="#/run/${encodeURIComponent(r.name)}/overview">
        <td>${esc(label)}</td>
        <td class="num">${r.kind === "human" ? "" : params(r.policy.parameters)}</td>
        <td class="num" ${r.training ? `data-tip="${r.training.train_episodes} episodes"` : ""}>${r.training ? r.training.train_frames.toLocaleString() : ""}</td>
        <td class="num">${r.training ? sci(r.training.final_test_loss) : ""}</td>
        ${defs.map((d) => `<td class="num ${best[d.key] === r.name ? "best" : ""}">${fmt(d, mval(r, d.key))}</td>`).join("")}
      </tr>`).join("")}</tbody></table>
    </div>
    ${list.length > 1 ? `<p class="foot-note">● best model run per column.</p>` : ""}`;
}

// ---------- run view ----------
const TABS = { model: ["overview", "architecture", "training", "evaluation"], human: ["overview", "evaluation"] };

function viewRun(run, tab) {
  const tabs = TABS[run.kind] || TABS.model;
  if (!tabs.includes(tab)) tab = "overview";
  const it = run.kind === "model" ? iterOf(run) : 0;
  const sub = run.kind === "human"
    ? `Baseline: the human demos in <code>${esc(run.policy.data)}</code>, re-driven with their recorded steering`
    : `<span class="mono">${esc(run.policy.model)}</span> · evaluated ${dateTime(run.created)} · ${run.split} split, ${run.eval.seeds?.length ?? "?"} seeds`;
  const body = { overview: tabOverview, architecture: tabArchitecture, training: tabTraining, evaluation: tabEvaluation }[tab](run);
  return `<div class="head"><div>
      <h1>${run.kind === "human" ? "Human baseline" : esc(run.name)}${it ? `<span class="iter">iteration #${it}</span>` : ""}</h1>
      <div class="sub">${sub}</div>
    </div></div>
    <nav class="tabs">${tabs.map((t) => `<a class="${t === tab ? "on" : ""}" href="#/run/${encodeURIComponent(run.name)}/${t}">${t[0].toUpperCase() + t.slice(1)}</a>`).join("")}</nav>
    ${body}`;
}

function kpiTile(label, value, { delta, verdictV = 0, humanText, sub, dir, tip } = {}) {
  const cls = verdictV > 0 ? "good" : verdictV < 0 ? "bad" : "same";
  return `<div class="kpi" ${tip ? `data-tip="${esc(tip)}"` : ""}>
    <div class="l"><span>${esc(label)}</span>${dir ? `<span class="dir">${dir}</span>` : ""}</div>
    <div class="val num">${value}</div>
    <div class="foot">${delta ? `<span class="delta ${cls}">${verdictV > 0 ? "▲" : verdictV < 0 ? "▼" : "■"} ${delta} vs prev</span>` : ""}${humanText ? `<span class="hum">${humanText}</span>` : ""}${sub ? `<span>${sub}</span>` : ""}</div>
  </div>`;
}

function tabOverview(run) {
  const hum = human(), prev = prevOf(run), defs = metricDefs();
  const ep0 = run.episodes.find((e) => e.seed === 0);
  let clip;
  if (run.kind === "human") {
    clip = `<div class="noclip"><div>No clip for the baseline: the demos are on training tracks (seeds ≥ 1000), not seed 0.<br><br>Watch one with<br><code>python -m il.replay data/plain/ep_0000.npz</code></div></div>`;
  } else if (run.gif) {
    clip = `<img src="${esc(run.gif)}" alt="${esc(run.name)} driving evaluation seed 0" loading="lazy">`;
  } else {
    const rec = state.data?.status?.recording?.includes(run.name);
    clip = `<div class="noclip"><div>${rec ? "Recording the seed-0 clip… refresh in a few seconds." : `No clip yet. <code>evaluate rollout</code> records one; for older runs restart the server or run <code>python -m dashboard.record ${esc(run.name)}</code> (needs the same checkpoint that was evaluated).`}</div></div>`;
  }
  const cap = run.kind === "human" ? "" : `<div class="cap">Seed 0 · first 10 s · bar = steering command${ep0 ? ` · full episode: <b>${esc(END_LABELS[ep0.end_reason] || ep0.end_reason)}</b> after ${ep0.steps} steps, ${ep0.hits} hit${ep0.hits === 1 ? "" : "s"}` : ""}</div>`;

  const kpis = [];
  if (run.kind === "model") {
    const pp = prev?.policy.parameters, p = run.policy.parameters;
    kpis.push(kpiTile("Parameters", params(p), { delta: pp ? (p >= pp ? "+" : "−") + params(Math.abs(p - pp)) : null, tip: `${p?.toLocaleString()} trainable weights` }));
    const t = run.training;
    const tf = t?.train_frames, ptf = prev?.training?.train_frames;
    kpis.push(kpiTile("Training data", tf != null ? `${short(tf)}<small>frames</small>` : "–", {
      dir: "↑ more", delta: tf != null && ptf != null ? fmtDelta({ fmt: "int" }, tf - ptf) : null,
      verdictV: tf != null && ptf != null ? Math.sign(tf - ptf) : 0,
      sub: t ? `${t.train_episodes}${t.extra_episodes ? ` + ${t.extra_episodes} DAgger` : ""} episodes · ${t.epochs} epochs` : "",
      tip: TRAIN_DATA.desc + (t ? `\n${tf.toLocaleString()} frames from ${t.train_episodes} episodes${t.all_data ? "" : `; ${t.test_episodes} held out`}${dagger(t)}` : "\nno training record") }));
    const tl = t?.final_test_loss, ptl = prev?.training?.final_test_loss;
    kpis.push(kpiTile("Final test loss", sci(tl), { dir: "↓ better", delta: tl != null && ptl != null ? (((tl - ptl) / ptl) * 100).toFixed(0) + "%" : null, verdictV: tl != null && ptl != null ? (tl < ptl ? 1 : tl > ptl ? -1 : 0) : 0, tip: "MSE on held-out demo episodes, last epoch" }));
  }
  for (const k of ["tiles_frac", "hit_rate", "first_offroad_step", "center_dev", "wheels_on_road"].slice(0, run.kind === "model" ? 3 : 5)) {
    const d = defs.find((x) => x.key === k), v = mval(run, k), pv = mval(prev, k), hv = mval(hum, k);
    kpis.push(kpiTile(d.label, fmt(d, v), {
      dir: dirLabel(d), delta: prev && v != null && pv != null ? fmtDelta(d, v - pv) : null, verdictV: verdict(d, v, pv, hv),
      humanText: run.kind === "model" && hum ? `human ${fmt(d, hv)}` : "", tip: d.desc,
    }));
  }
  const ends = Object.entries(run.end_reasons || {}).sort((a, b) => b[1] - a[1]);
  const total = ends.reduce((a, [, v]) => a + v, 0);
  return `<div class="overview">
      <div class="card clip">${clip}${cap}</div>
      <div>
        ${run.note ? `<p class="note">“${esc(run.note)}”</p>` : ""}
        <div class="meta">
          ${run.training?.model_doc ? `<span>${esc(run.training.model_doc)}</span>` : ""}
          ${run.training?.trained_at ? `<span>trained ${dateTime(run.training.trained_at)}</span>` : ""}
          ${run.code?.commit ? `<span class="mono">${esc(run.code.commit.slice(0, 7))}${run.code.dirty ? "+dirty" : ""}</span>` : ""}
          ${prev ? `<span>compared with <a href="#/run/${encodeURIComponent(prev.name)}/overview"><b>#${iterOf(prev)} ${esc(prev.name)}</b></a></span>` : run.kind === "model" ? "<span>first iteration</span>" : ""}
        </div>
        <div class="grid g3" style="grid-template-columns:repeat(auto-fill,minmax(180px,1fr))">${kpis.join("")}</div>
        <div class="card" style="margin-top:14px">
          <h3>How episodes ended</h3>
          <p class="hint">${total} episodes${ends.length ? `; most common: ${esc(END_LABELS[ends[0][0]] || ends[0][0])}` : ""}</p>
          ${stackBar(run.end_reasons || {}, END_COLORS, END_LABELS)}
        </div>
      </div>
    </div>`;
}

// ---------- architecture ----------
const TYPE_COLOR = { Conv2d: "--conv", MaxPool2d: "--pool", AvgPool2d: "--pool", Flatten: "--flat", Linear: "--dense" };
const SHAPE_CHANGERS = new Set(["Conv2d", "MaxPool2d", "AvgPool2d", "Flatten", "Linear"]);

function stagesOf(arch) {
  const stages = [{ input: true, type: "Input", out_shape: arch.input_shape, extras: [], params: 0 }];
  for (const l of arch.layers) {
    if (SHAPE_CHANGERS.has(l.type) || l.params == null) stages.push({ ...l, layer: l, extras: [] });
    else {
      const s = stages[stages.length - 1];
      s.extras.push(l);
      s.params = (s.params || 0) + (l.params || 0);
      if (l.out_shape) s.out_shape = l.out_shape;
    }
  }
  return stages;
}
const shapeStr = (s) => !s ? "?" : s.length === 3 ? `${s[1]}×${s[2]}×${s[0]}` : s.join("×");

function opLabel(st, isLast) {
  if (st.input) return "Input frame";
  const k = st.kernel ? `${st.kernel[0]}×${st.kernel[1]}` : "";
  const sd = st.stride && st.stride[0] > 1 && st.type === "Conv2d" ? ` /${st.stride[0]}` : "";
  return { Conv2d: `Conv ${k}${sd}`, MaxPool2d: `MaxPool ${k}`, AvgPool2d: `AvgPool ${k}`, Flatten: "Flatten", Linear: isLast ? "Output" : "Dense" }[st.type] || st.type;
}

function drawTensor(shape, color, isOut) {
  if (!shape) return `<svg width="40" height="40"><text x="20" y="24" text-anchor="middle">?</text></svg>`;
  if (shape.length === 3) {
    const [c, hgt] = shape;
    const s = Math.round(16 + Math.min(hgt, 128) * 1.05);  // spatial size -> face height
    const d = Math.round(5 + 4.2 * Math.log2(Math.max(c, 1)));  // channels -> depth
    const o = Math.round(s * 0.38), oy = Math.round(o * 0.6);
    const W = d + o + 2, H = s + oy + 2, x = 1, y = oy + 1;
    return `<svg width="${W}" height="${H}">
      <polygon points="${x},${y} ${x + o},${y - oy} ${x + d + o},${y - oy} ${x + d},${y}" fill="${color}" opacity="0.55"/>
      <polygon points="${x + d},${y} ${x + d + o},${y - oy} ${x + d + o},${y + s - oy} ${x + d},${y + s}" fill="${color}" opacity="0.35"/>
      <rect x="${x}" y="${y}" width="${d}" height="${s}" fill="${color}" opacity="0.85"/>
      ${c <= 3 ? [0, 1, 2].slice(0, c).map((i) => `<rect x="${x + (d / c) * i}" y="${y}" width="${d / c}" height="${s}" fill="${["#e5484d", "#30a46c", "#3e63dd"][i]}" opacity="0.55"/>`).join("") : ""}
    </svg>`;
  }
  const n = shape[0];
  if (isOut && n <= 4) return `<svg width="34" height="34"><circle cx="17" cy="17" r="13" fill="${color}" opacity="0.9"/><text x="17" y="21" text-anchor="middle" style="fill:#fff;font-size:11px;font-weight:600">${n === 1 ? "s" : n}</text></svg>`;
  const hh = Math.round(Math.min(150, 14 + 9.5 * Math.log2(Math.max(n, 1))));
  const dots = n <= 64 ? Math.min(n, 10) : 0;
  return `<svg width="18" height="${hh}"><rect x="1" y="0" width="16" height="${hh}" rx="5" fill="${color}" opacity="0.8"/>
    ${dots ? Array.from({ length: dots }, (_, i) => `<circle cx="9" cy="${((i + 0.5) * hh) / dots}" r="2.2" fill="#fff" opacity="0.8"/>`).join("") : ""}</svg>`;
}

const EXPLAIN = {
  Input: () => "One 96×96 RGB frame from the environment: exactly what the policy sees, normalized by preprocess() in models/dataset.py. The policy gets a single frame, so it has no memory of earlier frames (it can't see its own speed or turn rate except through the HUD bars at the bottom).",
  Conv2d: (l) => `Slides ${l.out_channels} learnable filters, each ${l.kernel[0]}×${l.kernel[1]}×${l.in_channels}, across the image. Each filter produces one output channel: a map of where its pattern (a road edge, grass, an obstacle's brown) appears. The same weights are reused at every position, which is why convolutions need so few parameters.${l.stride[0] > 1 ? ` Stride ${l.stride[0]} moves the filter ${l.stride[0]} pixels at a time, shrinking the map ${l.stride[0]}× per side.` : ""}${l.padding[0] ? ` Padding ${l.padding[0]} adds a border of zeros so edge pixels are covered too.` : ""}`,
  MaxPool2d: (l) => `Keeps only the strongest response in each ${l.kernel[0]}×${l.kernel[1]} window, so each map shrinks ${l.stride[0]}× per side while the channels stay. Nothing to learn here: it cheaply cuts computation and makes features a little tolerant to small shifts.`,
  AvgPool2d: (l) => `Averages each ${l.kernel[0]}×${l.kernel[1]} window, shrinking each map ${l.stride[0]}× per side. No weights.`,
  Flatten: (l) => `Unrolls the ${shapeStr(l.in_shape)} feature maps into one list of ${l.out_shape?.[0]?.toLocaleString()} numbers so dense layers can use them. Spatial layout is now implicit: the next layer has to learn which position each number came from, and that's why it has so many weights.`,
  Linear: (l, isLast) => isLast
    ? `The output layer: a weighted sum of the ${l.in_features.toLocaleString()} features plus a bias, giving ${l.out_features === 1 ? "one number, the steering command. Training pushes it toward the human's steering with MSE; at drive time it's clipped to [-1, 1] (model_testing/watch.py: act)" : `${l.out_features} outputs`}.`
    : `Fully connected: each of the ${l.out_features.toLocaleString()} outputs is a weighted sum of all ${l.in_features.toLocaleString()} inputs plus a bias. Here the network combines the detected features into a decision.`,
  ReLU: () => "max(0, x) zeroes out negative values. Without a nonlinearity like this between layers, any stack of layers would collapse into a single linear function.",
  Dropout: (l) => `During training, randomly zeroes ${l.p != null ? Math.round(l.p * 100) + "% of" : "some"} activations so the network can't rely on any single unit. Does nothing at evaluation time.`,
  BatchNorm2d: () => "Normalizes each channel to mean 0 and variance 1 over the batch, then rescales it with 2 learned numbers per channel. Usually makes training faster and more stable.",
  BatchNorm1d: () => "Normalizes each feature over the batch, then rescales it with 2 learned numbers per feature.",
};
const explain = (l, isLast) => (EXPLAIN[l.type] || (() => (l.type in { Tanh: 1, Sigmoid: 1, GELU: 1, SiLU: 1, ELU: 1, LeakyReLU: 1 } ? `${l.type}: a nonlinearity between layers.` : `No explanation for ${l.type} yet.`)))(l, isLast);

function tabArchitecture(run) {
  const arch = run.architecture;
  if (!arch) return `<div class="notice">No model summary in this run.</div>`;
  const stages = stagesOf(arch);
  const sel = Math.min(Number(load("arch." + run.name) ?? 1), stages.length - 1);
  const lastIdx = stages.length - 1;
  const cols = stages.map((st, i) => {
    const color = st.input ? css("--flat") : i === lastIdx ? css("--out") : css(TYPE_COLOR[st.type] || "--flat");
    return `${i ? `<div class="aarrow">→</div>` : ""}<button class="acol ${i === sel ? "on" : ""}" data-stage="${i}">
      <span class="op">${esc(opLabel(st, i === lastIdx))}</span>
      <span class="draw">${drawTensor(st.out_shape, color, i === lastIdx)}</span>
      <span class="shape">${i === lastIdx && st.out_shape?.[0] === 1 ? "steer" : shapeStr(st.out_shape)}</span>
      <span class="pc">${st.input ? "" : st.params ? params(st.params) + " w" : "0 w"}</span>
      <span class="tags">${st.extras.map((e) => `<span class="tag">${esc(e.type.replace("BatchNorm2d", "BN").replace("BatchNorm1d", "BN"))}</span>`).join("")}</span>
    </button>`;
  }).join("");

  const st = stages[sel];
  const facts = st.input
    ? [["Shape", shapeStr(st.out_shape)], ["Values", (st.out_shape || []).reduce((a, b) => a * b, 1).toLocaleString()]]
    : [["Layer", `<span class="mono">${esc(st.path)}</span>`], ["Shape", `<span class="mono">${shapeStr(st.in_shape)} → ${shapeStr(st.layer.out_shape)}</span>`],
       ["Weights", `<span class="mono">${esc(st.formula || "–")}</span>`],
       ...(st.receptive_field ? [["Sees", `${st.receptive_field}×${st.receptive_field} px of the frame (${Math.round((st.receptive_field / arch.input_shape[2]) * 100)}% of its width)`]] : []),
       ["Code", `<span class="mono">${esc(st.type)}(${esc(st.args)})</span>`]];
  const detail = `<div class="card adetail" style="margin-top:12px">
      <div><h4>${esc(opLabel(st, sel === lastIdx))}</h4><p>${esc(explain(st, sel === lastIdx))}</p>
        ${st.receptive_field ? `<p>Each unit of this output depends on a <b>${st.receptive_field}×${st.receptive_field}</b> pixel patch of the input (its receptive field). Deeper layers see larger patches, so they can respond to larger structures like a whole curve or an obstacle with the road around it.</p>` : ""}
        ${st.extras.map((e) => `<div class="extra"><b>then ${esc(e.type)}</b>: ${esc(explain(e))}</div>`).join("")}
      </div>
      <div class="facts">${facts.map(([k, v]) => `<span class="k">${k}</span><span>${v}</span>`).join("")}</div>
    </div>`;

  const wl = arch.layers.filter((l) => l.params);
  const total = arch.total_params || 1;
  const palette = { Conv2d: css("--conv"), Linear: css("--dense"), BatchNorm2d: css("--pool"), BatchNorm1d: css("--pool") };
  const biggest = wl.reduce((a, b) => (b.params > (a?.params || 0) ? b : a), null);
  const convShare = wl.filter((l) => l.type === "Conv2d").reduce((a, l) => a + l.params, 0) / total;
  const wbar = `<div class="wbar">${wl.map((l, i) => `<div style="width:${(l.params / total) * 100}%;background:${palette[l.type] || css("--flat")};opacity:${1 - (i % 2) * 0.25}" data-tip="${esc(`${l.path} (${l.type})\n${l.params.toLocaleString()} weights · ${((l.params / total) * 100).toFixed(2)}%\n${l.formula}`)}"></div>`).join("")}</div>`;
  const wtable = `<table class="t"><thead><tr><th>Layer</th><th>Type</th><th>Formula</th><th>Weights</th><th>Share</th></tr></thead><tbody>
    ${wl.map((l) => `<tr><td class="mono">${esc(l.path)}</td><td style="text-align:left">${esc(l.type)}</td><td class="mono">${esc(l.formula.split(" = ")[0])}</td><td class="num">${l.params.toLocaleString()}</td><td class="num">${((l.params / total) * 100).toFixed(1)}%</td></tr>`).join("")}
    <tr><td><b>Total</b></td><td></td><td></td><td class="num"><b>${arch.total_params.toLocaleString()}</b></td><td class="num">100%</td></tr></tbody></table>`;

  return `<div class="card">
      <div class="cardhead"><h3>Forward pass, left to right</h3><span class="dir">click a layer</span></div>
      <p class="hint">Blocks are drawn to scale: face height ∝ image size, depth ∝ log(channels). Bars are flat feature vectors. Tags are the no-weight layers applied right after.</p>
      <div class="arch">${cols}</div>
    </div>
    ${detail}
    <div class="section-title">Where the weights live</div>
    <div class="card">
      <p class="insight">${biggest ? `<b>${esc(biggest.path)}</b> (${esc(biggest.type)}, ${esc(biggest.formula.split(" = ")[0])}) holds <b>${((biggest.params / total) * 100).toFixed(1)}%</b> of the ${arch.total_params.toLocaleString()} weights; the convolutions together hold ${(convShare * 100).toFixed(1)}%.` : ""}
      ${biggest?.type === "Linear" && biggest.in_features > 1000 ? " Dense layers right after Flatten are expensive: every input pixel-feature connects to every unit. Shrinking the map before flattening (more pooling/stride, or global average pooling) is the usual way to cut this." : ""}</p>
      ${wbar}
      <div class="legend"><span style="--c:${css("--conv")}">convolution</span><span style="--c:${css("--dense")}">dense</span></div>
      <details style="margin-top:10px"><summary class="dir" style="cursor:pointer">Per-layer table</summary><div class="tablewrap" style="margin-top:8px">${wtable}</div></details>
      ${arch.matches_recorded ? "" : `<p class="foot-note">⚠ Parsed total (${arch.total_params.toLocaleString()}) differs from the recorded ${run.policy.parameters?.toLocaleString()}${arch.unknown_layers.length ? `: unknown layer types ${esc(arch.unknown_layers.join(", "))}` : ""}.</p>`}
    </div>`;
}

// ---------- training ----------
function tabTraining(run) {
  const t = run.training;
  if (!t) return `<div class="notice">No training record for this run: it was evaluated from a checkpoint without a <code>models/checkpoints/&lt;name&gt;.json</code> sidecar. Runs evaluated by name (<code>evaluate rollout &lt;name&gt;</code>) after <code>models.train</code> include it.</div>`;
  const hist = t.history || [];
  const bestTest = hist.filter((h) => h.test_loss != null).reduce((a, h) => (!a || h.test_loss < a.test_loss ? h : a), null);
  const kv = [
    ["Optimizer", esc(t.optimizer)], ["Loss", esc(t.model_doc?.match(/\b(MSE|L1|Huber|cross[- ]entropy|NLL)\b/i)?.[0] || "model.loss()")],
    ["Learning rate", `<span class="num">${t.lr}</span>`], ["Batch size", t.batch_size], ["Epochs", t.epochs], ["Init seed", t.seed],
    ["Train data", `${t.train_episodes} episodes · ${t.train_frames?.toLocaleString()} frames` + dagger(t)],
    ["Held out", t.all_data ? "none (all data)" : `${t.test_episodes} episodes` + (t.test_frac != null ? ` (${Math.round(t.test_frac * 100)}%)` : "")],
    ["Dataset", `<span class="mono">${esc(t.data)}</span>`], ["Trained", dateTime(t.trained_at)],
    ["Final train loss", `<span class="num">${sci(t.final_train_loss)}</span>`], ["Final test loss", `<span class="num">${sci(t.final_test_loss)}</span>`],
  ];
  const acc = css("--accent"), hc = css("--human");
  const series = [
    { name: "train", color: acc, points: hist.map((h) => [h.epoch, h.train_loss, `epoch ${h.epoch}\ntrain loss ${sci(h.train_loss)}`]) },
    { name: "test (held-out episodes)", color: hc, points: hist.map((h) => [h.epoch, h.test_loss, `epoch ${h.epoch}\ntest loss ${sci(h.test_loss)}`]) },
  ];
  const last = hist[hist.length - 1];
  const gap = last?.test_loss != null ? last.test_loss / last.train_loss : null;
  return `<div class="kv">${kv.map(([k, v]) => `<div><div class="k">${k}</div><div class="v">${v}</div></div>`).join("")}</div>
    ${t.model_doc ? `<p class="foot-note">${esc(t.model)}: ${esc(t.model_doc)}</p>` : ""}
    <div class="card" style="margin-top:18px">
      <div class="cardhead"><h3>Loss per epoch</h3><button class="toggle" id="logtoggle">${state.lossLog ? "log scale" : "linear scale"}</button></div>
      <p class="hint">Mean squared error between predicted and human steering. Train loss is averaged over the epoch's batches (while the weights are changing); test loss is measured after the epoch on the held-out episodes.
      ${bestTest ? ` Lowest test loss: <b>${sci(bestTest.test_loss)}</b> at epoch ${bestTest.epoch}.` : ""}${gap ? ` Final test/train ratio ${gap.toFixed(2)}${gap > 1.3 ? ": overfitting starts to show" : ": no sign of overfitting"}.` : ""}</p>
      ${lineChart({ series, w: 1000, h: 300, log: state.lossLog, xLabel: "epoch", yFmt: (v) => v.toExponential(0) })}
      <div class="legend">${series.map((s) => `<span style="--c:${s.color}">${s.name}</span>`).join("")}</div>
    </div>`;
}

// ---------- evaluation ----------
function tabEvaluation(run) {
  const hum = human(), prev = prevOf(run), defs = metricDefs();
  const isHuman = run.kind === "human";
  const cards = defs.map((d) => {
    const cur = run.metrics?.[d.key];
    if (!cur) return "";
    const p = prev?.metrics?.[d.key], hm = isHuman ? null : hum?.metrics?.[d.key];
    const v = verdict(d, cur.mean, p?.mean, hm?.mean);
    return `<div class="mcard">
      <div class="top"><span class="name">${esc(d.label)}</span><span class="dir">${dirLabel(d)}</span></div>
      <div class="big num">${fmt(d, cur.mean)}</div>
      <span class="ci num">95% CI ${fmt(d, cur.low)} – ${fmt(d, cur.high)} · n=${cur.n}</span>
      ${ciStrip(d, cur, p, hm)}
      <div class="cmp">${p ? `<span class="delta ${v > 0 ? "good" : v < 0 ? "bad" : "same"}">${v > 0 ? "▲" : v < 0 ? "▼" : "■"} ${fmtDelta(d, cur.mean - p.mean)} vs #${iterOf(prev)}</span>` : ""}${hm ? `<span class="hum">human ${fmt(d, hm.mean)}</span>` : ""}${d.key === "first_offroad_step" && cur.never_left != null ? `<span>${cur.never_left}/${cur.n} never left the road</span>` : ""}</div>
      <div class="desc">${esc(d.desc)}</div>
    </div>`;
  }).join("");

  const sh = run.steer_hist, hsh = hum?.steer_hist;
  const norm = (c) => { const n = c.reduce((a, b) => a + b, 0) || 1; return c.map((x) => x / n); };
  const steer = sh ? histChart({
    edges: sh.edges, xFmt: (v) => (Math.abs(v) < 1e-9 ? 0 : v).toFixed(1),
    series: [{ name: run.kind === "human" ? "human" : run.name, color: isHuman ? css("--human") : css("--accent"), values: norm(sh.counts) },
      ...(!isHuman && hsh ? [{ name: "human", color: css("--human"), values: norm(hsh.counts) }] : [])],
  }) : "";
  const dEdges = Array.from({ length: 33 }, (_, i) => -8 + i * 0.5);
  const dobs = histChart({
    edges: dEdges, xFmt: (v) => v, band: [-2.6, 2.6, "hit zone"],
    series: [{ name: isHuman ? "human" : run.name, color: isHuman ? css("--human") : css("--accent"), values: binValues(run.d_obs, dEdges) },
      ...(!isHuman && hum ? [{ name: "human", color: css("--human"), values: binValues(hum.d_obs, dEdges) }] : [])],
  });
  const legend = `<div class="legend"><span style="--c:${isHuman ? css("--human") : css("--accent")}">${isHuman ? "human" : esc(run.name)}</span>${!isHuman && hum ? `<span style="--c:${css("--human")}">human (outline)</span>` : ""}</div>`;

  const strip = run.episodes.map((e) => `<div style="background:${END_COLORS[e.end_reason] || "#999"}" data-tip="${esc(`seed ${e.seed}: ${END_LABELS[e.end_reason] || e.end_reason}\n${e.steps} steps · ${Math.round(e.tiles_frac * 100)}% of track\n${e.hits} hit · ${e.left} left · ${e.right} right${e.off_road ? ` · ${e.off_road} off road` : ""}\n${e.left_road ? `left the road at step ${e.first_offroad_step}` : "never left the road"}`)}">${e.hits ? "×".repeat(Math.min(e.hits, 3)) : ""}</div>`).join("");
  const ev = run.eval || {};
  return `<div class="grid g4">${cards}</div>
    <div class="section-title">Episodes</div>
    <div class="grid g2">
      <div class="card"><h3>How episodes ended</h3><p class="hint">${run.episodes.length} episodes, one lap attempt each.</p>${stackBar(run.end_reasons || {}, END_COLORS, END_LABELS)}</div>
      <div class="card"><h3>Obstacle outcomes</h3><p class="hint">Every obstacle on every track: passed left/right, hit, passed while off road, or never reached.</p>${stackBar(run.obstacle_outcomes || {}, OUTCOME_COLORS, { not_reached: "not reached", off_road: "off road" })}</div>
    </div>
    <div class="card" style="margin-top:14px"><h3>Every episode</h3><p class="hint">One square per ${isHuman ? "demo" : "seed"}, colored by how it ended; × marks obstacle hits. Hover for details.</p><div class="strip">${strip}</div></div>
    <div class="section-title">Behavior</div>
    <div class="grid g2">
      <div class="card"><h3>Steering distribution</h3><p class="hint">Share of steps at each steering command (−1 full left … +1 full right).</p>${steer}${legend}</div>
      <div class="card"><h3>Offset when passing an obstacle</h3><p class="hint">Car's sideways distance from each obstacle's center as it passes (+ = left). Inside the shaded zone is a hit.</p>${dobs}${legend}</div>
    </div>
    <p class="foot-note">${esc(ev.env_id || "")} · target speed ${ev.target_speed ?? "?"} · ${ev.num_obstacles ?? "?"} obstacles of size ${ev.obstacle_size ?? "?"} · max ${ev.max_episode_steps ?? "?"} steps${run.code?.commit ? ` · code ${esc(run.code.commit.slice(0, 7))}${run.code.dirty ? " (uncommitted changes)" : ""}` : ""}</p>`;
}

// ---------- routing + refresh ----------
function parseRoute() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  if (parts[0] === "run" && parts[1]) return { view: "run", run: parts[1], tab: parts[2] || "overview" };
  return { view: "progress" };
}

function render() {
  if (!state.data) return;
  const route = parseRoute();
  let html;
  if (route.view === "run") {
    const run = runs().find((r) => r.name === route.run);
    if (!run) html = `<div class="notice">No run named <code>${esc(route.run)}</code> in <code>evals/</code>. <a href="#/progress"><b>Back to progress</b></a></div>`;
    else {
      if (run.kind === "model" && run.split !== state.split && (run.split === "dev" || run.split === "test")) state.split = run.split;
      html = viewRun(run, route.tab);
    }
  } else html = viewProgress();
  renderSidebar(route);
  const y = window.scrollY;
  $main.innerHTML = html;
  if (route.keep) window.scrollTo(0, y);

  $main.querySelectorAll("[data-href]").forEach((el) => el.addEventListener("click", () => { location.hash = el.dataset.href; }));
  $main.querySelectorAll("[data-stage]").forEach((el) => el.addEventListener("click", () => {
    save("arch." + route.run, el.dataset.stage);
    const y2 = window.scrollY; render(); window.scrollTo(0, y2);
  }));
  const lt = document.getElementById("logtoggle");
  if (lt) lt.addEventListener("click", () => { state.lossLog = !state.lossLog; const y2 = window.scrollY; render(); window.scrollTo(0, y2); });
  document.title = route.view === "run" ? `${route.run} · Policy Dashboard` : "Policy Dashboard";
}

async function refresh(initial = false) {
  try {
    const res = await fetch("/api/runs", { cache: "no-store" });
    const data = await res.json();
    state.updated = new Date();
    const sig = JSON.stringify([data.runs.map((r) => [r.name, r.created, r.gif]), data.status, data.warnings]);
    if (initial || sig !== state.sig) {
      state.sig = sig; state.data = data;
      const y = window.scrollY; render(); if (!initial) window.scrollTo(0, y);
    } else renderSidebar(parseRoute());
  } catch (e) {
    if (initial) $main.innerHTML = `<div class="notice">Couldn't load <code>/api/runs</code>. Start the server from the repo root: <code>.venv/bin/python -m dashboard.serve</code></div>`;
  }
}

window.addEventListener("hashchange", () => { render(); window.scrollTo(0, 0); });
window.addEventListener("focus", () => refresh());
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, 15000);  // new rollouts appear without a reload

// Tooltips for any element with data-tip.
const $tip = document.getElementById("tip");
document.addEventListener("mouseover", (e) => {
  const t = e.target.closest?.("[data-tip]");
  if (!t) { $tip.hidden = true; return; }
  $tip.textContent = t.getAttribute("data-tip"); $tip.hidden = false;
});
document.addEventListener("mousemove", (e) => {
  if ($tip.hidden) return;
  const r = $tip.getBoundingClientRect();
  const x = Math.min(e.clientX + 14, window.innerWidth - r.width - 8), y = e.clientY + 16 + r.height > window.innerHeight ? e.clientY - r.height - 10 : e.clientY + 16;
  $tip.style.left = x + "px"; $tip.style.top = y + "px";
});

refresh(true);
