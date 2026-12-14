// Inventory Agent Platform dashboard. Plain JS + Plotly (bundled), no build step.
// Pages: overview, product, models, runs, about. Chat: "Ask the inventory agent".
"use strict";

const STORE_COLORS = { CA_1: "#2a78d6", CA_2: "#1baf7a", CA_3: "#eb6834", CA_4: "#6250d6" };
const SUPPLIER_COLORS = { domestic: "#6250d6", offshore: "#eda100" };
const HORIZON_COLORS = { "1-7 days": "#2a78d6", "8-14 days": "#4f8fdc", "15-28 days": "#9ec5f0" };
const STATE_COLORS = { success: "#1d7a46", failed: "#b42318", upstream_failed: "#eda100", skipped: "#c9ccd1" };
const NEUTRAL = "#c9ccd1", GRID = "#ececea", INK = "#0b0b0b", MUTED = "#6b6a66";
const ACTIONS = ["Do nothing", "Small domestic order", "Medium domestic order", "Large domestic order",
  "Small offshore order", "Medium offshore order", "Large offshore order"];
const DAG_LABELS = { daily_batch_pipeline: "Daily batch", inventory_agent_pipeline: "Forecast + DQN + briefing",
  model_monitoring: "Monitoring", demand_model_training: "Retraining", history_backfill: "History load" };

const S = { meta: null, view: "overview", cache: {}, product: { store: "CA_1", item: null, items: [] },
  runs: { dag: "daily_batch_pipeline", days: 14, run: null }, chat: { history: [], busy: false } };

// ------------------------------------------------------------------ helpers
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => (v == null || !isFinite(v) ? "–" : (v * 100).toFixed(d) + "%");
const num = (v, d = 0) => (v == null || !isFinite(v) ? "–" : Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d }));
const money = (v) => (v == null ? "–" : "$" + num(v, 0));
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const sum = (a) => a.reduce((x, y) => x + (Number(y) || 0), 0);
const groupBy = (rows, key) => rows.reduce((m, r) => ((m[r[key]] = m[r[key]] || []).push(r), m), {});
const dayName = (iso) => new Date(iso + "T00:00:00").toLocaleDateString(undefined, { weekday: "long", year: "numeric", month: "long", day: "numeric" });
const shortDate = (iso) => new Date(iso.slice(0, 10) + "T00:00:00").toLocaleDateString(undefined, { month: "short", day: "numeric" });
const timeOf = (iso) => (iso ? new Date(iso).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "–");
const mins = (s) => (s == null ? "–" : s < 90 ? `${Math.round(s)}s` : `${(s / 60).toFixed(1)} min`);
const tag = (cls, text) => `<span class="st ${esc(cls)}">${esc(text ?? cls)}</span>`;
function toast(msg) { const t = $("#toast"); t.textContent = msg; t.classList.add("on"); setTimeout(() => t.classList.remove("on"), 2200); }

async function api(path, body) {
  const opts = body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {};
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({ error: `Server error (${r.status})` }));
  if (!r.ok) throw new Error(j.error || `Request failed (${r.status})`);
  return j;
}
async function cachedApi(path) {
  if (!S.cache[path]) S.cache[path] = api(path).catch((e) => { delete S.cache[path]; throw e; });
  return S.cache[path];
}

// ------------------------------------------------------------------ plotly
const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d", "toggleSpikelines"],
  toImageButtonOptions: { format: "png", scale: 3, filename: "inventory_agent_platform" } };
function layout(titleText, { height = 320, legend = true, ...rest } = {}) {
  const extra = legend ? 30 : 0;
  return Object.assign({
    height: height + extra,
    margin: { l: 56, r: 16, t: 44 + extra, b: 40 },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: "Inter, ui-sans-serif, system-ui, sans-serif", size: 12, color: INK },
    title: { text: titleText, x: 0, xanchor: "left", y: 1, yref: "container", yanchor: "top", pad: { t: 10, l: 2 }, font: { size: 14.5 } },
    showlegend: legend,
    legend: { orientation: "h", x: 0, y: 1.0, yanchor: "bottom", font: { color: MUTED, size: 12 } },
    hoverlabel: { font: { size: 12 }, bgcolor: "#fff", bordercolor: GRID },
    xaxis: { showgrid: false, linecolor: GRID, tickfont: { color: MUTED }, automargin: true },
    yaxis: { gridcolor: GRID, zeroline: false, tickfont: { color: MUTED }, automargin: true },
    bargap: 0.28, bargroupgap: 0.08,
  }, rest);
}
function plot(id, traces, lay) { if (window.Plotly) Plotly.react(id, traces, lay, CONFIG); }
function emptyChart(id, titleText, msg) {
  plot(id, [], layout(titleText, { height: 200, legend: false, xaxis: { visible: false }, yaxis: { visible: false },
    annotations: [{ text: msg, showarrow: false, font: { color: MUTED, size: 13 }, xref: "paper", yref: "paper", x: 0.5, y: 0.5 }] }));
}
function kpi(label, value, sub = "", tone = "") {
  return `<div class="kpi"><div class="label">${esc(label)}</div><div class="value ${tone}">${value}</div><div class="kpi-sub">${sub}</div></div>`;
}
function table(el, cols, rows, { rowClass } = {}) {
  el.innerHTML = `<thead><tr>${cols.map((c) => `<th class="${c.l ? "l" : ""}">${esc(c.label)}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map((r, i) => `<tr data-i="${i}" class="${rowClass ? rowClass(r) : ""}">${cols.map((c) =>
      `<td class="${c.l ? "l" : ""}">${c.html ? c.html(r) : esc(c.fmt ? c.fmt(r[c.key]) : r[c.key])}</td>`).join("")}</tr>`).join("")}</tbody>`;
}
function md(text) {
  const lines = esc(text).split(/\n/);
  let html = "", list = null, para = [];
  const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/(^|[^*])\*(?!\s)(.+?)\*(?!\*)/g, "$1<i>$2</i>").replace(/`([^`]+)`/g, "<code>$1</code>");
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  const flush = () => { if (para.length) { html += `<p>${inline(para.join(" "))}</p>`; para = []; } };
  for (const raw of lines) {
    const line = raw.trim();
    const ul = line.match(/^[-*•]\s+(.*)/), ol = line.match(/^\d+[.)]\s+(.*)/);
    if (ul || ol) {
      flush();
      const kind = ul ? "ul" : "ol";
      if (list !== kind) { close(); html += `<${kind}>`; list = kind; }
      html += `<li>${inline((ul || ol)[1])}</li>`;
    } else if (!line) { flush(); close(); }
    else if (/^#{1,4}\s/.test(line)) { flush(); close(); html += `<p><b>${inline(line.replace(/^#+\s*/, ""))}</b></p>`; }
    else { close(); para.push(line); }
  }
  flush(); close();
  return html;
}
function showError(id, e) { const el = $(id); if (!el) return toast(e.message); el.hidden = false; el.textContent = e.message; }

// ================================================================== OVERVIEW
async function renderOverview() {
  let o;
  try { o = await cachedApi("/api/overview"); } catch (e) { return showError("#o-error", e); }
  if (!o.as_of) { $("#o-title").textContent = "No data yet"; return; }
  S.overview = o;
  const byDay = groupBy(o.store_days, "sale_date");
  const days = Object.keys(byDay).sort();
  const last = byDay[o.as_of] || [], prev7 = days.slice(-8, -1).map((d) => byDay[d]);
  const units = sum(last.map((r) => r.total_units)), revenue = sum(last.map((r) => r.total_revenue));
  const avgRev = prev7.length ? sum(prev7.map((rows) => sum(rows.map((r) => r.total_revenue)))) / prev7.length : null;
  const inv = groupBy(o.inventory, "as_of_date"), invDays = Object.keys(inv).sort(), invLast = inv[invDays[invDays.length - 1]] || [];
  const fill = (rows) => { const d = sum(rows.map((r) => r.demand)); return d ? sum(rows.map((r) => r.sold)) / d : null; };
  const dec = groupBy(o.decisions, "as_of_date"), decDays = Object.keys(dec).sort(), decLast = dec[decDays[decDays.length - 1]] || [];
  const orders = sum(decLast.map((r) => r.orders)), orderUnits = sum(decLast.map((r) => r.units)), guard = sum(decLast.map((r) => r.guard_changed));
  const dqPass = o.dq.PASS || 0, dqTotal = sum(Object.values(o.dq));

  $("#o-title").textContent = dayName(o.as_of);
  $("#o-eyebrow").textContent = `Replayed business day · ${o.as_of}`;
  const chip = (cls, text) => `<span class="${cls}">${esc(text)}</span>`;
  $("#o-chips").innerHTML = [
    dqTotal ? chip(dqPass === dqTotal ? "ok" : "bad", `Data quality ${dqPass}/${dqTotal} checks passed`) : chip("", "No quality checks for this day"),
    chip("", `Forecast model ${S.meta.champion} (champion)`),
    chip(o.drift_status === "OK" ? "ok" : o.drift_status === "ALERT" ? "bad" : "warn", `Drift ${o.drift_status}`),
    chip("", `${S.meta.stores.length} stores · 500 items`),
  ].join("");
  $("#o-side").innerHTML = `<div><b>${num(units)}</b><span>units sold</span></div><div><b>${money(revenue)}</b><span>revenue</span></div>`;
  $("#o-kpis").innerHTML = [
    kpi("Revenue", money(revenue), avgRev ? `${revenue >= avgRev ? "▲" : "▼"} ${pct(Math.abs(revenue / avgRev - 1))} vs 7-day average` : ""),
    kpi("Fill rate", pct(fill(invLast)), `${num(sum(invLast.map((r) => r.lost)))} units of lost sales`, fill(invLast) >= 0.95 ? "good" : "bad"),
    kpi("Orders placed", num(orders), `${num(orderUnits)} units · guard stepped in ${num(guard)}×`),
    kpi("Items out of stock", num(sum(invLast.map((r) => r.stockouts))), `of ${num(sum(invLast.map((r) => r.items)))} store-items simulated`),
  ].join("");

  // briefing + live
  if (o.briefing) {
    $("#o-briefing").innerHTML = md(o.briefing.briefing || "");
    $("#o-briefing-meta").textContent = `Written by the agent · ${timeOf(o.briefing.generated_at)}`;
  } else $("#o-briefing").innerHTML = `<p class="muted">No briefing yet for this day.</p>`;
  if (o.live && o.live.length) {
    $("#o-live-meta").textContent = `Sales on ${o.live[0].sale_date} so far`;
    $("#o-live").innerHTML = `<div class="live-grid">${o.live.map((r) =>
      `<div><span>${esc(r.store_id)}</span><b>${num(r.units)} units</b><span>${num(r.transactions)} transactions · ${money(r.revenue)} · last sale ${esc((r.last_sale_local || "").slice(11, 16))} store time</span></div>`).join("")}</div>`;
  } else $("#o-live").innerHTML = `<p class="muted">The POS simulator hasn't streamed today yet (<code>make stream</code>).</p>`;

  // charts
  const stores = S.meta.stores;
  plot("c-o-sales", stores.map((s) => {
    const rows = o.store_days.filter((r) => r.store_id === s);
    return { x: rows.map((r) => r.sale_date), y: rows.map((r) => r.total_revenue), name: s, mode: "lines",
      line: { color: STORE_COLORS[s] || NEUTRAL, width: 2 }, hovertemplate: `${s} %{x}<br>$%{y:,.0f}<extra></extra>` };
  }).concat([{ x: o.store_days.filter((r) => r.is_event_day && r.store_id === stores[0]).map((r) => r.sale_date),
    y: o.store_days.filter((r) => r.is_event_day && r.store_id === stores[0]).map(() => 0), mode: "markers", name: "Event day",
    marker: { color: "#0b0b0b", size: 6, symbol: "diamond" }, hovertemplate: "Event day %{x}<extra></extra>" }]),
  layout("Revenue per store, last 90 days", { yaxis: { gridcolor: GRID, tickprefix: "$", rangemode: "tozero" } }));

  plot("c-o-fill", stores.map((s) => {
    const rows = o.inventory.filter((r) => r.store_id === s);
    return { x: rows.map((r) => r.as_of_date), y: rows.map((r) => (r.demand ? r.sold / r.demand : null)), name: s, mode: "lines+markers",
      marker: { size: 4 }, line: { color: STORE_COLORS[s] || NEUTRAL, width: 2 }, hovertemplate: `${s} %{x}<br>%{y:.1%}<extra></extra>` };
  }), layout("Fill rate per store", { yaxis: { gridcolor: GRID, tickformat: ".0%" },
    shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.95, y1: 0.95, line: { color: MUTED, dash: "dot", width: 1 } }] }));

  plot("c-o-orders", ["domestic", "offshore"].map((sup) => {
    const rows = o.decisions.filter((r) => r.supplier === sup);
    return { x: rows.map((r) => r.as_of_date), y: rows.map((r) => r.orders), name: sup, type: "bar", marker: { color: SUPPLIER_COLORS[sup] },
      hovertemplate: `${sup} %{x}<br>%{y} orders<extra></extra>` };
  }), layout("Orders placed per day", { barmode: "stack" }));

  table($("#t-alerts"), [
    { label: "Store", key: "store_id", l: 1 }, { label: "Item", key: "item_id", l: 1 },
    { label: "On hand", key: "on_hand_end", fmt: num }, { label: "On order", key: "on_order_units", fmt: num },
    { label: "Days of cover", key: "days_of_cover", fmt: (v) => num(v, 1) }, { label: "Forecast / day", key: "avg_daily_forecast", fmt: (v) => num(v, 1) },
    { label: "Decision", l: 1, html: (r) => `${esc(r.action)}${r.guard_changed ? ' <span class="st WARN">guard</span>' : ""}` },
    { label: "Units", key: "order_units", fmt: num }, { label: "Supplier", key: "supplier", l: 1 },
  ], o.alerts, { rowClass: (r) => (r.is_stockout ? "hl" : "") });
  $("#t-alerts").onclick = (e) => {
    const tr = e.target.closest("tbody tr"); if (!tr) return;
    const r = o.alerts[+tr.dataset.i]; openProduct(r.store_id, r.item_id);
  };
}

// ================================================================== PRODUCT
async function loadItems() {
  const store = S.product.store;
  $("#p-meta").textContent = "Loading items…";
  try { S.product.items = await cachedApi(`/api/items?store=${encodeURIComponent(store)}`); }
  catch (e) { $("#p-meta").textContent = e.message; return; }
  renderItemList();
  if (!S.product.item && S.product.items.length) selectItem(S.product.items[0].item_id);
}
function renderItemList() {
  const q = $("#p-q").value.trim().toUpperCase();
  const rows = S.product.items.filter((r) => !q || r.item_id.includes(q));
  $("#p-meta").textContent = `${rows.length} of ${S.product.items.length} items at ${S.product.store}`;
  $("#p-list").innerHTML = rows.slice(0, 400).map((r) =>
    `<li data-id="${esc(r.item_id)}" class="${r.item_id === S.product.item ? "sel" : ""}"><span class="pid">${esc(r.item_id)}</span><span class="avg">${num(r.avg_units, 1)}/day</span></li>`).join("");
}
function selectItem(item) {
  S.product.item = item;
  $$("#p-list li").forEach((li) => li.classList.toggle("sel", li.dataset.id === item));
  writeHash();
  renderProduct();
}
function openProduct(store, item) {
  S.product.store = store; S.product.item = item; $("#p-store").value = store; $("#p-q").value = "";
  showView("product");
  loadItems();
  renderProduct();
}
async function renderProduct() {
  const { store, item } = S.product;
  if (!item) return;
  $("#p-loading").classList.add("on"); $("#p-error").hidden = true;
  let p;
  try { p = await cachedApi(`/api/product?store=${encodeURIComponent(store)}&item=${encodeURIComponent(item)}`); }
  catch (e) { $("#p-loading").classList.remove("on"); return showError("#p-error", e); }
  $("#p-loading").classList.remove("on");
  if (S.product.item !== item) return;  // a newer click won
  S.productData = p;
  const inv = p.inventory[p.inventory.length - 1] || {}, dec = p.decisions[p.decisions.length - 1] || null;
  const fc = p.forecast, fcWeek = sum(fc.slice(0, 7).map((r) => r.forecast_units));
  const sales28 = p.sales.slice(-28), avg28 = sum(sales28.map((r) => r.units)) / Math.max(sales28.length, 1);
  $("#p-eyebrow").textContent = `${p.store_id} · ${p.info.dept_id || ""} · as of ${p.as_of}`;
  $("#p-title").textContent = p.item_id;
  $("#p-chips").innerHTML = [
    `<span>Price $${num(p.info.current_avg_price, 2)}</span>`,
    fc.length ? `<span>Forecast: ${esc(fc[0].method)} · ${esc(fc[0].model_version)}</span>` : "",
    dec ? `<span class="${dec.guard_changed ? "warn" : "ok"}">${dec.guard_changed ? "Guard changed today's decision" : "Network's choice kept"}</span>` : "",
  ].join("");
  $("#p-side").innerHTML = `<div><b>${num(avg28, 1)}</b><span>units/day, last 28 days</span></div><div><b>${num(fcWeek, 0)}</b><span>forecast next 7 days</span></div>`;
  $("#p-kpis").innerHTML = [
    kpi("On hand", num(inv.on_hand_end), `${num(inv.on_order_units)} on order${inv.overdue_units ? ` (${num(inv.overdue_units)} overdue)` : ""}`),
    kpi("Days of cover", num(inv.days_of_cover, 1), `at ${num(inv.avg_daily_forecast, 1)} units/day forecast`, inv.days_of_cover < 3 ? "bad" : ""),
    kpi("Lost sales (30 days)", num(sum(p.inventory.slice(-30).map((r) => r.lost_sales_units))), `${num(sum(p.inventory.slice(-30).map((r) => r.is_stockout ? 1 : 0)))} stockout days`),
    kpi("Today's order", dec ? (dec.order_units ? num(dec.order_units) : "None") : "–", dec ? esc(dec.action) : ""),
  ].join("");

  // decision card + Q-values
  if (dec) {
    $("#p-reco").innerHTML = `<div class="label">Today's decision · DQN + guards</div><div class="big">${esc(dec.action)}</div>
      <div class="units">${dec.order_units ? `${num(dec.order_units)} units from the ${esc(dec.supplier)} supplier` : "No order today"}</div>
      <div class="facts"><div><b>${num(dec.on_hand)}</b><span>on hand</span></div><div><b>${num(dec.on_order)}</b><span>on order</span></div><div><b>${esc(dec.baseline_units ? num(dec.baseline_units) : "0")}</b><span>baseline rule would order</span></div></div>
      <div class="guard-note ${dec.guard_changed || dec.overstock_rule ? "on" : "off"}">${dec.guard_changed || dec.overstock_rule
        ? `<b>Changed by ${dec.overstock_rule ? "the overstock rule" : "the lead-time guard"}.</b> The network chose <i>${esc(dec.network_action)}</i>. ${esc(dec.guard_reasons || "")}`
        : `<b>No guard needed.</b> The network's top choice was allowed.`}</div>`;
    if (dec.q_values) {
      const blocked = (a) => dec.guard_changed && ACTIONS[a] === dec.network_action;
      plot("c-p-q", [{ type: "bar", orientation: "h", y: ACTIONS, x: dec.q_values,
        marker: { color: ACTIONS.map((a, i) => (a === dec.action ? "#2a78d6" : blocked(i) ? NEUTRAL : "#9ec5f0")) },
        hovertemplate: "%{y}: %{x:.2f}<extra></extra>" }],
      layout("Q-values for today", { legend: false, height: 280, margin: { l: 170, r: 16, t: 44, b: 40 }, yaxis: { autorange: "reversed", tickfont: { color: MUTED } } }));
    } else emptyChart("c-p-q", "Q-values for today", "Not recorded");
  } else {
    $("#p-reco").innerHTML = `<p class="muted">No decision for this item yet.</p>`;
    emptyChart("c-p-q", "Q-values for today", "No decision yet");
  }

  // demand + forecast
  const ev = p.sales.filter((r) => r.is_event_day);
  plot("c-p-demand", [
    { x: p.sales.map((r) => r.sale_date), y: p.sales.map((r) => r.units), name: "Units sold", type: "bar", marker: { color: "#9ec5f0" }, hovertemplate: "%{x}<br>%{y} units<extra></extra>" },
    { x: fc.map((r) => r.forecast_date), y: fc.map((r) => r.forecast_units), name: "Forecast (28 days)", mode: "lines", line: { color: "#eb6834", width: 2.5 }, hovertemplate: "%{x}<br>%{y:.1f} forecast<extra></extra>" },
    { x: ev.map((r) => r.sale_date), y: ev.map((r) => r.units), name: "Event day", mode: "markers", marker: { color: INK, size: 6, symbol: "diamond" }, hovertemplate: "Event day %{x}<extra></extra>" },
  ], layout("Sales and forecast", { shapes: [{ type: "line", x0: p.as_of, x1: p.as_of, yref: "paper", y0: 0, y1: 1, line: { color: MUTED, dash: "dot", width: 1 } }] }));
  const sel = p.selection;
  $("#cap-p-demand").innerHTML = sel
    ? `The forecast method is picked per item by back-test WAPE over the previous 28 days: LightGBM <b>${pct(sel.wape_lightgbm, 0)}</b>, weekday profile <b>${pct(sel.wape_weekday_profile, 0)}</b>, moving average <b>${pct(sel.wape_moving_average, 0)}</b> → <b>${esc(sel.method)}</b>.`
    : "Bars: daily units sold (gold fct_daily_sales). Line: the latest 28-day forecast.";

  // stock
  plot("c-p-stock", [
    { x: p.inventory.map((r) => r.as_of_date), y: p.inventory.map((r) => r.on_hand_end), name: "On hand (end of day)", mode: "lines", line: { color: "#2a78d6", width: 2.5 }, fill: "tozeroy", fillcolor: "rgba(42,120,214,.08)" },
    { x: p.inventory.map((r) => r.as_of_date), y: p.inventory.map((r) => r.on_order_units), name: "On order", mode: "lines", line: { color: "#6250d6", dash: "dot", width: 2 } },
    { x: p.inventory.map((r) => r.as_of_date), y: p.inventory.map((r) => r.lost_sales_units), name: "Lost sales", type: "bar", marker: { color: "#e34948" } },
  ], layout("Stock, orders and lost sales"));

  table($("#t-decisions"), [
    { label: "Day", key: "as_of_date", l: 1 }, { label: "On hand", key: "on_hand", fmt: num }, { label: "On order", key: "on_order", fmt: num },
    { label: "Network wanted", key: "network_action", l: 1 }, { label: "Decision", key: "action", l: 1 }, { label: "Units", key: "order_units", fmt: num },
    { label: "Supplier", key: "supplier", l: 1, fmt: (v) => v || "–" }, { label: "Baseline", l: 1, html: (r) => `${esc(r.baseline_action || "–")}${r.baseline_units ? ` (${num(r.baseline_units)})` : ""}` },
    { label: "Why changed", key: "guard_reasons", l: 1, fmt: (v) => v || "" },
  ], [...p.decisions].reverse(), { rowClass: (r) => (r.guard_changed || r.overstock_rule ? "guard" : "") });
  if (!$("#chat").hidden) chatRefresh();
}

// ================================================================== MODELS
async function renderModels() {
  let m;
  try { m = await cachedApi("/api/models"); } catch (e) { return toast(e.message); }
  S.models = m;
  const champ = m.evaluations.find((e) => e.role === "challenger" && e.promoted);
  const champRow = m.evaluations.find((e) => e.version === m.champion);
  const acc = m.accuracy.filter((a) => a.horizon === "1-7 days"), accLast = acc.slice(-7);
  const liveW = accLast.length ? sum(accLast.map((a) => a.wape)) / accLast.length : null;
  const evalPass = m.evals.length ? m.evals.filter((e) => e.passed).length / m.evals.length : null;
  $("#m-kpis").innerHTML = [
    kpi("Champion", esc(m.champion), champ ? `promoted ${timeOf(champ.evaluated_at)}` : "the original notebook model"),
    kpi("Holdout WAPE", champRow ? pct(champRow.wape) : "–", champRow ? `bias ${champRow.bias >= 0 ? "+" : ""}${pct(champRow.bias)}` : ""),
    kpi("Live WAPE, 1–7 days ahead", pct(liveW), "average of the last 7 days"),
    kpi("Drift", esc(m.drift_status), evalPass != null ? `agent evals ${pct(evalPass, 0)} passed` : "", m.drift_status === "OK" ? "good" : m.drift_status === "ALERT" ? "bad" : ""),
  ].join("");
  table($("#t-evals"), [
    { label: "Evaluated", key: "evaluated_at", l: 1, fmt: timeOf }, { label: "Version", key: "version", l: 1 }, { label: "Role", key: "role", l: 1 },
    { label: "WAPE", key: "wape", fmt: (v) => pct(v) }, { label: "Bias", key: "bias", fmt: (v) => pct(v) },
    { label: "Week 1", key: "wape_week1", fmt: (v) => pct(v) }, { label: "Week 4", key: "wape_week4", fmt: (v) => pct(v) },
    { label: "Promoted", html: (r) => (r.role === "challenger" ? tag(r.promoted ? "yes" : "no", r.promoted ? "yes" : "no") : "") },
    { label: "Why", key: "decision_reason", l: 1 },
  ], m.evaluations, { rowClass: (r) => (r.role === "challenger" && r.promoted ? "hl" : "") });

  if (m.accuracy.length) {
    plot("c-m-acc", Object.keys(HORIZON_COLORS).map((h) => {
      const rows = m.accuracy.filter((a) => a.horizon === h);
      return { x: rows.map((r) => r.as_of_date), y: rows.map((r) => r.wape), name: h, mode: "lines+markers", marker: { size: 4 },
        line: { color: HORIZON_COLORS[h], width: 2 }, customdata: rows.map((r) => r.model_version),
        hovertemplate: `${h} ahead · %{x}<br>WAPE %{y:.1%} · %{customdata}<extra></extra>` };
    }), layout("Live forecast error (WAPE) by horizon", { yaxis: { gridcolor: GRID, tickformat: ".0%" } }));
  } else emptyChart("c-m-acc", "Live forecast error (WAPE) by horizon", "No accuracy measured yet");

  if (m.drift.length) {
    // Three stacked panels sharing one date axis: WAPE ratio, PSI units, PSI prices.
    const metrics = ["forecast_wape_ratio_7d", "psi_units", "psi_sell_price"];
    const names = { forecast_wape_ratio_7d: "WAPE ratio (live ÷ holdout)", psi_units: "PSI: units sold", psi_sell_price: "PSI: prices" };
    const domains = [[0.72, 0.98], [0.37, 0.63], [0.02, 0.28]];
    const traces = [], shapes = [], annotations = [], axes = {};
    metrics.forEach((k, i) => {
      const rows = m.drift.filter((d) => d.metric === k), ax = i ? String(i + 1) : "";
      traces.push({ x: rows.map((r) => r.as_of_date), y: rows.map((r) => r.value), yaxis: "y" + ax, name: names[k], mode: "lines+markers",
        marker: { size: 5, color: rows.map((r) => (r.status === "ALERT" ? "#b42318" : r.status === "WARN" ? "#eda100" : "#1d7a46")) },
        line: { color: "#9ec5f0", width: 2 }, hovertemplate: `${names[k]} %{x}<br>%{y:.3f}<extra></extra>` });
      const top = rows.length ? Math.max(rows[0].alert_threshold * 1.08, ...rows.map((r) => r.value * 1.05)) : 1;
      const bottom = k === "forecast_wape_ratio_7d" ? Math.min(0.8, ...rows.map((r) => r.value * 0.95)) : 0;
      axes["yaxis" + ax] = { domain: domains[i], gridcolor: GRID, zeroline: false, tickfont: { color: MUTED, size: 10 }, range: [bottom, top], nticks: 4 };
      if (rows.length) ["warn_threshold", "alert_threshold"].forEach((t) => shapes.push({ type: "line", xref: "paper", x0: 0, x1: 1, yref: "y" + ax,
        y0: rows[0][t], y1: rows[0][t], line: { color: t === "alert_threshold" ? "#b42318" : "#eda100", dash: "dash", width: 1 } }));
      annotations.push({ text: names[k], xref: "paper", yref: "paper", x: 0, y: domains[i][1] + 0.02, xanchor: "left", yanchor: "bottom",
        showarrow: false, font: { size: 11, color: MUTED } });
    });
    plot("c-m-drift", traces, layout("Drift checks", Object.assign({ height: 400, legend: false, shapes, annotations,
      xaxis: { anchor: "y3", showgrid: false, linecolor: GRID, tickfont: { color: MUTED } },
      margin: { l: 50, r: 16, t: 50, b: 36 } }, axes)));
  } else emptyChart("c-m-drift", "Drift checks", "No drift checks yet");

  if (m.experiments.length) {
    // One column per rule variant, oldest rule first; "Change" compares the
    // newest variant with the one before it (e.g. + gap rule vs distrust only).
    const rank = (v) => (v.startsWith("trust") ? 0 : v.includes("gap") ? 2 : 1);
    const label = (v) => ({ 0: "Trust late orders", 1: "Distrust late orders", 2: "+ Gap rule" })[rank(v)];
    const vs = [...m.experiments].sort((x, y) => rank(x.variant) - rank(y.variant));
    const [a, b] = vs.length > 1 ? vs.slice(-2) : [null, vs[0]];
    const rows = [["Fill rate", "fill_rate", (v) => pct(v, 2)], ["Lost sales (units)", "lost_sales_units", num], ["Stockout item-days", "stockout_item_days", num],
      ["Orders placed", "orders_placed", num], ["Units ordered", "units_ordered", num], ["Average units on hand", "avg_on_hand_units", (v) => num(v, 2)]];
    $("#m-exp-meta").textContent = `${vs[0].days} days · ${vs[0].start_date} to ${vs[0].end_date}`;
    $("#t-exp").innerHTML = `<thead><tr><th class="l">Metric</th>${vs.map((e) => `<th>${esc(label(e.variant))}</th>`).join("")}<th>Change</th></tr></thead><tbody>${rows.map(([lab, k, f]) => {
      // Fill rate is already a rate: show the change in percentage points.
      const ch = !(a && b && a[k]) ? "–" : k === "fill_rate" ? `${b[k] >= a[k] ? "+" : ""}${num((b[k] - a[k]) * 100, 2)} pts`
        : `${b[k] >= a[k] ? "+" : ""}${pct(b[k] / a[k] - 1)}`;
      return `<tr><td class="l">${lab}</td>${vs.map((e) => `<td>${f(e[k])}</td>`).join("")}<td>${ch}</td></tr>`;
    }).join("")}</tbody>`;
  } else $("#t-exp").innerHTML = `<tbody><tr><td class="l muted">Run <code>make compare-guard</code> to fill this in.</td></tr></tbody>`;

  if (m.evals.length) {
    $("#m-eval-meta").textContent = `${m.evals.filter((e) => e.passed).length}/${m.evals.length} passed · ${m.evals[0].model} · ${timeOf(m.evals[0].run_at)}`;
    table($("#t-agent-evals"), [{ label: "Case", key: "case_id", l: 1 }, { label: "Category", key: "category", l: 1 },
      { label: "Result", html: (r) => tag(r.passed ? "PASS" : "FAIL") }, { label: "Judge", key: "judge_score", fmt: (v) => (v == null ? "–" : `${Math.round(v * 5)}/5`) },
      { label: "Seconds", key: "latency_seconds", fmt: (v) => num(v, 1) }], m.evals);
  } else $("#t-agent-evals").innerHTML = `<tbody><tr><td class="l muted">Run <code>make eval-live</code> with BigQuery output to fill this in.</td></tr></tbody>`;
  if (!$("#chat").hidden) chatRefresh();
}

// ================================================================== PIPELINE RUNS
async function renderRuns() {
  let r;
  try { r = await cachedApi(`/api/runs?days=${S.runs.days}`); } catch (e) { return toast(e.message); }
  S.runsData = r;
  const dags = [...new Set(r.runs.map((x) => x.dag_id))];
  const order = Object.keys(DAG_LABELS).filter((d) => dags.includes(d));
  if (!order.includes(S.runs.dag) && order.length) S.runs.dag = order[0];
  $("#r-dag").innerHTML = order.map((d) => `<option value="${d}" ${d === S.runs.dag ? "selected" : ""}>${esc(DAG_LABELS[d])} (${d})</option>`).join("");
  const week = r.runs.filter((x) => Date.now() - new Date(x.start_time) < 7 * 864e5);
  const failed = r.runs.filter((x) => x.state === "failed");
  const batch = r.runs.filter((x) => x.dag_id === "daily_batch_pipeline" && x.state === "success");
  $("#r-kpis").innerHTML = [
    kpi("Runs, last 7 days", num(week.length), (() => { const n = new Set(week.map((x) => x.start_time.slice(0, 10))).size; return `${num(n)} day${n === 1 ? "" : "s"} with Airflow running`; })()),
    kpi("Succeeded", pct(week.length ? week.filter((x) => x.state === "success").length / week.length : null, 0), `${num(week.filter((x) => x.state === "failed").length)} failed`),
    kpi("Daily batch", batch.length ? mins(sum(batch.map((x) => x.duration_seconds)) / batch.length) : "–", "average duration"),
    kpi("Last failure", failed.length ? shortDate(failed[failed.length - 1].start_time) : "None", failed.length ? esc(DAG_LABELS[failed[failed.length - 1].dag_id] || "") : "in this window", failed.length ? "" : "good"),
  ].join("");
  if (!r.runs.length) {
    $("#r-grid").innerHTML = `<p class="muted">No run history yet. It's recorded as runs finish; <code>make runs-import</code> copies earlier runs.</p>`;
  } else renderRunGrid();

  // durations
  plot("c-r-dur", Object.keys(DAG_LABELS).filter((d) => d !== "history_backfill").map((d, i) => {
    const rows = r.runs.filter((x) => x.dag_id === d && x.duration_seconds);
    return { x: rows.map((x) => x.start_time), y: rows.map((x) => x.duration_seconds / 60), name: DAG_LABELS[d], mode: "lines+markers",
      marker: { size: 6, color: rows.map((x) => STATE_COLORS[x.state] || NEUTRAL) }, line: { color: ["#2a78d6", "#1baf7a", "#6250d6", "#eb6834"][i], width: 1.5 },
      hovertemplate: `${DAG_LABELS[d]}<br>%{x}<br>%{y:.1f} min<extra></extra>` };
  }), layout("Run duration (minutes)", { yaxis: { gridcolor: GRID, rangemode: "tozero" } }));

  table($("#t-days"), [
    { label: "M5 day", key: "m5_date", l: 1 },
    { label: "Quality", html: (d) => (d.dq_total ? tag(d.dq_pass === d.dq_total ? "PASS" : "FAIL", `${d.dq_pass}/${d.dq_total}`) : "–") },
    { label: "Forecast model", key: "model_version", l: 1, fmt: (v) => v || "–" },
    { label: "Drift", html: (d) => (d.drift ? tag(d.drift) : "–") },
    { label: "Stream vs batch", html: (d) => (d.stream_match || d.stream_mismatch ? tag(d.stream_mismatch ? "MISMATCH" : "MATCH", d.stream_mismatch ? `${d.stream_mismatch} stores differ` : `${d.stream_match} stores match`) : '<span class="muted">not streamed</span>') },
  ], r.daily);
  renderEngineering().catch((e) => toast(e.message));
  if (!$("#chat").hidden) chatRefresh();
}
function renderRunGrid() {
  const r = S.runsData, dag = S.runs.dag;
  const runs = r.runs.filter((x) => x.dag_id === dag).slice(-40);
  const tasksBy = groupBy(r.tasks.filter((t) => t.dag_id === dag), "run_id");
  const taskOrder = [];
  runs.forEach((run) => (tasksBy[run.run_id] || []).forEach((t) => { if (!taskOrder.includes(t.task_id)) taskOrder.push(t.task_id); }));
  const maxDur = Math.max(...runs.map((x) => x.duration_seconds || 0), 1);
  const head = runs.map((run, i) => `<th class="run ${S.runs.run === run.run_id ? "sel" : ""}" data-i="${i}" title="${esc(run.run_id)} · ${esc(run.state)} · ${mins(run.duration_seconds)}">
    <div class="bar ${run.state}" style="height:${Math.max(6, 60 * (run.duration_seconds || 0) / maxDur)}px"></div></th>`).join("");
  const body = taskOrder.map((task) => `<tr><th class="task">${esc(task)}</th>${runs.map((run, i) => {
    const t = (tasksBy[run.run_id] || []).find((x) => x.task_id === task);
    return `<td><span class="cell ${t ? t.state : ""}" data-i="${i}" title="${esc(task)} · ${t ? esc(t.state) + " · " + mins(t.duration_seconds) : "not run"}"></span></td>`;
  }).join("")}</tr>`).join("");
  const foot = `<tr><th></th>${runs.map((run) => `<td>${esc(run.m5_date ? "M5 " + run.m5_date.slice(5) : shortDate(run.start_time))}</td>`).join("")}</tr>`;
  $("#r-grid").innerHTML = `<table><thead><tr><th></th>${head}</tr></thead><tbody>${body}</tbody><tfoot>${foot}</tfoot></table>`;
  $("#r-grid").onclick = (e) => {
    const el = e.target.closest("[data-i]"); if (!el) return;
    showRun(runs[+el.dataset.i]);
  };
  if (S.runs.run) { const run = runs.find((x) => x.run_id === S.runs.run); if (run) showRun(run); }
}
function showRun(run) {
  S.runs.run = run.run_id;
  $$("#r-grid th.run").forEach((th, i) => th.classList.toggle("sel", th.title.startsWith(run.run_id + " ")));
  const tasks = S.runsData.tasks.filter((t) => t.run_id === run.run_id && t.dag_id === run.dag_id).filter((t) => t.start_time);
  $("#r-detail-card").hidden = false;
  plot("c-r-gantt", [{ type: "bar", orientation: "h", y: tasks.map((t) => t.task_id), base: tasks.map((t) => t.start_time),
    x: tasks.map((t) => Math.max((new Date(t.end_time || t.start_time) - new Date(t.start_time)), 1000)),
    marker: { color: tasks.map((t) => STATE_COLORS[t.state] || NEUTRAL) }, customdata: tasks.map((t) => [t.state, mins(t.duration_seconds)]),
    hovertemplate: "%{y}<br>%{customdata[0]} · %{customdata[1]}<extra></extra>" }],
  layout(`${DAG_LABELS[run.dag_id] || run.dag_id} · ${run.run_id}`, { legend: false, height: 60 + 26 * tasks.length,
    xaxis: { type: "date", showgrid: true, gridcolor: GRID, tickfont: { color: MUTED } }, yaxis: { autorange: "reversed", tickfont: { color: MUTED } },
    margin: { l: 190, r: 16, t: 44, b: 40 } }));
  const failedTasks = tasks.filter((t) => t.state === "failed").map((t) => t.task_id);
  $("#cap-r-gantt").innerHTML = `${run.run_type} run · ${esc(run.state)} · ${mins(run.duration_seconds)}${run.m5_date ? ` · processed M5 day <b>${esc(run.m5_date)}</b>` : ""}${failedTasks.length ? ` · failed at <b>${esc(failedTasks.join(", "))}</b>` : ""}.`;
  if (!$("#chat").hidden) chatRefresh();
}

// ================================================================== DATA ENGINEERING (Pipeline runs page)
const LINEAGE = `flowchart LR
  classDef tbl fill:#eaf2fc,stroke:#9ec5f0,color:#0f2a43
  classDef job fill:#fff,stroke:#c9ccd1,color:#0b0b0b
  classDef src fill:#f1f1ee,stroke:#c9ccd1,color:#3d3c39
  subgraph Sources
    src_m5[M5 sales file]:::src
    src_wx[Open-Meteo weather]:::src
    src_pos[POS simulator]:::src
  end
  subgraph Bronze
    sales_raw[(sales_raw)]:::tbl
    weather_raw[(weather_raw)]:::tbl
    ref_raw[(calendar_raw / sell_prices_raw)]:::tbl
    stream[(sale_events_stream)]:::tbl
  end
  subgraph Silver
    silv[(sales / weather / calendar / prices · Parquet, BigLake)]:::tbl
  end
  subgraph Gold
    fct[(fct_daily_sales)]:::tbl
    agg[(agg_daily_store_sales)]:::tbl
    dims[(dim_date / dim_store / dim_item / dim_item_price_history)]:::tbl
    fc[(demand_forecast)]:::tbl
    pos[(inventory_position / open_orders)]:::tbl
    rec[(reorder_recommendations)]:::tbl
    live[(live_sales / stream_minutely views)]:::tbl
  end
  subgraph Ops
    dq[(dq_results)]:::tbl
    sel[(forecast_selection)]:::tbl
    brief[(agent_briefings)]:::tbl
    mon[(forecast_accuracy / drift_metrics)]:::tbl
    evals[(model_evaluations)]:::tbl
    recon[(stream_reconciliation)]:::tbl
    runs[(replay_log / pipeline_runs / task_runs)]:::tbl
  end
  src_m5 --> land(land_sales_file + load_sales_to_bronze):::job --> sales_raw
  src_wx --> wx(fetch_weather_to_bronze):::job --> weather_raw
  sales_raw & weather_raw & ref_raw --> tr(spark_transform · clean):::job --> silv
  silv --> tg(spark_transform · build gold):::job --> fct & agg & dims
  fct & dims --> qg(spark_quality_gate · Dataproc):::job --> dq
  fct --> rf(run_forecasts · LightGBM):::job --> fc & sel
  fc --> rr(run_replenishment · DQN + guards):::job --> pos & rec
  pos & rec --> co(check_outputs):::job --> dq
  rec --> db(daily_briefing · LangGraph + MCP):::job --> brief
  fc & fct --> mo(monitor):::job --> mon
  fct --> tc(train_challenger + evaluate):::job --> evals
  src_pos -.-> ps(Pub/Sub + BigQuery subscription):::job -.-> stream -.-> live
  stream & fct --> rc(reconcile_stream):::job --> recon
  af(Airflow listener + map_dates):::job -.-> runs`;

async function drawMermaid(el, id, text) {
  if (el.dataset.drawn) return;
  try {
    if (!window.mermaid) await loadScript(document.body.dataset.mermaid);
    mermaid.initialize({ startOnLoad: false, theme: "neutral", fontFamily: "Inter, system-ui, sans-serif", flowchart: { useMaxWidth: true } });
    const { svg } = await mermaid.render(id, text);
    el.innerHTML = svg; el.dataset.drawn = "1";
  } catch (e) { el.innerHTML = `<p class="alert">${esc(e.message)}</p>`; }
}
const ago = (iso) => { if (!iso) return "–"; const h = (Date.now() - new Date(iso)) / 36e5; return h < 1 ? `${Math.max(1, Math.round(h * 60))} min ago` : h < 48 ? `${Math.round(h)} h ago` : `${Math.round(h / 24)} days ago`; };

async function renderEngineering() {
  const e = await cachedApi("/api/engineering?days=30");
  S.eng = e;
  // KPIs
  const pass = e.dq.filter((d) => d.status === "PASS").length;
  const cost = sum(e.spark.map((x) => x.est_cost_usd)), batches = sum(e.spark.map((x) => x.batches));
  const fct = e.tables.find((t) => t.table === "fct_daily_sales");
  const mins = e.stream.minutes, ev = sum(mins.map((m) => m.events)), uniq = sum(mins.map((m) => m.unique_events));
  $("#e-kpis").innerHTML = [
    kpi("Quality checks, 30 days", e.dq.length ? pct(pass / e.dq.length) : "–", `${num(pass)} of ${num(e.dq.length)} passed`, pass === e.dq.length ? "good" : "bad"),
    kpi("Spark cost, 30 days (est.)", "$" + num(cost, 2), `${num(batches)} Dataproc batches · ${e.pricing.dcu} DCU × $${e.pricing.usd_per_dcu_hour}/h`),
    kpi("Data freshness", e.as_of ? shortDate(e.as_of) + ", 2016" : "–", fct ? `gold loaded ${ago(fct.last_modified)}` : ""),
    kpi("Stream duplicates removed", ev ? pct((ev - uniq) / ev) : "–", e.stream.dead_letters == null ? "dead-letter count unavailable" : `${num(e.stream.dead_letters)} in dead-letter topic`),
  ].join("");

  // recent daily batches
  const r = S.runsData, factBy = Object.fromEntries(e.facts.map((f) => [f.sale_date, f]));
  const sparkBy = Object.fromEntries(e.spark.map((x) => [x.run_id, x]));
  const daily = r.runs.filter((x) => x.dag_id === "daily_batch_pipeline").slice().reverse().slice(0, 12);
  const fixed = (run) => run.state === "failed" && r.runs.some((x) => x.dag_id === run.dag_id && x.m5_date === run.m5_date && x.state === "success" && x.start_time > run.start_time);
  table($("#t-batches"), [
    { label: "Run", key: "start_time", l: 1, fmt: timeOf }, { label: "M5 day", key: "m5_date", l: 1, fmt: (v) => v || "–" },
    { label: "Status", html: (x) => (x.state === "success" ? tag("success", x.run_type === "manual" ? "succeeded (manual)" : "succeeded")
      : tag(fixed(x) ? "WARN" : "failed", fixed(x) ? "gate failed, re-run" : "failed")) },
    { label: "Duration", key: "duration_seconds", fmt: mins_ },
    { label: "Spark time", html: (x) => (sparkBy[x.run_id] ? `${mins_(sparkBy[x.run_id].seconds)} · ~$${num(sparkBy[x.run_id].est_cost_usd, 2)}` : "–") },
    { label: "Fact rows", html: (x) => (factBy[x.m5_date] && x.state === "success" ? num(factBy[x.m5_date].fact_rows) : "–") },
  ], daily);
  $("#cap-batches").textContent = `Spark cost is an estimate: Spark task time × ${e.pricing.dcu} DCU (the Dataproc Serverless minimum) × $${e.pricing.usd_per_dcu_hour} per DCU-hour, including batch start-up.`;

  // quality gate: day picker + checks table + heatmap
  const days = [...new Set(e.dq.map((d) => d.m5_date))].sort().reverse();
  if (!days.length) {
    $("#t-checks").innerHTML = `<tbody><tr><td class="l muted">No quality results in the last 30 days.</td></tr></tbody>`;
    emptyChart("c-q-heat", "Checks by day", "No results yet");
  } else {
    if (!days.includes(S.qDay)) S.qDay = days[0];
    $("#q-day").innerHTML = days.map((d) => `<option ${d === S.qDay ? "selected" : ""}>${d}</option>`).join("");
    $("#q-day").onchange = () => { S.qDay = $("#q-day").value; renderChecks(); };
    renderChecks();
    const checks = [...new Set(e.dq.map((d) => `${d.table_name} · ${d.check_name}`))].sort();
    const asc = days.slice().reverse();
    const cell = Object.fromEntries(e.dq.map((d) => [`${d.table_name} · ${d.check_name}|${d.m5_date}`, d]));
    plot("c-q-heat", [{ type: "heatmap", x: asc, y: checks, xgap: 2, ygap: 2, showscale: false,
      z: checks.map((c) => asc.map((d) => { const v = cell[`${c}|${d}`]; return v ? (v.status === "PASS" ? 1 : 0) : null; })),
      text: checks.map((c) => asc.map((d) => { const v = cell[`${c}|${d}`]; return v ? `${v.status}${v.failed_rows ? ` · ${v.failed_rows} rows` : ""}${v.details ? " · " + v.details : ""}` : "not run"; })),
      colorscale: [[0, "#b42318"], [0.5, "#b42318"], [0.5, "#1d7a46"], [1, "#1d7a46"]], zmin: 0, zmax: 1,
      hovertemplate: "%{y}<br>%{x}: %{text}<extra></extra>" }],
    layout("Checks by day", { legend: false, height: Math.max(300, 18 * checks.length + 60), margin: { l: 300, r: 10, t: 44, b: 50 },
      yaxis: { autorange: "reversed", tickfont: { size: 10.5, color: MUTED } }, xaxis: { tickfont: { color: MUTED, size: 10.5 }, type: "category", nticks: 8, tickangle: -35 } }));
  }

  // warehouse tables
  const stale = (t) => t.kind === "table" && t.partitioned_by && t.last_modified && (Date.now() - new Date(t.last_modified)) / 864e5 > 3;
  $("#w-meta").textContent = `${e.tables.length} tables and views · ${num(sum(e.tables.map((t) => t.mb)), 1)} MB in BigQuery storage (silver stays in GCS)`;
  table($("#t-tables"), [
    { label: "Dataset", key: "dataset", l: 1 }, { label: "Table", l: 1, html: (t) => `<b>${esc(t.table)}</b>${t.kind === "view" ? ' <span class="st none">view</span>' : t.kind === "external" ? ' <span class="st none">BigLake · Parquet in GCS</span>' : ""}` },
    { label: "Rows", html: (t) => (t.kind === "external" ? '<span class="muted">in GCS</span>' : t.rows ? num(t.rows) : "–") },
    { label: "Size", html: (t) => (t.kind === "external" ? '<span class="muted">in GCS</span>' : t.mb ? `${num(t.mb, t.mb < 10 ? 2 : 1)} MB` : "–") },
    { label: "Columns", key: "columns", fmt: (v) => v ?? "–" },
    { label: "Partitioned by", key: "partitioned_by", l: 1, fmt: (v) => v || "–" }, { label: "Partitions", key: "partitions", fmt: (v) => (v ? num(v) : "–") },
    { label: "Clustered by", key: "clustered_by", l: 1, fmt: (v) => v || "–" },
    { label: "Last updated", l: 1, html: (t) => `<span class="${stale(t) ? "stale" : ""}">${esc(ago(t.last_modified))}${stale(t) ? " ⚠" : ""}</span>` },
  ], e.tables);

  // lineage (drawn once, when the page is open)
  drawMermaid($("#lineage"), "lineage-svg", LINEAGE);

  // streaming
  const peak = mins.length ? Math.max(...mins.map((m) => m.events)) : 0;
  $("#s-meta").textContent = mins.length ? `Last session: ${timeOf(mins[0].minute)} – ${timeOf(mins[mins.length - 1].minute)}` : "No stream in the last 7 days";
  $("#s-stats").innerHTML = [
    `<div><span>Events received</span><b>${num(ev)}</b><span>peak ${num(peak)} / min</span></div>`,
    `<div><span>Duplicates removed</span><b>${ev ? pct((ev - uniq) / ev) : "–"}</b><span>${num(ev - uniq)} re-delivered events</span></div>`,
    `<div><span>Dead-letter topic</span><b>${e.stream.dead_letters == null ? "–" : num(e.stream.dead_letters)}</b><span>messages waiting</span></div>`,
    `<div><span>Stream vs batch</span><b>${e.stream.reconciliation.length ? `${e.stream.reconciliation.filter((x) => x.status === "MATCH").length}/${e.stream.reconciliation.length}` : "–"}</b><span>${e.stream.reconciliation.length ? "stores match on " + e.stream.reconciliation[0].m5_date : "not reconciled yet"}</span></div>`,
  ].join("");
  if (mins.length) {
    plot("c-s-min", [{ x: mins.map((m) => m.minute), y: mins.map((m) => m.events), mode: "lines", line: { color: "#2a78d6", width: 2 }, fill: "tozeroy", fillcolor: "rgba(42,120,214,.08)", name: "events", hovertemplate: "%{x}<br>%{y} events<extra></extra>" },
      { x: mins.map((m) => m.minute), y: mins.map((m) => m.events - m.unique_events), type: "bar", marker: { color: "#eb6834" }, name: "duplicates", hovertemplate: "%{x}<br>%{y} duplicates<extra></extra>" }],
    layout("Events per minute", { height: 200, xaxis: { type: "date", showgrid: false, tickfont: { color: MUTED } } }));
  } else emptyChart("c-s-min", "Events per minute", "Run make stream to see a session here");
  table($("#t-recon"), [{ label: "Store", key: "store_id", l: 1 }, { label: "Batch units", key: "batch_units", fmt: num },
    { label: "Stream units", key: "stream_units", fmt: num }, { label: "Duplicates dropped", key: "duplicates_dropped", fmt: num },
    { label: "Status", html: (x) => tag(x.status) }], e.stream.reconciliation);

  // eval breakdown
  const v = e.evals;
  if (v) {
    $("#ev-meta").textContent = `${v.model} · ${timeOf(v.run_at)}`;
    const bar = (label, val) => `<div class="bar-row"><div class="bar-head"><span>${esc(label)}</span><b>${pct(val, 0)}</b></div><div class="track"><div class="fill" style="width:${Math.round((val || 0) * 100)}%"></div></div></div>`;
    $("#ev-bars").innerHTML = bar("Cases passed (all three checks)", v.passed / v.cases) + bar("Right tools, right arguments", v.right_tools / v.cases) + bar("LLM judge score", v.judge);
    $("#ev-stats").innerHTML = `<div><span>Cases</span><b>${num(v.cases)}</b><span>incl. safety cases</span></div><div><span>Latency</span><b>${num(v.p50_seconds, 1)} s</b><span>median · p95 ${num(v.p95_seconds, 1)} s</span></div>`;
  } else $("#ev-bars").innerHTML = `<p class="muted">No eval run stored yet. <code>make eval-live</code> writes one to BigQuery.</p>`;
}
const mins_ = (s) => mins(s);
function renderChecks() {
  // Spark gate checks first (they run before anything is published), then the agent_ output checks.
  const rows = S.eng.dq.filter((d) => d.m5_date === S.qDay).sort((a, b) =>
    (a.check_name.startsWith("agent_") - b.check_name.startsWith("agent_")) || a.table_name.localeCompare(b.table_name) || a.check_name.localeCompare(b.check_name));
  const failed = rows.filter((d) => d.status !== "PASS").length;
  $("#q-title").textContent = `Quality gate · ${S.qDay}`;
  $("#q-meta").textContent = `${rows.length} checks · ${failed ? failed + " failed" : "all passed"} · ops.dq_results`;
  table($("#t-checks"), [{ label: "Check", l: 1, html: (d) => `<code>${esc(d.check_name)}</code>` }, { label: "Table", key: "table_name", l: 1 },
    { label: "Status", html: (d) => tag(d.status) }, { label: "Details", l: 1, html: (d) => `<span class="wrap-cell">${esc(d.details || (d.failed_rows ? `${d.failed_rows} rows failed` : "0 rows failed"))}</span>` }], rows,
  { rowClass: (d) => (d.status !== "PASS" ? "hl" : "") });
}

// ================================================================== HOW IT WORKS
const ER = `erDiagram
  dim_date ||--o{ fct_daily_sales : "sale_date"
  dim_store ||--o{ fct_daily_sales : "store_id"
  dim_item ||--o{ fct_daily_sales : "item_id"
  dim_item ||--o{ dim_item_price_history : "item_id (SCD2)"
  dim_store ||--o{ agg_daily_store_sales : "store_id"
  fct_daily_sales ||--o{ demand_forecast : "store + item"
  demand_forecast ||--o{ reorder_recommendations : "feeds"
  inventory_position ||--|| reorder_recommendations : "same day + store + item"
  reorder_recommendations ||--o{ open_orders : "creates"
  fct_daily_sales {
    date sale_date PK
    string store_id PK
    string item_id PK
    int units
    float sell_price
    float revenue
    bool is_event_day
    float temp_max_c
  }
  dim_date {
    date date_key PK
    int wm_yr_wk
    string weekday
    string event_name
    bool is_snap_day
  }
  dim_store {
    string store_id PK
    string state_id
    date first_sale_date
  }
  dim_item {
    string item_id PK
    string dept_id
    string cat_id
    float current_avg_price
  }
  dim_item_price_history {
    string store_id PK
    string item_id PK
    date valid_from PK
    date valid_to
    float sell_price
    bool is_current
  }
  agg_daily_store_sales {
    date sale_date PK
    string store_id PK
    int total_units
    float total_revenue
  }
  demand_forecast {
    date as_of_date PK
    string store_id PK
    string item_id PK
    date forecast_date PK
    float forecast_units
    string method
    string model_version
  }
  inventory_position {
    date as_of_date PK
    string store_id PK
    string item_id PK
    int on_hand_end
    int on_order_units
    int lost_sales_units
    float days_of_cover
  }
  reorder_recommendations {
    date as_of_date PK
    string store_id PK
    string item_id PK
    string action
    int order_units
    string supplier
    bool guard_changed
    string q_values
  }
  open_orders {
    string order_id PK
    string store_id
    string item_id
    int quantity
    date expected_arrival_date
  }`;

function loadScript(src) {
  return new Promise((ok, fail) => { const s = document.createElement("script"); s.src = src; s.onload = ok; s.onerror = () => fail(new Error("Could not load " + src)); document.head.appendChild(s); });
}
async function drawER() {
  if (S.erDrawn) return;
  try {
    if (!window.mermaid) await loadScript(document.body.dataset.mermaid);
    mermaid.initialize({ startOnLoad: false, theme: "neutral", er: { useMaxWidth: true }, fontFamily: "Inter, system-ui, sans-serif" });
    const { svg } = await mermaid.render("er-svg", ER);
    $("#er-diagram").innerHTML = svg;
    S.erDrawn = true;
  } catch (e) { $("#er-diagram").innerHTML = `<p class="alert">${esc(e.message)}</p>`; }
}
function applyToggles() {
  $("#arch-detail").hidden = !$("#tg-arch").checked;
  $("#er-card").hidden = !$("#tg-er").checked;
  if ($("#tg-er").checked) drawER();
  try { localStorage.setItem("hiw-toggles", JSON.stringify({ arch: $("#tg-arch").checked, er: $("#tg-er").checked })); } catch { /* storage may be off */ }
  if (!$("#chat").hidden) chatRefresh();
}
function initToggles() {
  try { const t = JSON.parse(localStorage.getItem("hiw-toggles") || "{}"); $("#tg-arch").checked = !!t.arch; $("#tg-er").checked = !!t.er; } catch { /* ignore */ }
  $("#tg-arch").addEventListener("change", applyToggles);
  $("#tg-er").addEventListener("change", applyToggles);
}

// ================================================================== CHAT
const VIEW_NAMES = { overview: "Overview", product: "Product", models: "Models", runs: "Pipeline runs", about: "How it works" };
function chatContext() {
  const v = S.view, ctx = { page: VIEW_NAMES[v], replay_day: S.meta && S.meta.as_of };
  if (v === "overview" && S.overview) {
    const o = S.overview;
    ctx.visible = { kpis: $$("#o-kpis .kpi").map((k) => `${$(".label", k).textContent}: ${$(".value", k).textContent} (${$(".kpi-sub", k).textContent})`),
      top_alerts: o.alerts.slice(0, 5).map((a) => `${a.store_id} ${a.item_id}: ${a.action} ${a.order_units} units, ${a.days_of_cover} days cover`),
      drift: o.drift_status, live_stream_stores: o.live.length };
  } else if (v === "product" && S.productData) {
    const p = S.productData, inv = p.inventory[p.inventory.length - 1] || {}, d = p.decisions[p.decisions.length - 1] || {};
    Object.assign(ctx, { store_id: p.store_id, item_id: p.item_id });
    ctx.visible = { on_hand: inv.on_hand_end, on_order: inv.on_order_units, days_of_cover: inv.days_of_cover, todays_decision: d.action,
      order_units: d.order_units, network_wanted: d.network_action, guard_changed: d.guard_changed, forecast_method: (p.forecast[0] || {}).method };
  } else if (v === "models" && S.models) {
    const m = S.models;
    ctx.visible = { champion: m.champion, drift: m.drift_status, latest_evaluation: m.evaluations.slice(0, 2).map((e) => `${e.version} ${e.role} WAPE ${pct(e.wape)} promoted=${e.promoted}`) };
  } else if (v === "runs" && S.runsData) {
    const run = S.runsData.runs.find((x) => x.run_id === S.runs.run);
    ctx.visible = { pipeline: S.runs.dag, window_days: S.runs.days, failed_runs: S.runsData.runs.filter((x) => x.state === "failed").map((x) => `${x.dag_id} ${x.start_time.slice(0, 10)}`),
      selected_run: run ? `${run.dag_id} ${run.run_id} ${run.state} m5_day=${run.m5_date || "-"}` : null,
      quality_day_shown: S.qDay || null };
  } else if (v === "about") {
    ctx.visible = { showing: ["flowchart", $("#tg-arch").checked ? "detailed architecture" : null, $("#tg-er").checked ? "data model" : null].filter(Boolean) };
  }
  return ctx;
}
function contextLine() {
  const v = S.view;
  if (v === "product" && S.productData) return `Sharing: ${S.productData.item_id} at ${S.productData.store_id} · Product page`;
  if (v === "runs" && S.runs.run) return `Sharing: Pipeline runs · selected ${S.runs.run}`;
  return `Sharing: ${VIEW_NAMES[v]} page${S.meta ? " · replay day " + S.meta.as_of : ""}`;
}
function suggestions() {
  const p = S.productData;
  return {
    overview: ["Write me a short summary of today", "Which items need attention right now?", "How are sales going today in the live stream?"],
    product: p ? [`Should ${p.store_id} reorder ${p.item_id}?`, "Why did the guard change the decision?", "How good is the forecast for this item?"] : ["Which items are selling the most?"],
    models: ["Is the forecast model still accurate?", "Why wasn't v3 promoted?", "Explain the drift checks in plain words"],
    runs: ["Did anything fail this week?", "Did every quality check pass on the latest day?", "How long does the daily batch take?"],
    about: ["Explain how a day flows through the platform", "What does the MCP server do here?", "Is this a star or snowflake schema?"],
  }[S.view] || [];
}
function chatAdd(kind, html) {
  const el = document.createElement("div");
  el.className = `msg ${kind}`; el.innerHTML = html;
  $("#chat-log").appendChild(el); $("#chat-log").scrollTop = 1e9;
  return el;
}
function chatTools(tools) {
  if (!tools || !tools.length) return;
  const el = document.createElement("details");
  el.className = "tool";
  el.innerHTML = `<summary>🔧 ${tools.map((t) => `<b>${esc(t.name)}</b>`).join(" → ")}</summary><pre>${esc(tools.map((t) =>
    `${t.name}(${JSON.stringify(t.args)})${t.error ? " ERROR" : ""}\n${(t.output || "").slice(0, 600)}`).join("\n\n"))}</pre>`;
  $("#chat-log").appendChild(el);
}
function chatRefresh() {
  $("#chat-context").textContent = contextLine();
  $("#chat-suggest").innerHTML = suggestions().map((q) => `<button type="button">${esc(q)}</button>`).join("");
}
function chatQuota(remaining) {
  const c = (S.meta && S.meta.chat) || {};
  if (remaining != null) c.remaining = remaining;
  $("#chat-quota").textContent = S.meta && S.meta.agent_enabled && c.per_visitor_hour ? `${c.remaining} of ${c.per_visitor_hour} questions left this hour` : "";
}
function chatIntro() {
  $("#chat-log").innerHTML = "";
  chatQuota();
  if (!S.meta.agent_enabled) {
    chatAdd("intro", "<p><b>The agent isn't connected on this deployment.</b> It needs the MCP server's address in <code>MCP_SERVER_URL</code>.</p>");
    $("#chat-input").disabled = true; $("#chat-send").disabled = true;
    return;
  }
  chatAdd("intro", "<p>Ask anything about what you're looking at. Each question is sent with a short summary of this page, and the agent looks up the real numbers with its MCP tools. It's read-only: it can explain orders, not place them.</p>");
}
async function chatSend(text) {
  text = (text || "").trim();
  if (!text || S.chat.busy || !S.meta.agent_enabled) return;
  S.chat.busy = true; $("#chat-send").disabled = true;
  chatAdd("user", esc(text));
  $("#chat-input").value = "";
  const typing = document.createElement("div");
  typing.className = "typing"; typing.innerHTML = '<div class="spinner"></div>The agent is checking its tools…';
  $("#chat-log").appendChild(typing); $("#chat-log").scrollTop = 1e9;
  try {
    const res = await api("/api/chat", { message: text, history: S.chat.history.slice(-8), context: chatContext() });
    typing.remove();
    chatQuota(res.remaining);
    chatTools(res.tools);
    chatAdd("bot", md(res.reply));
    S.chat.history.push({ role: "user", content: text }, { role: "assistant", content: res.reply });
  } catch (e) {
    typing.remove(); chatAdd("err", esc(e.message));
  } finally {
    S.chat.busy = false; $("#chat-send").disabled = false; $("#chat-input").focus();
  }
}
function chatInit() {
  if (S.meta.agent_configured && !(S.meta.chat || {}).enabled) { $("#chat-open").hidden = true; return; }
  chatIntro();
  $("#chat-open").addEventListener("click", () => { $("#chat").hidden = false; $("#chat-open").hidden = true; chatRefresh(); $("#chat-input").focus(); });
  $("#chat-close").addEventListener("click", () => { $("#chat").hidden = true; $("#chat-open").hidden = false; });
  $("#chat-new").addEventListener("click", () => { S.chat.history = []; chatIntro(); chatRefresh(); });
  $("#chat-form").addEventListener("submit", (e) => { e.preventDefault(); chatSend($("#chat-input").value); });
  $("#chat-input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); chatSend($("#chat-input").value); } });
  $("#chat-suggest").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) chatSend(b.textContent); });
}

// ================================================================== wiring
function readHash() {
  const h = new URLSearchParams(location.hash.slice(1));
  if (h.get("view") && VIEW_NAMES[h.get("view")]) S.view = h.get("view");
  if (h.get("store")) S.product.store = h.get("store");
  if (h.get("item")) S.product.item = h.get("item");
}
function writeHash() {
  const h = new URLSearchParams({ view: S.view });
  if (S.view === "product" && S.product.item) { h.set("store", S.product.store); h.set("item", S.product.item); }
  history.replaceState(null, "", "#" + h.toString());
}
function showView(v) {
  S.view = v;
  $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
  $$(".view").forEach((el) => el.classList.toggle("active", el.id === "view-" + v));
  writeHash();
  const run = { overview: renderOverview, product: () => (S.product.items.length ? renderProduct() : loadItems()), models: renderModels, runs: renderRuns, about: applyToggles }[v];
  if (run) Promise.resolve(run()).catch((e) => toast(e.message));
  window.dispatchEvent(new Event("resize"));
  if (!$("#chat").hidden) chatRefresh();
}
async function init() {
  readHash();
  try { S.meta = await api("/api/meta"); }
  catch (e) { $("#asof-pill").textContent = "Data unavailable"; showError("#o-error", e); return; }
  $("#asof-pill").textContent = S.meta.as_of ? `Data as of ${S.meta.as_of}` : "No data yet";
  $("#p-store").innerHTML = S.meta.stores.map((s) => `<option ${s === S.product.store ? "selected" : ""}>${esc(s)}</option>`).join("");
  if (!S.meta.stores.includes(S.product.store)) S.product.store = S.meta.stores[0];
  $$(".nav-btn").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));
  // The logo goes back to the Overview page (the "home" page) and the top.
  $("#brand-home").addEventListener("click", (e) => { e.preventDefault(); showView("overview"); window.scrollTo({ top: 0, behavior: "smooth" }); });
  $("#p-store").addEventListener("change", () => { S.product.store = $("#p-store").value; S.product.item = null; loadItems(); });
  $("#p-q").addEventListener("input", debounce(renderItemList, 150));
  $("#p-list").addEventListener("click", (e) => { const li = e.target.closest("li"); if (li) selectItem(li.dataset.id); });
  $("#r-dag").addEventListener("change", () => { S.runs.dag = $("#r-dag").value; S.runs.run = null; $("#r-detail-card").hidden = true; renderRunGrid(); });
  $("#r-days").addEventListener("change", () => { S.runs.days = +$("#r-days").value; renderRuns(); });
  initToggles();
  chatInit();
  showView(S.view);
}
document.addEventListener("DOMContentLoaded", () => init().catch((e) => toast(e.message)));
