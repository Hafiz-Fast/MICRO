"use strict";

const CLASS_COLORS = {
  "Open": "#ff5a5f", "Short": "#ffb000", "Mousebite": "#2ec4ff",
  "Spur": "#b36bff", "Copper": "#3ddc84", "Pin hole": "#ff6bd6",
};
// Ask the API for everything above this score once; the slider then filters locally.
const FETCH_THRESHOLD = 0.05;

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, digits = 2) => (v === null || v === undefined || v === "" ? "—"
  : typeof v === "number" ? v.toLocaleString(undefined, { maximumFractionDigits: digits }) : esc(v));
const safeUrl = (u) => {
  if (!u) return "";
  const url = /^https?:\/\//i.test(u) ? u : `https://${u}`;
  return /^https:\/\/[^\s"'<>]+$/i.test(url) ? url : "";
};

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 6000);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch { /* non-JSON body */ }
  if (!response.ok) {
    let detail = body?.detail ?? response.statusText;
    if (Array.isArray(detail)) detail = detail.map((d) => `${d.loc?.slice(-1)[0]}: ${d.msg}`).join("; ");
    throw new Error(detail);
  }
  return body;
}

async function busy(button, task) {
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Working…";
  try { return await task(); }
  catch (error) { toast(error.message); }
  finally { button.disabled = false; button.textContent = label; }
}

const stat = (label, value, sub = "", cls = "") =>
  `<div class="stat"><div class="label">${esc(label)}</div>
   <div class="value ${cls}">${value}</div>${sub ? `<div class="sub">${sub}</div>` : ""}</div>`;

/* ------------------------------------------------------------------ tabs */
$$(".tab[data-tab]").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
function showTab(name) {
  $$(".tab[data-tab]").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
  if (name !== "detect") ensureCircuit();
}

/* ------------------------------------------------------------ model info */
api("/api/model").then((m) => {
  const badge = $("#model-badge");
  const s = m.source || {};
  const map = s.metrics?.test_map50;
  badge.className = "badge ok";
  badge.textContent = `${m.architecture} · v${s.version ?? "?"}` +
    (map ? ` · test mAP50 ${map.toFixed(3)}` : "") + ` · ${m.device}`;
  badge.title = `Run ${s.run_name ?? ""} (${s.run_id ?? ""})`;
  $("#threshold").value = m.default_score_threshold ?? 0.5;
  $("#threshold-value").textContent = Number($("#threshold").value).toFixed(2);
}).catch((error) => {
  const badge = $("#model-badge");
  badge.className = "badge bad";
  badge.textContent = "Detector unavailable";
  badge.title = error.message;
});

/* ======================================================= Module 1: detect */
const detectState = { image: null, detections: [], groundTruth: null, meta: null };
const canvas = $("#canvas");
const ctx = canvas.getContext("2d");

$("#legend").innerHTML = Object.entries(CLASS_COLORS)
  .map(([name, color]) => `<span style="--c:${color}">${esc(name)}</span>`).join("");

let sampleOffset = 0;
async function loadSamples() {
  try {
    const data = await api(`/api/samples?limit=12&offset=${sampleOffset}`);
    if (!data.total) { $("#samples-empty").hidden = false; $("#more-samples").hidden = true; return; }
    $("#samples").innerHTML = data.samples.map((s) =>
      `<button type="button" data-index="${s.index}" title="${esc(s.name)}">
         <img loading="lazy" src="/api/samples/${s.index}/image" alt="${esc(s.name)}"></button>`).join("");
    sampleOffset = (sampleOffset + data.samples.length) % data.total;
  } catch (error) { toast(error.message); }
}
loadSamples();
$("#more-samples").addEventListener("click", loadSamples);
$("#samples").addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-index]");
  if (!button) return;
  $$("#samples button").forEach((b) => b.classList.toggle("selected", b === button));
  const index = button.dataset.index;
  const [blob, gt] = await Promise.all([
    fetch(`/api/samples/${index}/image`).then((r) => r.blob()),
    api(`/api/samples/${index}/ground-truth`).catch(() => null),
  ]);
  runDetection(new File([blob], gt?.name || `sample-${index}.jpg`, { type: blob.type }), gt);
});

const input = $("#image-input");
const dropzone = $("#dropzone");
input.addEventListener("change", () => {
  if (input.files[0]) { clearSampleSelection(); runDetection(input.files[0], null); }
  input.value = "";
});
["dragenter", "dragover"].forEach((e) => dropzone.addEventListener(e, (ev) => {
  ev.preventDefault(); dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((e) => dropzone.addEventListener(e, () => dropzone.classList.remove("drag")));
dropzone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const file = ev.dataTransfer.files[0];
  if (file) { clearSampleSelection(); runDetection(file, null); }
});
function clearSampleSelection() { $$("#samples button").forEach((b) => b.classList.remove("selected")); }

async function runDetection(file, groundTruth) {
  const bitmap = await createImageBitmap(file).catch(() => null);
  if (!bitmap) { toast("That file isn't an image the browser can read."); return; }
  Object.assign(detectState, { image: bitmap, detections: [], groundTruth, meta: null });
  const gtBox = $("#show-gt");
  gtBox.disabled = !groundTruth;
  if (!groundTruth) gtBox.checked = false;
  $("#canvas-empty").hidden = true;
  $("#canvas-busy").hidden = false;
  draw();
  try {
    const form = new FormData();
    form.append("image", file);
    form.append("score_threshold", FETCH_THRESHOLD);
    const result = await api("/api/detect", { method: "POST", body: form });
    detectState.detections = result.detections;
    detectState.meta = result;
  } catch (error) {
    toast(error.message);
  } finally {
    $("#canvas-busy").hidden = true;
    draw();
  }
}

$("#threshold").addEventListener("input", (e) => {
  $("#threshold-value").textContent = Number(e.target.value).toFixed(2);
  draw();
});
$("#show-gt").addEventListener("change", draw);

function visibleDetections() {
  const threshold = Number($("#threshold").value);
  return detectState.detections.filter((d) => d.score >= threshold);
}

function draw() {
  const { image, groundTruth, meta } = detectState;
  if (!image) return;
  canvas.width = image.width;
  canvas.height = image.height;
  ctx.drawImage(image, 0, 0);
  const scale = Math.max(1, image.width / 640);
  const shown = visibleDetections();

  if ($("#show-gt").checked && groundTruth) {
    ctx.setLineDash([6 * scale, 4 * scale]);
    ctx.lineWidth = 2 * scale;
    ctx.strokeStyle = "#ffffff";
    groundTruth.detections.forEach(({ box: [x1, y1, x2, y2] }) => ctx.strokeRect(x1, y1, x2 - x1, y2 - y1));
    ctx.setLineDash([]);
  }
  ctx.font = `600 ${12 * scale}px system-ui, sans-serif`;
  ctx.textBaseline = "bottom";
  shown.forEach((d) => {
    const [x1, y1, x2, y2] = d.box;
    const color = CLASS_COLORS[d.class_name] || "#ffffff";
    ctx.lineWidth = 2.5 * scale;
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${d.class_name} ${(d.score * 100).toFixed(0)}%`;
    const w = ctx.measureText(label).width + 8 * scale;
    const h = 16 * scale;
    const ty = y1 - h < 0 ? y2 + h : y1;
    ctx.fillStyle = color;
    ctx.fillRect(x1, ty - h, w, h);
    ctx.fillStyle = "#000";
    ctx.fillText(label, x1 + 4 * scale, ty - 2 * scale);
  });

  if (!meta) { $("#detect-summary").innerHTML = ""; $("#detect-table").hidden = true; $("#detect-meta").textContent = ""; return; }
  $("#detect-meta").textContent = `${meta.filename} · ${meta.image.width}×${meta.image.height} · ${meta.inference_ms} ms`;
  const counts = {};
  shown.forEach((d) => { counts[d.class_name] = (counts[d.class_name] || 0) + 1; });
  const gtCount = groundTruth ? groundTruth.detections.length : null;
  $("#detect-summary").innerHTML =
    `<span class="chip ${shown.length ? "warn" : "ok"}"><b>${shown.length}</b> defect${shown.length === 1 ? "" : "s"} found</span>` +
    (gtCount !== null ? `<span class="chip">${gtCount} in ground truth</span>` : "") +
    Object.entries(counts).map(([name, n]) =>
      `<span class="chip"><span class="swatch" style="background:${CLASS_COLORS[name]}"></span>${esc(name)}: ${n}</span>`).join("");
  const tbody = $("#detect-table tbody");
  tbody.innerHTML = shown.map((d, i) => `<tr><td>${i + 1}</td>
      <td><span class="swatch" style="background:${CLASS_COLORS[d.class_name]}"></span>${esc(d.class_name)}</td>
      <td class="num">${(d.score * 100).toFixed(1)}%</td>
      <td class="mono">${d.box.map((v) => Math.round(v)).join(", ")}</td></tr>`).join("");
  $("#detect-table").hidden = !shown.length;
}

/* ===================================================== Module 2: circuit */
let designId = localStorage.getItem("micro.design") || "default";
let circuitLoaded = null;

async function ensureCircuit(force = false) {
  if (!force && circuitLoaded === designId) return;
  circuitLoaded = designId;
  try {
    renderCircuit(await api(`/api/designs/${designId}/circuit`));
  } catch (error) {
    if (designId !== "default") { setDesign("default"); toast(`${error.message} Switched back to the default board.`); return; }
    $("#circuit-out").innerHTML = `<div class="alert bad">${esc(error.message)}</div>`;
  }
}

function setDesign(id) {
  designId = id;
  localStorage.setItem("micro.design", id);
  $("#recommend-out").innerHTML = "";
  $("#rank-out").innerHTML = "";
  ensureCircuit(true);
}

$("#design-form").addEventListener("submit", (event) => {
  event.preventDefault();
  busy(event.submitter, async () => {
    const result = await api("/api/designs", { method: "POST", body: new FormData(event.target) });
    event.target.reset();
    setDesign(result.design_id);
  });
});
$("#use-default").addEventListener("click", () => setDesign("default"));

function renderCircuit(c) {
  const v = c.validation;
  $("#design-active").innerHTML = `Active design: <b>${c.design_id === "default" ? "default board" : esc(c.design_id)}</b>` +
    (c.design?.tool ? ` · ${esc(c.design.tool)}` : "") + (c.design?.date ? ` · ${esc(c.design.date)}` : "");

  const refs = c.mosfet_references;
  $$(".ref-select").forEach((sel) => {
    const previous = sel.value;
    sel.innerHTML = refs.length ? refs.map((r) => `<option>${esc(r)}</option>`).join("")
      : `<option value="">No Q references</option>`;
    if (refs.includes(previous)) sel.value = previous;
  });

  const issues = [
    ["References only in BOM", v.bom_only_references],
    ["References only in netlist", v.netlist_only_references],
    ["Value mismatches", v.value_mismatches.map((m) => `${m.reference}: ${m.bom_value} ≠ ${m.netlist_value}`)],
    ["Footprint mismatches", v.footprint_mismatches.map((m) => m.reference)],
    ["Unknown node references", v.unknown_node_references.map((m) => `${m.reference}:${m.pin}`)],
  ].filter(([, list]) => list.length);

  $("#circuit-out").innerHTML = `
    <div class="grid-4">
      ${stat("Cross-validation", v.is_valid ? "Valid" : "Issues", v.is_valid ? "BOM and netlist agree" : `${issues.length} issue type(s)`, v.is_valid ? "ok" : "bad")}
      ${stat("Components", v.matched_component_count, `${v.bom_component_count} in BOM · ${v.netlist_component_count} in netlist`)}
      ${stat("Nets", v.active_nets, `${v.total_nets} total · ${v.unconnected_nets} unconnected`)}
      ${stat("Pin connections", v.total_pin_connections)}
    </div>
    ${issues.map(([label, list]) => `<div class="alert bad"><b>${esc(label)}:</b> ${list.map(esc).join(", ")}</div>`).join("")}
    ${v.netlist_non_bom_hardware.length ? `<p class="note">Netlist-only hardware not expected in the BOM: ${v.netlist_non_bom_hardware.map(esc).join(", ")}</p>` : ""}
    <div class="card">
      <div class="row"><h2>Components</h2>
        <div class="chips">${Object.entries(c.category_summary).map(([k, n]) => `<span class="chip">${esc(k)}: ${n}</span>`).join("")}</div>
      </div>
      <div class="table-wrap"><table class="table">
        <thead><tr><th>Ref</th><th>Category</th><th>Value</th><th>Footprint</th><th class="num">Pins</th><th>Connections</th><th></th></tr></thead>
        <tbody>${c.components.map(componentRow).join("")}</tbody>
      </table></div>
    </div>`;
}

function componentRow(comp) {
  const isMosfet = comp.reference.toUpperCase().startsWith("Q");
  const pins = comp.pins.map((p) => `<tr><td class="mono">${esc(p.pin)}</td><td>${esc(p.pinfunction)}</td>
      <td class="mono">${esc(p.net_name)}</td><td class="mono small">${p.connected_peers.map(esc).join(", ") || "—"}</td></tr>`).join("");
  const datasheet = safeUrl(comp.datasheet);
  return `<tr>
    <td><b>${esc(comp.reference)}</b></td><td>${esc(comp.category)}</td>
    <td>${esc(comp.value)}${datasheet ? ` <a href="${esc(datasheet)}" target="_blank" rel="noopener">datasheet</a>` : ""}</td>
    <td class="mono small">${esc(comp.footprint)}</td>
    <td class="num">${comp.active_pin_count}/${comp.pin_count}</td>
    <td>${comp.pins.length ? `<details><summary>${comp.pins.length} pins</summary>
      <table class="table compact"><thead><tr><th>Pin</th><th>Function</th><th>Net</th><th>Peers</th></tr></thead>
      <tbody>${pins}</tbody></table></details>` : "—"}</td>
    <td>${isMosfet ? `<button class="link" data-goto="${esc(comp.reference)}">Find replacements →</button>` : ""}</td>
  </tr>`;
}

$("#circuit-out").addEventListener("click", (event) => {
  const ref = event.target.closest("[data-goto]")?.dataset.goto;
  if (!ref) return;
  $$(".ref-select").forEach((sel) => { sel.value = ref; });
  showTab("recommend");
  $("#recommend-form").requestSubmit();
});

/* ================================================ Module 3: recommendations */
function formPayload(form) {
  const payload = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    if (el.type === "checkbox") payload[el.name] = el.checked;
    else if (el.type === "number" || el.type === "range") { if (el.value !== "") payload[el.name] = Number(el.value); }
    else payload[el.name] = el.value;
  }
  return payload;
}

$("#recommend-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const button = $("button[type=submit]", event.target);
  busy(button, async () => {
    const report = await api(`/api/designs/${designId}/recommendations`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(formPayload(event.target)),
    });
    renderRecommendations(report);
  });
});

const REQ_LABELS = [
  ["min_vds_v", "Min V_DS", "V"], ["min_id_a", "Min I_D", "A"], ["max_vgs_th_v", "Max V_GS(th)", "V"],
  ["max_rds_on_ohm", "Max R_DS(on)", "Ω"], ["min_pd_w", "Min P_D", "W"],
];

function requirementsCard(req, target) {
  const op = req.dynamic_circuit_derivation || {};
  return `<div class="card">
    <h2>${esc(target.reference)} · ${esc(target.value)} <span class="muted small">${esc(target.footprint)}</span></h2>
    <div class="chips">
      <span class="chip">Package ${esc(req.package)}</span><span class="chip">${esc(req.channel)}</span>
      <span class="chip">Pinout ${Object.entries(req.pinout || {}).map(([p, f]) => `${esc(p)}=${esc(f)}`).join(" ")}</span>
      ${REQ_LABELS.map(([k, label, unit]) => `<span class="chip">${label} ${fmt(req[k], 4)} ${unit}</span>`).join("")}
    </div>
    <p class="note">Derived from the netlist: operating voltage ${fmt(op.operating_voltage_v)} V, smallest connected
      resistor ${fmt(op.minimum_connected_resistance_ohm)} Ω, estimated branch current ${fmt(op.estimated_branch_current_a, 4)} A
      (safety factors ×${fmt(op.vds_safety_factor)} V, ×${fmt(op.id_safety_factor)} I).</p>
  </div>`;
}

function renderRecommendations(r) {
  const s = r.summary;
  const eligible = r.eligible_candidates.map((c) => {
    const ds = safeUrl(c.datasheet?.url);
    return `<tr>
      <td><b>${esc(c.part_number)}</b><div class="muted small">${esc(c.manufacturer)}</div></td>
      <td>${esc(c.package)}</td>
      <td class="num">${fmt(c.specs.vds_max_v)} V</td><td class="num">${fmt(c.specs.id_max_a)} A</td>
      <td class="num">${fmt(c.specs.vgs_th_max_v)} V</td><td class="num">${fmt(c.specs.rds_on_max_ohm)} Ω</td>
      <td class="num">${fmt(c.specs.pd_max_w)} W</td>
      <td class="num">${fmt(c.electrical_suitability_score, 1)}<div class="bar"><i style="width:${Math.min(100, c.electrical_suitability_score)}%"></i></div></td>
      <td class="num">${fmt(c.logistic_compatibility_probability * 100, 1)}%</td>
      <td>${c.requires_human_review ? `<span class="chip warn">Review: ${c.missing_required_specs.concat(c.missing_optional_specs).map(esc).join(", ")}</span>` : `<span class="chip ok">Complete</span>`}</td>
      <td>${ds ? `<a href="${esc(ds)}" target="_blank" rel="noopener">${esc(c.datasheet.revision || "datasheet")}</a>` : "—"}
        ${c.datasheet?.evidence ? `<details><summary>evidence</summary><p class="small">${esc(c.datasheet.evidence)}</p></details>` : ""}</td>
    </tr>`;
  }).join("");
  const rejected = r.rejected_candidates.map((c) => `<tr><td><b>${esc(c.part_number)}</b>
      <div class="muted small">${esc(c.manufacturer)}</div></td><td>${esc(c.package)}</td>
      <td class="small">${c.violations.map(esc).join("<br>")}</td></tr>`).join("");

  $("#recommend-out").innerHTML = `
    <div class="grid-4">
      ${stat("Catalog parts", s.total_catalog_candidates)}
      ${stat("Eligible", s.eligible_count, "", s.eligible_count ? "ok" : "bad")}
      ${stat("Rejected", s.rejected_count)}
      ${stat("Need review", s.flagged_missing_specs_count, "missing specs")}
    </div>
    ${requirementsCard(r.operating_requirements, r.target_component)}
    <div class="card"><h2>Eligible replacements</h2>
      ${eligible ? `<div class="table-wrap"><table class="table">
        <thead><tr><th>Part</th><th>Package</th><th class="num">V<sub>DS</sub></th><th class="num">I<sub>D</sub></th>
        <th class="num">V<sub>GS(th)</sub></th><th class="num">R<sub>DS(on)</sub></th><th class="num">P<sub>D</sub></th>
        <th class="num">Suitability</th><th class="num">Compat. prob.</th><th>Specs</th><th>Datasheet</th></tr></thead>
        <tbody>${eligible}</tbody></table></div>` : `<p class="muted">No catalog part meets these requirements.</p>`}
      <p class="note">${esc(r.disclaimer)}</p>
      <button class="btn ghost" id="to-ranking" ${s.eligible_count ? "" : "disabled"}>Rank these by supplier →</button>
    </div>
    <div class="card"><details><summary>${s.rejected_count} rejected part(s) and why</summary>
      <table class="table compact"><thead><tr><th>Part</th><th>Package</th><th>Violations</th></tr></thead>
      <tbody>${rejected}</tbody></table></details></div>`;
  $("#to-ranking").addEventListener("click", () => {
    $("select[name=reference]", $("#rank-form")).value = r.target_component.reference;
    showTab("rank");
    $("#rank-form").requestSubmit();
  });
}

/* ===================================================== Module 4: ranking */
$$("#rank-form input[type=range]").forEach((el) => el.addEventListener("input", () => {
  el.previousElementSibling.textContent = Number(el.value).toFixed(2);
}));

$("#rank-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const button = $("button[type=submit]", event.target);
  busy(button, async () => {
    const payload = formPayload(event.target);
    // Carry the Module 3 overrides over so both tabs rank the same candidate set.
    Object.assign(payload, Object.fromEntries(Object.entries(formPayload($("#recommend-form")))
      .filter(([k]) => k !== "reference")));
    const report = await api(`/api/designs/${designId}/ranking`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    renderRanking(report);
  });
});

function sparkline(history, forecast) {
  const values = [...history, ...forecast];
  if (values.length < 2) return "";
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const x = (i) => (i / (values.length - 1)) * 110 + 2;
  const y = (v) => 24 - ((v - min) / span) * 20;
  const path = (pts, offset) => pts.map((v, i) => `${i ? "L" : "M"}${x(i + offset).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const join = history.length - 1;
  return `<svg width="114" height="28" viewBox="0 0 114 28" aria-label="price history and forecast">
    <path d="${path(history, 0)}" fill="none" stroke="currentColor" stroke-width="1.5" opacity=".7"/>
    <path d="${path([history[join], ...forecast], join)}" fill="none" stroke="var(--accent)" stroke-width="1.5" stroke-dasharray="3 2"/>
  </svg>`;
}

function renderRanking(r) {
  const cur = r.purchasing_conditions.currency;
  const qty = r.purchasing_conditions.quantity;
  const ps = r.price_summary || {};
  const alerts = r.alerts || {};
  const alertList = [
    ["Stale quotes", alerts.stale_quote_parts], ["Insufficient stock", alerts.insufficient_stock_parts],
    ["Missing specs", alerts.missing_spec_parts],
  ].filter(([, list]) => list && list.length);

  const rows = r.ranked_candidates.map((c) => {
    const q = c.best_quote;
    const ml = c.ml_predictions || {};
    const lstm = ml.lstm_forecast || {};
    const others = (q.all_supplier_quotes || []).map((o) => `<tr><td>${esc(o.supplier)}</td><td class="mono">${esc(o.sku)}</td>
        <td class="num">${fmt(o.original_unit_price, 4)} ${esc(o.original_currency)}</td>
        <td class="num">${fmt(o.normalized_unit_price, 4)} ${esc(cur)}</td><td class="num">${fmt(o.stock, 0)}</td>
        <td class="num">${fmt(o.lead_time_days, 0)} d</td><td class="num">${fmt(o.quote_age_days, 1)} d${o.is_stale_quote ? " ⚠" : ""}</td></tr>`).join("");
    return `<tr>
      <td class="num"><b>#${c.rank}</b></td>
      <td><b>${esc(c.part_number)}</b><div class="muted small">${esc(c.manufacturer)}</div></td>
      <td>${esc(q.supplier)}<div class="muted small mono">${esc(q.sku)}</div></td>
      <td class="num">${fmt(q.normalized_unit_price, 4)}<div class="muted small">${fmt(q.total_price)} total</div></td>
      <td class="num">${fmt(q.stock, 0)}${q.sufficient_stock ? "" : ` <span class="chip bad">short</span>`}<div class="muted small">${fmt(q.lead_time_days, 0)} d lead</div></td>
      <td class="num"><b>${fmt(c.scores.total_score, 1)}</b><div class="bar"><i style="width:${Math.min(100, c.scores.total_score)}%"></i></div>
        <div class="muted small">C ${fmt(c.scores.cost_score, 0)} · P ${fmt(c.scores.performance_score, 0)} · S ${fmt(c.scores.stock_score, 0)}${c.scores.penalty ? ` · −${fmt(c.scores.penalty, 0)}` : ""}</div></td>
      <td class="small">${ml.linear_regression_valuation ? `<span class="chip">${esc(ml.linear_regression_valuation.replace(/_/g, " "))}</span>
        <div class="muted">fair ${fmt(ml.linear_regression_fair_unit_price, 4)}</div>` : "—"}</td>
      <td class="small">${lstm.price_history_6w ? `${sparkline(lstm.price_history_6w, lstm.price_forecast_3w || [])}
        <div class="muted">next ${fmt(lstm.predicted_next_unit_price, 4)}</div>` : "—"}</td>
      <td class="small">${esc(c.tradeoff_explanation)}
        ${others ? `<details><summary>${q.all_supplier_quotes.length} supplier quote(s)</summary>
        <table class="table compact"><thead><tr><th>Supplier</th><th>SKU</th><th class="num">Quoted</th><th class="num">Normalized</th>
        <th class="num">Stock</th><th class="num">Lead</th><th class="num">Age</th></tr></thead><tbody>${others}</tbody></table></details>` : ""}</td>
    </tr>`;
  }).join("");

  const best = r.ranked_candidates[0];
  $("#rank-out").innerHTML = `
    <div class="grid-4">
      ${stat("Top pick", best ? esc(best.part_number) : "—", best ? `${esc(best.best_quote.supplier)} · score ${fmt(best.scores.total_score, 1)}` : "", best ? "ok" : "bad")}
      ${stat("Unit price range", ps.lowest_unit_price !== undefined ? `${fmt(ps.lowest_unit_price, 4)}–${fmt(ps.highest_unit_price, 4)}` : "—", `${esc(cur)} @ qty ${fmt(qty, 0)}`)}
      ${stat("Max savings", ps.max_total_savings_at_quantity !== undefined ? `${fmt(ps.max_total_savings_at_quantity)} ${esc(cur)}` : "—", "cheapest vs most expensive order")}
      ${stat("Weights", `${fmt(r.weights.cost)} / ${fmt(r.weights.performance)} / ${fmt(r.weights.stock)}`, "cost / performance / stock")}
    </div>
    ${alertList.map(([label, list]) => `<div class="alert warn"><b>${esc(label)}:</b> ${list.map(esc).join(", ")}</div>`).join("")}
    <div class="card"><h2>Ranked candidates for ${esc(r.target_component.reference)}</h2>
      ${rows ? `<div class="table-wrap"><table class="table">
        <thead><tr><th class="num">Rank</th><th>Part</th><th>Best supplier</th><th class="num">Unit (${esc(cur)})</th>
        <th class="num">Stock</th><th class="num">Score</th><th>Fair price (LR)</th><th>Price trend (LSTM)</th><th>Trade-offs</th></tr></thead>
        <tbody>${rows}</tbody></table></div>` : `<p class="muted">No eligible candidate has a supplier quote.</p>`}
      ${r.unquoted_candidates?.length ? `<p class="note">Eligible but not quoted: ${r.unquoted_candidates.map((u) => esc(u.part_number || u)).join(", ")}</p>` : ""}
      <p class="note">${esc(r.disclaimer)}</p>
    </div>`;
}
