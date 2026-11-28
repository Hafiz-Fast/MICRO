"use strict";
/* The browser only collects the photo and shows results. All four modules run on the
   server in one call (POST /api/analyze), which also writes the plain-language text. */

const SEVERITY_COLOR = { serious: "#e5484d", minor: "#f5a524" };
const STEPS = [
  { key: "inspection", short: "Faults", render: renderInspection },
  { key: "circuit", short: "Circuit", render: renderCircuit },
  { key: "replacements", short: "Parts", render: renderReplacements },
  { key: "purchasing", short: "Where to buy", render: renderPurchasing },
  { key: "summary", short: "Summary", render: renderSummary },
];

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const usd = (v, digits = 2) => (v === null || v === undefined ? "—"
  : `$${Number(v).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits })}`);
const num = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString());
const safeUrl = (u) => {
  if (!u) return "";
  const url = /^https?:\/\//i.test(u) ? u : `https://${u}`;
  return /^https:\/\/[^\s"'<>]+$/i.test(url) ? url : "";
};
const plural = (n, word, many = `${word}s`) => `${n} ${n === 1 ? word : many}`;

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { el.hidden = true; }, 7000);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try { body = await response.json(); } catch { /* not JSON */ }
  if (!response.ok) {
    let detail = body?.detail ?? response.statusText;
    if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
    throw new Error(detail);
  }
  return body;
}

/* ------------------------------------------------------------ screens */
const state = { report: null, image: null, heat: null, step: 0 };

function showScreen(name) {
  $$(".screen").forEach((s) => s.classList.toggle("active", s.id === `screen-${name}`));
  $("#stepper").hidden = name !== "result";
  $("#restart").hidden = name === "start";
  window.scrollTo({ top: 0 });
}

$("#restart").addEventListener("click", () => {
  state.report = null;
  showScreen("start");
});

/* ------------------------------------------------------------ input */
let sampleOffset = 0;
async function loadSamples() {
  try {
    const data = await api(`/api/samples?limit=8&offset=${sampleOffset}`);
    if (!data.total) { $("#examples-block").hidden = true; return; }
    $("#samples").innerHTML = data.samples.map((s) =>
      `<button type="button" data-index="${s.index}" title="Example board ${s.index + 1}">
         <img loading="lazy" src="/api/samples/${s.index}/image" alt="Example board ${s.index + 1}"></button>`).join("");
    sampleOffset = (sampleOffset + data.samples.length) % data.total;
  } catch { $("#examples-block").hidden = true; }
}
loadSamples();
$("#more-samples").addEventListener("click", loadSamples);

$("#samples").addEventListener("click", async (event) => {
  const index = event.target.closest("button[data-index]")?.dataset.index;
  if (index === undefined) return;
  const blob = await fetch(`/api/samples/${index}/image`).then((r) => r.blob());
  const form = new FormData();
  form.append("sample_index", index);
  analyze(form, blob);
});

const input = $("#image-input");
const dropzone = $("#dropzone");
input.addEventListener("change", () => { if (input.files[0]) analyzeFile(input.files[0]); input.value = ""; });
["dragenter", "dragover"].forEach((e) => dropzone.addEventListener(e, (ev) => {
  ev.preventDefault(); dropzone.classList.add("drag");
}));
["dragleave", "drop"].forEach((e) => dropzone.addEventListener(e, () => dropzone.classList.remove("drag")));
dropzone.addEventListener("drop", (ev) => {
  ev.preventDefault();
  if (ev.dataTransfer.files[0]) analyzeFile(ev.dataTransfer.files[0]);
});

function analyzeFile(file) {
  const form = new FormData();
  form.append("image", file);
  analyze(form, file);
}

async function analyze(form, imageBlob) {
  const image = await createImageBitmap(imageBlob).catch(() => null);
  if (!image) { toast("That file isn't a photo we can open. Please choose a JPG or PNG image."); return; }
  showScreen("loading");
  try {
    state.report = await api("/api/analyze", { method: "POST", body: form });
    state.image = image;
    state.heat = null;
    goTo(0);
  } catch (error) {
    showScreen("start");
    toast(`Sorry, we couldn't check this board: ${error.message}`);
  }
}

/* ------------------------------------------------------------ step viewer */
function goTo(step) {
  state.step = Math.max(0, Math.min(STEPS.length - 1, step));
  showScreen("result");
  $("#stepper").innerHTML = STEPS.map((s, i) => `<button type="button" data-step="${i}"
      class="${i === state.step ? "current" : i < state.step ? "done" : ""}">
      <b>${i < state.step ? "✓" : i + 1}</b><span>${esc(s.short)}</span></button>`).join("");
  $("#step-body").innerHTML = "";
  STEPS[state.step].render($("#step-body"), state.report);
  $("#prev").classList.toggle("invisible", state.step === 0);
  $("#next").classList.toggle("invisible", state.step === STEPS.length - 1);
  $("#next").textContent = state.step === STEPS.length - 2 ? "See summary →" : "Next step →";
  $("#step-count").textContent = `Step ${state.step + 1} of ${STEPS.length}`;
}
$("#stepper").addEventListener("click", (e) => {
  const step = e.target.closest("[data-step]")?.dataset.step;
  if (step !== undefined) goTo(Number(step));
});
$("#prev").addEventListener("click", () => goTo(state.step - 1));
$("#next").addEventListener("click", () => goTo(state.step + 1));

const stepHeader = (number, title, what) => `
  <div class="step-head">
    <span class="step-num">Step ${number}</span>
    <h2>${esc(title)}</h2>
    <p class="muted">${esc(what)}</p>
  </div>`;

const verdictBox = (v) => `<div class="verdict ${v.level}">
    <span class="verdict-icon" aria-hidden="true">${v.level === "ok" ? "✓" : "!"}</span>
    <div><strong>${esc(v.title)}</strong><p>${esc(v.message)}</p></div></div>`;

const technical = (label, html) => `<details class="tech"><summary>${esc(label)}</summary>${html}</details>`;

/* ======================================================= Step 1: faults */
function renderInspection(root, report) {
  const r = report.inspection;
  root.innerHTML = `
    ${stepHeader(1, "Faults on your board", "We looked closely at every copper track (the thin lines that carry electricity) for manufacturing faults.")}
    ${verdictBox(r.verdict)}
    <div class="inspect">
      <div class="card">
        <div class="canvas-wrap"><canvas id="canvas"></canvas></div>
        <div class="row tight canvas-foot">
          <p class="muted small">Each box is one fault, labelled with its number and type.
            <span class="key"><i style="background:${SEVERITY_COLOR.serious}"></i>serious</span>
            <span class="key"><i style="background:${SEVERITY_COLOR.minor}"></i>minor</span></p>
          <div class="toggles">
            ${r.explanation ? `<label class="check small"><input id="show-heat" type="checkbox"> Show what the AI looked at</label>` : ""}
            <label class="check small"><input id="show-labels" type="checkbox" checked> Show labels</label>
          </div>
        </div>
        <div id="heat-legend" class="heat-legend" hidden><span>weak</span><i></i><span>strong evidence</span></div>
      </div>
      <div class="card">
        ${r.defects.length ? `<h3 class="mb">What we found</h3>
        <ul class="defect-list">${r.groups.map((g) => `
          <li class="${g.severity}" data-type="${esc(g.type)}">
            <div class="row tight"><strong>${esc(g.name)} × ${g.count}</strong>
              <span class="pill ${g.severity === "serious" ? "bad" : "warn"}">${g.severity}</span></div>
            <p>${esc(g.meaning)}</p>
            <p class="muted small">Fault number${g.count === 1 ? "" : "s"}: ${r.defects.filter((d) => d.type === g.type).map((d) => d.number).join(", ")}</p>
          </li>`).join("")}</ul>
        <p class="muted small">Point at a fault type to highlight it in the photo.</p>`
        : `<p>Every track we checked looks healthy. You can continue to see the circuit and parts for this board.</p>`}
      </div>
    </div>
    ${r.explanation && r.defects.length ? `
    <div class="card explain">
      <div class="row tight"><h3>Why the AI flagged each fault</h3><span class="pill info">Explainable AI</span></div>
      <p class="muted small">${esc(r.explanation.how_to_read)} ${esc(r.explanation.confidence_note)}</p>
      <div class="evidence-grid">${r.defects.map((d) => `
        <figure class="evidence" data-number="${d.number}">
          <div class="evidence-pics"><canvas data-crop="${d.number}" data-heat="0" title="Photo"></canvas>
            <canvas data-crop="${d.number}" data-heat="1" title="What the AI looked at"></canvas></div>
          <figcaption>
            <div class="row tight"><strong>${d.number}. ${esc(d.name)}</strong>
              <span class="pill ${d.severity === "serious" ? "bad" : "warn"}">${d.severity}</span></div>
            <div class="conf" title="Confidence ${d.confidence}%"><i style="width:${d.confidence}%"></i></div>
            <p class="small">${d.confidence}% confident${d.saliency ? `. The AI's evidence covers ${d.saliency.evidence_area}% of the box` : ""}.</p>
          </figcaption>
        </figure>`).join("")}</div>
    </div>` : ""}
    ${technical("Technical details", `
      <p class="small">Detector: ${esc(report.technical.detector.architecture)} (model version ${esc(report.technical.detector.source?.version ?? "?")}),
        confidence threshold ${report.technical.score_threshold}, ran in ${r.seconds} s.
        ${r.explanation ? `Explanation method: ${esc(r.explanation.method)}.` : ""}</p>
      <div class="table-wrap"><table class="table compact"><thead><tr><th>#</th><th>Class</th><th class="num">Confidence</th>
        <th class="num">Evidence area</th><th>Peak (x, y)</th><th>Box (x1, y1, x2, y2)</th></tr></thead>
      <tbody>${r.defects.map((d) => `<tr><td>${d.number}</td><td>${esc(d.type)}</td><td class="num">${(d.confidence_exact * 100).toFixed(1)}%</td>
        <td class="num">${d.saliency ? `${d.saliency.evidence_area}%` : "—"}</td><td class="mono">${d.saliency ? d.saliency.peak.join(", ") : "—"}</td>
        <td class="mono">${d.box.map(Math.round).join(", ")}</td></tr>`).join("")}</tbody></table></div>`)}`;

  const canvas = $("#canvas");
  const heatToggle = $("#show-heat");
  const redraw = (highlight = null) => drawDefects(canvas, state.image, r.defects, $("#show-labels").checked, highlight,
    heatToggle?.checked ? state.heat : null);
  redraw();
  $("#show-labels").addEventListener("change", () => redraw());
  heatToggle?.addEventListener("change", () => { $("#heat-legend").hidden = !heatToggle.checked; redraw(); });
  if (r.explanation) {
    loadHeat(r.explanation.overlay_png).then((heat) => {
      $$("canvas[data-crop]", root).forEach((c) =>
        drawCrop(c, state.image, heat, r.defects[Number(c.dataset.crop) - 1], c.dataset.heat === "1"));
      if (heatToggle?.checked) redraw();
    });
    $$(".evidence", root).forEach((fig) => {
      const d = r.defects[Number(fig.dataset.number) - 1];
      fig.addEventListener("mouseenter", () => drawDefects(canvas, state.image, [d], true, null, state.heat));
      fig.addEventListener("mouseleave", () => redraw());
    });
  }
  $$(".defect-list li").forEach((li) => {
    li.addEventListener("mouseenter", () => redraw(li.dataset.type));
    li.addEventListener("mouseleave", () => redraw());
  });
}

/* Saliency overlay: a transparent PNG from the server, the same size as the photo. */
async function loadHeat(dataUrl) {
  const blob = await fetch(dataUrl).then((res) => res.blob());
  state.heat = await createImageBitmap(blob);
  return state.heat;
}

function drawCrop(canvas, image, heat, defect, withHeat) {
  const [x1, y1, x2, y2] = defect.box;
  // Square window around the box with some context, so the fault is visible next to its tracks.
  const side = Math.min(Math.max(image.width, image.height), Math.max(x2 - x1, y2 - y1) * 2.2 + 24);
  const sx = Math.max(0, Math.min(image.width - side, (x1 + x2) / 2 - side / 2));
  const sy = Math.max(0, Math.min(image.height - side, (y1 + y2) / 2 - side / 2));
  const size = 160;
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(image, sx, sy, side, side, 0, 0, size, size);
  if (withHeat && heat) ctx.drawImage(heat, sx, sy, side, side, 0, 0, size, size);
  const k = size / side;
  ctx.strokeStyle = SEVERITY_COLOR[defect.severity];
  ctx.lineWidth = 2;
  ctx.strokeRect((x1 - sx) * k, (y1 - sy) * k, (x2 - x1) * k, (y2 - y1) * k);
}

function drawDefects(canvas, image, defects, showLabels = true, highlight = null, heat = null) {
  const ctx = canvas.getContext("2d");
  // Draw at 2x so labels stay sharp when the photo is shown large.
  const k = Math.max(1, Math.round(1280 / Math.max(image.width, image.height)));
  canvas.width = image.width * k;
  canvas.height = image.height * k;
  ctx.scale(k, k);
  ctx.drawImage(image, 0, 0);
  if (heat) ctx.drawImage(heat, 0, 0, image.width, image.height);
  const s = Math.max(1, image.width / 640);
  ctx.font = `700 ${11 * s}px system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  defects.forEach((d) => {
    const dim = highlight && d.type !== highlight;
    ctx.globalAlpha = dim ? 0.2 : 1;
    const [x1, y1, x2, y2] = d.box;
    const color = SEVERITY_COLOR[d.severity];
    ctx.lineWidth = (highlight && !dim ? 3.5 : 2.5) * s;
    ctx.strokeStyle = color;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = showLabels ? `${d.number} ${d.name}` : String(d.number);
    const w = ctx.measureText(label).width + 8 * s;
    const h = 16 * s;
    const lx = Math.min(image.width - w, Math.max(0, x1));
    const ly = y1 - h < 0 ? y2 : y1 - h;
    ctx.fillStyle = color;
    ctx.fillRect(lx, ly, w, h);
    ctx.fillStyle = "#000";
    ctx.fillText(label, lx + 4 * s, ly + h / 2 + 0.5 * s);
  });
  ctx.globalAlpha = 1;
}

/* ======================================================= Step 2: circuit */
const KIND_COLOR = {
  "Transistors": "#3fbf8c", "Chips": "#6aa8ff", "Resistors": "#d6a75a", "Capacitors": "#c78bf2",
  "Diodes": "#ef7f7f", "Coils (inductors)": "#5ccfd6", "Connectors": "#9aa5a0",
};
const kindColor = (kind) => KIND_COLOR[kind] || "#9aa5a0";

function renderCircuit(root, report) {
  const c = report.circuit;
  const parts = Object.fromEntries(c.parts.map((p) => [p.reference, p]));
  const first = c.parts.find((p) => p.replaceable) || c.parts[0];
  root.innerHTML = `
    ${stepHeader(2, "The circuit on your board", c.message)}
    <div class="callout"><strong>${esc(c.headline)}.</strong>
      ${c.check.ok ? "✓ " : "⚠ "}${esc(c.check.message)}
      ${c.defects_on_tracks ? ` ${plural(c.defects_on_tracks, "fault")} from step 1 ${c.defects_on_tracks === 1 ? "is" : "are"} on these tracks, so the wiring they cut or join would not work as designed.` : ""}</div>

    <div class="tiles">${c.groups.map((g) => `
      <div class="tile tinted" style="--k:${kindColor(g.name)}"><div class="tile-num">${g.count}</div><div><strong>${esc(g.name)}</strong>
        <p class="muted small">${esc(g.role)}</p></div></div>`).join("")}</div>

    <div class="card">
      <h3 class="mb">Explore the parts</h3>
      <p class="muted small">Click any part to see what it does and what it is wired to.</p>
      <div class="explorer">
        <div class="part-groups">${c.groups.map((g) => `
          <div class="part-group"><div class="small"><b>${esc(g.name)}</b> <span class="muted">· ${esc(g.role)}</span></div>
            <div class="part-chips">${g.references.map((ref) => `<button type="button" class="part-chip" data-ref="${esc(ref)}"
              style="--k:${kindColor(g.name)}">${esc(ref)}</button>`).join("")}</div></div>`).join("")}
        </div>
        <div id="part-detail" class="part-detail"></div>
      </div>
    </div>

    ${technical("See every part in a table", `
      <p class="small">Copper covers ${c.copper_coverage}% of the photo, in ${c.copper_regions} separate copper areas.</p>
      <div class="table-wrap"><table class="table compact"><thead><tr><th>Label on board</th><th>Type</th><th>Value / model</th><th>Wired to</th><th>Power lines</th></tr></thead>
      <tbody>${c.parts.map((p) => `<tr><td><b>${esc(p.reference)}</b></td><td>${esc(p.kind)}</td><td>${esc(p.value)}</td>
        <td>${p.neighbours.map((n) => esc(n.reference)).join(", ") || "—"}</td><td class="small">${p.power_lines.map(esc).join(", ") || "—"}</td></tr>`).join("")}</tbody></table></div>`)}`;

  const select = (ref) => {
    $$(".part-chip").forEach((b) => b.classList.toggle("selected", b.dataset.ref === ref));
    renderPartDetail($("#part-detail"), parts[ref]);
  };
  $(".explorer", root).addEventListener("click", (e) => {
    const ref = e.target.closest("[data-ref]")?.dataset.ref;
    if (ref && parts[ref]) select(ref);
  });
  select(first.reference);
}

function renderPartDetail(el, part) {
  const n = part.neighbours.length;
  const W = 340, H = 240, cx = W / 2, cy = 112, R = 86;
  const nodes = part.neighbours.map((nb, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / Math.max(n, 1);
    return { ...nb, x: cx + R * Math.cos(a) * 1.35, y: cy + R * Math.sin(a) };
  });
  const box = (x, y, label, color, big = false, ref = "") => {
    const w = big ? 78 : 50, h = big ? 34 : 26;
    return `<g ${ref ? `data-ref="${esc(ref)}" class="node"` : ""}>
      <rect x="${x - w / 2}" y="${y - h / 2}" width="${w}" height="${h}" rx="7" fill="var(--surface)" stroke="${color}" stroke-width="${big ? 3 : 2}"/>
      <text x="${x}" y="${y + 1}" text-anchor="middle" dominant-baseline="middle" font-size="${big ? 14 : 12}" font-weight="700" fill="var(--ink)">${esc(label)}</text></g>`;
  };
  el.innerHTML = `
    <div class="row tight"><h3>${esc(part.reference)} <span class="muted">· ${esc(part.value)}</span></h3>
      <span class="pill" style="background:color-mix(in srgb, ${kindColor(part.kind)} 22%, transparent)">${esc(part.kind)}</span></div>
    <p>${esc(part.sentence)}</p>
    <svg class="wiring" viewBox="0 0 ${W} ${H}" role="img" aria-label="Parts wired directly to ${esc(part.reference)}">
      ${nodes.map((p) => `<line x1="${cx}" y1="${cy}" x2="${p.x}" y2="${p.y}" stroke="var(--line)" stroke-width="2"/>`).join("")}
      ${nodes.map((p) => box(p.x, p.y, p.reference, kindColor(p.kind), false, p.reference)).join("")}
      ${box(cx, cy, part.reference, kindColor(part.kind), true)}
      ${n ? "" : `<text x="${cx}" y="${cy + 44}" text-anchor="middle" font-size="12" fill="var(--muted)">No direct signal wires. It only joins the power lines.</text>`}
      ${part.power_lines.length ? `<text x="${cx}" y="${H - 8}" text-anchor="middle" font-size="12" fill="var(--muted)">Also on: ${esc(part.power_lines.join(", "))}</text>` : ""}
    </svg>
    ${part.replaceable ? `<p class="small good">This is one of the transistors we find a modern replacement for in step 3.</p>` : ""}`;
}

/* ======================================================= Step 3: parts */
const TRANSISTOR = KIND_COLOR["Transistors"];
const refChip = (ref) => `<span class="ref-chip" style="--k:${TRANSISTOR}">${esc(ref)}</span>`;

function renderReplacements(root, report) {
  const r = report.replacements;
  root.innerHTML = `
    ${stepHeader(3, "Replacement parts", r.message)}
    <div class="callout" style="--k:${TRANSISTOR}"><strong>${esc(r.headline)}.</strong></div>
    ${r.items.map((item) => `
      <div class="card part tinted" style="--k:${TRANSISTOR}">
        <div class="part-head">
          <div><span class="muted small">Transistor ${refChip(item.reference)}</span>
            <h3>Original: <span class="old-part">${esc(item.original)}</span></h3></div>
          <span class="arrow" aria-hidden="true">→</span>
          <div>${item.best ? `<span class="muted small">Our pick</span>
            <h3><span class="new-part">${esc(item.best.part_number)}</span></h3>
            <span class="muted small">by ${esc(item.best.manufacturer)}</span>`
            : `<h3 class="bad">No fitting part found</h3>`}</div>
        </div>
        <div class="grid-2 tight">
          <div class="soft-box"><p class="small"><b>A replacement must:</b></p>
            <ul class="checks">${item.needs.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></div>
          <div class="soft-box"><p class="small"><b>Our search:</b> we checked ${item.checked} parts and
            ${plural(item.fitting, "part")} ${item.fitting === 1 ? "meets" : "meet"} every requirement.
            ${item.best ? `Our pick is <b>${esc(item.best.part_number)}</b>: it does the job safely and is the best value to buy (see the next step).` : ""}</p>
            ${item.best?.needs_review ? `<p class="small warn-text">Some of its specifications are missing from our catalog, so please double-check its datasheet.</p>` : ""}
            ${safeUrl(item.best?.datasheet_url) ? `<a class="small" href="${esc(safeUrl(item.best.datasheet_url))}" target="_blank" rel="noopener">Open the manufacturer's datasheet ↗</a>` : ""}</div>
        </div>
        ${technical(`All ${item.fitting} fitting parts and why ${item.rejected.length} others were rejected`, `
          <div class="table-wrap"><table class="table compact"><thead><tr><th>Part</th><th class="num">Max volts</th>
            <th class="num">Max current</th><th class="num">Switch-on voltage</th><th class="num">Resistance when on</th></tr></thead>
          <tbody>${item.options.map((o) => `<tr><td><b>${esc(o.part_number)}</b> <span class="muted">${esc(o.manufacturer)}</span></td>
            <td class="num">${num(o.specs.vds_max_v)} V</td><td class="num">${num(o.specs.id_max_a * 1000)} mA</td>
            <td class="num">${num(o.specs.vgs_th_max_v)} V</td><td class="num">${num(o.specs.rds_on_max_ohm)} Ω</td></tr>`).join("")}</tbody></table></div>
          <div class="table-wrap"><table class="table compact"><thead><tr><th>Rejected part</th><th>Reason</th></tr></thead>
          <tbody>${item.rejected.map((x) => `<tr><td><b>${esc(x.part_number)}</b></td><td class="small">${x.reasons.map(esc).join("<br>")}</td></tr>`).join("")}</tbody></table></div>`)}
      </div>`).join("")}`;
}

/* ======================================================= Step 4: buying */
function trendLine(trend) {
  const values = [...trend.history, ...trend.forecast];
  if (values.length < 2) return "";
  // Keep at least ±10% of vertical range so tiny changes don't look like big swings.
  const mid = (Math.min(...values) + Math.max(...values)) / 2;
  const min = Math.min(...values, mid * 0.9), max = Math.max(...values, mid * 1.1), span = max - min || 1;
  const x = (i) => (i / (values.length - 1)) * 196 + 2;
  const y = (v) => 34 - ((v - min) / span) * 28;
  const path = (pts, offset) => pts.map((v, i) => `${i ? "L" : "M"}${x(i + offset).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const join = trend.history.length - 1;
  return `<svg class="trend" viewBox="0 0 200 40" aria-label="Price trend and forecast">
    <path d="${path(trend.history, 0)}" fill="none" stroke="currentColor" stroke-width="2" opacity=".55"/>
    <path d="${path([trend.history[join], ...trend.forecast], join)}" fill="none" stroke="var(--accent)" stroke-width="2" stroke-dasharray="4 3"/>
  </svg><div class="muted small">Solid: past 6 weeks (simulated) · dashed: forecast</div>`;
}

const TREND_COLOR = { up: "#ef7f7f", down: "#3fbf8c", flat: "#6aa8ff" };

function renderPurchasing(root, report) {
  const r = report.purchasing;
  root.innerHTML = `
    ${stepHeader(4, "Where to buy", r.message)}
    <div class="callout" style="--k:${TRANSISTOR}"><strong>${esc(r.headline)}.</strong> Buying all of them costs about <b>${usd(r.total_price)}</b>.
      <span class="muted small">Prices are from a saved supplier price list, so check the live price before ordering.</span></div>
    ${r.items.map((p) => !p.available ? `<div class="card"><h3>Transistor ${refChip(p.reference)}</h3><p>${esc(p.message)}</p></div>` : `
      <div class="card buy tinted" style="--k:${TRANSISTOR}">
        <div class="buy-head">
          <div><span class="muted small">For transistor ${refChip(p.reference)}</span>
            <h3><span class="new-part">${esc(p.part_number)}</span> from <span class="good">${esc(p.supplier)}</span></h3>
            <span class="muted small">Supplier code ${esc(p.sku)}</span></div>
          <div class="price"><div class="big-num">${usd(p.total_price)}</div>
            <div class="muted small">${usd(p.unit_price, 3)} each × ${r.quantity}</div></div>
        </div>
        <div class="facts">
          <div style="--k:${p.enough_stock ? "#3fbf8c" : "#ef7f7f"}"><span class="muted small">In stock</span><strong>${num(p.in_stock)}</strong>
            <span class="small ${p.enough_stock ? "good" : "bad"}">${p.enough_stock ? "Enough for your order" : "Not enough for your order"}</span></div>
          <div style="--k:#6aa8ff"><span class="muted small">Delivery</span><strong>${plural(p.delivery_days, "day")}</strong></div>
          <div style="--k:${TREND_COLOR[p.trend?.direction] || "#9aa5a0"}"><span class="muted small">Price next week</span><strong>${{ up: "Rising ↑", down: "Falling ↓", flat: "Steady" }[p.trend?.direction] ?? "—"}</strong></div>
        </div>
        ${p.value_note ? `<p class="small">💲 ${esc(p.value_note)}</p>` : ""}
        ${p.trend ? `<div class="trend-box"><p class="small"><b>Price outlook:</b> the price ${esc(p.trend.text)}.</p>${trendLine(p.trend)}</div>` : ""}
        ${technical(`Compare all ${p.alternatives.length} options`, `
          <div class="table-wrap"><table class="table compact"><thead><tr><th>Rank</th><th>Part</th><th>Supplier</th><th class="num">Each</th>
            <th class="num">Total</th><th class="num">Stock</th><th class="num">Delivery</th><th class="num">Score</th></tr></thead>
          <tbody>${p.alternatives.map((a) => `<tr><td>#${a.rank}</td><td><b>${esc(a.part_number)}</b></td><td>${esc(a.supplier)}</td>
            <td class="num">${usd(a.unit_price, 3)}</td><td class="num">${usd(a.total_price)}</td><td class="num">${num(a.in_stock)}</td>
            <td class="num">${a.delivery_days} d</td><td class="num">${a.score}</td></tr>`).join("")}</tbody></table></div>
          <p class="small muted">${esc(p.why)}</p>`)}
      </div>`).join("")}`;
}

/* ======================================================= Summary */
function renderSummary(root, report) {
  const s = report.summary;
  root.innerHTML = `
    <div class="step-head"><span class="step-num">Summary</span><h2>Your board report</h2>
      <p class="muted">Everything we found, on one page.</p></div>
    ${verdictBox(s.verdict)}
    <div class="tiles">
      <div class="tile"><div class="tile-num">${s.defect_count}</div><div><strong>Faults found</strong><p class="muted small">See step 1</p></div></div>
      <div class="tile"><div class="tile-num">${s.part_count}</div><div><strong>Parts on the board</strong><p class="muted small">See step 2</p></div></div>
      <div class="tile"><div class="tile-num">${usd(s.total_price, 0)}</div><div><strong>Total parts cost</strong><p class="muted small">${report.purchasing.quantity} of each</p></div></div>
      <div class="tile"><div class="tile-num">${s.delivery_days ?? "—"}</div><div><strong>Days to get everything</strong><p class="muted small">Slowest delivery</p></div></div>
    </div>
    <div class="card"><h3 class="mb">Shopping list</h3>
      ${s.shopping_list.length ? `<table class="table"><thead><tr><th>Replaces</th><th>Buy this part</th><th>From</th><th class="num">Cost</th></tr></thead>
      <tbody>${s.shopping_list.map((i) => `<tr><td>Transistor ${esc(i.reference)}</td><td><b>${esc(i.part_number)}</b></td>
        <td>${esc(i.supplier)}</td><td class="num">${usd(i.total_price)}</td></tr>`).join("")}
        <tr class="total"><td colspan="3">Total</td><td class="num">${usd(s.total_price)}</td></tr></tbody></table>`
        : `<p class="muted">No parts to buy.</p>`}
    </div>
    <p class="note">Recommendations are automatic. Before ordering in bulk, have an engineer confirm the parts against their datasheets.</p>`;
}
