/* PACE — simple product page. Talks directly to the PACE inference container:
 * GET /api/health, POST /api/predict. Nothing is stored in the browser except the server URL. */
"use strict";

const $ = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v == null || Number.isNaN(+v) ? "—" : Number(v).toFixed(d));
const api = () => localStorage.getItem("pace.api") ||
  (location.protocol.startsWith("http") ? location.origin : "http://localhost:8000");

let file = null, online = false, lastResult = null;

// ── server status ──────────────────────────────────────────────────────────
async function refreshStatus() {
  const el = $("status");
  try {
    const r = await fetch(`${api()}/api/health`, { cache: "no-store" });
    if (!r.ok) throw new Error(r.status);
    const h = await r.json();
    online = true;
    el.className = "status ok";
    $("status-text").textContent = `Online · ${h.n_models} models`;
  } catch {
    online = false;
    el.className = "status bad";
    $("status-text").textContent = "Server offline";
  }
  el.title = `${api()} (click to change)`;
  updateButton();
}
$("status").onclick = () => {
  const v = prompt("PACE server URL", api());
  if (v) { localStorage.setItem("pace.api", v.trim().replace(/\/+$/, "")); refreshStatus(); }
};

// ── file selection ─────────────────────────────────────────────────────────
const drop = $("drop");
$("file").onchange = (e) => setFile(e.target.files[0]);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); setFile(e.dataTransfer.files[0]); };

const isNpy = (f) => !!f && f.name.toLowerCase().endsWith(".npy");
["lm-kind", "lm-w", "lm-h"].forEach((id) => ($(id).oninput = () => { syncNpyOpts(); updateButton(); }));
function syncNpyOpts() {
  $("npy-opts").classList.toggle("hidden", !isNpy(file));
  const prepared = $("lm-kind").value === "prepared";
  $("lm-size").classList.toggle("hidden", prepared);
  $("lm-hint").textContent = prepared
    ? "A (300, 33, 2) array made by src/preprocess.py: hip-centred and scaled by shoulder width."
    : $("lm-kind").value === "auto"
      ? "Prepared PACE arrays are recognised automatically. For MediaPipe landmarks, give the size of the video they came from."
      : "MediaPipe landmarks are in image coordinates, so give the size of the video they came from.";
}

function setFile(f) {
  file = f || null;
  drop.classList.toggle("has", !!file);
  syncNpyOpts();
  if (file) {
    const mb = file.size / 1e6;
    $("drop-main").textContent = file.name;
    $("drop-sub").textContent = `${mb >= 1 ? mb.toFixed(1) + " MB" : Math.ceil(file.size / 1e3) + " kB"} · click to choose another file`;
  } else {
    $("drop-main").innerHTML = "Drop a file here or <u>browse</u>";
    $("drop-sub").textContent = "The file is deleted from the server after scoring.";
    $("file").value = "";
  }
  updateButton();
}
function updateButton() {
  const needSize = isNpy(file) && $("lm-kind").value === "mediapipe" && !($("lm-w").value > 0 && $("lm-h").value > 0);
  $("run").disabled = !file || !online || needSize;
  $("run").textContent = online ? "Analyze" : "Server offline";
}

// ── views ──────────────────────────────────────────────────────────────────
function view(id) { ["v-upload", "v-run", "v-err", "v-res"].forEach((v) => $(v).classList.toggle("hidden", v !== id)); }
document.querySelectorAll("[data-reset]").forEach((b) => (b.onclick = () => { setFile(null); view("v-upload"); }));

// ── analysis ───────────────────────────────────────────────────────────────
$("run").onclick = () => {
  if (!file) return;
  const isVideo = !isNpy(file), t0 = performance.now(), name = file.name;
  view("v-run");
  $("run-title").textContent = "Uploading…";
  const tick = setInterval(() => {
    const s = Math.round((performance.now() - t0) / 1000);
    $("run-sub").textContent = `${s} s${isVideo ? " · a 5-second video takes about half a minute" : ""}`;
  }, 500);

  const fd = new FormData();
  fd.append("file", file, name);
  if (!isVideo) {
    fd.append("landmarks", $("lm-kind").value);
    for (const [k, id] of [["width", "lm-w"], ["height", "lm-h"], ["fps", "lm-fps"]])
      if ($(id).value > 0 && !($("lm-kind").value === "prepared")) fd.append(k, $(id).value);
  }
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `${api()}/api/predict`);
  xhr.responseType = "json";
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) $("run-title").textContent = `Uploading… ${Math.round(100 * e.loaded / e.total)}%`; };
  xhr.upload.onload = () => { $("run-title").textContent = isVideo ? "Tracking the body and scoring…" : "Scoring…"; };
  xhr.onload = () => {
    clearInterval(tick);
    if (xhr.status === 200 && xhr.response) showResult(xhr.response, name);
    else showError((xhr.response && xhr.response.detail) || `The server returned an error (HTTP ${xhr.status}).`);
  };
  xhr.onerror = () => { clearInterval(tick); showError(`Could not reach the PACE server at ${api()}.`); };
  xhr.send(fd);
};

function showError(msg) { $("err-msg").textContent = msg; view("v-err"); }

function showResult(r, name) {
  const { skeleton, ...details } = r;   // the replay data is left out of the JSON download
  lastResult = { file: name, analyzed: new Date().toISOString(), ...details };

  const probs = r.member_probabilities, n = probs.length;
  const above = probs.filter((p) => p >= r.threshold).length;
  const agree = r.above_threshold ? above : n - above;

  $("res-file").textContent = name;
  $("res-score").textContent = fmt(r.probability);
  $("res-pill").className = `pill ${r.above_threshold ? "above" : "below"}`;
  $("res-pill").textContent = r.above_threshold ? "Above model threshold" : "Below model threshold";
  $("res-fill").style.width = `${Math.min(100, r.probability * 100)}%`;
  $("res-thr").style.left = `${r.threshold * 100}%`;
  $("res-thr-label").style.left = `${r.threshold * 100}%`;
  $("res-thr-label").textContent = `threshold ${fmt(r.threshold)}`;

  const v = r.video, lm = r.landmarks;
  const rows = [
    ["Models in agreement", `${agree} of ${n}`],
    ["Spread across models", `± ${fmt(r.probability_sd)}`],
    ["Frames with body tracked", `${r.n_detected_frames} of 300`],
    ["Frames discarded", r.n_frames_rejected_implausible],
    ["Input", v ? `Video · ${v.width}×${v.height}` : lm ? `MediaPipe · ${lm.width}×${lm.height}` : "Prepared array"],
    ["Frame rate", v ? `${fmt(v.fps, 0)} fps` : lm && lm.fps ? `${fmt(lm.fps, 0)} fps` : "—"],
    ["Processing time", `${fmt(r.total_seconds, 1)} s`],
    ["Score range", `${fmt(Math.min(...probs))} – ${fmt(Math.max(...probs))}`],
  ];
  $("res-details").innerHTML = "";
  for (const [k, val] of rows) {
    const d = document.createElement("div");
    d.innerHTML = "<dt></dt><dd></dd>";
    d.firstChild.textContent = k; d.lastChild.textContent = val;
    $("res-details").appendChild(d);
  }

  const notes = [];
  if (r.n_detected_frames < 30) notes.push("Very little of the recording was tracked. Re-record with the whole body in view.");
  else if (r.n_detected_frames < 90) notes.push("Only a short stretch of walking was tracked, so the score is less certain.");
  const cut = (v || lm || {}).truncated_frames;
  if (cut > 0) notes.push(`Only the first 300 frames were analyzed (${cut} frames ignored).`);
  if (agree < Math.ceil(n * 0.75)) notes.push(`The models disagree (${agree} of ${n} on the same side of the threshold).`);
  $("res-notes").innerHTML = "";
  for (const t of notes) { const li = document.createElement("li"); li.textContent = t; $("res-notes").appendChild(li); }

  view("v-res");
  renderReplay(r);
  $("analyze").scrollIntoView({ behavior: "smooth" });
}

// ── movement replay & selected segments ────────────────────────────────────
const T = 300;
const EDGES = [[11,12],[11,23],[12,24],[23,24],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
  [12,14],[14,16],[16,18],[16,20],[16,22],[18,20],[23,25],[25,27],[27,29],[29,31],[27,31],
  [24,26],[26,28],[28,30],[30,32],[28,32],[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10]];
const LEFT = new Set([1,2,3,7,9,11,13,15,17,19,21,23,25,27,29,31]);
const RIGHT = new Set([4,5,6,8,10,12,14,16,18,20,22,24,26,28,30,32]);
const COL = { left: "#257de0", right: "#f47230", centre: "#9aa3ad", grid: "#e6e9ee", axis: "#c2c8d0", ink: "#0f1720", bar: "#257de0" };
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
let rp = null;   // replay state for the current result

function stopReplay() {
  if (!rp) return;
  rp.playing = false; cancelAnimationFrame(rp.raf); $("rp-play").textContent = "Play";
}
document.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", stopReplay));

function renderReplay(r) {
  stopReplay();
  const sk = r.skeleton, vm = sk.valid;
  const validIdx = vm.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
  const lastValid = validIdx.length ? validIdx[validIdx.length - 1] : T - 1;
  // bounds from each frame's extent: the middle half of frames (25th–75th percentile) plus a 10%
  // margin, so turning or glitched frames do not shrink the figure
  const ext = [[], [], [], []];
  for (const i of validIdx) {
    const px = sk.positions[i].map((p) => p[0]), py = sk.positions[i].map((p) => p[1]);
    ext[0].push(Math.min(...px)); ext[1].push(Math.max(...px)); ext[2].push(Math.min(...py)); ext[3].push(Math.max(...py));
  }
  const q = (a, p) => { const b = a.slice().sort((m, n) => m - n); return b[Math.min(b.length - 1, Math.floor(p * b.length))]; };
  let bounds = [-2, 2, -4, 4];
  if (validIdx.length) {
    const [bx0, bx1, by0, by1] = [q(ext[0], 0.25), q(ext[1], 0.75), q(ext[2], 0.25), q(ext[3], 0.75)];
    const mx = 0.1 * (bx1 - bx0), my = 0.1 * (by1 - by0);
    bounds = [bx0 - mx, bx1 + mx, by0 - my, by1 + my];
  }
  const sel = r.selection, L = sel ? sel.block_size : 15;
  const blockFrac = {};
  if (sel) for (const b of sel.blocks) blockFrac[b.block] = b.selected_by_fraction_of_models;
  rp = { r, sk, frame: validIdx[0] || 0, playing: false, raf: 0, last: 0, lastValid, L, blockFrac, bounds,
    nM: r.member_probabilities.length, span: Math.min(T, Math.ceil((lastValid + 1) / L) * L),
    fps: (r.video && r.video.fps > 1 && r.video.fps) || (r.landmarks && r.landmarks.fps > 1 && r.landmarks.fps) || 30 };

  const scrub = $("rp-scrub");
  scrub.max = lastValid; scrub.value = rp.frame;
  scrub.oninput = () => { rp.frame = +scrub.value; drawFrame(); };
  $("rp-play").onclick = () => {
    rp.playing = !rp.playing;
    $("rp-play").textContent = rp.playing ? "Pause" : "Play";
    if (rp.playing) { rp.last = performance.now(); rp.raf = requestAnimationFrame(tick); }
  };
  $("rp-info").textContent = sel ? `${sel.n_valid_blocks} tracked blocks · budget ${sel.budget_blocks} per model` : "";
  renderSelection();
  drawFrame();
}

function tick(now) {
  if (!rp || !rp.playing) return;
  rp.frame += ((now - rp.last) / 1000) * rp.fps * +$("rp-speed").value;
  rp.last = now;
  if (rp.frame > rp.lastValid) rp.frame = 0;
  $("rp-scrub").value = Math.floor(rp.frame);
  drawFrame();
  rp.raf = requestAnimationFrame(tick);
}

function drawFrame() {
  if (!rp) return;
  const f = Math.floor(rp.frame), cv = $("skel"), ctx = cv.getContext("2d");
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const [x0, x1, y0, y1] = rp.bounds, pad = 28;
  const s = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const ox = W / 2 - s * (x0 + x1) / 2, oy = H / 2 - s * (y0 + y1) / 2;
  const P = (p) => [ox + s * p[0], oy + s * p[1]];
  ctx.strokeStyle = COL.grid; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, oy + s * y1 + 10); ctx.lineTo(W - pad, oy + s * y1 + 10); ctx.stroke();
  if (rp.sk.valid[f]) {
    const g = f - 6;      // faint trace of the pose 6 frames earlier
    if (g >= 0 && rp.sk.valid[g]) { ctx.globalAlpha = 0.18; drawSkeleton(ctx, rp.sk.positions[g].map(P), 2); ctx.globalAlpha = 1; }
    drawSkeleton(ctx, rp.sk.positions[f].map(P), 3);
  } else {
    ctx.fillStyle = COL.centre; ctx.font = "13px system-ui"; ctx.textAlign = "center";
    ctx.fillText("No pose detected in this frame", W / 2, H / 2);
  }
  $("rp-frame").textContent = `frame ${f + rp.r.onset_frame} · ${(f / rp.fps).toFixed(2)} s`;
  const frac = rp.blockFrac[Math.floor(f / rp.L)] || 0;
  $("rp-badge").innerHTML = frac > 0
    ? `<span class="sel${frac >= 0.5 ? "" : " weak"}">Selected by ${Math.round(frac * rp.nM)}/${rp.nM} models</span>` : "";
  const ph = $("c-select").querySelector(".playhead");
  if (ph) { const xx = +ph.dataset.l + (f / rp.span) * +ph.dataset.w; ph.setAttribute("x1", xx); ph.setAttribute("x2", xx); }
}

function drawSkeleton(ctx, P, lw) {
  ctx.lineCap = "round"; ctx.lineWidth = lw;
  for (const [a, b] of EDGES) {
    ctx.strokeStyle = LEFT.has(a) && LEFT.has(b) ? COL.left : RIGHT.has(a) && RIGHT.has(b) ? COL.right : COL.centre;
    ctx.beginPath(); ctx.moveTo(...P[a]); ctx.lineTo(...P[b]); ctx.stroke();
  }
  for (let j = 0; j < 33; j++) {
    ctx.fillStyle = j > 10 ? (LEFT.has(j) ? COL.left : COL.right) : COL.centre;
    ctx.beginPath(); ctx.arc(P[j][0], P[j][1], j > 10 ? lw + 0.5 : lw - 1, 0, 2 * Math.PI); ctx.fill();
  }
}

function renderSelection() {
  const svg = $("c-select"), r = rp.r, sel = r.selection, span = rp.span;
  const W = svg.clientWidth || 600, H = 104, Lm = 30, R = 6, Tp = 10, B = 22;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.innerHTML = "";
  const pw = W - Lm - R, x = (fr) => Lm + (fr / span) * pw, y = (v) => Tp + (1 - v) * (H - Tp - B);
  for (const t of [0.5, 1]) {
    svg.appendChild(svgEl("line", { class: "grid", x1: Lm, x2: W - R, y1: y(t), y2: y(t) }));
    svg.appendChild(svgEl("text", { x: Lm - 6, y: y(t) + 4, "text-anchor": "end" })).textContent = t;
  }
  for (let fr = 0; fr <= span; fr += span > 200 ? 60 : 30)
    svg.appendChild(svgEl("text", { x: x(fr), y: H - 5, "text-anchor": "middle" })).textContent = fr + r.onset_frame;
  if (sel) {
    const Lb = sel.block_size, bw = Math.max(2, (Lb / span) * pw - 3);
    for (const b of sel.blocks) {
      if (b.block * Lb >= span) continue;
      const bx = x(b.block * Lb) + 1.5, f = b.selected_by_fraction_of_models;
      if (b.valid_frames === 0) svg.appendChild(svgEl("rect", { x: bx, y: y(0) - 4, width: bw, height: 4, rx: 1, fill: COL.grid }));
      else if (f > 0) svg.appendChild(svgEl("path", { d: roundTop(bx, y(f), bw, y(0) - y(f), 3), fill: COL.bar }));
      else svg.appendChild(svgEl("rect", { x: bx, y: y(0) - 2, width: bw, height: 2, fill: COL.axis }));
      const hit = svg.appendChild(svgEl("rect", { x: bx - 1, y: Tp, width: bw + 3, height: H - Tp - B, fill: "transparent", style: "cursor:pointer" }));
      hit.appendChild(svgEl("title")).textContent =
        `Frames ${b.input_frames[0]}–${b.input_frames[1]}: selected by ${Math.round(f * rp.nM)} of ${rp.nM} models`;
      hit.onclick = () => { rp.frame = Math.min(rp.lastValid, b.block * Lb); $("rp-scrub").value = rp.frame; drawFrame(); };
    }
  }
  svg.appendChild(svgEl("line", { x1: Lm, x2: W - R, y1: y(0), y2: y(0), stroke: COL.axis }));
  svg.appendChild(svgEl("line", { class: "playhead", "data-l": Lm, "data-w": pw, x1: Lm, x2: Lm, y1: Tp - 4, y2: y(0) + 3, stroke: COL.ink, "stroke-width": 1.5 }));
}

function roundTop(x, y, w, h, r) {
  r = Math.min(r, w / 2, h);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

let resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (rp && !$("v-res").classList.contains("hidden")) { renderSelection(); drawFrame(); } }, 150);
});

$("res-json").onclick = () => {
  if (!lastResult) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(lastResult, null, 1)], { type: "application/json" }));
  a.download = `${lastResult.file.replace(/\.[^.]+$/, "").replace(/[^\w.-]+/g, "_")}_pace.json`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

refreshStatus();
setInterval(refreshStatus, 20000);
