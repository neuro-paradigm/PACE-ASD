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
const TRAIN_FPS = 60, SINGLE_MAX = 180, WIN = 120, STRIDE = 60;   // as the server
const FLAT = { 66: 2, 99: 3, 132: 4, 258: 4, 1662: 4 };
let npyInfo = null;

/* Read a .npy in the browser: its shape, and for float arrays whether the
 * landmarks are image coordinates (0-1) or centred on the hips. */
async function inspectNpy(f) {
  const buf = await f.arrayBuffer(), u8 = new Uint8Array(buf);
  if (u8[0] !== 0x93 || String.fromCharCode(...u8.slice(1, 6)) !== "NUMPY") return { error: "This is not a NumPy .npy file." };
  const major = u8[6], dv = new DataView(buf);
  const hoff = major === 1 ? 10 : 12, hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true);
  const header = new TextDecoder().decode(u8.slice(hoff, hoff + hlen));
  const descr = (/'descr':\s*'([^']+)'/.exec(header) || [])[1];
  const fortran = /'fortran_order':\s*True/.test(header);
  const shape = ((/'shape':\s*\(([^)]*)\)/.exec(header) || [])[1] || "").split(",").map((v) => v.trim()).filter(Boolean).map(Number);
  const info = { shape };
  let T, k, stride, transposed = false;
  if (shape.length === 3 && shape[1] === 33 && shape[2] >= 2) { [T, , k] = shape; stride = 33 * k; info.layout = `${T} × 33 × ${k}`; }
  else if (shape.length === 2 && FLAT[shape[1]]) {
    T = shape[0]; k = FLAT[shape[1]]; stride = shape[1];
    info.layout = `${T} × ${shape[1]}${shape[1] > 132 ? " (MediaPipe Holistic; pose part used)" : ` (33 landmarks × ${k})`}`;
  } else if (shape.length === 3 && shape[0] === 33 && shape[2] >= 2) { T = shape[1]; k = shape[2]; transposed = true; info.layout = `33 × ${T} × ${k} (transposed)`; }
  else return { ...info, error: `Unrecognised shape (${shape.join(", ")}). Expected (frames, 33, 2–4), (frames, 66/99/132) or a Holistic vector (frames, 258/1662).` };
  info.frames = T;
  const Typed = descr === "<f4" ? Float32Array : descr === "<f8" ? Float64Array : null;
  if (!Typed || fortran || transposed) return info;        // the server works it out
  const data = new Typed(buf.slice(hoff + hlen));
  const at = (t, j, c) => data[t * stride + j * k + c];
  const hip = [], sh = [];
  let detected = 0;
  for (let t = 0; t < T; t++) {
    let any = false;
    for (let j = 0; j < 33 && !any; j++) { const x = at(t, j, 0), y = at(t, j, 1); if (Number.isFinite(x) && Number.isFinite(y) && Math.abs(x) + Math.abs(y) > 1e-4) any = true; }
    if (!any || !Number.isFinite(at(t, 23, 0))) continue;
    detected++;
    hip.push(Math.hypot((at(t, 23, 0) + at(t, 24, 0)) / 2, (at(t, 23, 1) + at(t, 24, 1)) / 2));
    sh.push(Math.hypot(at(t, 11, 0) - at(t, 12, 0), at(t, 11, 1) - at(t, 12, 1)));
  }
  const med = (a) => { const b = a.slice().sort((p, q) => p - q); return b[b.length >> 1]; };
  info.detected = detected;
  if (detected) info.kind = med(hip) < 0.05 ? (Math.abs(med(sh) - 1) < 1e-3 ? "prepared" : "world") : "image";
  return info;
}

const KIND_LABEL = { image: "MediaPipe image landmarks (x, y from 0 to 1)", world: "MediaPipe world landmarks (centred on the hips)",
  prepared: "a prepared PACE array (hip-centred, shoulder-scaled)" };

$("lm-preset").onchange = () => {
  const [w, h] = $("lm-preset").value.split("x");
  if (w) { $("lm-w").value = w; $("lm-h").value = h; }
  syncNpyOpts(); updateButton();
};
["lm-kind", "lm-w", "lm-h", "lm-fps", "lm-start", "lm-match"].forEach((id) =>
  ($(id).oninput = $(id).onchange = () => { if (id === "lm-w" || id === "lm-h") $("lm-preset").value = ""; syncNpyOpts(); updateButton(); }));

function syncNpyOpts() {
  $("npy-opts").classList.toggle("hidden", !isNpy(file));
  if (!isNpy(file)) return;
  const kind = $("lm-kind").value, info = npyInfo || {};
  const image = kind === "mediapipe" || (kind === "auto" && info.kind !== "world" && info.kind !== "prepared");
  $("lm-size").classList.toggle("hidden", !image);
  const fps = +$("lm-fps").value;
  $("lm-match-wrap").classList.toggle("hidden", !(fps > 0 && Math.abs(fps - TRAIN_FPS) / TRAIN_FPS > 0.02));

  const el = $("npy-info");
  el.className = "npy-info" + (info.error ? " bad" : "");
  el.innerHTML = info.error ? "" : info.frames == null ? "Reading the file…" : "";
  if (info.error) el.textContent = info.error;
  else if (info.frames != null) {
    const parts = [`<b>${info.frames.toLocaleString()} frames</b>`, info.layout];
    if (fps > 0) parts.push(`${(info.frames / fps).toFixed(1)} s at ${fps} fps`);
    if (info.detected != null) parts.push(`pose in ${info.detected.toLocaleString()}`);
    el.innerHTML = parts.join(" · ") + (info.kind ? `<br>Looks like ${KIND_LABEL[info.kind]}.` : "");
  }

  const hint = $("lm-hint"), resample = fps > 0 && $("lm-match").checked && Math.abs(fps - TRAIN_FPS) / TRAIN_FPS > 0.02;
  const k = resample ? fps / TRAIN_FPS : 1;                    // input frames per analysis frame
  const pose = info.detected != null ? info.detected : info.frames;
  const long = pose / k > SINGLE_MAX;
  hint.classList.toggle("warn", false);
  const oneWin = $("lm-start").value !== "";
  const nWin = Math.max(1, Math.ceil((info.frames / k - WIN) / STRIDE) + 1);
  hint.textContent = long
    ? (oneWin
      ? `One 2 s window (${Math.round(WIN * k)} input frames) is scored, from frame ${Math.floor($("lm-start").value)}. Leave the start frame empty to score the whole recording.`
      : `Scored whole: about ${nWin} windows of 2 s, one every second, averaged. 2 s is the length of a typical training clip; ` +
        "the models were not trained on longer stretches of walking. Set a start frame to score one window only.")
    : image ? "Give the size of the video the landmarks came from: preprocessing converts them to pixels before centring and scaling."
      : "Hip-centred landmarks need no frame size. The frame rate lets the recording be matched to the 60 fps of the training videos.";
}

async function setFile(f) {
  file = f || null;
  npyInfo = null;
  drop.classList.toggle("has", !!file);
  if (file) {
    const mb = file.size / 1e6;
    $("drop-main").textContent = file.name;
    $("drop-sub").textContent = `${mb >= 1 ? mb.toFixed(1) + " MB" : Math.ceil(file.size / 1e3) + " kB"} · click to choose another file`;
  } else {
    $("drop-main").innerHTML = "Drop a file here or <u>browse</u>";
    $("drop-sub").textContent = "The file is deleted from the server after scoring.";
    $("file").value = "";
  }
  syncNpyOpts(); updateButton();
  if (isNpy(file)) {
    const mine = file;
    let info;
    try { info = await inspectNpy(mine); } catch (e) { info = { error: `Could not read the file: ${e.message}` }; }
    if (file !== mine) return;
    npyInfo = info;
    $("lm-kind").value = info.kind === "image" ? "mediapipe" : info.kind ? "prepared" : "auto";
    syncNpyOpts(); updateButton();
  }
}
function updateButton() {
  const npy = isNpy(file), kind = $("lm-kind").value;
  const image = kind === "mediapipe" || (kind === "auto" && npyInfo && npyInfo.kind === "image");
  const needSize = npy && image && !($("lm-w").value > 0 && $("lm-h").value > 0);
  const bad = npy && npyInfo && npyInfo.error;
  $("run").disabled = !file || !online || needSize || !!bad;
  $("run").textContent = !online ? "Server offline" : needSize ? "Enter the video frame size" : "Analyze";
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
    if ($("lm-kind").value !== "prepared")
      for (const [k, id] of [["width", "lm-w"], ["height", "lm-h"]]) if ($(id).value > 0) fd.append(k, $(id).value);
    if ($("lm-fps").value > 0) fd.append("fps", $("lm-fps").value);
    if ($("lm-start").value !== "" && $("lm-start").value >= 0) fd.append("start", Math.floor($("lm-start").value));
    fd.append("match_fps", $("lm-match").checked ? "true" : "false");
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

$("res-part").onclick = () => {
  stopReplay(); view("v-upload");
  $("analyze").scrollIntoView({ behavior: "smooth" });
  setTimeout(() => $("lm-start").focus({ preventScroll: true }), 400);
};

function partAnalyzed(r) {
  const lm = r.landmarks, v = r.video;
  if (r.whole) {
    const ws = r.whole.windows;
    return `all · ${ws[0].start_frame}–${ws[ws.length - 1].end_frame}`;
  }
  if (lm) {
    const toIn = lm.resampled ? lm.fps / lm.analysis_fps : 1;
    const a = lm.window_start_frame, b = a + Math.round(lm.window_frames * toIn) - 1;
    return lm.frames_outside_window > 0 ? `${a}–${b} of ${lm.frames.toLocaleString()}` : "whole recording";
  }
  if (v) return v.truncated_frames > 0 ? `0–299 of ${v.frames_read}` : "whole recording";
  return "whole array";
}

function showError(msg) { $("err-msg").textContent = msg; view("v-err"); }

function showResult(r, name) {
  const { skeleton, recording, ...details } = r;   // the replay data is left out of the JSON download
  const wh = r.whole;
  lastShown = r; curWin = 0;
  lastResult = { file: name, analyzed: new Date().toISOString(), ...details };

  const probs = r.member_probabilities, n = probs.length;
  const above = probs.filter((p) => p >= r.threshold).length;
  const agree = r.above_threshold ? above : n - above;

  $("res-file").textContent = name;
  $("res-score").textContent = fmt(r.probability);
  $("res-score-label").textContent = wh ? "whole-recording score" : "model score";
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
    ...(wh ? [
      ["Windows above threshold", `${wh.n_above_threshold} of ${wh.n_windows}`],
      ["Window scores", `${fmt(wh.min)} – ${fmt(wh.max)}`],
      ["Frames tracked", `${(lm.frames_detected).toLocaleString()} of ${lm.frames.toLocaleString()}`],
    ] : [
      ["Frames with body tracked", `${r.n_detected_frames} of 300`],
      ["Frames discarded", r.n_frames_rejected_implausible],
    ]),
    ["Input", v ? `Video · ${v.width}×${v.height}` : !lm ? "Prepared array" : lm.format === "mediapipe" ? `MediaPipe · ${lm.width}×${lm.height}`
      : lm.format === "hip_centred" ? "World landmarks" : "Prepared array"],
    ["Frame rate", v ? `${fmt(v.fps, 0)} fps` : lm && lm.fps ? (lm.resampled ? `${fmt(lm.fps, 0)} → ${fmt(lm.analysis_fps, 0)} fps` : `${fmt(lm.fps, 0)} fps`) : "—"],
    ["Frames analyzed", partAnalyzed(r)],
    ["Processing time", `${fmt(r.total_seconds, 1)} s`],
  ];
  $("res-details").innerHTML = "";
  for (const [k, val] of rows) {
    const d = document.createElement("div");
    d.innerHTML = "<dt></dt><dd></dd>";
    d.firstChild.textContent = k; d.lastChild.textContent = val;
    $("res-details").appendChild(d);
  }

  const notes = [];
  for (const w of r.warnings || []) notes.push(w);
  if (wh && wh.n_above_threshold > 0 && wh.n_above_threshold < wh.n_windows)
    notes.push(`The score changes along the recording (${fmt(wh.min)} to ${fmt(wh.max)}): ${wh.n_above_threshold} of ${wh.n_windows} windows are above the threshold. The chart below shows where.`);
  if (!wh && r.n_detected_frames < 30) notes.push("Very little of the recording was tracked. Re-record with the whole body in view.");
  else if (!wh && r.n_detected_frames < 90) notes.push("Only a short stretch of walking was tracked, so the score is less certain.");
  if (lm && lm.frames_outside_window > 0) notes.push(`Only frames ${partAnalyzed(r)} were analyzed (${fmt(lm.window_seconds, 1)} s of ` +
    `${lm.duration_seconds ? fmt(lm.duration_seconds, 1) + " s" : "the recording"}). To score another part, choose Analyze another part and set a start frame; leave it empty to score the whole recording.`);
  $("res-part").classList.toggle("hidden", !(lm && lm.frames_outside_window > 0 && !v));
  if (agree < Math.ceil(n * 0.75)) notes.push(`The models disagree (${agree} of ${n} on the same side of the threshold).`);
  $("res-notes").innerHTML = "";
  for (const t of notes) { const li = document.createElement("li"); li.textContent = t; $("res-notes").appendChild(li); }

  view("v-res");
  $("whole").classList.toggle("hidden", !wh);
  if (wh) { renderWhole(r); selectWindow(0); }
  else { $("rp-title").textContent = "Movement replay & selected segments"; renderReplay(r); }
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
    fps: (r.landmarks && r.landmarks.analysis_fps) || (r.video && r.video.fps > 1 && r.video.fps) || 30,
    // analysis frame -> input frame: window start, onset shift and resampling
    offset: ((r.landmarks && r.landmarks.window_start_analysis_frame) || 0) + r.onset_frame,
    toIn: r.landmarks && r.landmarks.resampled ? r.landmarks.fps / r.landmarks.analysis_fps : 1 };
  rp.inFrame = (f) => Math.round((rp.offset + f) * rp.toIn);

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
  $("rp-frame").textContent = `frame ${rp.inFrame(f)} · ${((rp.offset + f) / rp.fps).toFixed(2)} s`;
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
    svg.appendChild(svgEl("text", { x: x(fr), y: H - 5, "text-anchor": "middle" })).textContent = rp.inFrame(fr);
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
        `Frames ${rp.inFrame(b.block * Lb)}–${rp.inFrame(b.block * Lb + Lb - 1)}: selected by ${Math.round(f * rp.nM)} of ${rp.nM} models`;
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

// ── whole recording: one bar per window ────────────────────────────────────
let curWin = 0, lastShown = null;
function renderWhole(r) {
  const svg = $("c-whole"), wh = r.whole, ws = wh.windows, fps = r.recording.fps;
  const W = svg.clientWidth || 600, H = 150, Lm = 30, R = 6, Tp = 12, B = 22;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.innerHTML = "";
  const total = r.recording.positions.length / fps, pw = W - Lm - R;
  const x = (t) => Lm + (t / total) * pw, y = (v) => Tp + (1 - v) * (H - Tp - B);
  for (const t of [0.5, 1]) {
    svg.appendChild(svgEl("line", { class: "grid", x1: Lm, x2: W - R, y1: y(t), y2: y(t) }));
    svg.appendChild(svgEl("text", { x: Lm - 6, y: y(t) + 4, "text-anchor": "end" })).textContent = t;
  }
  const step = [1, 2, 5, 10, 15, 30, 60, 120, 300].find((s) => total / s <= 8) || 600;
  for (let t = 0; t <= total + 1e-6; t += step)
    svg.appendChild(svgEl("text", { x: x(t), y: H - 5, "text-anchor": "middle" })).textContent = `${t} s`;
  // each bar covers the stretch from its window's start to the next window's start
  const strideS = wh.stride_frames / fps;
  ws.forEach((w, i) => {
    const t0 = w.start_seconds, t1 = Math.min(w.end_seconds, i + 1 < ws.length ? ws[i + 1].start_seconds : w.end_seconds, t0 + strideS);
    const bx = x(t0) + 1, bw = Math.max(2, x(t1) - x(t0) - 2), v = w.probability;
    const bar = svg.appendChild(svgEl("path", { class: `bar${i === curWin ? " on" : ""}`, "data-i": i, d: roundTop(bx, y(v), bw, y(0) - y(v), 3) }));
    bar.appendChild(svgEl("title")).textContent =
      `Window ${i + 1} of ${ws.length} · frames ${w.start_frame}–${w.end_frame} (${fmt(w.start_seconds, 1)}–${fmt(w.end_seconds, 1)} s)\n` +
      `Score ${fmt(w.probability)} ± ${fmt(w.probability_sd)}${w.little_leg_movement ? " · legs barely move" : ""}`;
    bar.onclick = () => selectWindow(i);
  });
  svg.appendChild(svgEl("line", { x1: Lm, x2: W - R, y1: y(0), y2: y(0), stroke: COL.axis }));
  svg.appendChild(svgEl("line", { class: "thr", x1: Lm, x2: W - R, y1: y(r.threshold), y2: y(r.threshold) }));
  $("wh-info").textContent = `${ws.length} windows of ${fmt(wh.window_seconds, 0)} s, every ${fmt(strideS, 0)} s · mean ${fmt(r.probability)}` +
    (wh.n_windows_skipped ? ` · ${wh.n_windows_skipped} skipped (under 1 s tracked)` : "");
}

function selectWindow(i) {
  const r = lastShown, w = r.whole.windows[i], rec = r.recording.positions;
  curWin = i;
  const s = w.start_analysis_frame + w.onset_frame, empty = Array.from({ length: 33 }, () => [0, 0]);
  const n = r.whole.window_frames - w.onset_frame;           // the window, then zero padding as the models see it
  const positions = Array.from({ length: T }, (_, k) => (k < n && rec[s + k]) || empty);
  const valid = positions.map((p) => p.some((q) => q[0] !== 0 || q[1] !== 0));
  renderReplay({ ...r, skeleton: { positions, valid }, selection: w.selection, onset_frame: w.onset_frame,
    landmarks: { ...r.landmarks, window_start_analysis_frame: w.start_analysis_frame } });
  rp.base = r;
  $("rp-title").textContent = `Replay · window ${i + 1} of ${r.whole.windows.length} · score ${fmt(w.probability)}`;
  $("c-whole").querySelectorAll(".bar").forEach((b) => b.classList.toggle("on", +b.dataset.i === i));
}

let resizeTimer;
addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (rp && !$("v-res").classList.contains("hidden")) { if (rp.base) renderWhole(rp.base); renderSelection(); drawFrame(); } }, 150);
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
