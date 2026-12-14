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

function setFile(f) {
  file = f || null;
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
  updateButton();
}
function updateButton() {
  $("run").disabled = !file || !online;
  $("run").textContent = online ? "Analyze" : "Server offline";
}

// ── views ──────────────────────────────────────────────────────────────────
function view(id) { ["v-upload", "v-run", "v-err", "v-res"].forEach((v) => $(v).classList.toggle("hidden", v !== id)); }
document.querySelectorAll("[data-reset]").forEach((b) => (b.onclick = () => { setFile(null); view("v-upload"); }));

// ── analysis ───────────────────────────────────────────────────────────────
$("run").onclick = () => {
  if (!file) return;
  const isVideo = !file.name.toLowerCase().endsWith(".npy"), t0 = performance.now(), name = file.name;
  view("v-run");
  $("run-title").textContent = "Uploading…";
  const tick = setInterval(() => {
    const s = Math.round((performance.now() - t0) / 1000);
    $("run-sub").textContent = `${s} s${isVideo ? " · a 5-second video takes about half a minute" : ""}`;
  }, 500);

  const fd = new FormData();
  fd.append("file", file, name);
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
  const { skeleton, ...details } = r;   // the replay data is not needed here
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

  const v = r.video;
  const rows = [
    ["Models in agreement", `${agree} of ${n}`],
    ["Spread across models", `± ${fmt(r.probability_sd)}`],
    ["Frames with body tracked", `${r.n_detected_frames} of 300`],
    ["Frames discarded", r.n_frames_rejected_implausible],
    ["Input", v ? `Video · ${v.width}×${v.height}` : "Landmark array"],
    ["Frame rate", v ? `${fmt(v.fps, 0)} fps` : "—"],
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
  if (v && v.truncated_frames > 0) notes.push(`Only the first 300 frames were analyzed (${v.truncated_frames} frames ignored).`);
  if (agree < Math.ceil(n * 0.75)) notes.push(`The models disagree (${agree} of ${n} on the same side of the threshold).`);
  $("res-notes").innerHTML = "";
  for (const t of notes) { const li = document.createElement("li"); li.textContent = t; $("res-notes").appendChild(li); }

  view("v-res");
  $("analyze").scrollIntoView({ behavior: "smooth" });
}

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
