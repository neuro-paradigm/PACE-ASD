/* PACE clinician console.
 * Talks directly to the PACE inference container (GET /api/health, POST /api/predict).
 * Case details never leave this tab; they live in sessionStorage and vanish when it closes. */
"use strict";

// ── constants ──────────────────────────────────────────────────────────────
const T = 300;
const EDGES = [[11,12],[11,23],[12,24],[23,24],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
  [12,14],[14,16],[16,18],[16,20],[16,22],[18,20],[23,25],[25,27],[27,29],[29,31],[27,31],
  [24,26],[26,28],[28,30],[30,32],[28,32],[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10]];
const LEFT = new Set([1,2,3,7,9,11,13,15,17,19,21,23,25,27,29,31]);
const RIGHT = new Set([4,5,6,8,10,12,14,16,18,20,22,24,26,28,30,32]);
const LM_NAMES = ["nose","left eye (inner)","left eye","left eye (outer)","right eye (inner)","right eye",
  "right eye (outer)","left ear","right ear","mouth (left)","mouth (right)","left shoulder","right shoulder",
  "left elbow","right elbow","left wrist","right wrist","left pinky","right pinky","left index","right index",
  "left thumb","right thumb","left hip","right hip","left knee","right knee","left ankle","right ankle",
  "left heel","right heel","left foot index","right foot index"];
const REGION_LABEL = { head: "Head", arms_hands: "Arms & hands", hips: "Hips", legs_feet: "Legs & feet" };
const STREAM_LABEL = { position: "Posture (position)", velocity: "Velocity", acceleration: "Acceleration" };

// ── helpers ────────────────────────────────────────────────────────────────
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};
const bytes = (n) => (n > 1e6 ? `${(n / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(n / 1e3))} kB`);
const memberInfo = (name) => {
  const m = /fold(\d+)_seed(\d+)/.exec(name || "");
  return m ? { fold: +m[1], seed: +m[2] } : { fold: 0, seed: 0 };
};
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v)), f = v / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 2.5 ? 2.5 : f <= 5 ? 5 : 10) * p;
}

// ── tooltip ────────────────────────────────────────────────────────────────
const tip = $("tip");
function showTip(ev, title, rows) {
  tip.innerHTML = `<div class="t">${esc(title)}</div>` +
    rows.map(([k, v]) => `<div class="r"><span>${esc(k)}</span><span>${esc(v)}</span></div>`).join("");
  tip.classList.remove("hidden");
  const w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + w > innerWidth - 8) x = ev.clientX - w - 14;
  if (y + h > innerHeight - 8) y = ev.clientY - h - 14;
  tip.style.left = `${x}px`; tip.style.top = `${y}px`;
}
const hideTip = () => tip.classList.add("hidden");

// ── state ──────────────────────────────────────────────────────────────────
const store = {
  get api() {
    const saved = localStorage.getItem("pace.api");
    if (saved) return saved;
    return location.protocol.startsWith("http") ? location.origin : "http://localhost:8000";
  },
  set api(v) { localStorage.setItem("pace.api", v.replace(/\/+$/, "")); },
};
let cases = [];
try { cases = JSON.parse(sessionStorage.getItem("pace.cases") || "[]"); } catch { cases = []; }
cases.forEach((c) => { if (c.status === "running") { c.status = "failed"; c.error = "Interrupted (page reloaded)."; } });
let activeId = null;
let manifest = {};
let health = null;
let file = null;

function persist() {
  try { sessionStorage.setItem("pace.cases", JSON.stringify(cases)); }
  catch {   // storage full: keep the newest results only
    try { sessionStorage.setItem("pace.cases", JSON.stringify(cases.slice(0, 5))); } catch { /* ignore */ }
  }
}

// ── server connection ──────────────────────────────────────────────────────
async function checkHealth(base = store.api) {
  const r = await fetch(`${base}/api/health`, { cache: "no-store" });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
async function refreshHealth() {
  const el = $("conn"), txt = $("conn-text");
  try {
    health = await checkHealth();
    el.className = "conn ok";
    txt.textContent = `Connected · ${health.n_models}/${health.expected_models} models · ${health.device}`;
    el.title = `${store.api} — PACE ${health.version}`;
    if (!Object.keys(manifest).length) {
      const m = await (await fetch(`${store.api}/api/models`)).json();
      for (const e of m.members || []) manifest[e.file.replace(/\.pt$/, "")] = e;
    }
  } catch (e) {
    health = null;
    el.className = "conn bad";
    txt.textContent = "Server unreachable";
    el.title = `${store.api} — ${e.message}`;
  }
  updateRunButton();
}

const dlg = $("dlg");
$("conn").onclick = () => { $("api-url").value = store.api; $("dlg-status").textContent = ""; dlg.showModal(); };
$("dlg-cancel").onclick = () => dlg.close();
$("dlg-test").onclick = async () => {
  const s = $("dlg-status");
  s.textContent = "Testing…";
  try { const h = await checkHealth($("api-url").value.replace(/\/+$/, "")); s.textContent = `OK — ${h.n_models} models on ${h.device}, PACE ${h.version}.`; }
  catch (e) { s.textContent = `Could not reach the server: ${e.message}`; }
};
$("dlg-save").onclick = () => { store.api = $("api-url").value || "http://localhost:8000"; manifest = {}; dlg.close(); refreshHealth(); };

// ── theme ──────────────────────────────────────────────────────────────────
const savedTheme = localStorage.getItem("pace.theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("theme-btn").onclick = () => {
  const dark = document.documentElement.dataset.theme
    ? document.documentElement.dataset.theme === "dark"
    : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark";
  localStorage.setItem("pace.theme", document.documentElement.dataset.theme);
  renderActive();
};

// ── intake ─────────────────────────────────────────────────────────────────
const drop = $("drop"), input = $("file");
drop.onclick = () => input.click();
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]); };
input.onchange = () => input.files[0] && setFile(input.files[0]);
$("file-clear").onclick = () => setFile(null);
$("f-date").valueAsDate = new Date();

function setFile(f) {
  file = f;
  const prev = $("preview");
  if (prev.src) { URL.revokeObjectURL(prev.src); prev.removeAttribute("src"); }
  prev.classList.add("hidden");
  $("file-chip").classList.toggle("hidden", !f);
  drop.classList.toggle("hidden", !!f);
  if (f) {
    $("file-name").textContent = f.name;
    $("file-size").textContent = `${bytes(f.size)} · ${f.name.toLowerCase().endsWith(".npy") ? "landmark array" : "video"}`;
    if (!f.name.toLowerCase().endsWith(".npy")) { prev.src = URL.createObjectURL(f); prev.classList.remove("hidden"); }
  } else input.value = "";
  updateRunButton();
}
function updateRunButton() {
  const busy = cases.some((c) => c.status === "running");
  $("run").disabled = !file || !health || busy;
  $("run").textContent = busy ? "Analysis in progress…" : !health ? "Server not connected" : "Run analysis";
}

$("intake").onsubmit = (e) => {
  e.preventDefault();
  if (!file || !health) return;
  const meta = {
    caseId: $("f-case").value.trim() || `Case ${new Date().toISOString().slice(0, 16).replace("T", " ")}`,
    age: $("f-age").value, sex: $("f-sex").value, date: $("f-date").value,
    assessor: $("f-assessor").value.trim(), notes: $("f-notes").value.trim(),
  };
  const c = { id: crypto.randomUUID ? crypto.randomUUID() : String(Date.now()), meta, fileName: file.name,
    isVideo: !file.name.toLowerCase().endsWith(".npy"), status: "running", createdAt: new Date().toISOString() };
  cases.unshift(c);
  activeId = c.id;
  runAnalysis(c, file);
  $("intake").reset(); $("f-date").valueAsDate = new Date(); setFile(null);
  renderWorklist(); renderActive();
};

// ── analysis request ───────────────────────────────────────────────────────
let runTimer = null;
function setStep(k, cls) { const li = document.querySelector(`#run-steps li[data-k="${k}"]`); if (li) li.className = cls; }

function runAnalysis(c, f) {
  const t0 = performance.now();
  ["upload", "pose", "score", "report"].forEach((k) => setStep(k, ""));
  setStep("upload", "now");
  $("run-title").textContent = c.isVideo ? "Analyzing video…" : "Scoring landmark array…";
  $("run-bar").style.width = "0%";
  clearInterval(runTimer);
  runTimer = setInterval(() => {
    const s = Math.round((performance.now() - t0) / 1000);
    $("run-sub").textContent = `${c.fileName} · ${s} s elapsed${c.isVideo ? " · pose extraction takes about 0.1–0.3 s per frame on CPU" : ""}`;
  }, 500);

  const fd = new FormData();
  fd.append("file", f, f.name);
  const xhr = new XMLHttpRequest();
  xhr.open("POST", `${store.api}/api/predict`);
  xhr.responseType = "json";
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) $("run-bar").style.width = `${(100 * e.loaded / e.total).toFixed(0)}%`; };
  xhr.upload.onload = () => {
    setStep("upload", "done");
    if (c.isVideo) setStep("pose", "now"); else { setStep("pose", "done"); setStep("score", "now"); }
  };
  const finish = (ok, payload) => {
    clearInterval(runTimer);
    if (ok) { c.status = "done"; c.result = payload; c.clientSeconds = (performance.now() - t0) / 1000; }
    else { c.status = "failed"; c.error = payload; }
    persist(); renderWorklist(); updateRunButton();
    if (activeId === c.id) renderActive();
  };
  xhr.onload = () => {
    if (xhr.status === 200 && xhr.response) finish(true, xhr.response);
    else finish(false, (xhr.response && xhr.response.detail) || `Server returned HTTP ${xhr.status}.`);
  };
  xhr.onerror = () => finish(false, `Could not reach the analysis server at ${store.api}.`);
  xhr.send(fd);
  persist(); updateRunButton();
}

// ── worklist ───────────────────────────────────────────────────────────────
function scoreChip(c) {
  if (c.status === "running") return `<span class="chip running">Running</span>`;
  if (c.status === "failed") return `<span class="chip failed">Failed</span>`;
  const r = c.result;
  return `<span class="chip ${r.above_threshold ? "above" : "neutral"} num">${fmt(r.probability)}</span>`;
}
function renderWorklist() {
  const ul = $("worklist");
  ul.innerHTML = "";
  $("wl-empty").classList.toggle("hidden", cases.length > 0);
  for (const c of cases) {
    const li = document.createElement("li");
    li.className = c.id === activeId ? "active" : "";
    const t = new Date(c.createdAt).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    li.innerHTML = `<span class="wl-id">${esc(c.meta.caseId)}</span><span class="wl-score">${scoreChip(c)}</span>
      <span class="wl-meta">${esc(t)} · ${esc(c.fileName)}</span>`;
    li.onclick = () => { activeId = c.id; renderWorklist(); renderActive(); };
    ul.appendChild(li);
  }
}
$("wl-clear").onclick = () => {
  if (cases.some((c) => c.status === "running")) return;
  if (cases.length && !confirm("Remove all cases from this session?")) return;
  cases = []; activeId = null; persist(); renderWorklist(); renderActive();
};
$("err-back").onclick = () => { activeId = null; renderWorklist(); renderActive(); };

// ── result rendering ───────────────────────────────────────────────────────
function show(id) { ["st-empty", "st-run", "st-err", "st-res"].forEach((s) => $(s).classList.toggle("hidden", s !== id)); }
const active = () => cases.find((c) => c.id === activeId);

function renderActive() {
  const c = active();
  stopReplay();
  if (!c) return show("st-empty");
  if (c.status === "running") return show("st-run");
  if (c.status === "failed") { $("err-msg").textContent = c.error; return show("st-err"); }
  show("st-res");
  const r = c.result;
  renderHeader(c, r);
  renderScore(r);
  renderMembers(r);
  renderQuality(r);
  renderReplay(r);
  renderAttribution(r);
  renderSpeed(r);
  renderMemberTable(r);
}

function renderHeader(c, r) {
  $("r-case").textContent = c.meta.caseId;
  const items = [
    ["Age", c.meta.age ? `${c.meta.age} y` : "—"], ["Sex", c.meta.sex || "—"],
    ["Recorded", c.meta.date || "—"], ["Assessor", c.meta.assessor || "—"],
    ["Source", c.fileName], ["Analyzed", new Date(c.createdAt).toLocaleString()],
  ];
  $("r-meta").innerHTML = items.map(([k, v]) => `<span>${esc(k)} <b>${esc(v)}</b></span>`).join("") +
    (c.meta.notes ? `<span style="flex-basis:100%">Notes <b>${esc(c.meta.notes)}</b></span>` : "");
}

const sameSide = (r) => {
  const above = r.member_probabilities.filter((p) => p >= r.threshold).length;
  return r.above_threshold ? above : r.member_probabilities.length - above;
};

function renderScore(r) {
  const probs = r.member_probabilities, lo = Math.min(...probs), hi = Math.max(...probs);
  $("r-score").textContent = fmt(r.probability);
  $("r-chip").innerHTML = r.above_threshold
    ? `<span class="chip above">▲ Above model threshold</span>`
    : `<span class="chip neutral">▼ Below model threshold</span>`;
  $("r-sd").textContent = fmt(r.probability_sd, 3);
  $("r-range").textContent = `${fmt(lo)} – ${fmt(hi)}`;
  $("r-agree").textContent = `${sameSide(r)} of ${probs.length}`;
  $("r-thr").textContent = fmt(r.threshold);
  const P = (v) => `${(Math.min(1, Math.max(0, v)) * 100).toFixed(2)}%`;
  $("r-scale").innerHTML = `<div class="track"></div>
    <div class="band" style="left:${P(lo)};width:calc(${P(hi)} - ${P(lo)})" title="range of the 15 members"></div>
    <div class="thr" style="left:${P(r.threshold)}"><span>threshold ${fmt(r.threshold)}</span></div>
    <div class="pin" style="left:${P(r.probability)}" title="ensemble score ${fmt(r.probability, 3)}"></div>
    <div class="ticks"><span>0</span><span>0.25</span><span>0.5</span><span>0.75</span><span>1</span></div>`;
}

function renderMembers(r) {
  const svg = $("c-members");
  const W = svg.clientWidth || 420, H = 184, L = 54, R = 14, Tp = 38, B = 26;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.innerHTML = "";
  const x = (v) => L + v * (W - L - R);
  const folds = [0, 1, 2], rowH = (H - Tp - B) / folds.length, y = (f) => Tp + rowH * (f + 0.5);
  const g = svg.appendChild(svgEl("g", { class: "grid" }));
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    g.appendChild(svgEl("line", { x1: x(t), x2: x(t), y1: Tp - 6, y2: H - B }));
    const tx = svg.appendChild(svgEl("text", { x: x(t), y: H - 8, "text-anchor": "middle", class: "num" })); tx.textContent = t;
  }
  svg.appendChild(svgEl("line", { class: "axis", x1: L, x2: W - R, y1: H - B, y2: H - B }));
  for (const f of folds) {
    const tx = svg.appendChild(svgEl("text", { x: L - 10, y: y(f) + 4, "text-anchor": "end" })); tx.textContent = `Fold ${f + 1}`;
  }
  const thr = svg.appendChild(svgEl("line", { x1: x(r.threshold), x2: x(r.threshold), y1: Tp - 8, y2: H - B, stroke: css("--ink"), "stroke-width": 1.5, "stroke-dasharray": "4 3" }));
  thr.setAttribute("aria-hidden", "true");
  // two label rows (threshold above, ensemble below) so they never collide
  const tt = svg.appendChild(svgEl("text", { x: x(r.threshold) + 4, y: 11 }));
  tt.textContent = "threshold";
  const mean = svg.appendChild(svgEl("line", { x1: x(r.probability), x2: x(r.probability), y1: 17, y2: H - B, stroke: css("--brand"), "stroke-width": 2 }));
  mean.setAttribute("aria-hidden", "true");
  const meanRight = x(r.probability) < L + 90;
  const mt = svg.appendChild(svgEl("text", { x: x(r.probability) + (meanRight ? 4 : -4), y: 26, "text-anchor": meanRight ? "start" : "end", style: `fill:${css("--ink")};font-weight:600` }));
  mt.textContent = `ensemble ${fmt(r.probability)}`;
  const colors = [css("--s1"), css("--s2"), css("--s3")];
  r.checkpoints.forEach((name, i) => {
    const { fold, seed } = memberInfo(name), p = r.member_probabilities[i];
    const cy = y(fold) + (seed - 2) * 3.2;
    const dot = svg.appendChild(svgEl("circle", { cx: x(p), cy, r: 5.5, fill: colors[fold % 3], stroke: css("--surface"), "stroke-width": 2 }));
    const hit = svg.appendChild(svgEl("circle", { cx: x(p), cy, r: 11, fill: "transparent" }));
    hit.style.cursor = "default";
    hit.onmousemove = (ev) => {
      dot.setAttribute("r", 7.5);
      const m = manifest[name] || {};
      showTip(ev, `Fold ${fold + 1} · seed ${seed}`, [["score", fmt(p, 3)], ["logit", fmt(r.member_logits[i], 2)],
        ["validation AUC", m.val_auc != null ? fmt(m.val_auc, 3) : "—"]]);
    };
    hit.onmouseleave = () => { dot.setAttribute("r", 5.5); hideTip(); };
  });
  $("mem-legend").innerHTML = folds.map((f) => `<span><i style="background:${colors[f]}"></i>fold ${f + 1} (5 seeds)</span>`).join("") +
    `<span><i class="line" style="background:var(--brand)"></i>ensemble mean</span>`;
}

function renderQuality(r) {
  const v = r.video, rows = [
    ["Input", r.input_type === "video" ? "Video" : "Landmark array"],
    ["Frames with a detected pose", `${r.n_detected_frames} of ${T}`],
    ["Frames removed (implausible)", r.n_frames_rejected_implausible],
    ["First detected frame", r.onset_frame],
  ];
  if (v) {
    rows.push(["Resolution", `${v.width} × ${v.height}`], ["Frame rate", `${fmt(v.fps, 1)} fps`],
      ["Frames in video", `${v.frames_read} (pose in ${v.frames_detected})`],
      ["Pose extraction", `${fmt(v.pose_seconds ?? v.seconds, 1)} s`]);
  }
  rows.push(["Model scoring", `${fmt(r.model_seconds, 2)} s`]);
  $("r-quality").innerHTML = rows.map(([k, val]) => `<dt>${esc(k)}</dt><dd class="num">${esc(val)}</dd>`).join("");

  const flags = [], n = r.n_detected_frames;
  if (n < 30) flags.push(["critical", "!", `Pose detected in only ${n} frames: too little walking to score reliably. Re-record with the whole body in view.`]);
  else if (n < 90) flags.push(["warning", "!", `Short tracked segment (${n} frames). Scores from short segments vary more.`]);
  else flags.push(["good", "✓", `Pose tracked in ${n} of the ${T} frames analyzed.`]);
  if (v && v.truncated_frames > 0) flags.push(["warning", "!", `Video longer than ${T} frames: only the first ${T} were analyzed (${v.truncated_frames} ignored).`]);
  if (v && v.frames_read && v.frames_detected / v.frames_read < 0.5) flags.push(["warning", "!", `No pose found in ${v.frames_read - v.frames_detected} of ${v.frames_read} video frames.`]);
  if (r.n_frames_rejected_implausible > 0) flags.push(["info", "i", `${r.n_frames_rejected_implausible} frame(s) discarded because the landmarks collapsed (shoulders overlapping in the image).`]);
  const agree = sameSide(r), N = r.member_probabilities.length;
  if (agree < Math.ceil(N * 0.75)) flags.push(["warning", "!", `Members disagree: ${agree} of ${N} on the same side of the threshold.`]);
  else flags.push(["good", "✓", `${agree} of ${N} members on the same side of the threshold.`]);
  if (r.selection && r.selection.selection_is_trivial) flags.push(["info", "i", `Every tracked segment was used (${r.selection.n_valid_blocks} blocks ≤ budget of ${r.selection.budget_blocks}); the models did not have to choose.`]);
  flags.push(["info", "i", "Valid only for recordings like the training videos: a child walking towards a fixed camera."]);
  $("r-flags").innerHTML = flags.map(([cls, ic, t]) => `<li class="${cls}"><span class="ic" aria-hidden="true">${ic}</span><span>${esc(t)}</span></li>`).join("");
}

// ── replay ─────────────────────────────────────────────────────────────────
let rp = null;   // { r, frame, playing, raf, last, fps, lastValid, bounds, blockFrac }
function stopReplay() { if (rp) { rp.playing = false; cancelAnimationFrame(rp.raf); $("rp-play").textContent = "Play"; } }

function renderReplay(r) {
  const sk = r.skeleton, vm = sk.valid;
  const validIdx = vm.map((v, i) => (v ? i : -1)).filter((i) => i >= 0);
  const lastValid = validIdx.length ? validIdx[validIdx.length - 1] : T - 1;
  // robust bounds (1st-99th percentile) so a few stray landmarks do not shrink the figure
  const xs = [], ys = [];
  for (const i of validIdx) for (const [x, y] of sk.positions[i]) { xs.push(x); ys.push(y); }
  const q = (a, p) => { const b = a.slice().sort((m, n) => m - n); return b[Math.min(b.length - 1, Math.floor(p * b.length))]; };
  let [x0, x1, y0, y1] = xs.length ? [q(xs, 0.01), q(xs, 0.99), q(ys, 0.01), q(ys, 0.99)] : [-2, 2, -4, 4];
  const sel = r.selection, L = sel ? sel.block_size : 15, nM = r.member_probabilities.length;
  const span = Math.min(T, Math.ceil((lastValid + 1) / L) * L);   // shared time axis, whole blocks
  const blockFrac = {};
  if (sel) for (const b of sel.blocks) blockFrac[b.block] = b.selected_by_fraction_of_models;
  rp = { r, frame: validIdx[0] || 0, playing: false, raf: 0, last: 0, lastValid, span, L, nM, blockFrac,
    fps: (r.video && r.video.fps > 1 ? r.video.fps : 30), bounds: [x0, x1, y0, y1] };
  const scrub = $("rp-scrub");
  scrub.max = lastValid; scrub.value = rp.frame;
  scrub.oninput = () => { rp.frame = +scrub.value; drawFrame(); };
  $("rp-play").onclick = () => {
    rp.playing = !rp.playing; $("rp-play").textContent = rp.playing ? "Pause" : "Play";
    if (rp.playing) { rp.last = performance.now(); rp.raf = requestAnimationFrame(tick); }
  };
  $("rp-info").textContent = sel ? `${sel.n_valid_blocks} tracked blocks · budget ${sel.budget_blocks} per member` : "";
  renderSelection(r);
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
  const f = Math.floor(rp.frame), r = rp.r, cv = $("skel"), ctx = cv.getContext("2d");
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const [x0, x1, y0, y1] = rp.bounds, pad = 24;
  const s = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const ox = W / 2 - s * (x0 + x1) / 2, oy = H / 2 - s * (y0 + y1) / 2;
  const P = (p) => [ox + s * p[0], oy + s * p[1]];
  const frac = rp.blockFrac[Math.floor(f / rp.L)] || 0;
  const pts = r.skeleton.positions[f], valid = r.skeleton.valid[f];
  // ground line
  ctx.strokeStyle = css("--grid"); ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, oy + s * y1 + 8); ctx.lineTo(W - pad, oy + s * y1 + 8); ctx.stroke();
  if (valid) {
    // ghost of 6 frames earlier
    const g = f - 6;
    if (g >= 0 && r.skeleton.valid[g]) {
      ctx.globalAlpha = 0.18; drawSkeleton(ctx, r.skeleton.positions[g].map(P), 2); ctx.globalAlpha = 1;
    }
    drawSkeleton(ctx, pts.map(P), 3);
  } else {
    ctx.fillStyle = css("--ink-3"); ctx.font = "13px system-ui"; ctx.textAlign = "center";
    ctx.fillText("No pose detected in this frame", W / 2, H / 2);
  }
  $("rp-frame").textContent = `frame ${f + r.onset_frame} · ${(f / rp.fps).toFixed(2)} s`;
  $("rp-badge").innerHTML = frac > 0
    ? `<span class="chip ${frac >= 0.5 ? "running" : "neutral"}">Selected by ${Math.round(frac * rp.nM)}/${rp.nM} members</span>` : "";
  for (const id of ["c-select", "c-wrist", "c-ankle"]) {
    const ph = $(id).querySelector(".playhead");
    if (ph) { const xx = +ph.dataset.l + (f / rp.span) * (+ph.dataset.w); ph.setAttribute("x1", xx); ph.setAttribute("x2", xx); }
  }
}
function drawSkeleton(ctx, P, lw) {
  const cL = css("--s1"), cR = css("--s2"), cC = css("--ink-2");
  ctx.lineCap = "round"; ctx.lineWidth = lw;
  for (const [a, b] of EDGES) {
    ctx.strokeStyle = LEFT.has(a) && LEFT.has(b) ? cL : RIGHT.has(a) && RIGHT.has(b) ? cR : cC;
    ctx.beginPath(); ctx.moveTo(...P[a]); ctx.lineTo(...P[b]); ctx.stroke();
  }
  for (let j = 0; j < 33; j++) {
    ctx.fillStyle = j > 10 ? (LEFT.has(j) ? cL : cR) : cC;
    ctx.beginPath(); ctx.arc(P[j][0], P[j][1], j > 10 ? lw + 0.5 : lw - 1, 0, 2 * Math.PI); ctx.fill();
  }
}

function renderSelection(r) {
  const svg = $("c-select"), sel = r.selection;
  const W = svg.clientWidth || 600, H = 96, L = 34, R = 8, Tp = 8, B = 22;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.innerHTML = "";
  const span = rp.span, pw = W - L - R, x = (fr) => L + (fr / span) * pw, y = (v) => Tp + (1 - v) * (H - Tp - B);
  const g = svg.appendChild(svgEl("g", { class: "grid" }));
  for (const t of [0.5, 1]) {
    g.appendChild(svgEl("line", { x1: L, x2: W - R, y1: y(t), y2: y(t) }));
    const tx = svg.appendChild(svgEl("text", { x: L - 6, y: y(t) + 4, "text-anchor": "end", class: "num" })); tx.textContent = t;
  }
  for (let fr = 0; fr <= span; fr += span > 200 ? 60 : 30) {
    const tx = svg.appendChild(svgEl("text", { x: x(fr), y: H - 6, "text-anchor": "middle", class: "num" }));
    tx.textContent = fr + r.onset_frame;
  }
  if (sel) {
    const Lb = sel.block_size, bw = Math.max(2, (Lb / span) * pw - 2);
    for (const b of sel.blocks) {
      if (b.block * Lb >= span) continue;
      const bx = x(b.block * Lb) + 1, f = b.selected_by_fraction_of_models;
      let mark;
      if (b.valid_frames === 0) mark = svg.appendChild(svgEl("rect", { x: bx, y: y(0) - 4, width: bw, height: 4, rx: 1, fill: css("--grid") }));
      else if (f > 0) mark = svg.appendChild(svgEl("path", { d: roundTop(bx, y(f), bw, y(0) - y(f), 3), fill: css("--s1") }));
      else mark = svg.appendChild(svgEl("rect", { x: bx, y: y(0) - 2, width: bw, height: 2, fill: css("--axis") }));
      const hit = svg.appendChild(svgEl("rect", { x: bx - 1, y: Tp, width: bw + 2, height: H - Tp - B, fill: "transparent" }));
      hit.onmousemove = (ev) => showTip(ev, `Frames ${b.input_frames[0]}–${b.input_frames[1]}`, [
        ["selected by", `${Math.round(f * rp.nM)} of ${rp.nM} members`], ["mean gate score", fmt(b.mean_gate_score, 3)],
        ["frames with pose", `${b.valid_frames} of ${Lb}`]]);
      hit.onmouseleave = hideTip;
      hit.onclick = () => { rp.frame = Math.min(rp.lastValid, b.block * Lb); $("rp-scrub").value = rp.frame; drawFrame(); };
      hit.style.cursor = "pointer";
    }
  }
  svg.appendChild(svgEl("line", { class: "axis", x1: L, x2: W - R, y1: y(0), y2: y(0) }));
  svg.appendChild(svgEl("line", { class: "playhead", "data-l": L, "data-w": pw, x1: L, x2: L, y1: Tp - 4, y2: y(0) + 3, stroke: css("--ink"), "stroke-width": 1.5 }));
}
function roundTop(x, y, w, h, r) {
  r = Math.min(r, w / 2, h);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

// ── attribution ────────────────────────────────────────────────────────────
function renderAttribution(r) {
  const a = r.attribution;
  const bars = (el, obj, labels) => {
    const max = Math.max(...Object.values(obj), 1e-9);
    $(el).innerHTML = Object.entries(obj).map(([k, v]) => `<div class="bar-row"><span>${esc(labels[k] || k)}</span>
      <div class="track"><div class="fill" style="width:${(100 * v / max).toFixed(1)}%"></div></div><span class="v">${pct(v)}</span></div>`).join("");
  };
  if (!a) { $("r-regions").innerHTML = $("r-streams").innerHTML = `<span class="muted small">Not computed.</span>`; return; }
  bars("r-regions", a.region_share_velocity_acceleration, REGION_LABEL);
  bars("r-streams", a.stream_share, STREAM_LABEL);

  // mean pose of the tracked frames as the body figure
  const sk = r.skeleton, svg = $("c-body");
  svg.innerHTML = "";
  const mean = Array.from({ length: 33 }, () => [0, 0]); let n = 0;
  sk.positions.forEach((p, i) => { if (sk.valid[i] && p.every(([x, y]) => Math.abs(x) < 8 && Math.abs(y) < 8)) { n++; p.forEach(([x, y], j) => { mean[j][0] += x; mean[j][1] += y; }); } });
  if (!n) return;
  mean.forEach((m) => { m[0] /= n; m[1] /= n; });
  const xs = mean.map((m) => m[0]), ys = mean.map((m) => m[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const s = Math.min(120 / (x1 - x0 || 1), 210 / (y1 - y0 || 1));
  const P = (m) => [75 + s * (m[0] - (x0 + x1) / 2), 120 + s * (m[1] - (y0 + y1) / 2)];
  for (const [i, j] of EDGES) {
    const [ax, ay] = P(mean[i]), [bx, by] = P(mean[j]);
    svg.appendChild(svgEl("line", { x1: ax, y1: ay, x2: bx, y2: by, stroke: css("--axis"), "stroke-width": 3, "stroke-linecap": "round" }));
  }
  const share = a.landmark_share, mx = Math.max(...share, 1e-9);
  const ramp = ["--seq-0", "--seq-1", "--seq-2", "--seq-3", "--seq-4"].map(css);
  share.map((v, j) => [v, j]).sort((p, q) => p[0] - q[0]).forEach(([v, j]) => {
    const [cx, cy] = P(mean[j]), t = v / mx;
    const c = svg.appendChild(svgEl("circle", { cx, cy, r: 2.5 + 6 * t, fill: ramp[Math.min(4, Math.floor(t * 4.999))], stroke: css("--surface"), "stroke-width": 1.5 }));
    c.onmousemove = (ev) => showTip(ev, LM_NAMES[j], [["share of sensitivity", pct(v)]]);
    c.onmouseleave = hideTip;
  });
}

// ── speed traces ───────────────────────────────────────────────────────────
function renderSpeed(r) {
  const sp = r.skeleton.speed;
  lineChart($("c-wrist"), r, [["left", sp.left_wrist, "--s1"], ["right", sp.right_wrist, "--s2"]]);
  lineChart($("c-ankle"), r, [["right", sp.right_ankle, "--s2"], ["left", sp.left_ankle, "--s1"]]);
}
function lineChart(svg, r, series) {
  const vm = r.skeleton.valid, last = rp.lastValid, span = rp.span, n = last + 1;
  const W = svg.clientWidth || 420, H = 170, L = 38, R = 10, Tp = 10, B = 24;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.innerHTML = "";
  const pw = W - L - R, ymax = niceMax(Math.max(...series.flatMap(([, d]) => d.slice(0, n)), 1e-6));
  const x = (i) => L + (i / span) * pw, y = (v) => Tp + (1 - v / ymax) * (H - Tp - B);
  // selected segments
  const sel = r.selection;
  if (sel) for (const b of sel.blocks) if (b.selected_by_fraction_of_models >= 0.5 && b.block * sel.block_size <= last) {
    const a0 = b.block * sel.block_size, a1 = Math.min(span, a0 + sel.block_size);
    svg.appendChild(svgEl("rect", { x: x(a0), y: Tp, width: Math.max(1, x(a1) - x(a0)), height: H - Tp - B, fill: css("--brand-soft") }));
  }
  const g = svg.appendChild(svgEl("g", { class: "grid" }));
  for (const t of [0.5, 1]) {
    g.appendChild(svgEl("line", { x1: L, x2: W - R, y1: y(t * ymax), y2: y(t * ymax) }));
    const tx = svg.appendChild(svgEl("text", { x: L - 6, y: y(t * ymax) + 4, "text-anchor": "end", class: "num" })); tx.textContent = +(t * ymax).toPrecision(2);
  }
  for (let i = 0; i <= span; i += span > 200 ? 60 : 30) {
    const tx = svg.appendChild(svgEl("text", { x: x(i), y: H - 6, "text-anchor": "middle", class: "num" })); tx.textContent = i + r.onset_frame;
  }
  svg.appendChild(svgEl("line", { class: "axis", x1: L, x2: W - R, y1: y(0), y2: y(0) }));
  for (const [, d, col] of series) {
    let path = "", pen = false;
    for (let i = 0; i < n; i++) {
      if (!vm[i] || (i > 0 && !vm[i - 1])) { pen = false; if (!vm[i]) continue; }
      path += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(d[i]).toFixed(1)}`; pen = true;
    }
    svg.appendChild(svgEl("path", { d: path, fill: "none", stroke: css(col), "stroke-width": 1.6, "stroke-linejoin": "round" }));
  }
  svg.appendChild(svgEl("line", { class: "playhead", "data-l": L, "data-w": pw, x1: L, x2: L, y1: Tp, y2: y(0), stroke: css("--ink-3"), "stroke-width": 1 }));
  const cross = svg.appendChild(svgEl("line", { y1: Tp, y2: y(0), stroke: css("--ink"), "stroke-width": 1, visibility: "hidden" }));
  const hit = svg.appendChild(svgEl("rect", { x: L, y: Tp, width: pw, height: H - Tp - B, fill: "transparent" }));
  hit.onmousemove = (ev) => {
    const bb = svg.getBoundingClientRect(), px = (ev.clientX - bb.left) * (W / bb.width);
    const i = Math.max(0, Math.min(last, Math.round(((px - L) / pw) * span)));
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    showTip(ev, `Frame ${i + r.onset_frame}`, vm[i] ? series.map(([nm, d]) => [nm, fmt(d[i], 2)]) : [["", "no pose detected"]]);
  };
  hit.onmouseleave = () => { cross.setAttribute("visibility", "hidden"); hideTip(); };
  hit.onclick = (ev) => {
    const bb = svg.getBoundingClientRect(), px = (ev.clientX - bb.left) * (W / bb.width);
    if (rp) { rp.frame = Math.max(0, Math.min(last, Math.round(((px - L) / pw) * span))); $("rp-scrub").value = rp.frame; drawFrame(); }
  };
}

function renderMemberTable(r) {
  const sel = r.selection;
  const rows = r.checkpoints.map((name, i) => {
    const { fold, seed } = memberInfo(name), m = manifest[name] || {};
    const blocks = sel ? sel.per_model[i].map((b) => `${b * sel.block_size + r.onset_frame}`).join(", ") : "—";
    return `<tr><td>${esc(name)}</td><td>${fold + 1}</td><td>${seed}</td><td>${fmt(r.member_probabilities[i], 3)}</td>
      <td>${fmt(r.member_logits[i], 2)}</td><td>${m.val_auc != null ? fmt(m.val_auc, 3) : "—"}</td>
      <td style="text-align:left">${esc(blocks)}</td></tr>`;
  });
  $("r-members").innerHTML = `<thead><tr><th>Member</th><th>Fold</th><th>Seed</th><th>Score</th><th>Logit</th>
    <th>Val. AUC</th><th style="text-align:left">Selected blocks (first frame)</th></tr></thead><tbody>${rows.join("")}</tbody>`;
}

// ── export / print ─────────────────────────────────────────────────────────
$("btn-json").onclick = () => {
  const c = active(); if (!c) return;
  const blob = new Blob([JSON.stringify({ case: c.meta, file: c.fileName, analyzed: c.createdAt, server: store.api, result: c.result }, null, 1)],
    { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${c.meta.caseId.replace(/[^\w.-]+/g, "_")}_pace.json`;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$("btn-print").onclick = () => { $("print-date").textContent = new Date().toLocaleString(); window.print(); };

let rz;
addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => { const c = active(); if (c && c.status === "done") { const f = rp && rp.frame; renderActive(); if (rp && f != null) { rp.frame = f; $("rp-scrub").value = f; drawFrame(); } } }, 150); });

// ── boot ───────────────────────────────────────────────────────────────────
activeId = cases[0] ? cases[0].id : null;
renderWorklist();
renderActive();
refreshHealth();
setInterval(refreshHealth, 20000);
