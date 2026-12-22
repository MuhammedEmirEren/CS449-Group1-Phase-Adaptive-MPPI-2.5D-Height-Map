// Experiment explorer: browses data/catalog.json and plays back archived runs.
// Everything is read from static files; nothing is simulated or queried.
import { el, fmt } from "./common.js";

const FPS = 20; // archived videos: one frame per simulator state at 20 fps
const ROOT = "../";
const PHASE_COLORS = {
  START: "#E9EBEA", MOVE_ABOVE: "#CFDCD9", APPROACH: "#A9C6C0", GRASP: "#6F9C94", LIFT: "#9DBBCF",
  TRANSPORT: "#BCC8DA", PLACE: "#DCCBA6", RELEASE: "#CDBCDD", RETREAT: "#DADDDB", PRE_EXTRACT: "#E5E5E5",
  RECOVER: "#E9B7B1", DONE: "#EEEEEE",
};
const phaseName = (p) => p.toLowerCase().replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());

const S = {
  catalog: null, group: null, caseObj: null, primaryKey: null, compareKey: "", sync: "step",
  p: null, c: null, i: 0, j: 0, acc: 0, last: 0, playing: false, speed: 1, bounds: null, plots: [],
};
const traceCache = new Map();
const $ = (id) => document.getElementById(id);

function loadJSON(path) {
  return fetch(ROOT + path).then((r) => {
    if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
    return r.json();
  });
}
function loadTrace(path) {
  if (!traceCache.has(path)) traceCache.set(path, loadJSON(path).catch((e) => { traceCache.delete(path); throw e; }));
  return traceCache.get(path);
}

// ---------- catalog, filters and case list ----------

async function init() {
  const welcome = $("ex-welcome");
  welcome.addEventListener("close", () => $("f-group").focus());
  welcome.showModal();

  try {
    S.catalog = await loadJSON("data/catalog.json");
  } catch (err) {
    $("ex-empty").textContent = `The catalog could not be loaded (${err.message}). Build the site with scripts/website/build_site.py and serve the _site folder.`;
    return;
  }
  S.catalog.cases = S.catalog.cases.map((c) => ({
    ...c,
    runs: Object.fromEntries(Object.entries(c.runs).filter(([, run]) => run.video || run.trace)),
  })).filter((c) => Object.keys(c.runs).length > 0);
  if (!S.catalog.cases.length) {
    $("ex-empty").textContent = "No archived videos or traces are available.";
    for (const select of document.querySelectorAll(".ex-side select")) select.disabled = true;
    return;
  }

  const params = new URLSearchParams(location.search);
  const requested = params.get("case");
  const groups = S.catalog.groups;
  const counts = {};
  for (const c of S.catalog.cases) counts[c.group] = (counts[c.group] || 0) + 1;
  for (const [key, g] of Object.entries(groups)) {
    if (counts[key]) $("f-group").append(el("option", { value: key }, g.label));
  }
  S.group = requested && requested.includes("/") ? requested.split("/")[0] : "small";
  if (!counts[S.group]) S.group = Object.keys(counts)[0];
  $("f-group").value = S.group;
  S.primaryKey = params.get("method");
  S.compareKey = params.get("compare") || "";
  S.sync = params.get("sync") === "phase" ? "phase" : "step";

  $("f-group").addEventListener("change", () => {
    S.group = $("f-group").value;
    resetFacets();
    $("f-outcome").value = "any";
    refreshList(true);
  });
  for (const id of ["f-task", "f-init", "f-family", "f-shift", "f-outcome"]) $(id).addEventListener("change", () => refreshList(false));
  $("m-primary").addEventListener("change", () => { S.primaryKey = $("m-primary").value; openCase(S.caseObj, { keepStep: true }); });
  $("m-compare").addEventListener("change", () => { S.compareKey = $("m-compare").value; openCase(S.caseObj, { keepStep: true }); });
  for (const [v, label] of [["step", "Same step"], ["phase", "Same phase"]]) {
    const b = el("button", { type: "button", "data-v": v, "aria-pressed": String(v === S.sync) }, label);
    b.addEventListener("click", () => { S.sync = v; openCase(S.caseObj, { keepStep: true }); });
    $("sync-seg").append(b);
  }
  bindTransport();
  resetFacets();
  refreshList(false);
  const linkedCase = S.catalog.cases.find((c) => c.id === requested);
  const first = linkedCase || visibleCases()[0];
  openCase(first, { step: linkedCase ? Number(params.get("step")) || 0 : 0 });
}

const groupCases = () => S.catalog.cases.filter((c) => c.group === S.group);
const methodOrder = () => Object.keys(S.catalog.methods);

function groupMethods() {
  const present = new Set(groupCases().flatMap((c) => Object.keys(c.runs)));
  return methodOrder().filter((m) => present.has(m)).concat([...present].filter((m) => !S.catalog.methods[m]));
}

const FACETS = {
  "f-task": [(c) => c.task, (v) => `Task ${v}`],
  "f-init": [(c) => c.init, (v) => `Init ${v}`],
  "f-family": [(c) => c.family || "nominal", (v) => v.replace(/_/g, "-")],
  "f-shift": [(c) => (!c.shift_cm || !c.axis ? "none" : `${c.axis || ""}${c.direction || ""}${c.shift_cm}`), (v) => (v === "none" ? "No shift" : `${v} cm`)],
};

function resetFacets() {
  for (const id of Object.keys(FACETS)) $(id).value = "all";
}

function caseMatches(c, skip) {
  for (const [id, [key]] of Object.entries(FACETS)) {
    if (id === skip) continue;
    const want = $(id).value;
    if (want && want !== "all" && String(key(c)) !== want) return false;
  }
  return true;
}

function updateFacetOptions() {
  for (const [id, [key, label]] of Object.entries(FACETS)) {
    const sel = $(id), current = sel.value || "all";
    const values = [...new Set(groupCases().filter((c) => caseMatches(c, id)).map((c) => String(key(c))))];
    values.sort((a, b) => (Number.isNaN(+a) || Number.isNaN(+b) ? a.localeCompare(b, "en", { numeric: true }) : a - b));
    sel.replaceChildren(el("option", { value: "all" }, "All"), ...values.map((v) => el("option", { value: v }, label(v))));
    sel.value = values.includes(current) ? current : "all";
    // A filter with a single possible value adds nothing: hide it.
    document.querySelector(`[data-facet="${id}"]`).hidden = values.length <= 1;
  }
}

function visibleCases() {
  const outcome = $("f-outcome").value;
  return groupCases().filter((c) => {
    if (!caseMatches(c)) return false;
    const p = c.runs[S.primaryKey], q = c.runs[S.compareKey];
    if (outcome === "success") return p?.success === true;
    if (outcome === "failure") return p && p.success === false;
    if (outcome === "differ") return p && q && p.success !== q.success;
    return true;
  });
}

function caseLabel(c) {
  const init = c.init ? ` · init ${c.init}` : "";
  if (!c.family || c.family === "nominal" || !c.axis) return `Task ${c.task} · no shift${init}`;
  return `Task ${c.task} · ${c.family.replace(/_/g, "-")} ${c.axis}${c.direction}${c.shift_cm} cm${init}`;
}

function refreshList(groupChanged) {
  updateFacetOptions();
  const methods = groupMethods();
  if (!methods.includes(S.primaryKey)) S.primaryKey = preferred(methods);
  const list = $("case-list");
  const cases = visibleCases();
  $("case-count").textContent = `${cases.length} of ${groupCases().length} cases`;
  list.replaceChildren();
  for (const c of cases) {
    const dots = el("span", { class: "dots", "aria-hidden": "true" });
    for (const m of methods) {
      const r = c.runs[m];
      if (!r) continue;
      const color = S.catalog.methods[m]?.color || "#888";
      dots.append(el("span", { class: `dot ${r.success ? "ok" : "fail"}`, style: `color:${color}`, title: `${label(m)}: ${r.success ? "success" : "failure"}` }));
    }
    const summary = methods.filter((m) => c.runs[m]).map((m) => `${label(m)} ${c.runs[m].success ? "success" : "failure"}`).join(", ");
    const li = el("li", { role: "option", tabindex: "0", "aria-selected": String(S.caseObj?.id === c.id), "data-id": c.id, "aria-label": `${caseLabel(c)}. ${summary}` },
      el("span", {}, caseLabel(c)), dots);
    li.addEventListener("click", () => openCase(c));
    li.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openCase(c); } });
    list.append(li);
  }
  if (groupChanged && cases[0]) openCase(cases[0]);
}

const preferred = (methods) => ["original", "warm", "adaptive_k32", "gemini", "readiness"].find((m) => methods.includes(m)) || methods[0];
const label = (m) => S.catalog.methods[m]?.label || m;
const color = (m) => S.catalog.methods[m]?.color || "#666";

// ---------- opening a case ----------

async function openCase(c, { keepStep = false, step = 0 } = {}) {
  if (!c) return;
  stop();
  const startAt = keepStep ? S.i : step;
  S.caseObj = c;
  for (const li of $("case-list").children) li.setAttribute("aria-selected", String(li.dataset.id === c.id));
  const methods = methodOrder().filter((m) => c.runs[m]).concat(Object.keys(c.runs).filter((m) => !S.catalog.methods[m]));
  if (!c.runs[S.primaryKey]) S.primaryKey = preferred(methods);
  if (S.compareKey === S.primaryKey || (S.compareKey && !c.runs[S.compareKey])) S.compareKey = "";
  $("m-primary").replaceChildren(...methods.map((m) => el("option", { value: m }, `${label(m)} (${c.runs[m].success ? "success" : "failure"})`)));
  $("m-primary").value = S.primaryKey;
  $("m-compare").replaceChildren(el("option", { value: "" }, "None"),
    ...methods.filter((m) => m !== S.primaryKey).map((m) => el("option", { value: m }, `${label(m)} (${c.runs[m].success ? "success" : "failure"})`)));
  $("m-compare").value = S.compareKey;
  $("o-differ").hidden = !S.compareKey;
  if (!S.compareKey && $("f-outcome").value === "differ") $("f-outcome").value = "any";

  caseHeader(c);
  $("ex-empty").hidden = true;
  $("ex-content").hidden = false;
  $("panes").replaceChildren(el("p", { class: "muted" }, "Loading the recorded traces…"));

  const token = Symbol("open");
  S.token = token;
  const [p, q] = await Promise.all([runView(c, S.primaryKey), S.compareKey ? runView(c, S.compareKey) : null]);
  if (S.token !== token) return; // a newer selection replaced this one
  S.p = p; S.c = q;
  // Phase alignment only makes sense when both runs have FSM phases.
  const phased = q && p.trace?.phases?.length && q.trace?.phases?.length;
  if (!phased) S.sync = "step";
  $("sync-seg").hidden = !phased;
  $("sync-seg").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === S.sync)));
  S.pMax = p.states - 1;
  S.bounds = sceneBounds([p, q].filter(Boolean));
  warnings();
  buildPanes();
  buildPlots();
  selectorBlock();
  provenance();
  $("seek").max = String(S.pMax);
  seek(Math.min(startAt, S.pMax));
  refreshOutcomeFilterIfNeeded();
}

function refreshOutcomeFilterIfNeeded() {
  if ($("f-outcome").value !== "any") refreshList(false);
}

async function runView(c, key) {
  const run = c.runs[key];
  const view = { key, run, trace: null, error: null, video: null };
  if (run.trace) {
    try { view.trace = await loadTrace(run.trace); } catch (e) { view.error = e.message; }
  }
  view.states = view.trace ? view.trace.states : (run.steps != null ? run.steps + 1 : 1);
  return view;
}

function caseHeader(c) {
  $("case-title").textContent = caseLabel(c);
  $("case-instruction").textContent = `“${S.catalog.tasks[c.task] ?? S.catalog.tasks[String(c.task)]}”`;
}

function warnings() {
  const host = $("warnings");
  host.replaceChildren();
  const note = (t) => host.append(el("p", {}, t));
  for (const v of [S.p, S.c].filter(Boolean)) {
    if (v.error) note(`${label(v.key)}: the trace could not be loaded (${v.error}).`);
    else if (!v.trace) note(`${label(v.key)}: no trace archived, so no plots for this run.`);
  }
  if (!S.c) return;
  const a = S.p.run, b = S.c.run;
  const plan = (r) => (r.K ? `K=${r.K}, H=${r.H}, ${r.workers} worker${r.workers === 1 ? "" : "s"}` : null);
  if (plan(a) && plan(b) && plan(a) !== plan(b)) note(`Different planner settings: ${plan(a)} vs ${plan(b)}.`);
}

// ---------- panes (video or recorded-state view) ----------

function buildPanes() {
  const host = $("panes");
  host.replaceChildren();
  for (const [v, role] of [[S.p, "p"], [S.c, "c"]]) {
    if (!v) continue;
    const r = v.run;
    const mode = r.video ? "" : v.trace ? "No video archived; drawn from the recorded states." : "No video or trace archived.";
    const head = el("div", { class: "pane-head" },
      el("b", {}, el("span", { class: "swatch", style: `background:${color(v.key)}` }), label(v.key)),
      el("span", { class: r.success ? "ok" : "bad" }, `${r.success ? "Success" : "Failure"}${r.steps != null ? ` · ${r.steps} steps` : ""}${r.failure_phase ? ` · ended in ${phaseName(r.failure_phase)}` : ""}`));
    const box = el("div", { class: "video-box" });
    v.video = null; v.canvas = null;
    if (r.video) {
      const video = el("video", { src: ROOT + r.video, preload: "auto", muted: true, playsinline: true, "aria-label": `${label(v.key)} video` });
      video.muted = true;
      // timeupdate keeps the clock moving when animation frames are throttled (background tab).
      if (role === "p") video.addEventListener("timeupdate", () => { if (S.playing) { S.i = frameOf(video, S.pMax); render(); } });
      if (role === "p") video.addEventListener("ended", () => { if (S.playing) { S.i = S.pMax; stop(); render(); } });
      box.append(video);
      v.video = video;
    } else if (v.trace) {
      const canvas = el("canvas", { class: "state", width: 1024, height: 1024, "aria-label": `Recorded-state view for ${label(v.key)}` });
      box.append(canvas);
      v.canvas = canvas;
    } else {
      box.append(el("p", { style: "color:#ddd;padding:1rem" }, "Nothing to play back for this run."));
    }
    const pane = el("div", { class: "pane" }, head, box, mode ? el("div", { class: "mode" }, mode) : "");
    host.append(pane);
  }
}

function frameOf(video, max) {
  return Math.max(0, Math.min(max, Math.floor(video.currentTime * FPS + 1e-4)));
}
function setFrame(video, k, force = false) {
  const t = (k + 0.5) / FPS;
  if (force || Math.abs(video.currentTime - t) > 0.6 / FPS) video.currentTime = t;
}

// ---------- playback clock ----------

function bindTransport() {
  $("b-play").addEventListener("click", () => (S.playing ? stop() : play()));
  $("b-restart").addEventListener("click", () => seek(0));
  $("seek").addEventListener("input", () => seek(Number($("seek").value)));
  $("speed").addEventListener("change", () => {
    S.speed = Number($("speed").value);
    for (const v of [S.p?.video, S.c?.video]) if (v) v.playbackRate = S.speed;
  });
  document.addEventListener("keydown", (e) => {
    if (!S.p || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName) || e.target.closest?.(".case-list, dialog")) return;
    if (e.key === " ") { e.preventDefault(); S.playing ? stop() : play(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); stop(); seek(S.i - 1); }
    else if (e.key === "ArrowRight") { e.preventDefault(); stop(); seek(S.i + 1); }
    else if (e.key === "Home") { e.preventDefault(); seek(0); }
  });
}

function play() {
  if (!S.p) return;
  if (S.i >= S.pMax) seek(0);
  S.playing = true;
  S.acc = S.i;
  S.last = performance.now();
  $("b-play").textContent = "Pause";
  if (S.p.video) {
    S.p.video.playbackRate = S.speed;
    setFrame(S.p.video, S.i);
    S.p.video.play().catch(() => {});
  }
  requestAnimationFrame(tick);
}

function stop() {
  S.playing = false;
  $("b-play").textContent = "Play";
  S.p?.video?.pause();
  S.c?.video?.pause();
  if (S.p?.video) { S.i = frameOf(S.p.video, S.pMax); render(); }
  updateURL();
}

function tick(now) {
  if (!S.playing) return;
  const dt = Math.max(0, (now - S.last) / 1000); // rAF time can precede the play() timestamp
  S.last = now;
  if (S.p.video) {
    S.i = frameOf(S.p.video, S.pMax);
  } else {
    S.acc += dt * FPS * S.speed;
    S.i = Math.max(0, Math.min(S.pMax, Math.floor(S.acc)));
    if (S.i >= S.pMax) { render(); stop(); return; }
  }
  render();
  requestAnimationFrame(tick);
}

function seek(k) {
  if (!S.p) return;
  S.i = Math.max(0, Math.min(S.pMax, Math.round(k)));
  S.acc = S.i;
  if (S.p.video) setFrame(S.p.video, S.i, true);
  render();
  if (!S.playing) updateURL();
}

function compareIndex(i) {
  if (!S.c) return null;
  const n = S.c.states - 1;
  if (S.sync === "phase") {
    const ps = S.p.trace?.phases, cs = S.c.trace?.phases;
    if (ps?.length && cs?.length) {
      const idx = ps.findIndex(([, s, e]) => i >= s && i < e);
      if (idx < 0) {
        const lastP = ps[ps.length - 1][2], lastC = cs[cs.length - 1][2];
        return Math.min(n, i < ps[0][1] ? i : lastC + (i - lastP));
      }
      const [name, s, e] = ps[idx];
      const occurrence = ps.slice(0, idx).filter((x) => x[0] === name).length;
      const same = cs.filter((x) => x[0] === name);
      const target = same[Math.min(occurrence, same.length - 1)];
      if (!target) return S.j ?? 0; // the comparison run never entered this phase: hold
      const f = (i - s) / Math.max(1, e - s);
      return Math.min(n, Math.round(target[1] + f * (target[2] - target[1])));
    }
  }
  return Math.min(i, n);
}

function render() {
  if (!S.p) return;
  const i = S.i;
  $("seek").value = String(i);
  $("step-read").textContent = `step ${i} / ${S.pMax}`;
  S.j = compareIndex(i);
  const cv = S.c?.video;
  if (cv) {
    const cMax = S.c.states - 1;
    if (S.playing && S.sync === "step" && S.p.video && S.j < cMax) {
      cv.playbackRate = S.speed;
      if (cv.paused) { setFrame(cv, S.j, true); cv.play().catch(() => {}); }
      else if (Math.abs(frameOf(cv, cMax) - S.j) > 2) setFrame(cv, S.j, true);
    } else {
      if (!cv.paused) cv.pause();
      setFrame(cv, S.j);
    }
  }
  if (S.p.canvas) drawScene(S.p.canvas, [[S.p, i, false]], { big: true });
  if (S.c?.canvas) drawScene(S.c.canvas, [[S.c, S.j, false]], { big: true });
  drawScene($("p-xy"), [[S.p, i, false], ...(S.c ? [[S.c, S.j, true]] : [])], {});
  for (const plot of S.plots) plot.set(i, S.j);
}

let urlTimer = 0;
function updateURL() {
  clearTimeout(urlTimer);
  urlTimer = setTimeout(() => {
    if (!S.caseObj) return;
    const q = new URLSearchParams({ case: S.caseObj.id, method: S.primaryKey });
    if (S.compareKey) { q.set("compare", S.compareKey); q.set("sync", S.sync); }
    if (S.i) q.set("step", String(S.i));
    history.replaceState(null, "", `?${q}`);
  }, 150);
}

// ---------- top-view scene (Mode B and trajectory plot) ----------

function sceneBounds(views) {
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const v of views) {
    if (!v.trace) continue;
    for (const arr of [v.trace.ee, v.trace.bowl, v.trace.plate]) {
      for (const [x, y] of arr) { xmin = Math.min(xmin, x); xmax = Math.max(xmax, x); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); }
    }
  }
  if (!Number.isFinite(xmin)) return null;
  const pad = 0.1;
  return { xmin: xmin - pad, xmax: xmax + pad, ymin: ymin - pad, ymax: ymax + pad };
}

function drawScene(canvas, items, { big = false }) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, u = W / (big ? 400 : 520);
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#F7F8F7";
  ctx.fillRect(0, 0, W, H);
  const b = S.bounds;
  if (!b || !items.some(([v]) => v?.trace)) {
    ctx.fillStyle = "#626970"; ctx.font = `${13 * u}px sans-serif`;
    ctx.fillText("No recorded trace for this run.", 16 * u, 28 * u);
    return;
  }
  // Camera orientation: screen right = world -y, screen down = world +x.
  const s = 0.92 * Math.min(W / (b.ymax - b.ymin), H / (b.xmax - b.xmin));
  const xc = (b.xmin + b.xmax) / 2, yc = (b.ymin + b.ymax) / 2;
  const P = ([x, y]) => [W / 2 - (y - yc) * s, H / 2 + (x - xc) * s];
  ctx.strokeStyle = "#E2E5E3"; ctx.lineWidth = 1 * u;
  for (let g = Math.ceil(b.xmin * 10) / 10; g <= b.xmax; g += 0.1) { const [, py] = P([g, 0]); line(ctx, 0, py, W, py); }
  for (let g = Math.ceil(b.ymin * 10) / 10; g <= b.ymax; g += 0.1) { const [px] = P([0, g]); line(ctx, px, 0, px, H); }
  for (const [v, k, dashed] of items) {
    if (!v?.trace) continue;
    const t = v.trace, c = color(v.key);
    ctx.setLineDash(dashed ? [6 * u, 5 * u] : []);
    ring(ctx, P(t.plate[k]), 0.08 * s, "#B9A27A", 2 * u);
    ring(ctx, P(t.bowl[0]), 0.05 * s, "#C9CFCC", 1.5 * u);
    ring(ctx, P(t.bowl[k]), 0.05 * s, "#202428", 2 * u);
    ctx.strokeStyle = c; ctx.globalAlpha = 0.25; ctx.lineWidth = 2 * u;
    path(ctx, t.ee.map(P));
    ctx.globalAlpha = 1; ctx.lineWidth = 2.6 * u;
    path(ctx, t.ee.slice(0, k + 1).map(P));
    ctx.setLineDash([]);
    const [ex, ey] = P(t.ee[k]);
    const closed = (t.actions[Math.min(k, t.actions.length - 1)] || [])[6] > 0;
    ctx.beginPath(); ctx.arc(ex, ey, 7 * u, 0, Math.PI * 2);
    ctx.fillStyle = closed ? c : "#fff"; ctx.fill();
    ctx.strokeStyle = c; ctx.lineWidth = 2.4 * u; ctx.stroke();
  }
  ctx.font = `${11.5 * u}px sans-serif`; ctx.fillStyle = "#626970";
  const [first] = items;
  const t0 = first[0].trace;
  if (t0) {
    const [bx, by] = P(t0.bowl[first[1]]), [px, py] = P(t0.plate[first[1]]);
    ctx.fillText("bowl", bx + 0.055 * s, by - 0.03 * s);
    ctx.fillText("plate", px + 0.085 * s, py - 0.04 * s);
  }
  // orientation key
  const ox = 16 * u, oy = H - 16 * u;
  ctx.strokeStyle = "#626970"; ctx.lineWidth = 1.4 * u;
  line(ctx, ox + 34 * u, oy - 34 * u, ox + 34 * u, oy - 6 * u); line(ctx, ox + 34 * u, oy - 34 * u, ox + 6 * u, oy - 34 * u);
  ctx.fillText("+x", ox + 40 * u, oy - 6 * u); ctx.fillText("+y", ox - 6 * u, oy - 40 * u);
  ctx.fillText("grid 10 cm · filled marker: gripper commanded closed", W - 300 * u, H - 10 * u);
  if (big) {
    const [v, k] = first;
    const phase = phaseAt(v.trace, k);
    ctx.font = `600 ${13 * u}px sans-serif`; ctx.fillStyle = "#202428";
    ctx.fillText(`step ${k}${phase ? ` · ${phaseName(phase)}` : ""} · EE height ${(v.trace.ee[k][2]).toFixed(3)} m`, 14 * u, 22 * u);
  }
}
function line(ctx, x0, y0, x1, y1) { ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke(); }
function ring(ctx, [x, y], r, c, w) { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.strokeStyle = c; ctx.lineWidth = w; ctx.stroke(); }
function path(ctx, pts) {
  if (pts.length < 2) return;
  ctx.beginPath(); ctx.moveTo(...pts[0]);
  for (const p of pts.slice(1)) ctx.lineTo(...p);
  ctx.stroke();
}
function phaseAt(trace, k) {
  if (!trace?.phases?.length) return null;
  const seg = trace.phases.find(([, s, e]) => k >= s && k < e);
  return seg ? seg[0] : trace.phases[trace.phases.length - 1][0];
}

// ---------- synchronized plots ----------

const distXY = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function buildPlots() {
  S.plots = [];
  const views = [S.p, S.c].filter((v) => v?.trace);
  const n = Math.max(S.pMax, S.c ? S.c.states - 1 : 0);
  S.plots.push(phaseTimeline($("p-phase"), n));
  const series = (fn, extra = {}) => views.map((v) => ({ key: v.key, dash: v === S.c, values: fn(v.trace), ...extra }));
  const defs = [
    ["p-z", [...series((t) => t.ee.map((p) => p[2]), { label: "gripper" }), ...series((t) => t.bowl.map((p) => p[2]), { label: "bowl", thin: true })], {}],
    ["p-grip", series((t) => t.finger_opening, { label: "opening" }), {}],
    ["p-bowl-plate", series((t) => t.bowl.map((p, k) => distXY(p, t.plate[k])), { label: "distance" }), { yMin: 0 }],
  ];
  for (const [id, s, opts] of defs) S.plots.push(tsPlot($(id), s, n, opts));
}

function svgEl(tag, attrs) { return el(tag, attrs); }

function tsPlot(host, series, n, { yMin, yMax } = {}) {
  host.replaceChildren();
  if (!series.length) {
    host.append(el("p", { class: "muted", style: "font-size:.85rem" }, "No trace data for this run."));
    return { set() {} };
  }
  const W = 640, H = 190, l = 54, r = 12, t = 10, b = 24;
  const vals = series.flatMap((s) => s.values).filter(Number.isFinite);
  let lo = yMin ?? Math.min(...vals), hi = yMax ?? Math.max(...vals);
  if (yMin === undefined || yMax === undefined) {
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.06;
    if (yMin === undefined) lo -= pad;
    if (yMax === undefined) hi += pad;
  }
  const x = (k) => l + (W - l - r) * k / Math.max(1, n);
  const y = (v) => t + (H - t - b) * (1 - (v - lo) / (hi - lo));
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" });
  for (let q = 0; q <= 4; q++) {
    const v = lo + (hi - lo) * q / 4;
    svg.append(svgEl("line", { class: "grid", x1: l, x2: W - r, y1: y(v), y2: y(v) }));
    svg.append(el("text", { x: l - 6, y: y(v) + 4, "text-anchor": "end" }, Math.abs(hi - lo) < 0.5 ? v.toFixed(3) : v.toFixed(2)));
  }
  const stepTick = n > 250 ? 50 : n > 100 ? 25 : 10;
  for (let k = 0; k <= n; k += stepTick) svg.append(el("text", { x: x(k), y: H - 6, "text-anchor": "middle" }, String(k)));
  const axisShades = ["", "#8A8F94", "#C9CFCC"];
  for (const s of series) {
    let d = "", pen = false;
    s.values.forEach((v, k) => {
      if (!Number.isFinite(v)) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(k).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    const stroke = s.axis ? axisShades[s.axis] : color(s.key);
    svg.append(svgEl("path", { d, fill: "none", stroke: s.axis === 0 || s.axis === undefined ? color(s.key) : stroke,
      "stroke-width": s.thin ? 1.2 : 1.9, "stroke-dasharray": s.dash ? "5 4" : null, opacity: s.thin ? 0.7 : 1 }));
  }
  const curP = svgEl("line", { x1: 0, x2: 0, y1: t, y2: H - b, stroke: "#202428", "stroke-width": 1.3 });
  const curC = svgEl("line", { x1: 0, x2: 0, y1: t, y2: H - b, stroke: "#202428", "stroke-width": 1.1, "stroke-dasharray": "3 3" });
  svg.append(curP, curC);
  svg.addEventListener("click", (e) => {
    const rect = svg.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width * W;
    stop(); seek((px - l) / (W - l - r) * n);
  });
  const legend = el("div", { class: "legend" }, ...series.map((s) => el("span", {
    class: s.dash ? "dash" : "", style: `--c:${s.axis ? axisShades[s.axis] : color(s.key)}`,
  }, `${label(s.key)}${s.label && series.length > 1 ? ` · ${s.label}` : ""}`)));
  host.append(svg, legend);
  return {
    set(i, j) {
      curP.setAttribute("x1", x(i)); curP.setAttribute("x2", x(i));
      const show = S.c && j != null && j !== i;
      curC.setAttribute("visibility", show ? "visible" : "hidden");
      if (show) { curC.setAttribute("x1", x(j)); curC.setAttribute("x2", x(j)); }
    },
  };
}

function phaseTimeline(host, n) {
  host.replaceChildren();
  const rows = [S.p, S.c].filter(Boolean);
  const W = 1000, lab = 150, rowH = 26, top = 4, H = top + rows.length * (rowH + 8) + 22;
  const x = (k) => lab + (W - lab - 10) * k / Math.max(1, n);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Phase timeline" });
  const cursors = [];
  const seen = new Set();
  rows.forEach((v, r) => {
    const y0 = top + r * (rowH + 8);
    svg.append(el("text", { x: 0, y: y0 + rowH / 2 + 4, class: "label" }, label(v.key)));
    const segs = v.trace?.phases || [];
    if (!segs.length) {
      svg.append(svgEl("rect", { x: lab, y: y0, width: x(v.states - 1) - lab, height: rowH, fill: "#F1F2F1", rx: 3 }));
      svg.append(el("text", { x: lab + 8, y: y0 + rowH / 2 + 4 }, v.trace ? "No live FSM phases: this method does not run the phase machine." : "No trace archived."));
    }
    for (const [name, s, e] of segs) {
      seen.add(name);
      const rect = svgEl("rect", { x: x(s), y: y0, width: Math.max(1, x(e) - x(s)), height: rowH, fill: PHASE_COLORS[name] || "#DDD" });
      rect.append(el("title", {}, `${phaseName(name)}: steps ${s}–${e}`));
      svg.append(rect);
      if (x(e) - x(s) > 52) svg.append(el("text", { x: x(s) + 4, y: y0 + rowH / 2 + 4, style: "fill:#202428;font-size:11px;pointer-events:none" }, phaseName(name)));
    }
    for (const occ of v.trace?.selector || []) {
      if (occ.activation_step == null) continue;
      const ax = x(occ.activation_step);
      const tri = svgEl("path", { d: `M${ax - 5},${y0 + rowH + 6} L${ax + 5},${y0 + rowH + 6} L${ax},${y0 + rowH - 1}z`, fill: color(v.key) });
      tri.append(el("title", {}, `MPPI activated at step ${occ.activation_step} (${phaseName(occ.phase)})`));
      svg.append(tri);
    }
    if (!v.run.success && v.run.steps != null) {
      svg.append(svgEl("line", { x1: x(v.run.steps), x2: x(v.run.steps), y1: y0, y2: y0 + rowH, stroke: "#B4473F", "stroke-width": 2 }));
    }
    const cur = svgEl("line", { y1: y0 - 2, y2: y0 + rowH + 2, stroke: "#202428", "stroke-width": 2 });
    svg.append(cur);
    cursors.push(cur);
  });
  const stepTick = n > 250 ? 50 : n > 100 ? 25 : 10;
  for (let k = 0; k <= n; k += stepTick) svg.append(el("text", { x: x(k), y: H - 4, "text-anchor": "middle" }, String(k)));
  svg.style.cursor = "crosshair";
  svg.addEventListener("click", (e) => {
    const rect = svg.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width * W;
    if (px >= lab) { stop(); seek((px - lab) / (W - lab - 10) * n); }
  });
  const legend = el("div", { class: "legend" }, ...[...seen].map((name) => el("span", { style: `--c:${PHASE_COLORS[name] || "#DDD"}` }, phaseName(name))));
  if (rows.some((v) => v.trace?.selector?.some((o) => o.activation_step != null))) legend.append(el("span", { style: "--c:#626970" }, "▲ MPPI activation (selective methods)"));
  if (rows.some((v) => !v.run.success)) legend.append(el("span", { style: "--c:#B4473F" }, "end of a failed episode"));
  host.append(svg, legend);
  return {
    set(i, j) {
      cursors[0].setAttribute("x1", x(i)); cursors[0].setAttribute("x2", x(i));
      if (cursors[1] && j != null) { cursors[1].setAttribute("x1", x(j)); cursors[1].setAttribute("x2", x(j)); }
    },
  };
}

// ---------- selector decisions ----------

function selectorBlock() {
  const host = $("selector-block");
  host.replaceChildren();
  for (const v of [S.p, S.c]) {
    const occs = v?.trace?.selector;
    if (!occs?.length) continue;
    host.append(el("h3", {}, `Selector · ${label(v.key)}`));
    const queries = occs.flatMap((o) => (o.gemini_queries || []).map((q) => ({ ...q, phase: o.phase })));
    if (queries.length) host.append(geminiPlot(v, queries));
    const table = el("table", { class: "sel-table" });
    table.append(el("thead", {}, el("tr", {}, ...["Phase", "Steps", "MPPI from step", "Reason", "Gemini scores (step: score)"].map((h) => el("th", {}, h)))));
    const body = el("tbody");
    for (const o of occs) {
      const tr = el("tr", { style: "cursor:pointer", title: "Jump to this phase" },
        el("td", {}, `${phaseName(o.phase)} (#${o.occurrence})`),
        el("td", { class: "num" }, `${o.start_step}–${o.end_step}`),
        el("td", { class: "num" }, o.activation_step == null ? "–" : String(o.activation_step)),
        el("td", { class: "reason" }, (o.activation_reasons || []).map((r) => r.replace(/_/g, " ")).join(", ") || "–"),
        el("td", { class: "reason" }, (o.gemini_queries || []).map((q) => `${q.step}: ${q.score.toFixed(2)}${q.fallback ? " (fallback)" : ""}`).join(", ") || "–"));
      tr.addEventListener("click", () => {
        stop();
        if (v === S.p) seek(o.start_step);
      });
      body.append(tr);
    }
    table.append(body);
    host.append(el("details", {}, el("summary", {}, "Decision per phase"), el("div", { class: "table-wrap" }, table)));
  }
}

function geminiPlot(v, queries) {
  const n = v.states - 1;
  const W = 1000, H = 150, l = 54, r = 12, t = 10, b = 24;
  const x = (k) => l + (W - l - r) * k / Math.max(1, n);
  const y = (s) => t + (H - t - b) * (1 - s);
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": "Gemini adaptation scores" });
  for (const s of [0, 0.5, 1]) {
    svg.append(svgEl("line", { class: "grid", x1: l, x2: W - r, y1: y(s), y2: y(s), "stroke-dasharray": s === 0.5 ? "5 4" : null, stroke: s === 0.5 ? "#626970" : null }));
    svg.append(el("text", { x: l - 6, y: y(s) + 4, "text-anchor": "end" }, s.toFixed(1)));
  }
  svg.append(el("text", { x: W - r, y: y(0.5) - 5, "text-anchor": "end" }, "threshold 0.5"));
  for (const q of queries) {
    const dot = svgEl("circle", { cx: x(q.step), cy: y(q.score), r: 5, fill: q.score >= 0.5 ? color(v.key) : "#fff", stroke: color(v.key), "stroke-width": 1.6 });
    dot.append(el("title", {}, `Step ${q.step}, ${phaseName(q.phase)}${q.trigger ? ` (${q.trigger.replace(/_/g, " ")})` : ""}: score ${q.score.toFixed(3)}. ${q.reason}${q.fallback ? " (fallback)" : ""}`));
    svg.append(dot);
  }
  svg.addEventListener("click", (e) => {
    if (v !== S.p) return;
    const rect = svg.getBoundingClientRect();
    stop(); seek(((e.clientX - rect.left) / rect.width * W - l) / (W - l - r) * n);
  });
  return el("figure", { class: "plot-card" }, el("figcaption", {}, "Gemini scores", el("span", { class: "plot-note" }, "Each dot is one question to Gemini about whether the replay needs correction, placed at the step it was asked. 0 means keep replaying and 1 means correction is needed. Filled dots (0.5 or higher) start MPPI for the rest of that phase; hollow dots continue the replay. Hover over a dot for the reason.")), svg);
}

// ---------- provenance ----------

function provenance() {
  const host = $("provenance");
  host.replaceChildren();
  const wrap = el("div", { class: "prov" });
  const repo = S.catalog.repository;
  const fields = [
    ["Archive", "source"], ["Internal method", "internal_method"], ["Status", "status"], ["End reason", "end_reason"],
    ["Failure reason", "reason"], ["Failure phase", "failure_phase"], ["Steps / cap", (r) => `${r.steps ?? "–"} / ${r.episode_cap ?? "–"}`],
    ["Wall time (s)", (r) => fmt(r.wall_s, 2)], ["Planning time (s)", (r) => fmt(r.planning_s, 2)], ["Map time (s)", (r) => fmt(r.map_s, 2)],
    ["Policy inference (s)", (r) => fmt(r.inference_s, 2)], ["Candidate rollouts", "candidates"], ["Simulated steps", "simulated_steps"],
    ["K / H / workers", (r) => (r.K ? `${r.K} / ${r.H} / ${r.workers}` : null)], ["Action mask", "mask_mode"], ["Fallbacks", "fallbacks"],
    ["Eligible / activated phases", (r) => (r.eligible_phases != null ? `${r.eligible_phases} / ${r.activated_phases}` : null)],
    ["MPPI / replay steps", (r) => (r.mppi_steps != null ? `${r.mppi_steps} / ${r.reference_steps}` : null)],
    ["Gemini queries", "gemini_queries"], ["Reset match", "reset_match"], ["Live reset hash", "reset_hash"],
    ["Manifest reset hash", "manifest_reset_hash"], ["Trajectory SHA-256", "trajectory_sha256"],
  ];
  for (const v of [S.p, S.c]) {
    if (!v) continue;
    const r = v.run;
    const table = el("table", {}, el("caption", {}, label(v.key)));
    const body = el("tbody");
    for (const [name, f] of fields) {
      const value = typeof f === "function" ? f(r) : r[f];
      if (value === undefined || value === null || value === "–") continue;
      body.append(el("tr", {}, el("td", {}, name), el("td", { class: "mono" }, String(value))));
    }
    for (const [name, key] of [["Trace (archive)", "trace_source"], ["Video (archive)", "video_source"]]) {
      if (r[key]) body.append(el("tr", {}, el("td", {}, name), el("td", {}, el("a", { href: repo + r[key] }, r[key]))));
    }
    if (r.trace) body.append(el("tr", {}, el("td", {}, "Trace (site JSON)"), el("td", {}, el("a", { href: ROOT + r.trace }, r.trace))));
    for (const occ of v.trace?.selector || []) {
      if (occ.activation_measurements) {
        const m = Object.entries(occ.activation_measurements).map(([k, val]) => `${k}=${val}`).join(", ");
        body.append(el("tr", {}, el("td", {}, `Activation measurements, ${phaseName(occ.phase)} #${occ.occurrence}`), el("td", { class: "mono" }, m)));
      }
    }
    table.append(body);
    wrap.append(table);
  }
  host.append(wrap);
}

init();
