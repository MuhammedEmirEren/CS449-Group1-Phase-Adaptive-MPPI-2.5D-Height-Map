// Project page: fills numbers, tables, charts and demonstrations from data/*.json.
import { barChart, lineChart, el, fmt, outcomeLabel, METHOD_ORDER } from "./common.js";

const load = (path) => fetch(path).then((r) => {
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
});

const get = (obj, path) => path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj);

async function main() {
  const [config, results, demos] = await Promise.all([
    load("site.config.json"), load("data/results.json"), load("data/demos.json")]);
  const methods = demos.methods;
  header(config);
  bindNumbers(results);
  maskTable();
  alignmentFigure();
  hero(demos.hero, methods);
  demoGrid(demos.demos, methods);
  mainResults(results, methods);
  breakdown(results, methods);
  ablations(results, methods);
  budget(results, methods);
  selective(results, methods);
  presentation(config.presentation);
  resources(config);
  renderMath();
  navHighlight();
}

function header(config) {
  document.getElementById("authors").replaceChildren(...config.authors.map((a) => el("span", {}, a)));
  document.getElementById("affiliation").innerHTML = config.affiliation.join("<br>");
  const icons = {
    paper: '<path d="M6 2h9l5 5v15H6z M14 2v6h6" fill="none" stroke="currentColor" stroke-width="1.6"/>',
    code: '<path d="M8 7l-5 5 5 5M16 7l5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.8"/>',
    video: '<path d="M4 5h12v14H4z M16 10l5-3v10l-5-3" fill="none" stroke="currentColor" stroke-width="1.6"/>',
    explorer: '<circle cx="11" cy="11" r="6" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M15.5 15.5L21 21" stroke="currentColor" stroke-width="1.8"/>',
    data: '<ellipse cx="12" cy="6" rx="7" ry="3" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3" fill="none" stroke="currentColor" stroke-width="1.6"/>',
  };
  const names = { paper: "Paper", code: "Code", video: "Presentation video", explorer: "Experiment explorer", data: "Data" };
  const links = document.getElementById("resource-links");
  for (const [key, label] of Object.entries(names)) {
    const href = config.links[key];
    // A missing resource is shown as plain text, never as a link or button.
    const a = href ? el("a", { class: "pill", href }) : el("span", { class: "pill", "aria-disabled": "true" });
    a.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[key]}</svg>`;
    a.append(href ? label : `${label}: coming soon`);
    links.append(a);
  }
}

function bindNumbers(results) {
  for (const node of document.querySelectorAll("[data-r]")) {
    const value = get(results, node.dataset.r);
    if (value === undefined) continue;
    const f = node.dataset.f;
    node.textContent = f === "rate" ? `${value.rate.toFixed(1)}%` : f === "frac" ? `${value.successes}/${value.total}`
      : f === "total" ? String(value.total) : String(value);
  }
}

function maskTable() {
  const phases = [["Move above", ["dx", "dy"]], ["Approach", ["dx", "dy", "dz"]], ["Grasp", []], ["Lift", ["dz"]],
    ["Transport", ["dx", "dy"]], ["Place", ["dx", "dy", "dz"]], ["Release", []]];
  const axes = ["dx", "dy", "dz", "rx", "ry", "rz", "g"];
  const body = document.getElementById("mask-table");
  for (const [name, active] of phases) {
    const row = el("tr", {}, el("td", {}, name));
    for (const axis of axes) {
      const on = active.includes(axis);
      row.append(el("td", { class: on ? "on" : "" }, on ? "active" : "–"));
    }
    body.append(row);
  }
}

function alignmentFigure() {
  // Schematic only: a recorded phase of 14 steps and a slower live phase of 24 steps.
  const host = document.getElementById("alignment-svg");
  const slider = document.getElementById("alignment-slider");
  const label = document.getElementById("alignment-step");
  const recorded = 14, live = 24, H = 5, W = 760, x0 = 120, x1 = 730;
  const ease = (u) => 1 - Math.pow(1 - u, 2); // progress profile: fast start, slow finish
  const xr = (i) => x0 + (x1 - x0) * i / recorded;
  const xl = (i) => x0 + (x1 - x0) * i / live;
  const draw = () => {
    const t = Number(slider.value);
    label.textContent = String(t);
    const p = ease(t / live);
    let progressIdx = 0;
    while (progressIdx < recorded && ease((progressIdx + 1) / recorded) <= p + 1e-9) progressIdx++;
    const elapsedIdx = Math.min(t, recorded);
    const rows = [];
    for (let i = 0; i <= recorded; i++) rows.push(`<circle cx="${xr(i)}" cy="40" r="4" fill="#C9CFCC"/>`);
    for (let i = 0; i <= live; i++) rows.push(`<circle cx="${xl(i)}" cy="118" r="3.4" fill="${i <= t ? "#202428" : "#C9CFCC"}"/>`);
    const horizon = `<rect x="${xr(progressIdx) - 6}" y="28" width="${Math.max(12, xr(Math.min(recorded, progressIdx + H)) - xr(progressIdx) + 12)}" height="24" rx="6" fill="#23675F" fill-opacity=".12" stroke="#23675F"/>`;
    host.innerHTML = `<svg viewBox="0 0 ${W} 190" class="chart" aria-hidden="true">
      <text x="10" y="44" class="label">Recorded phase</text>
      <text x="10" y="122" class="label">Live phase</text>
      <line x1="${x0}" x2="${x1}" y1="40" y2="40" class="grid"/><line x1="${x0}" x2="${x1}" y1="118" y2="118" class="grid"/>
      ${horizon}${rows.join("")}
      <path d="M${xl(t)} 110 L${xr(elapsedIdx)} 50" stroke="#C08443" stroke-width="2" stroke-dasharray="5 4" fill="none"/>
      <path d="M${xl(t)} 110 L${xr(progressIdx)} 50" stroke="#23675F" stroke-width="2.2" fill="none"/>
      <circle cx="${xr(elapsedIdx)}" cy="40" r="6" fill="none" stroke="#C08443" stroke-width="2"/>
      <circle cx="${xr(progressIdx)}" cy="40" r="6" fill="#23675F"/>
      <circle cx="${xl(t)}" cy="118" r="6" fill="#202428"/>
      <text x="${x0}" y="160">live progress p(t) = ${(p * 100).toFixed(0)}%</text>
      <text x="${x0}" y="180" style="fill:#23675F">progress index ${progressIdx} (+ next ${H} actions)</text>
      <text x="${x0 + 330}" y="180" style="fill:#C08443">elapsed-step index ${elapsedIdx}</text>
    </svg>`;
  };
  slider.addEventListener("input", draw);
  draw();
}

function videoCard(run, methods, method, opts = {}) {
  const fig = el("figure");
  const head = el("div", { class: "video-label" }, el("b", {}, methods[method].label),
    el("span", { class: run.success ? "ok" : "bad" }, outcomeLabel(run)));
  const box = el("div", { class: "video-box" });
  if (run.video) {
    const v = el("video", { controls: "", muted: "", playsinline: "", preload: opts.eager ? "auto" : "none",
      src: run.video, "aria-label": `${methods[method].label} video` });
    v.muted = true;
    box.append(v);
  } else {
    box.append(el("p", { style: "color:#ddd;padding:1rem" }, "No video was archived for this run."));
  }
  fig.append(head, box);
  return fig;
}

function caseLine(demo) {
  const dir = demo.variant.split("/")[1] || "";
  return `Task ${demo.task}: “${demo.instruction}.” ${demo.family.replace(/_/g, "-")} shift ${dir}, initial state ${demo.init}.`;
}

function hero(demo, methods) {
  const pair = document.getElementById("hero-pair");
  const left = videoCard(demo.runs[demo.left], methods, demo.left, { eager: true });
  const right = videoCard(demo.runs[demo.right], methods, demo.right, { eager: true });
  pair.append(left, right);
  document.getElementById("hero-caption").innerHTML = `<b>${caseLine(demo)}</b> ${demo.caption}`;
  document.getElementById("hero-explore").href = `explorer/?case=${encodeURIComponent(demo.id)}&method=${demo.right}&compare=${demo.left}`;
  document.getElementById("hero-play").addEventListener("click", () => {
    for (const v of pair.querySelectorAll("video")) { v.currentTime = 0; v.play(); }
  });
}

function demoGrid(demos, methods) {
  const grid = document.getElementById("demo-grid");
  for (const demo of demos) {
    const fig = el("figure");
    const pair = el("div", { class: "pair" }, ...demo.methods.map((m) => videoCard(demo.runs[m], methods, m)));
    const sync = el("button", { class: "btn", type: "button" }, "Play both");
    sync.addEventListener("click", () => pair.querySelectorAll("video").forEach((v) => { v.currentTime = 0; v.play(); }));
    const link = el("a", { class: "btn", href: `explorer/?case=${encodeURIComponent(demo.id)}&method=${demo.methods[1]}&compare=${demo.methods[0]}` }, "Inspect");
    const cap = el("figcaption");
    cap.innerHTML = `<b>${demo.title}.</b> ${caseLine(demo)} ${demo.text}`;
    fig.append(el("h3", { style: "margin:0 0 .6rem;font-size:1.02rem" }, demo.title), pair,
      el("div", { style: "display:flex;gap:8px;margin-top:8px" }, sync, link), cap);
    grid.append(fig);
  }
}

function scoreTable(table, rows, methods, extra = []) {
  table.replaceChildren();
  const head = el("tr", {}, el("th", {}, "Method"), el("th", { class: "num" }, "Successes"),
    el("th", { class: "num" }, "Success rate"), ...extra.map(([label]) => el("th", { class: "num" }, label)));
  table.append(el("thead", {}, head));
  const body = el("tbody");
  for (const [method, score] of rows) {
    const name = el("td", {}, el("span", { class: "swatch", style: `background:${methods[method].color}` }), methods[method].label);
    body.append(el("tr", {}, name, el("td", { class: "num" }, `${score.successes}/${score.total}`),
      el("td", { class: "num" }, `${score.rate.toFixed(1)}%`),
      ...extra.map(([, f]) => el("td", { class: "num" }, f(score, method)))));
  }
  table.append(body);
}

function mainResults(results, methods) {
  const wall = ["Median wall (s)", (s) => fmt(s.median_wall_s, 1)];
  const cand = ["Median candidates", (s) => (s.median_candidates ? fmt(s.median_candidates, 0) : "–")];
  for (const [key, order] of [["small", ["replay", "fresh_oft", "original", "readiness", "gemini"]],
    ["large", ["fresh_oft", "original", "readiness", "gemini"]]]) {
    const rows = order.map((m) => [m, results[key][m]]);
    barChart(document.getElementById(`chart-${key}`), rows.map(([m, s]) => ({
      label: methods[m].label, value: s.rate, color: methods[m].color, text: `${s.successes}/${s.total} · ${s.rate.toFixed(1)}%`,
    })), { max: 100, unit: "%", title: `Success rate, ${key === "small" ? "5–10 cm (108 scenes)" : "15–20 cm (45 scenes)"}` });
    const table = document.getElementById(`table-${key}`);
    scoreTable(table, rows, methods, [wall, cand]);
    table.append(el("caption", {}, key === "small"
      ? "Wall times come from different machines (Colab GPU for fresh OpenVLA-OFT, local CPUs for the others) and are not a controlled efficiency comparison."
      : "Original and rule-based selective MPPI ran as matched pairs with identical resets; Gemini matched within the pose tolerance."));
  }
}

function breakdown(results, methods) {
  const benches = { small: ["replay", "fresh_oft", "original", "readiness", "gemini"], large: ["fresh_oft", "original", "readiness", "gemini"] };
  const keys = { task: "Task", family: "Variant family", magnitude: "Shift magnitude", axis: "Axis and direction" };
  let bench = "small", key = "task";
  const benchSeg = document.getElementById("bd-bench"), keySeg = document.getElementById("bd-key");
  const draw = () => {
    const table = document.getElementById("table-breakdown");
    const order = benches[bench];
    table.replaceChildren(el("thead", {}, el("tr", {}, el("th", {}, keys[key]),
      ...order.map((m) => el("th", { class: "num" }, methods[m].label)))));
    const body = el("tbody");
    for (const row of results.breakdowns[bench][key]) {
      body.append(el("tr", {}, el("td", {}, row.group.replace(/_/g, "-")), ...order.map((m) => {
        const c = row[m];
        return el("td", { class: "num" }, c ? `${c.successes}/${c.total}` : "–");
      })));
    }
    table.append(body);
    segState(benchSeg, bench); segState(keySeg, key);
  };
  segment(benchSeg, { small: "5–10 cm", large: "15–20 cm" }, (v) => { bench = v; draw(); });
  segment(keySeg, keys, (v) => { key = v; draw(); });
  draw();
}

function segment(host, options, onPick) {
  for (const [value, label] of Object.entries(options)) {
    const b = el("button", { type: "button", "data-v": value, "aria-pressed": "false" }, label);
    b.addEventListener("click", () => onPick(value));
    host.append(b);
  }
}
function segState(host, value) {
  host.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.v === value)));
}

const ABLATIONS = [
  { m: "historical_original", vs: null, title: "Historical phase-adaptive MPPI",
    changed: "The published 108-scene runs of these 45 scenes, with mixed K=48/H=8 and K=32/H=5 budgets.",
    note: "Reference point only: mixed budgets and an earlier code state." },
  { m: "full_space", vs: "historical_full_space", title: "Full-space MPPI (initial comparison)",
    changed: "Samples all six arm coordinates in every planning phase instead of the phase mask. Live FSM, VLA prior, height map, guards and costs are unchanged.",
    question: "Does restricting the sampled coordinates by phase matter?" },
  { m: "warm", vs: "full_space_warm", title: "Phase-adaptive MPPI, warm start (baseline rerun)",
    changed: "The original controller rerun at K=32, H=5 with eight workers. Baseline for the ablations below.",
    question: "Same-budget reference for the full-space comparison." },
  { m: "cold", vs: "warm_cold", title: "Cold start",
    changed: "Clears the previous optimized correction before every planning call. The aligned VLA prior remains a candidate.",
    question: "Does reusing the previous correction help?",
    note: "The final local run solved 37/45. The public archive holds cases 1–40 (shown here); cases 41–45 are kept locally." },
  { m: "reference_free", vs: "warm_reference_free", title: "Reference-free MPPI",
    changed: "Replaces the recorded VLA actions with a live geometric prior and guarded gripper commands; no alignment and no reference-deviation cost. Live phases, warm start and other costs remain.",
    question: "Is the demonstrated trajectory needed?",
    note: "Failed every scene, mostly in RECOVER after losing or failing to confirm the grasp. The ablation changes the proposal, guards and cost together." },
  { m: "elapsed", vs: "physical_elapsed", title: "Elapsed-step alignment",
    changed: "Selects the recorded index by steps since phase entry instead of physical progress. Segments, holds and everything else unchanged.",
    question: "Does progress-based alignment matter?",
    note: "Compared with a same-machine rerun of progress alignment (40/45). The elapsed cursor ran into padding or hold on about 40% of steps; median episode length rose from 124 to 148 actions." },
  { m: "no_heightmap", vs: "warm_no_heightmap", title: "No height map or clearance cost",
    changed: "The height map is never built or refreshed; the clearance weight is zero and map-based candidate rejection is off.",
    question: "Does the height-map clearance improve success on these scenes?",
    note: "Ran with one rollout worker on a laptop against eight for the baseline: wall times are not comparable. Serial and parallel rollouts give identical candidates." },
  { m: "no_nominal", vs: "warm_no_nominal", title: "No reference-deviation cost",
    changed: "The reference-deviation (nominal) weight is zero. Sampling around the aligned VLA prior and the importance correction remain.",
    question: "Is the explicit deviation penalty needed?",
    note: "Same one-worker caveat as above." },
];

function ablations(results, methods) {
  const list = document.getElementById("ablation-list");
  for (const a of ABLATIONS) {
    const s = results.hard[a.m];
    const pair = a.vs ? results.pairs[a.vs] : null;
    const left = el("div", {}, el("h4", {}, a.title), el("div", { class: "score" }, `${s.successes}/${s.total}`));
    const right = el("div");
    right.append(el("p", {}, el("b", {}, "Changed. "), a.changed));
    if (a.question) right.append(el("p", {}, el("b", {}, "Question. "), a.question));
    if (pair) {
      right.append(el("p", {}, el("b", {}, "Paired. "),
        `${pair.both} both succeed, ${pair.left_only} only ${methods[pair.left].label.toLowerCase()}, ${pair.right_only} only ${methods[pair.right].label.toLowerCase()}, ${pair.neither} neither; exact McNemar p = ${pair.mcnemar_p}. ${pair.exact_reset}/${pair.cases} identical live resets.`));
    }
    if (a.note) right.append(el("p", { class: "muted" }, a.note));
    list.append(el("div", {}, left, right));
  }
  const table = document.getElementById("table-ablation");
  const head = ["Method", "Successes", "OFT failures (30)", "Long OFT successes (15)", "Median wall (s)", "Median planning (s)", "Median candidates", "Median steps"];
  table.append(el("thead", {}, el("tr", {}, ...head.map((h, i) => el("th", { class: i ? "num" : "" }, h)))));
  const body = el("tbody");
  for (const m of ["replay", "fresh_oft", "historical_original", "full_space", "warm", "cold", "reference_free", "physical", "elapsed", "no_heightmap", "no_nominal"]) {
    const s = results.hard[m], c = results.hard_cohorts[m];
    body.append(el("tr", {}, el("td", {}, methods[m].label), el("td", { class: "num" }, `${s.successes}/${s.total}`),
      el("td", { class: "num" }, `${c.oft_failures.successes}/${c.oft_failures.total}`),
      el("td", { class: "num" }, `${c.long_oft_successes.successes}/${c.long_oft_successes.total}`),
      el("td", { class: "num" }, fmt(s.median_wall_s, 1)), el("td", { class: "num" }, fmt(s.median_planning_s, 1)),
      el("td", { class: "num" }, s.median_candidates ? fmt(s.median_candidates, 0) : "–"), el("td", { class: "num" }, fmt(s.median_steps, 0))));
  }
  table.append(body, el("caption", {}, "Candidates and hypothetical steps can include isolation preflights and detector work. Wall times span different machines, sessions and worker counts; compare them only within a matched protocol (full-space vs warm, warm vs cold, progress vs elapsed)."));
}

function budget(results, methods) {
  const ks = [4, 8, 16, 32];
  const metrics = {
    success: ["Success (of 45)", (s) => s.successes, (v) => String(v)],
    wall: ["Median episode wall time (s)", (s) => s.median_wall_s, (v) => v.toFixed(1)],
    candidates: ["Median candidate rollouts per episode", (s) => s.median_candidates, (v) => v.toFixed(0)],
    total: ["Total candidate rollouts (45 scenes)", (s) => s.candidates_total, (v) => v.toLocaleString("en-US")],
  };
  const seg = document.getElementById("budget-metric");
  let metric = "success";
  const draw = () => {
    const [label, f, show] = metrics[metric];
    lineChart(document.getElementById("chart-budget"), {
      xs: ks, xLabel: "Sampling budget K (H = 5)", yLabel: label, yMin: metric === "success" ? 30 : 0,
      yMax: metric === "success" ? 45 : undefined, format: show,
      series: [["full", "full_space"], ["adaptive", "original"]].map(([kind, colorKey]) => ({
        label: kind === "full" ? "Full-space MPPI" : "Phase-adaptive MPPI", color: methods[colorKey].color,
        values: ks.map((k) => f(results.budget[`${kind}_k${k}`])),
      })),
    });
    segState(seg, metric);
  };
  segment(seg, Object.fromEntries(Object.entries(metrics).map(([k, v]) => [k, v[0].replace(/ \(.*\)/, "")])), (v) => { metric = v; draw(); });
  draw();
  const table = document.getElementById("table-budget");
  const head = ["K", "Full-space success", "Phase-adaptive success", "Full-space median wall (s)", "Phase-adaptive median wall (s)", "Median candidates (full / adaptive)", "Paired (both / full only / adaptive only / neither)", "McNemar p"];
  table.append(el("thead", {}, el("tr", {}, ...head.map((h, i) => el("th", { class: i ? "num" : "" }, h)))));
  const body = el("tbody");
  for (const k of ks) {
    const f = results.budget[`full_k${k}`], a = results.budget[`adaptive_k${k}`], p = results.pairs[`budget_k${k}`];
    body.append(el("tr", {}, el("td", {}, String(k)), el("td", { class: "num" }, `${f.successes}/45`), el("td", { class: "num" }, `${a.successes}/45`),
      el("td", { class: "num" }, fmt(f.median_wall_s, 2)), el("td", { class: "num" }, fmt(a.median_wall_s, 2)),
      el("td", { class: "num" }, `${fmt(f.median_candidates, 0)} / ${fmt(a.median_candidates, 0)}`),
      el("td", { class: "num" }, `${p.both} / ${p.left_only} / ${p.right_only} / ${p.neither}`), el("td", { class: "num" }, String(p.mcnemar_p))));
  }
  table.append(body, el("caption", {}, "Matched sampling-budget campaign only; the earlier separately run K=32 experiments are not mixed in. Each planning call reserves two candidates for the prior and the warm proposal."));
}

function selective(results, methods) {
  const table = document.getElementById("table-selective");
  const head = ["Method", "5–10 cm", "15–20 cm", "Combined (153)"];
  table.append(el("thead", {}, el("tr", {}, ...head.map((h, i) => el("th", { class: i ? "num" : "" }, h)))));
  const body = el("tbody");
  for (const m of ["original", "readiness", "gemini"]) {
    const c = results.selective_combined[m];
    body.append(el("tr", {}, el("td", {}, el("span", { class: "swatch", style: `background:${methods[m].color}` }), methods[m].label),
      el("td", { class: "num" }, `${results.small[m].successes}/${results.small[m].total}`),
      el("td", { class: "num" }, `${results.large[m].successes}/${results.large[m].total}`),
      el("td", { class: "num" }, `${c.successes}/${c.total}`)));
  }
  const p1 = results.pairs.small_readiness_gemini, p2 = results.pairs.large_readiness_gemini;
  table.append(body, el("caption", {}, `Rule-based vs Gemini, paired: 5–10 cm ${p1.both} both / ${p1.left_only} rules only / ${p1.right_only} Gemini only / ${p1.neither} neither; 15–20 cm ${p2.both} / ${p2.left_only} / ${p2.right_only} / ${p2.neither}.`));
}

function presentation(p) {
  const host = document.getElementById("presentation");
  if (!p || !p.src) {
    host.append(el("p", { class: "muted" }, "The final presentation video will appear here."));
    return;
  }
  const v = el("video", { controls: "", preload: "metadata", src: p.src, style: "width:100%;border-radius:6px;background:#111" });
  if (p.captions) v.append(el("track", { kind: "subtitles", srclang: "en", label: "English", src: p.captions, default: "" }));
  host.append(v, el("p", { class: "muted", style: "font-size:.88rem;margin-top:.6rem" },
    `${p.note || ""} `, el("a", { href: p.src }, "Open the video file")));
}

function resources(config) {
  const list = document.getElementById("resource-list");
  const items = [
    ["Project repository", config.links.code, "source code, configurations and evaluation archives"],
    ["Evaluation archives", config.links.data, "ledgers, traces, videos and comparison reports"],
    ["Experiment explorer", config.links.explorer, "every archived case, with synchronized playback"],
    ["Final report", config.links.paper, null],
  ];
  for (const [label, href, text] of items) {
    list.append(el("li", {}, href ? el("a", { href }, label) : el("span", {}, `${label}: not yet available`), text ? ` — ${text}` : ""));
  }
  list.append(el("li", {}, "Reproduction: ", el("code", {}, "docs/setup/benchmark_runs.md"), " in the repository; this site is rebuilt with ",
    el("code", {}, "python scripts/website/build_site.py"), "."));
  document.getElementById("bibtex").textContent = `@misc{cs449group1_2026_phase_adaptive_mppi,
  title  = {${config.title}},
  author = {${config.authors.join(" and ")}},
  note   = {CS449 course research project, Bilkent University},
  year   = {2026}
}`;
}

function renderMath() {
  const nodes = document.querySelectorAll("[data-tex]");
  const go = () => {
    for (const n of nodes) {
      if (window.katex) window.katex.render(n.dataset.tex, n, { displayMode: true, throwOnError: false });
      else n.innerHTML = `<span class="eq-fallback">${n.dataset.tex.replace(/</g, "&lt;")}</span>`;
    }
  };
  if (window.katex) go(); else window.addEventListener("load", go, { once: true });
}

function navHighlight() {
  const links = [...document.querySelectorAll('.nav a[href^="#"]')];
  const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting && map.has(e.target.id)) {
        links.forEach((a) => a.removeAttribute("aria-current"));
        map.get(e.target.id).setAttribute("aria-current", "true");
      }
    }
  }, { rootMargin: "-40% 0px -55% 0px" });
  map.forEach((_, id) => { const s = document.getElementById(id); if (s) io.observe(s); });
}

main().catch((err) => {
  console.error(err);
  const box = el("p", { class: "note-banner bad" }, `Some content could not be loaded (${err.message}). Build the site with scripts/website/build_site.py.`);
  document.querySelector(".title").append(box);
});

export { METHOD_ORDER };
