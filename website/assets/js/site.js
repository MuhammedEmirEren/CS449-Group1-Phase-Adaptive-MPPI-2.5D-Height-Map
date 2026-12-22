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
  const names = { paper: "Paper", code: "Code", video: "Video", explorer: "Experiment explorer", data: "Data" };
  const links = document.getElementById("resource-links");
  for (const [key, label] of Object.entries(names)) {
    const href = config.links[key];
    if (!href) continue; // unavailable resources are not shown at all
    const a = el("a", { class: "pill", href });
    a.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[key]}</svg>`;
    a.append(label);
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
  return `Task ${demo.task}, ${demo.family.replace(/_/g, "-")} ${dir}.`;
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
    cap.innerHTML = `${caseLine(demo)} ${demo.text}`;
    fig.append(el("h3", {}, demo.title), pair, el("div", { class: "demo-actions" }, sync, link), cap);
    grid.append(fig);
  }
}

function scoreTable(table, rows, methods, extra = []) {
  table.replaceChildren();
  const head = el("tr", {}, el("th", {}, "Method"), el("th", { class: "num" }, "Successes"),
    el("th", { class: "num" }, "Success rate"), ...extra.map(([label, , align = "num"]) => el("th", { class: align }, label)));
  table.append(el("thead", {}, head));
  const body = el("tbody");
  for (const [method, score] of rows) {
    const name = el("td", {}, el("span", { class: "swatch", style: `background:${methods[method].color}` }), methods[method].label);
    body.append(el("tr", {}, name, el("td", { class: "num" }, `${score.successes}/${score.total}`),
      el("td", { class: "num" }, `${score.rate.toFixed(1)}%`),
      ...extra.map(([, f, align = "num"]) => el("td", { class: align }, f(score, method)))));
  }
  table.append(body);
}

function successChart(host, rows, methods, title) {
  barChart(host, rows.map(([method, score]) => ({
    label: methods[method].label, color: methods[method].color, value: score.rate,
    text: `${score.successes}/${score.total} · ${score.rate.toFixed(1)}%`,
  })), { title });
}

function mainResults(results, methods) {
  const wall = ["Median wall (s)", (s) => fmt(s.median_wall_s, 1)];
  const cand = ["Median candidates", (s) => (s.median_candidates ? fmt(s.median_candidates, 0) : "–")];
  for (const [key, order] of [["small", ["replay", "fresh_oft", "original", "readiness", "gemini"]],
    ["large", ["replay", "fresh_oft", "original", "readiness", "gemini"]]]) {
    const rows = order.map((m) => [m, results[key][m]]);
    successChart(document.getElementById(`chart-${key}`), rows, methods,
      `Success rate, ${key === "small" ? "5–10 cm (108 scenes)" : "15–20 cm (45 scenes)"}`);
    const table = document.getElementById(`table-${key}`);
    scoreTable(table, rows, methods, [wall, cand]);
    const caption = key === "small"
      ? "Median wall is the typical real time one episode took, in seconds. Median candidates is the typical number of motions MPPI simulated in one episode; replay and OpenVLA-OFT do not simulate any. Wall times come from different machines, so compare them only roughly."
      : "Columns as above. All methods start from the same scene: replay, phase-adaptive MPPI and rule-based selective MPPI match exactly (same reset hash), and fresh OpenVLA-OFT and Gemini match within a small position tolerance.";
    table.append(el("caption", {}, caption));
  }
}

function breakdown(results, methods) {
  const benches = { small: ["replay", "fresh_oft", "original", "readiness", "gemini"], large: ["replay", "fresh_oft", "original", "readiness", "gemini"] };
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

const ABLATIONS = {
  warm: { label: "Phase-adaptive baseline", change: "Uses warm starts, phase masks, and progress alignment." },
  full_space: { label: "Full-space MPPI", change: "Samples all six arm coordinates in every motion phase." },
  cold: { label: "Cold start", change: "Starts each plan from the aligned reference." },
  reference_free: { label: "No VLA reference", change: "Uses a geometric prior in place of the recorded actions." },
  elapsed: { label: "Elapsed-step alignment", change: "Indexes the reference by elapsed control steps." },
  no_heightmap: { label: "No height map", change: "Disables the clearance cost and map-based rejection." },
  no_nominal: { label: "No reference cost", change: "Sets the reference-deviation weight to zero." },
};

function ablations(results, methods) {
  const rows = Object.keys(ABLATIONS).map((method) => [method, results.hard[method]]);
  const variants = Object.fromEntries(rows.map(([method]) => [method, {
    label: ABLATIONS[method].label, color: methods[method].color,
  }]));
  successChart(document.getElementById("chart-ablations"), rows, variants, "Success rate, 45 difficult 5–10 cm scenes");
  scoreTable(document.getElementById("table-ablation-summary"), rows, variants,
    [["What changed", (_, method) => ABLATIONS[method].change, ""]]);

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
  table.append(body, el("caption", {}, "OFT failures and long OFT successes are the two groups that make up the 45 scenes. Planning is the part of the wall time spent in MPPI, and steps are executed robot commands. The historical row reuses the main-benchmark runs, many with a larger budget (K=48, H=8), so it is not a like-for-like ablation. Progress alignment, paired rerun repeats the warm-start controller next to the elapsed-step runs. Wall times span different machines and worker counts; compare them only within matched pairs."));
}

function budget(results, methods) {
  const ks = [4, 8, 16, 32];
  const metrics = {
    success: ["Success (of 45)", (s) => s.successes, (v) => String(v)],
    wall: ["Median episode wall time (s)", (s) => s.median_wall_s, (v) => v.toFixed(1)],
    candidates: ["Median candidate rollouts per episode", (s) => s.median_candidates, (v) => v.toFixed(0)],
    total: ["Total candidate rollouts (45 scenes)", (s) => s.candidates_total, (v) => v.toLocaleString("en-US")],
  };
  const notes = {
    success: "Scenes solved out of 45; higher is better. The vertical axis starts at 30, so gaps look larger than they are. Neither line is consistently higher, and success does not grow steadily with K.",
    wall: "Typical real time for one episode; lower is better. Phase-adaptive MPPI is faster at every K.",
    candidates: "Typical number of motions simulated in one episode; lower means less computation. Phase-adaptive MPPI needs fewer at every K.",
    total: "All motions simulated over the 45 scenes; lower means less computation. Phase-adaptive MPPI needs fewer at every K.",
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
    document.getElementById("budget-note").replaceChildren(el("b", {}, "How to read it. "),
      `Each point is one setting of K. The dashed line is full-space MPPI and the solid line is phase-adaptive MPPI. ${notes[metric]}`);
    segState(seg, metric);
  };
  segment(seg, Object.fromEntries(Object.entries(metrics).map(([k, v]) => [k, v[0].replace(/ \(.*\)/, "")])), (v) => { metric = v; draw(); });
  draw();
  const table = document.getElementById("table-budget");
  const head = ["K", "Full-space success", "Phase-adaptive success", "Full-space median wall (s)", "Phase-adaptive median wall (s)", "Median candidates (full / adaptive)", "Paired (both / full only / adaptive only / neither)"];
  table.append(el("thead", {}, el("tr", {}, ...head.map((h, i) => el("th", { class: i ? "num" : "" }, h)))));
  const body = el("tbody");
  for (const k of ks) {
    const f = results.budget[`full_k${k}`], a = results.budget[`adaptive_k${k}`], p = results.pairs[`budget_k${k}`];
    body.append(el("tr", {}, el("td", {}, String(k)), el("td", { class: "num" }, `${f.successes}/45`), el("td", { class: "num" }, `${a.successes}/45`),
      el("td", { class: "num" }, fmt(f.median_wall_s, 2)), el("td", { class: "num" }, fmt(a.median_wall_s, 2)),
      el("td", { class: "num" }, `${fmt(f.median_candidates, 0)} / ${fmt(a.median_candidates, 0)}`),
      el("td", { class: "num" }, `${p.both} / ${p.left_only} / ${p.right_only} / ${p.neither}`)));
  }
  table.append(body, el("caption", {}, "The paired column counts scenes solved by both methods, only by full-space, only by phase-adaptive, and by neither. These are separate runs from the ablation chart above, so full-space MPPI at K=32 can differ by a few scenes with the same settings."));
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
  table.append(body, el("caption", {}, "Scenes solved out of scenes tried on each benchmark and on both together. Phase-adaptive MPPI, which plans in every motion phase, is the baseline."));
}

function presentation(p) {
  const host = document.getElementById("presentation");
  if (!p || !p.src) return; // section stays hidden until site.config.json names a video
  document.getElementById("video").hidden = false;
  const v = el("video", { controls: "", preload: "metadata", src: p.src, style: "width:100%;border-radius:6px;background:#111" });
  if (p.captions) v.append(el("track", { kind: "subtitles", srclang: "en", label: "English", src: p.captions, default: "" }));
  host.append(v);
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
    if (href) list.append(el("li", {}, el("a", { href }, label), text ? ` — ${text}` : ""));
  }
  list.append(el("li", {}, "Reproduction: ", el("code", {}, "docs/setup/benchmark_runs.md"), " in the repository; this site is rebuilt with ",
    el("code", {}, "python scripts/website/build_site.py"), "."));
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
  const box = el("p", { class: "note-banner bad", role: "alert" }, "Some project content could not load. Reload the page to try again.");
  document.querySelector(".title").append(box);
});

export { METHOD_ORDER };
