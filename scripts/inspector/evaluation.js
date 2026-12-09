const evaluationView = $("evaluation-workspace");
let evaluationWorkspace;
let evaluationTimer;
let evaluationAction = false;
let evaluationGroupsKey;
let evaluationSelection;
let evaluationDetailsKey;
let evaluationActive = false;
let evaluationClip;
const task7RerunGroup = "task7-rerun-k32-h5";
const fullSpaceGroup = "full-space";
const geminiQueues = {selective: "gemini-small", "large-shifts": "gemini-large"};
const queueChoice = {};
const isGemini = group => Object.values(geminiQueues).includes(group);
const ablationGroups = {
  "no-heightmap": {
    method: "phase_adaptive_no_heightmap", label: "No height map MPPI", short: "No map",
    title: "Ablation · No height map",
    subtitle: "Phase-adaptive MPPI without the 2.5D height map or clearance cost on the 45 hard cases",
  },
  "no-nominal-cost": {
    method: "phase_adaptive_no_nominal_cost", label: "No nominal-cost MPPI", short: "No nominal",
    title: "Ablation · No nominal-deviation cost",
    subtitle: "Phase-adaptive MPPI without the nominal-deviation cost on the 45 hard cases",
  },
};
const evaluationWorkspaces = ["evaluation", "large-shifts", "selective", fullSpaceGroup, ...Object.keys(ablationGroups)];
const adaptiveRerunMethod = "phase_adaptive_rerun";
const coldStartMethod = "phase_adaptive_cold_start";
const referenceFreeMethod = "phase_adaptive_reference_free";
const fullSpaceRerunPanels = {
  [adaptiveRerunMethod]: {
    title: "Phase-adaptive timing rerun", methodLabel: "phase-adaptive", referenceLabel: "full-space",
    path: "rerun",
  },
  [coldStartMethod]: {
    title: "Phase-adaptive without warm starts", methodLabel: "cold start", referenceLabel: "original phase-adaptive",
    path: "cold-start", queuedNote: "Starts after the warm-start rerun finishes.",
  },
  [referenceFreeMethod]: {
    title: "Phase-adaptive MPPI without a VLA reference", methodLabel: "reference-free",
    referenceLabel: "original phase-adaptive", path: "reference-free",
    queuedNote: "Starts after the cold-start run finishes.",
    description: "Live phase targets and geometry drive motion and gripper commands.",
  },
};
const evaluationStateLabels = {
  ready: "Ready", queued: "Queued", running: "Running", pausing: "Finishing current case",
  paused: "Paused", interrupted: "Interrupted", error: "Needs attention", complete: "Complete", saved: "Saved results",
};
const expandedEvaluationTasks = new Set([
  "task5/5", "init0/9", `${task7RerunGroup}/7`, "selective/0", `${fullSpaceGroup}/1`,
  ...Object.keys(ablationGroups).map(group => `${group}/1`),
]);
const evaluationMethods = [
  ["fresh_vla", "Fresh OpenVLA-OFT"],
  ["nominal_replay", "Nominal replay"],
  ["phase_adaptive_mppi", "Phase-adaptive MPPI"],
];
const selectiveEvaluationMethods = [
  ["selective_phase_adaptive_mppi", "Selective phase-adaptive MPPI"],
  ...evaluationMethods,
];
const largeShiftEvaluationMethods = [
  ["nominal_replay", "Nominal VLA replay"],
  ...evaluationMethods.filter(([method]) => method !== "nominal_replay"),
  ["selective_phase_adaptive_mppi", "Rule-based selective MPPI"],
  ["gemini_decision_1", "Gemini Decision 1"],
];
const fullSpaceEvaluationMethods = [
  ["full_space_mppi", "Full-space MPPI"],
  [adaptiveRerunMethod, "Phase-adaptive MPPI (warm start)"],
  [coldStartMethod, "Phase-adaptive MPPI (cold start)"],
  [referenceFreeMethod, "Phase-adaptive MPPI (no VLA reference)"],
  ["phase_adaptive_mppi", "Phase-adaptive MPPI (archived)"],
  ...evaluationMethods.filter(([method]) => method !== "phase_adaptive_mppi"),
];

function methodsFor(group) {
  if (isGemini(group)) return [["gemini_decision_1", "Gemini Decision 1"], ["selective_phase_adaptive_mppi", "Rule-based selective MPPI"]];
  if (group === "selective") return selectiveEvaluationMethods;
  if (group === "large-shifts") return largeShiftEvaluationMethods;
  if (group === fullSpaceGroup) return fullSpaceEvaluationMethods;
  const ablation = ablationGroups[group];
  if (ablation) {
    return [[ablation.method, ablation.label], ["phase_adaptive_mppi", "Phase-adaptive MPPI · warm start"],
            ...evaluationMethods.filter(([method]) => method !== "phase_adaptive_mppi")];
  }
  return evaluationMethods;
}

function ablationSummary(group) {
  const ablation = ablationGroups[group.id];
  const parts = [];
  if (group.ablation?.description) parts.push(node("p", group.ablation.description, "evaluation-subtitle"));
  parts.push(node("p", "All 30 fresh OFT failures and the 15 successful fresh OFT runs with the most control steps. " +
    "Both MPPI runs use K=32, H=5. The warm-start rerun used eight rollout workers; each ablation case lists its own " +
    "count. Serial and parallel rollouts return the same candidates, so the count changes wall time only. " +
    "The baseline is the archived warm-start rerun; " +
    "fresh OFT and nominal replay come from the published benchmark.", "evaluation-subtitle"));
  const report = group.comparison;
  const pairedResult = report?.paired_with_warm_start ?? group.paired_with_warm_start;
  if (pairedResult?.paired_cases) {
    const outcomes = pairedResult.outcomes;
    const results = node("div", undefined, "evaluation-results");
    for (const [label, value] of [
      ["Both succeed", outcomes.both],
      [`Only ${ablation.short}`, outcomes[`only_${ablation.method}`]],
      ["Only warm start", outcomes.only_phase_adaptive_mppi],
      ["Both fail", outcomes.neither],
    ]) {
      const item = node("div");
      item.append(node("strong", value ?? 0), node("span", label));
      results.append(item);
    }
    parts.push(node("p", `Paired with the warm-start rerun on ${pairedResult.paired_cases} completed cases`), results);
  }
  if (report?.timing || report?.motion) {
    const table = node("table", undefined, "evaluation-cohorts");
    const header = table.createTHead().insertRow();
    for (const label of ["Median on matched cases", "Warm start", ablation.short]) {
      const cell = node("th", label);
      cell.scope = "col";
      header.append(cell);
    }
    const body = table.createTBody();
    const rowsFor = [
      ["timing", "median_total_s", "Wall time (s)"],
      ["timing", "median_planning_s", "Planning (s)"],
      ["timing", "median_map_s", "Height-map refresh (s)"],
      ["timing", "median_steps", "Control steps"],
      ["timing", "median_candidates", "Candidate rollouts"],
      ["motion", "median_ee_path_m", "EE path length (m)"],
      ["motion", "median_action_change_mean", "Mean squared action change"],
      ["motion", "median_min_ee_z_m", "Lowest EE height (m)"],
      ["motion", "median_plate_max_shift_mm", "Largest plate shift (mm)"],
      ["motion", "median_bowl_shift_before_grasp_mm", "Bowl shift before grasp (mm)"],
    ];
    for (const [section, key, label] of rowsFor) {
      const values = [report[section]?.phase_adaptive_mppi?.[key], report[section]?.[ablation.method]?.[key]];
      if (values.every(value => value == null)) continue;
      const row = body.insertRow();
      const name = node("th", label);
      name.scope = "row";
      row.append(name, ...values.map(value => node("td", value == null ? "–" : String(value))));
    }
    const container = node("div", undefined, "evaluation-table-scroll");
    container.append(table);
    parts.push(container, node("p", "Wall times can come from different computers. Steps, candidates and trace measures are comparable.",
                               "evaluation-subtitle"));
    if (report.different_resets?.length) {
      parts.push(node("p", `${report.different_resets.length} cases have different live resets and are excluded from pairing.`, "error"));
    }
  }
  return parts;
}

function evaluationUrl(workspace) {
  return workspace === "evaluation" ? "/api/evaluation" : `/api/evaluation/${workspace}`;
}

function caseUrl(group, id) {
  return `/api/evaluation/case/${group}/${encodeURIComponent(id)}`;
}

function selectEvaluationCase(group, entry) {
  evaluationSelection = {group, id: entry.id};
  evaluationDetailsKey = undefined;
  updateEvaluationSelection();
  refreshCaseDetails();
}

function updateEvaluationSelection() {
  const selectedUrl = evaluationSelection && caseUrl(evaluationSelection.group, evaluationSelection.id);
  for (const button of document.querySelectorAll("button[data-evaluation-case]")) {
    button.setAttribute("aria-pressed", String(button.dataset.evaluationCase === selectedUrl));
  }
}

function showWorkspace() {
  const hash = location.hash.slice(1);
  const selected = evaluationWorkspaces.includes(hash) ? hash : "trajectory";
  const queue = queueChoice[selected] === "gemini" ? geminiQueues[selected] : selected;
  $("selector-label").hidden = !geminiQueues[selected];
  $("selector-method").value = queueChoice[selected] ?? "original";
  $("trajectory-workspace").hidden = selected !== "trajectory";
  evaluationView.hidden = selected === "trajectory";
  for (const name of ["trajectory", ...evaluationWorkspaces]) {
    const tab = $(`${name}-tab`);
    if (name === selected) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  clearTimeout(evaluationTimer);
  if (queue !== evaluationWorkspace) {
    evaluationWorkspace = queue;
    evaluationSelection = evaluationGroupsKey = evaluationDetailsKey = undefined;
    $("evaluation-title").textContent = ({
      "large-shifts": "15–20 cm evaluation", selective: "5–10 cm · Selective MPPI",
      [fullSpaceGroup]: "Full-space MPPI",
    })[selected] ?? ablationGroups[selected]?.title ?? "Evaluation";
    $("evaluation-subtitle").textContent = ({
      "large-shifts": "Frozen 45-case benchmark with nominal replay, fresh OFT, and MPPI comparisons",
      selective: "The original 108 shifted cases with the selective controller, compared with saved baseline results.",
      [fullSpaceGroup]: "Six-axis MPPI on 45 challenging cases from the 108-case benchmark",
    })[selected] ?? ablationGroups[selected]?.subtitle ?? "Fresh OpenVLA-OFT, nominal replay, and phase-adaptive MPPI";
    $("evaluation-groups").replaceChildren();
    $("evaluation-detail").replaceChildren(node("h2", "Case details"),
      node("p", "Select a variant to inspect its matched results and traces."));
    $("evaluation-state").textContent = "Loading";
    $("evaluation-current").textContent = "";
    $("evaluation-error").textContent = "";
    $("evaluation-run-note").hidden = true;
    $("evaluation-progress").value = 0;
    $("evaluation-start").disabled = true;
    $("evaluation-pause").hidden = $("evaluation-log").hidden = true;
    if (isGemini(queue)) $("evaluation-subtitle").textContent = "Gemini and the rule-based selector on matched scenes and optimizer settings.";
    if (selected !== "trajectory") $("evaluation-log").href = `${evaluationUrl(queue)}/log`;
  }
  if (!evaluationView.hidden) refreshEvaluation();
}

function withDeferredCases(group, deferred) {
  if (!deferred?.length || !group.tasks) return group;
  const ids = new Set(deferred);
  const tasks = group.tasks.map(task => {
    const cases = task.cases.map(entry => ({...entry, deferred: !entry.saved && ids.has(entry.id)}));
    return {...task, cases, total: cases.filter(entry => !entry.deferred).length};
  });
  const total = tasks.reduce((sum, task) => sum + task.total, 0);
  return {...group, tasks, total, planned: group.total};
}

function fullSpaceScores(group, scores) {
  const table = node("table", undefined, "evaluation-cohorts");
  const header = table.createTHead().insertRow();
  for (const label of ["Method", "All 45", "OFT failures (30)", "Long OFT successes (15)"]) {
    const cell = node("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const [method, label] of methodsFor(group.id)) {
    const row = body.insertRow();
    const name = node("th", label);
    name.scope = "row";
    row.append(name);
    for (const methods of [scores, group.cohorts?.fresh_failures, group.cohorts?.fresh_successes]) {
      const pooled = methods?.[method]?.pooled;
      const text = pooled?.valid_completed
        ? `${pooled.successes}/${pooled.valid_completed} · ${Math.round(pooled.success_rate * 100)}%`
        : "Pending";
      row.append(node("td", text));
    }
  }
  const container = node("div", undefined, "evaluation-table-scroll");
  container.append(table);
  return container;
}

function timingRerunPanel(rerun, {title, methodLabel, referenceLabel, path, queuedNote, description}) {
  const url = `${evaluationUrl(fullSpaceGroup)}/${path}`;
  const panel = node("section", undefined, "evaluation-rerun");
  const heading = node("div", undefined, "panel-title");
  heading.append(node("h3", title),
                 node("span", evaluationStateLabels[rerun.state] ?? rerun.state, "chip"));
  const progress = node("progress");
  progress.max = rerun.total;
  progress.value = rerun.saved;
  progress.setAttribute("aria-label", `${title} cases saved`);
  panel.append(heading, node("p", `${rerun.saved}/${rerun.total} cases saved · K=32, H=5`), progress);
  if (description) panel.append(node("p", description));
  if (rerun.state === "queued" && queuedNote) panel.append(node("p", queuedNote));
  if (rerun.state === "running" && rerun.current) {
    const current = rerun.current.replace(
      /^task(\d+)_init\d+_seed\d+_(.+)_([xy][+-][\d.]+)$/,
      (_, task, family, shift) => `Task ${Number(task)} · ${family.replaceAll("_", " ")} / ${shift}`,
    );
    panel.append(node("p", `Case ${rerun.index}/${rerun.total} · ${current}`));
  }
  if (rerun.paired_timings) {
    const {adaptive, reference} = rerun.paired_timings;
    panel.append(node("p", `Median wall time across ${rerun.paired_cases} exact-reset pairs · ` +
      `${adaptive.total.toFixed(1)} s ${methodLabel} · ${reference.total.toFixed(1)} s ${referenceLabel}`));
    panel.append(node("p", `Median planning time · ${adaptive.planning.toFixed(1)} s ${methodLabel} · ` +
      `${reference.planning.toFixed(1)} s ${referenceLabel}`));
    panel.append(node("p", "The methods were measured in separate sessions."));
  }
  if (rerun.error) panel.append(node("p", rerun.error, "error"));
  const links = node("div", undefined, "links");
  const artifacts = [];
  if (rerun.has_log) artifacts.push(["log", "Rerun log"]);
  if (rerun.has_report) artifacts.push(["comparison.json", "Timing report"], ["ledger.csv", "Timing ledger"]);
  for (const [name, label] of artifacts) {
    const link = node("a", label);
    link.href = `${url}/${name}`;
    link.target = "_blank";
    link.rel = "noopener";
    links.append(link);
  }
  if (links.childElementCount) panel.append(links);
  return panel;
}

function evaluationGroup(group) {
  const section = node("section", undefined, "panel evaluation-group");
  if (group.published) section.classList.add("evaluation-three-methods");
  const heading = node("div", undefined, "panel-title");
  const counted = group.published || group.archive_only || group.id === "selective" ? "scored" : "local cases";
  heading.append(node("h2", group.label), node("span", `${group.local}/${group.total} ${counted}`, "chip"));
  section.append(heading);
  if (isGemini(group.id) && group.comparison) {
    const report = group.comparison;
    const rule = report.matched.selective_phase_adaptive_mppi;
    const model = report.matched.gemini_decision_1;
    section.append(node("p", `${report.matched_cases} matching resets · ${report.saved_videos}/${group.total} verified videos. ` +
      "Times are historical measurements, not a controlled speedup."));
    const tolerant = report.tolerance_matched_cases || 0;
    const unmatched = report.reset_hash_mismatches.length - tolerant;
    if (tolerant) section.append(node("p",
      `${tolerant} matched within the 1e-7 pose tolerance (reset hash differs only by floating-point rounding).`));
    if (unmatched) section.append(node("p",
      `${unmatched} reset mismatches; see comparison report for case IDs.`, "error"));
    const table = node("table", undefined, "evaluation-cohorts");
    const head = table.createTHead().insertRow();
    for (const title of ["Matched cases", "Rule-based", "Gemini Decision 1"]) head.append(node("th", title));
    const body = table.createTBody();
    for (const [key, label] of [["successes", "Native successes"], ["total_wall_s", "Wall time (s)"],
        ["mppi_planning_s", "MPPI planning (s)"], ["candidate_sequences", "Candidate sequences"],
        ["hypothetical_steps", "Hypothetical steps"], ["activated_phase_percent", "Eligible phases activated (%)"],
        ["api_latency_s", "API time (s)"], ["api_queries", "API queries"], ["api_fallbacks", "API fallbacks"],
        ["rule_fallback_steps", "Rule-decided fallback steps"]]) {
      body.insertRow().append(node("th", label), ...[rule, model].map(m => node("td",
        m[key] == null ? "–" : m[key].toLocaleString(undefined, {maximumFractionDigits: 2}))));
    }
    section.append(table);
  }
  if (group.archive_only) {
    if (group.fresh_available && group.selective_available) section.classList.add("evaluation-three-methods");
    if (group.fresh_input_error) {
      section.append(node("p", group.fresh_input_error, "error"));
    } else if (group.fresh_available) {
      const fresh = group.scores?.fresh_vla?.pooled;
      section.append(node("p", `Fresh OpenVLA-OFT · ${fresh?.successes ?? 0}/${group.fresh_local} succeeded · ` +
        `${group.fresh_videos}/${group.fresh_local - (fresh?.successes ?? 0)} failure clips saved.`));
    }
    const result = group.scores?.phase_adaptive_mppi?.pooled;
    section.append(node("p", `Original MPPI: ${result?.successes ?? 0}/${result?.valid_completed ?? 0} completed cases succeeded · ${group.videos}/${group.total} videos saved.`));
    if (group.selective_available) {
      const selective = group.scores?.selective_phase_adaptive_mppi?.pooled;
      section.append(node("p", `Selective MPPI: ${group.selective_local}/${group.total} scored · ` +
        `${selective?.successes ?? 0}/${selective?.valid_completed ?? 0} completed cases succeeded · ${group.selective_videos}/${group.total} videos saved.`));
    }
  }
  if (group.id === "selective") {
    section.append(node("p", "Run or resume the selective controller on the same scenes, starting states, and per-case MPPI settings. Saved results and traces can be opened without running the simulator."));
    if (group.videos != null) {
      section.append(node("p", `${group.videos}/${group.total} verified videos saved. Video replay is excluded from benchmark runtime.`));
    }
    const matched = group.comparison?.selective_comparison?.paired_completed;
    if (matched?.pairs) {
      const results = node("div", undefined, "evaluation-results");
      for (const [label, method] of [["Selective MPPI", matched.selective], ["Historical MPPI", matched.baseline]]) {
        const item = node("div");
        item.append(node("strong", `${method.successes}/${matched.pairs} succeeded`),
                    node("span", `${label} · Median ${method.runtime_s.median.toFixed(1)} s`));
        results.append(item);
      }
      section.append(node("p", "Matched cases. Historical timings came from a different computer."), results);
    }
  }
  if (group.input_error) {
    section.append(node("p", group.input_error, "error"));
    if (!group.tasks) return section;
  }
  const ablation = ablationGroups[group.id];
  const fullSpace = group.id === fullSpaceGroup || Boolean(ablation);
  if (ablation) {
    section.classList.add("evaluation-full-space");
    section.append(...ablationSummary(group));
    if (group.scores) section.append(fullSpaceScores(group, group.comparison?.methods ?? group.scores));
  } else if (fullSpace) {
    section.classList.add("evaluation-full-space");
    section.append(node("p", "All 30 fresh OFT failures and the 15 successful fresh OFT runs with the most control steps. " +
      "Local six-axis MPPI uses K=32, H=5. Saved baselines use their original settings and runtimes.", "evaluation-subtitle"));
    for (const [method, panel] of Object.entries(fullSpaceRerunPanels)) {
      if (group.reruns?.[method]) section.append(timingRerunPanel(group.reruns[method], panel));
    }
    if (group.scores) section.append(fullSpaceScores(group, group.scores));
  } else if (group.fresh_success != null) {
    const results = node("div", undefined, "evaluation-results");
    const values = [
      ["Fresh OFT successes", group.fresh_success],
      ["Fresh OFT failures", group.fresh_failure],
    ];
    if (group.fresh_videos != null) values.push(["Failure clips saved", `${group.fresh_videos}/${group.fresh_failure}`]);
    for (const [label, value] of values) {
      const item = node("div");
      item.append(node("strong", value), node("span", label));
      results.append(item);
    }
    section.append(results);
  }
  if (group.planned > group.total) {
    section.append(node("p", `${group.planned - group.total} cases deferred from local runs. ` +
      `Fresh OFT counts cover all ${group.planned} original cases.`));
  }
  for (const task of group.tasks) {
    const key = `${group.id}/${task.id}`;
    const details = node("details", undefined, "evaluation-task");
    details.open = expandedEvaluationTasks.has(key);
    details.addEventListener("toggle", () => {
      if (details.open) expandedEvaluationTasks.add(key);
      else expandedEvaluationTasks.delete(key);
    });
    const summary = node("summary");
    const original = group.includes_task7_rerun && task.id === 7 ? " (original)" : "";
    summary.append(node("strong", `Task ${task.id}${original}`),
                   node("span", `${task.local}/${task.total} saved`));
    const cases = node("div", undefined, "evaluation-cases");
    const multipleInits = new Set(task.cases.map(entry => entry.init)).size > 1;
    for (const entry of task.cases) {
      const button = node("button", undefined, "evaluation-case");
      button.type = "button";
      button.dataset.evaluationCase = caseUrl(group.id, entry.id);
      const variant = entry.provisional ? `${entry.variant} · provisional Init ${entry.init}`
        : multipleInits ? `${entry.variant} · Init ${entry.init}` : entry.variant;
      button.append(node("span", variant));
      if (isGemini(group.id)) {
        button.append(node("span", `Rule-based ${entry.selective}`, `evaluation-outcome ${entry.selective}`),
                      node("span", `Gemini ${entry.gemini}`, `evaluation-outcome ${entry.gemini}`));
      } else if (group.id === "selective") {
        const outcome = entry.selective ?? "pending";
        button.append(node("span", `Baseline ${entry.mppi ?? "pending"}`, `evaluation-outcome ${entry.mppi ?? "pending"}`),
                      node("span", `Selective ${outcome}`, `evaluation-outcome ${outcome}`));
      } else if (group.archive_only) {
        if (group.fresh_available) {
          button.append(node("span", `OFT ${entry.fresh}`, `evaluation-outcome ${entry.fresh}`));
        }
        button.append(node("span", `Original ${entry.mppi}`, `evaluation-outcome ${entry.mppi}`));
        if (group.selective_available) {
          button.append(node("span", `Selective ${entry.selective}`, `evaluation-outcome ${entry.selective}`));
        } else if (!group.fresh_available) {
          button.append(node("span", "Saved benchmark"));
        }
      } else {
        button.append(node("span", `OFT ${entry.fresh}`, `evaluation-outcome ${entry.fresh}`));
        if (entry.replay) button.append(node("span", `Replay ${entry.replay}`, `evaluation-outcome ${entry.replay}`));
        if (fullSpace) {
          button.append(node("span", `${ablation ? "Warm" : "Adaptive"} ${entry.adaptive}`, `evaluation-outcome ${entry.adaptive}`));
        }
        const label = ablation ? ablation.short : fullSpace ? "Full" : "MPPI";
        button.append(entry.mppi
          ? node("span", `${label} ${entry.mppi}`, `evaluation-outcome ${entry.mppi}`)
          : node("span", entry.saved ? "Local saved" : entry.deferred ? "Local deferred" : "Local pending"));
      }
      button.addEventListener("click", () => selectEvaluationCase(group.id, entry));
      cases.append(button);
    }
    details.append(summary, cases);
    section.append(details);
  }
  if (group.comparison && !fullSpace) {
    if (group.includes_task7_rerun) {
      section.append(node("p", "Final matched comparison includes the Task 7 rerun at K=32, H=5."));
    }
    const scores = node("ul", undefined, "evaluation-tasks");
    for (const [method, label] of methodsFor(group.id)) {
      if (group.id === "selective" && method === "selective_phase_adaptive_mppi") continue;
      const pooled = group.comparison.methods[method]?.pooled;
      if (!pooled) continue;
      const item = node("li");
      item.append(node("span", label), node("strong", `${pooled.successes}/${pooled.valid_completed}`));
      scores.append(item);
    }
    if (group.id === "selective") section.append(node("p", "Historical results across all 108 cases"));
    section.append(scores);
  }
  if (group.comparison) {
    const links = node("div", undefined, "links");
    const reportPath = `/api/evaluation/${group.id}${group.includes_task7_rerun ? "/final" : ""}`;
    const reports = group.id === "selective" || isGemini(group.id) || group.published
      ? [["comparison.json", "Comparison report"], ["ledger.csv", "Combined ledger"]]
      : [["comparison.json", "Comparison report"], ["ledger.csv", "Combined ledger"], ["examples.json", "Matched examples"]];
    for (const [name, label] of reports) {
      const link = node("a", label);
      link.href = `${reportPath}/${name}`;
      link.target = "_blank";
      link.rel = "noopener";
      links.append(link);
    }
    if (group.includes_task7_rerun) {
      const link = node("a", "Original comparison");
      link.href = `/api/evaluation/${group.id}/comparison.json`;
      link.target = "_blank";
      link.rel = "noopener";
      links.append(link);
    }
    section.append(links);
  }
  return section;
}

function traceChart(points) {
  const figure = node("figure", undefined, "evaluation-chart");
  const canvas = node("canvas");
  const width = 480, height = 130, left = 40, bottom = 106;
  canvas.width = width * 2;
  canvas.height = height * 2;
  const last = points.at(-1)[0];
  const initial = points[0][1];
  const final = points.at(-1)[1];
  const best = Math.min(...points.map(point => point[1]));
  const ceiling = Math.max(10, Math.ceil(Math.max(...points.map(point => point[1])) / 10) * 10);
  const ctx = canvas.getContext("2d");
  ctx.scale(2, 2);
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = "#506760";
  ctx.strokeStyle = "#d5ded5";
  for (const fraction of [0, 0.5, 1]) {
    const y = bottom - fraction * 90;
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(width - 14, y);
    ctx.stroke();
    ctx.fillText(`${ceiling * fraction}`, 4, y + 4);
  }
  ctx.fillText("0", left, bottom + 17);
  ctx.textAlign = "right";
  ctx.fillText(`Step ${last}`, width - 14, bottom + 17);
  ctx.strokeStyle = "#144f43";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [index, [step, distance]] of points.entries()) {
    const x = left + step / Math.max(last, 1) * (width - left - 14);
    const y = bottom - distance / ceiling * 90;
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  canvas.setAttribute("aria-hidden", "true");
  figure.append(node("figcaption", "Bowl to plate distance (XY, mm)"), canvas,
                node("p", `Start ${initial} mm · Closest ${best} mm · End ${final} mm`));
  return figure;
}

function caseMethod(label, row, url, clip, canRender = true) {
  const card = node("article", undefined, "evaluation-method");
  const title = node("div", undefined, "evaluation-method-title");
  title.append(node("h3", label));
  const result = row?.status ?? "pending";
  title.append(node("span", result.replaceAll("_", " "), `evaluation-outcome ${result}`));
  card.append(title);
  if (!row) return card;
  if (row.status === "unavailable") {
    if (row.reason) card.append(node("p", row.reason));
    return card;
  }

  if (row.provenance) card.append(node("p", row.provenance));
  const summary = [`${row.steps} steps`];
  if (row.method_case?.validation_status === "provisional") summary.push("provisional reference");
  if (row.planning?.samples && row.planning.horizon) {
    summary.push(`K=${row.planning.samples}, H=${row.planning.horizon}`);
  }
  if (row.planning?.rollout_workers) summary.push(`${row.planning.rollout_workers} rollout workers`);
  if (row.reason) summary.push(row.reason.replaceAll("_", " "));
  if (row.failure_phase) summary.push(row.failure_phase.replaceAll("_", " "));
  card.append(node("p", summary.join(" · ")));
  if (row.timings_s) {
    const timing = [];
    if (Number.isFinite(row.timings_s.total)) timing.push(`Wall time ${row.timings_s.total.toFixed(2)} s`);
    if (Number.isFinite(row.timings_s.planning)) timing.push(`Planning ${row.timings_s.planning.toFixed(2)} s`);
    if (row.provenance && row.counters?.candidates) {
      timing.push(`${row.counters.candidates.toLocaleString()} candidates`,
                  `${row.counters.simulated_steps.toLocaleString()} simulated steps`,
                  `${row.counters.fallbacks} fallbacks`);
    }
    if (timing.length) card.append(node("p", timing.join(" · ")));
  }
  if (row.same_reset != null) {
    const reset = `${row.same_reset ? "Same reset as" : "Different reset from"} ${row.reset_reference}`;
    card.append(node("p", reset));
  }
  if (row.swap_pages) {
    card.append(node("p", `WSL swap pages · ${row.swap_pages.pswpin} in · ${row.swap_pages.pswpout} out`));
  }
  if (row.error) card.append(node("p", row.error, "error"));
  if (row.selective) {
    const gate = row.selective;
    rows(card, [
      ["Phases using MPPI", `${gate.activated_phases} / ${gate.eligible_phases}`],
      ["Reference-only steps", gate.reference_steps],
      ["MPPI steps", gate.mppi_steps],
      ["Detector time (s)", gate.detection_s?.toFixed(3)],
    ]);
    if (gate.phases?.length) {
      const diagnostics = node("details");
      diagnostics.append(node("summary", "Phase activation details"));
      const list = node("ol", undefined, "evaluation-activation");
      for (const phase of gate.phases) {
        const activated = phase.activation_step != null;
        const label = phase.phase.replaceAll("_", " ");
        const state = activated ? `MPPI from step ${phase.activation_step + 1}`
          : phase.eligible ? "Reference only" : "No sampled planning";
        const item = node("li");
        item.append(node("strong", `${label} · ${state}`));
        for (const event of phase.gemini_queries ?? []) {
          const decision = event.fallback ? `Rule fallback: ${event.reason}` : `p(correction) ${event.adaptation_score.toFixed(2)} · ${event.reason_key ?? event.reason}` +
            (event.reason_probability == null ? "" : ` (${event.reason_probability.toFixed(2)})`);
          const tries = event.attempts > 1 ? `, ${event.attempts} attempts` : "";
          item.append(node("p", `Step ${event.step + 1} · ${event.trigger} · ${decision} (${event.latency_s.toFixed(2)} s${tries})`));
        }
        if (phase.gemini_fallback_steps) item.append(node("p", `${phase.gemini_fallback_steps} steps decided by the rule fallback`));
        if (phase.activation_reasons?.length) {
          item.append(node("p", phase.activation_reasons.map(reason => reason.replaceAll("_", " ")).join(" · ")));
        }
        list.append(item);
      }
      diagnostics.append(list);
      card.append(diagnostics);
    }
  }
  if (row.trace?.phases?.length) {
    const phases = node("ol", undefined, "evaluation-phases");
    for (const phase of row.trace.phases) {
      const item = node("li");
      item.append(node("span", phase.phase.replaceAll("_", " ")),
                  node("span", `${phase.first}–${phase.last}`));
      phases.append(item);
    }
    card.append(phases);
  }
  if (row.trace?.bowl_plate_xy_mm?.length) card.append(traceChart(row.trace.bowl_plate_xy_mm));
  if (row.trace_metrics) {
    const metrics = row.trace_metrics;
    card.append(node("p", [
      `EE path ${metrics.ee_path_m} m`, `Lowest EE ${metrics.min_ee_z_m} m`,
      `Plate shift ${metrics.plate_max_shift_mm} mm`, `Bowl shift before grasp ${metrics.bowl_shift_before_grasp_mm} mm`,
    ].join(" · ")));
  }
  if (row.has_video) {
    const video = node("video");
    video.controls = true;
    video.preload = "none";
    video.src = `${url}/video`;
    video.setAttribute("aria-label", `${label} video`);
    card.append(video);
  }
  if (row.has_trace) {
    const link = node("a", "Download trace");
    link.href = `${url}/trace`;
    link.download = `${row.method}.npz`;
    card.append(link);
    if (canRender && row.can_render_video !== false && !row.has_video && row.method !== "fresh_vla"
        && ["success", "failure"].includes(row.status)) {
      const rendering = clip?.state === "rendering";
      const blocked = evaluationActive || evaluationClip?.state === "rendering";
      const text = rendering ? "Rendering clip…" : evaluationActive ? "Pause evaluation to render" : "Render clip";
      const button = node("button", text, "save-tuning");
      button.type = "button";
      button.disabled = blocked;
      button.addEventListener("click", async () => {
        button.disabled = true;
        const {group, id} = evaluationSelection;
        try {
          await request("/api/evaluation/video", {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({group, case: id, method: row.method}),
          });
          await refreshEvaluation();
        } catch (error) {
          button.disabled = false;
          card.append(node("p", error.message, "error"));
        }
      });
      card.append(button);
      if (clip?.state === "error") card.append(node("p", clip.error, "error"));
    }
  }
  return card;
}

async function refreshCaseDetails() {
  if (!evaluationSelection) return;
  const selection = evaluationSelection;
  const url = caseUrl(selection.group, selection.id);
  const panel = $("evaluation-detail");
  try {
    const detail = await request(url);
    if (selection !== evaluationSelection) return;
    const clip = evaluationClip?.group === selection.group && evaluationClip.name === selection.id
      ? evaluationClip : undefined;
    const key = JSON.stringify([detail, evaluationActive, evaluationClip?.state, clip]);
    if (key === evaluationDetailsKey) return;
    evaluationDetailsKey = key;
    const {task_id, init_state_idx, seed, variant_id} = detail.case;
    const task = `Task ${task_id}${selection.group === task7RerunGroup ? " rerun" : ""}`;
    panel.replaceChildren(node("h2", variant_id),
                          node("p", `${task} · Init ${init_state_idx} · Seed ${seed}`));
    if (selection.group === "selective" || isGemini(selection.group)) {
      if (detail.settings) {
        const {samples, horizon, workers} = detail.settings;
        panel.append(node("p", `Shared MPPI settings · K=${samples} · H=${horizon} · ${workers} rollout workers`));
      }
      panel.append(node("p", "Historical timings came from a different computer."));
    }
    const methods = detail.archive_only
      ? [...(detail.fresh_available ? [["fresh_vla", "Fresh OpenVLA-OFT"]] : []),
         ["phase_adaptive_mppi", "Original phase-adaptive MPPI"],
         ...(detail.selective_available ? [["selective_phase_adaptive_mppi", "Selective phase-adaptive MPPI"]] : [])]
      : methodsFor(selection.group);
    panel.append(...methods.map(([method, label]) => caseMethod(
                            label, detail.methods[method], `${url}/${method}`,
                            clip?.method === method ? clip : undefined, selection.group !== "selective")));
  } catch (error) {
    if (selection === evaluationSelection) {
      evaluationDetailsKey = undefined;
      panel.replaceChildren(node("h2", "Case details"), node("p", error.message, "error"));
    }
  }
}

async function refreshEvaluation() {
  if (evaluationView.hidden) return;
  const workspace = evaluationWorkspace;
  clearTimeout(evaluationTimer);
  try {
    const state = await request(evaluationUrl(workspace));
    if (workspace !== evaluationWorkspace) return;
    const groups = state.groups.map(group => withDeferredCases(group, state.deferred_cases?.[group.id]));
    if (workspace === "large-shifts") {
      $("evaluation-subtitle").textContent = state.archive_only || groups.some(group => group.published)
        ? "Saved results on 45 frozen cases with 15–20 cm shifts"
        : "Fresh OpenVLA-OFT, nominal replay, and phase-adaptive MPPI";
    }
    const completed = groups.reduce((sum, group) => sum + group.local, 0);
    const total = groups.reduce((sum, group) => sum + group.total, 0);
    const active = ["running", "pausing"].includes(state.state);
    const reruns = workspace === fullSpaceGroup ? Object.values(groups[0]?.reruns ?? {}) : [];
    evaluationActive = active || state.other_active ||
      reruns.some(run => ["queued", "running", "pausing"].includes(run.state));
    evaluationClip = state.video_job;
    $("evaluation-state").textContent = evaluationStateLabels[state.state] ?? state.state;
    const group = groups.find(item => item.id === state.group);
    const groupLabel = group?.label ?? (state.group === task7RerunGroup ? "Task 7 rerun" : "");
    const budget = state.mppi_budget;
    const settings = budget && group?.id !== task7RerunGroup ? ` · K=${budget.samples}, H=${budget.horizon}` : "";
    const stage = state.stage === "rendering" ? " · Verifying saved video"
      : `${settings} · ${state.rollout_workers} rollout workers`;
    const videoCount = workspace === "selective" || isGemini(workspace)
      ? ` · ${groups.reduce((sum, item) => sum + (item.videos ?? 0), 0)}/${total} verified videos` : "";
    const selectiveCount = state.selective_available
      ? ` · ${groups.reduce((sum, item) => sum + item.selective_local, 0)}/${total} selective cases saved` : "";
    const freshCount = state.fresh_available
      ? ` · ${groups.reduce((sum, item) => sum + item.fresh_local, 0)}/${total} fresh OFT cases saved` : "";
    $("evaluation-current").textContent = active && state.current
      ? `${groupLabel} · Case ${state.index}/${state.total} · ${state.current}${stage}`
      : `${completed}/${total} ${state.archive_only ? "original" : "local"} cases saved${selectiveCount}${freshCount}${videoCount}${workspace !== "evaluation" ? settings : ""}${state.other_active ? " · Another evaluation is running" : ""}`;
    $("evaluation-progress").max = total || 1;
    $("evaluation-progress").value = completed;
    $("evaluation-start").textContent = state.archive_only ? "Saved benchmark"
      : state.state === "complete" ? "Evaluation complete"
      : !completed ? "Run evaluation" : "Continue evaluation";
    $("evaluation-start").disabled = evaluationAction || !state.can_run;
    $("evaluation-run-note").textContent = state.run_unavailable_reason ?? "";
    $("evaluation-run-note").hidden = !state.run_unavailable_reason;
    $("evaluation-pause").hidden = !active;
    $("evaluation-pause").disabled = evaluationAction || state.state === "pausing";
    $("evaluation-log").hidden = !state.has_log;
    if (!evaluationAction) $("evaluation-error").textContent = state.error ?? "";
    const key = JSON.stringify(groups);
    if (key !== evaluationGroupsKey) {
      evaluationGroupsKey = key;
      $("evaluation-groups").replaceChildren(...groups.map(evaluationGroup));
      updateEvaluationSelection();
    }
    if (!evaluationSelection && active && group && state.current) {
      selectEvaluationCase(state.group, {id: state.current});
    } else if (!evaluationSelection && (workspace === fullSpaceGroup || ablationGroups[workspace])
               && groups[0]?.tasks?.length) {
      selectEvaluationCase(workspace, groups[0].tasks[0].cases[0]);
    } else if (evaluationSelection) {
      await refreshCaseDetails();
    }
  } catch (error) {
    if (workspace === evaluationWorkspace) $("evaluation-error").textContent = error.message;
  } finally {
    if (workspace === evaluationWorkspace && !evaluationView.hidden) {
      clearTimeout(evaluationTimer);
      evaluationTimer = setTimeout(refreshEvaluation, 3000);
    }
  }
}

async function changeEvaluation(action) {
  const workspace = evaluationWorkspace;
  const campaign = workspace === "evaluation" ? "standard" : workspace;
  evaluationAction = true;
  $("evaluation-start").disabled = $("evaluation-pause").disabled = true;
  try {
    await request(`/api/evaluation/${action}`, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({campaign}),
    });
    evaluationAction = false;
    await refreshEvaluation();
  } catch (error) {
    evaluationAction = false;
    if (workspace === evaluationWorkspace) {
      $("evaluation-error").textContent = error.message;
      $("evaluation-start").disabled = false;
    }
  }
}

window.addEventListener("hashchange", showWorkspace);
$("selector-method").addEventListener("change", event => {
  queueChoice[location.hash.slice(1)] = event.target.value;
  showWorkspace();
});
$("evaluation-start").addEventListener("click", () => changeEvaluation("start"));
$("evaluation-pause").addEventListener("click", () => changeEvaluation("pause"));
showWorkspace();
