const evaluationPanels = {
  trajectory: $("trajectory-workspace"),
  evaluation: $("evaluation-workspace"),
};
let evaluationTimer;
let evaluationAction = false;
let evaluationGroupsKey;
let evaluationSelection;
let evaluationDetailsKey;
let evaluationActive = false;
let evaluationClip;
const expandedEvaluationTasks = new Set(["task5/5", "init0/9"]);
const evaluationMethods = [
  ["fresh_vla", "Fresh OpenVLA-OFT"],
  ["nominal_replay", "Nominal replay"],
  ["phase_adaptive_mppi", "Phase-adaptive MPPI"],
];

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
  const selected = location.hash === "#evaluation" ? "evaluation" : "trajectory";
  for (const [name, panel] of Object.entries(evaluationPanels)) {
    panel.hidden = name !== selected;
    const tab = $(`${name}-tab`);
    if (name === selected) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
  clearTimeout(evaluationTimer);
  if (selected === "evaluation") refreshEvaluation();
}

function evaluationGroup(group) {
  const section = node("section", undefined, "panel evaluation-group");
  const heading = node("div", undefined, "panel-title");
  heading.append(node("h2", group.label), node("span", `${group.local}/${group.total} local cases`, "chip"));
  section.append(heading);
  if (group.input_error) {
    section.append(node("p", group.input_error, "error"));
    return section;
  }
  const results = node("div", undefined, "evaluation-results");
  for (const [label, value] of [
    ["Fresh OFT successes", group.fresh_success],
    ["Fresh OFT failures", group.fresh_failure],
    ["Failure clips saved", `${group.fresh_videos}/${group.fresh_failure}`],
  ]) {
    const item = node("div");
    item.append(node("strong", value), node("span", label));
    results.append(item);
  }
  section.append(results);
  for (const task of group.tasks) {
    const key = `${group.id}/${task.id}`;
    const details = node("details", undefined, "evaluation-task");
    details.open = expandedEvaluationTasks.has(key);
    details.addEventListener("toggle", () => {
      if (details.open) expandedEvaluationTasks.add(key);
      else expandedEvaluationTasks.delete(key);
    });
    const summary = node("summary");
    summary.append(node("strong", `Task ${task.id}`),
                   node("span", `${task.local}/${task.total} saved`));
    const cases = node("div", undefined, "evaluation-cases");
    for (const entry of task.cases) {
      const button = node("button", undefined, "evaluation-case");
      button.type = "button";
      button.dataset.evaluationCase = caseUrl(group.id, entry.id);
      button.append(node("span", entry.variant),
                    node("span", `OFT ${entry.fresh}`, `evaluation-outcome ${entry.fresh}`),
                    node("span", entry.saved ? "Local saved" : "Local pending"));
      button.addEventListener("click", () => selectEvaluationCase(group.id, entry));
      cases.append(button);
    }
    details.append(summary, cases);
    section.append(details);
  }
  if (group.comparison) {
    const scores = node("ul", undefined, "evaluation-tasks");
    for (const [method, label] of evaluationMethods) {
      const pooled = group.comparison.methods[method]?.pooled;
      if (!pooled) continue;
      const item = node("li");
      item.append(node("span", label), node("strong", `${pooled.successes}/${pooled.valid_completed}`));
      scores.append(item);
    }
    section.append(scores);
    const links = node("div", undefined, "links");
    for (const [name, label] of [["comparison.json", "Comparison report"],
                                 ["ledger.csv", "Combined ledger"],
                                 ["examples.json", "Matched examples"]]) {
      const link = node("a", label);
      link.href = `/api/evaluation/${group.id}/${name}`;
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

function caseMethod(label, row, url, clip) {
  const card = node("article", undefined, "evaluation-method");
  const title = node("div", undefined, "evaluation-method-title");
  title.append(node("h3", label));
  const result = row?.status ?? "pending";
  title.append(node("span", result.replaceAll("_", " "), `evaluation-outcome ${result}`));
  card.append(title);
  if (!row) return card;

  const summary = [`${row.steps} steps`];
  if (row.planning?.rollout_workers) summary.push(`${row.planning.rollout_workers} rollout workers`);
  if (row.reason) summary.push(row.reason.replaceAll("_", " "));
  if (row.failure_phase) summary.push(row.failure_phase.replaceAll("_", " "));
  card.append(node("p", summary.join(" · ")));
  if (row.error) card.append(node("p", row.error, "error"));
  if (row.trace?.phases.length) {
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
    if (!row.has_video && row.method !== "fresh_vla" && ["success", "failure"].includes(row.status)) {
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
    panel.replaceChildren(node("h2", variant_id),
                          node("p", `Task ${task_id} · Init ${init_state_idx} · Seed ${seed}`),
                          ...evaluationMethods.map(([method, label]) => caseMethod(
                            label, detail.methods[method], `${url}/${method}`,
                            clip?.method === method ? clip : undefined)));
  } catch (error) {
    if (selection === evaluationSelection) {
      evaluationDetailsKey = undefined;
      panel.replaceChildren(node("h2", "Case details"), node("p", error.message, "error"));
    }
  }
}

async function refreshEvaluation() {
  clearTimeout(evaluationTimer);
  try {
    const state = await request("/api/evaluation");
    const groups = state.groups;
    const completed = groups.reduce((sum, group) => sum + group.local, 0);
    const total = groups.reduce((sum, group) => sum + group.total, 0);
    const active = ["running", "pausing"].includes(state.state);
    evaluationActive = active;
    evaluationClip = state.video_job;
    $("evaluation-state").textContent = ({
      ready: "Ready", running: "Running", pausing: "Finishing current case",
      paused: "Paused", interrupted: "Interrupted", error: "Needs attention",
      complete: "Complete",
    })[state.state] ?? state.state;
    const group = groups.find(item => item.id === state.group);
    $("evaluation-current").textContent = active && state.current
      ? `${group?.label ?? ""} · Case ${state.index}/${state.total} · ${state.current} · ${state.rollout_workers} rollout workers`
      : `${completed}/${total} local cases saved`;
    $("evaluation-progress").max = total;
    $("evaluation-progress").value = completed;
    $("evaluation-start").textContent = state.state === "ready" && !completed
      ? "Run evaluation" : "Continue evaluation";
    $("evaluation-start").disabled = evaluationAction || !state.can_run;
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
    if (!evaluationSelection && active && state.current) {
      selectEvaluationCase(state.group, {id: state.current});
    } else if (evaluationSelection) {
      await refreshCaseDetails();
    }
  } catch (error) {
    $("evaluation-error").textContent = error.message;
  } finally {
    if (!evaluationPanels.evaluation.hidden) evaluationTimer = setTimeout(refreshEvaluation, 3000);
  }
}

async function changeEvaluation(action) {
  evaluationAction = true;
  $("evaluation-start").disabled = $("evaluation-pause").disabled = true;
  try {
    await request(`/api/evaluation/${action}`, {
      method: "POST", headers: {"Content-Type": "application/json"}, body: "{}",
    });
    evaluationAction = false;
    await refreshEvaluation();
  } catch (error) {
    $("evaluation-error").textContent = error.message;
    evaluationAction = false;
    $("evaluation-start").disabled = false;
  }
}

window.addEventListener("hashchange", showWorkspace);
$("evaluation-start").addEventListener("click", () => changeEvaluation("start"));
$("evaluation-pause").addEventListener("click", () => changeEvaluation("pause"));
showWorkspace();
