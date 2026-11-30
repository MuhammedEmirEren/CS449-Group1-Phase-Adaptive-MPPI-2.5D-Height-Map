const $ = (id) => document.getElementById(id);
const methodNames = {replay: "Nominal VLA replay", mppi: "Phase-adaptive MPPI",
  selective: "Selective Phase-Adaptive MPPI"};
const displayWords = (value) => String(value ?? "").replaceAll("_", " ");
const activeStates = ["queued", "running", "stopping", "rendering"];
const noiseAxes = ["dx", "dy", "dz"];
const costKeys = ["goal", "clearance", "smoothness", "nominal", "goal_scale_m", "clearance_scale_m"];
let catalog, jobId, poll, requestVersion = 0;
let latest = null, timelines = {}, videos = {}, selectedMethod = "", chosenStep = 1;
let pendingAction;
const tuningStorageKey = "cs449-inspector-tuning-v2";
let motionDrafts = {}, editingPhase = "";

async function request(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const type = response.headers.get("Content-Type") ?? "";
    const data = type.includes("application/json") ? await response.json() : null;
    throw new Error(data?.error ?? `Request failed (${response.status})`);
  }
  return response.json();
}

function node(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function options(select, choices, preferred = select.value) {
  select.replaceChildren(...choices.map(([value, label]) => new Option(label, value)));
  if (choices.some(([value]) => String(value) === String(preferred))) select.value = preferred;
}

function shiftedName(variant) {
  if (variant === "nominal") return "Nominal scene";
  const [family, shift] = variant.split("/");
  const label = displayWords(family);
  const cm = Math.round(Number(shift.slice(1))*100);
  return `${label[0].toUpperCase()}${label.slice(1)} · ${shift[0].toUpperCase()} ${cm > 0 ? "+" : ""}${cm} cm`;
}

function updateCase(event) {
  const task = Number($("task").value);
  const cases = catalog.cases.filter((c) => c.task_id === task);
  const initialIds = [...new Set(cases.map((c) => c.init_state_idx))];
  const verified = new Set(cases.filter((c) => c.reference === "verified").map((c) => c.init_state_idx));
  const provisional = new Set(cases.filter((c) => c.reference === "provisional").map((c) => c.init_state_idx));
  let preferred = $("init").value;
  if (!preferred || (event?.target.id === "task" && !verified.has(Number(preferred)))) {
    preferred = initialIds.find((i) => verified.has(i)) ?? initialIds.find((i) => provisional.has(i));
  }
  options($("init"), initialIds.map((i) => [
    i, verified.has(i) ? String(i) : provisional.has(i) ? `${i} · provisional` : `${i} · no reference`,
  ]), preferred);
  if (["task", "init", "seed"].includes(event?.target.id)) $("provisional").checked = false;
  const starts = cases.filter((c) => c.init_state_idx === Number($("init").value));
  options($("seed"), [...new Set(starts.map((c) => c.seed))].map((seed) => [seed, seed]));
  const choices = starts.filter((c) => c.seed === Number($("seed").value));
  options($("variant"), choices.map((c) => [
    c.variant_id, shiftedName(c.variant_id) + (c.status === "valid" ? "" : ` · ${c.status}`),
  ]), $("variant").value || "goal_only/x+0.05");
  $("instruction").textContent = catalog.instructions[task] ?? "";
  const choice = choices.find((c) => c.variant_id === $("variant").value);
  $("provisional-box").hidden = choice?.reference !== "provisional";
  $("mppi-parameters").hidden = !catalog.mppi_defaults || $("mode").value === "replay";
  $("mppi-parameters").disabled = $("mppi-parameters").hidden;
  const message = [];
  if (choice?.status !== "valid") message.push(...(choice?.reasons ?? []).map(displayWords));
  if (choice?.reference === "verified") message.push("Replay-verified VLA reference.");
  if (choice?.reference === "provisional") message.push("Provisional reference for development.");
  if (choice && !["verified", "provisional"].includes(choice.reference)) {
    const available = initialIds.filter((i) => verified.has(i) || provisional.has(i));
    message.push(available.length
      ? `Init ${choice.init_state_idx} has no VLA reference. Available initial states: ${available.join(", ")}.`
      : "This task has no usable VLA reference.");
  }
  if (choice && !choice.supported) message.push("This task's MPPI phase profile is unsupported.");
  $("case-note").textContent = message.join(" ");
  $("run").disabled = activeStates.includes(latest?.state) || !choice || choice.status !== "valid" ||
    !["verified", "provisional"].includes(choice.reference) ||
    (choice.reference === "provisional" && !$("provisional").checked) ||
    (!choice.supported && ["mppi", "selective"].includes($("mode").value));
}

function artifact(name) {
  return `/files/${jobId}/${name}`;
}

function linksFor(container, targets) {
  container.replaceChildren();
  for (const [label, target] of targets) {
    const link = node("a", label);
    link.href = artifact(target);
    link.target = "_blank";
    link.rel = "noopener";
    container.append(link);
  }
}

function resultCards() {
  $("results").replaceChildren();
  for (const [method, result] of Object.entries(latest.results ?? {})) {
    const card = node("article", undefined, "result");
    card.append(node("h3", methodNames[method]));
    const answer = result.official_success ? "LIBERO success" :
      result.reason === "stopped_by_user" ? "Stopped by user" :
      result.reason === "episode_cap" ? "Step limit reached" :
        result.status === "failure" ? "Stopped without success" : displayWords(result.status);
    card.append(node("strong", answer, result.official_success ? "success" :
      result.reason === "stopped_by_user" ? undefined : "failure"));
    card.append(node("p", `${result.steps} executed steps` +
      (result.failure_phase ? ` · ${displayWords(result.failure_phase)}` : "")));
    if (result.reason && result.reason !== "stopped_by_user") card.append(node("p", displayWords(result.reason)));
    if (result.method_case?.validation_status) {
      card.append(node("p", `Reference: ${result.method_case.validation_status}`));
    }
    if (method !== "replay" && latest.mppi_config) {
      card.append(node("p", `Settings: ${latest.mppi_config.split(/[\\/]/).at(-1)}`));
    }
    if (method !== "replay" && latest.mppi_parameters) {
      const {samples, horizon, rollout_workers: workers} = latest.mppi_parameters;
      card.append(node("p", `K=${samples} · H=${horizon} · ${workers === 1 ? "Serial CPU" : `${workers} parallel CPU workers`}`));
      const tuning = latest.mppi_parameters.tuning;
      if (tuning && Object.keys(tuning).length) {
        const settings = node("details");
        settings.append(node("summary", "Tuning overrides"));
        rows(settings, [
          ...(tuning.noise || tuning.temperature !== undefined ? [["Motion scope", tuning.phase ?
            displayWords(tuning.phase) : "All phases"]] : []),
          ...(tuning.temperature !== undefined ? [["Temperature", tuning.temperature]] : []),
          ...Object.entries(tuning.noise ?? {}).map(([axis, value]) => [`${axis} noise`, value]),
          ...(tuning.seed !== undefined ? [["MPPI sampling seed", tuning.seed]] : []),
          ...Object.entries(tuning.costs ?? {}).map(([key, value]) => [displayWords(key), value]),
          ...Object.entries(tuning.phases ?? {}).flatMap(([phase, settings]) => [
            ...(settings.temperature === undefined ? [] : [[`${displayWords(phase)} temperature`, settings.temperature]]),
            ...Object.entries(settings.noise ?? {}).map(([axis, value]) => [`${displayWords(phase)} ${axis} noise`, value]),
          ]),
        ]);
        card.append(settings);
      }
    }
    if (result.error) card.append(node("p", result.error, "error"));
    if (result.video_error) card.append(node("p", result.video_error, "error"));
    if (result.planning?.reference_hold_actions) {
      const phases = Object.entries(result.planning.reference_hold_actions);
      if (phases.length) card.append(node("p", `Extra steps: ${phases.map(([p, n]) => `${displayWords(p)} ${n}`).join(" · ")}`));
    }
    const summary = node("details");
    summary.append(node("summary", "Runtime and candidate counts"));
    rows(summary, [
      ["Reset match", result.reset_match],
      ["Wall time (s)", result.timings_s?.total?.toFixed(2)],
      ["Planning time (s)", result.timings_s?.planning?.toFixed(2)],
      ...(result.selective ? [
        ["Detector time (s)", result.selective.detection_s.toFixed(2)],
        ["Phases using MPPI", `${result.selective.activated_phases} / ${result.selective.eligible_phases}`],
        ["Reference-only steps", result.selective.reference_steps],
        ["MPPI steps", result.selective.mppi_steps],
      ] : []),
      ["Video replay and encoding (s)", result.video_render_s?.toFixed(2)],
      ["Candidate sequences", result.counters?.candidates],
      ["Predicted control steps", result.counters?.simulated_steps],
      ["Final reference cursor", result.planning?.reference_cursor],
      ["Final recorded horizon", result.planning?.recorded_horizon],
      ["Final valid candidates", result.planning?.valid_candidates],
      ["Final candidates needing exact checks", result.planning?.exact_checks_required],
    ]);
    card.append(summary);
    $("results").append(card);
  }
  if (latest.error) $("results").append(node("p", latest.error, "error"));
}

function phaseAt(step, phases) {
  return phases.find((phase) => phase.first <= step && step <= phase.last);
}

function rows(target, values) {
  const list = node("dl", undefined, "detail-grid");
  for (const [label, value] of values) {
    const item = node("div");
    item.append(node("dt", label), node("dd", value === null || value === undefined ? "—" : value));
    list.append(item);
  }
  target.append(list);
}

function vector(values) {
  return Array.isArray(values) ? values.map((v) => Number(v).toFixed(3)).join(", ") : "—";
}

function planningRows(plan) {
  const result = [];
  if (plan?.selective) {
    const gate = plan.selective;
    result.push(["Control mode", gate.mode === "MPPI_ACTIVE" ? "MPPI active" :
      gate.mode === "REFERENCE_ONLY" ? "Reference only" : "Guarded phase action"]);
    if (gate.activation_step !== null) {
      result.push(["MPPI activated at step", gate.activation_step + 1],
        ["Activation reason", gate.reasons.map(displayWords).join(", ")]);
    }
  }
  const metrics = plan?.guard_metrics ?? {};
  const comparison = (value, limit) => `${(100 * value).toFixed(1)} / ${(100 * limit).toFixed(1)} cm`;
  if (plan?.phase === "MOVE_ABOVE" && Number.isFinite(metrics.move_above_xy_limit_m)) {
    result.push(["Gripper XY error / approach limit",
      comparison(metrics.grasp_xy_error_m, metrics.move_above_xy_limit_m)]);
  }
  if (plan?.phase === "PLACE" && Number.isFinite(metrics.release_xy_limit_m)) {
    result.push(["Bowl XY error / release limit",
      comparison(metrics.placement_xy_error_m, metrics.release_xy_limit_m)],
      ["Placement height", metrics.placement_height_ready ? "Within release band" : "Outside release band"]);
    if (plan.place_descent_prior_neutralized) result.push(["Descent prior", "Paused for centering"]);
  }
  if (plan?.temperature !== undefined && plan.temperature !== null) {
    result.push(["Temperature", plan.temperature], ["Noise std (dx, dy, dz)", vector(plan.noise_std)]);
  }
  return result;
}

function selectStep(step, seek = true) {
  const timeline = timelines[selectedMethod];
  const current = timeline?.steps[step - 1];
  if (!current) return;
  chosenStep = step;
  $("step").value = step;
  $("step-value").textContent = step;
  const phase = phaseAt(step, timeline.phases);
  for (const item of $("phase-list").children) {
    item.setAttribute("aria-pressed", String(Number(item.dataset.first) === phase?.first));
  }
  const details = $("step-detail");
  details.replaceChildren();
  const plan = current.plan;
  rows(details, [
    ["Phase", displayWords(current.phase)],
    ["Active mask", plan ? plan.mask.join(", ") || "None" : "Recorded action"],
    ["Planner result", displayWords(current.reason) || "—"],
    ["Reference cursor", plan?.reference_cursor],
    ["Window", plan ? `${plan.recorded_horizon} recorded · ${plan.horizon} planned` : null],
    ["Candidates", plan?.valid_candidates !== null && plan?.valid_candidates !== undefined ?
      `${plan.valid_candidates} / ${plan.samples}` : null],
    ...planningRows(plan),
  ]);
  const log = node("details");
  log.append(node("summary", "Actions, costs and phase guard measurements"));
  const finite = plan?.scores?.filter(Number.isFinite) ?? [];
  const best = finite.length ? plan.scores.indexOf(Math.min(...finite)) : -1;
  rows(log, [
    ["Action order", plan?.action_order?.join(", ") ?? "dx, dy, dz, drot_x, drot_y, drot_z, gripper"],
    ["Executed action", vector(current.action)], ["Reference action", vector(plan?.nominal_action)],
    ["MPPI correction", vector(plan?.correction)], ["Target XYZ (m)", vector(plan?.target_xyz)],
    ["Lowest candidate score", finite.length ? Math.min(...finite).toFixed(3) : null],
    ["Best candidate goal cost", plan?.goal_cost?.[best]?.toFixed(3)],
    ["Best candidate clearance cost", plan?.clearance_cost?.[best]?.toFixed(3)],
    ["Reference mode", plan?.reference_mode ? displayWords(plan.reference_mode) : null],
    ["FSM decision", plan?.phase_reason ? displayWords(plan.phase_reason) : null],
    ...Object.entries(plan?.guard_metrics ?? {}).map(([key, value]) => [
      displayWords(key), typeof value === "number" ? value.toFixed(4) : String(value),
    ]),
  ]);
  details.append(log);
  const map = $("phase-map");
  const hasMap = phase && (selectedMethod === "mppi" ? timeline.steps[phase.first - 1]?.plan :
    selectedMethod === "selective" && phase.has_map) && ["done", "stopped"].includes(latest.state);
  $("phase-map-panel").hidden = !hasMap;
  if (hasMap) {
    const src = artifact(`${selectedMethod}/phase-${String(phase.first).padStart(3, "0")}.png`);
    if (map.getAttribute("src") !== src) map.src = src;
  }
  if (seek && videos[selectedMethod]) videos[selectedMethod].currentTime = step / timeline.fps;
}

function phasePanel() {
  const available = Object.keys(timelines);
  if (latest.method && ["running", "stopping"].includes(latest.state) && !available.includes(latest.method)) {
    available.push(latest.method);
  }
  if (!available.includes(selectedMethod)) {
    selectedMethod = available.includes("mppi") ? "mppi" : available[0] ?? "";
  }
  const timeline = timelines[selectedMethod];
  const phases = timeline?.phases ?? (selectedMethod === latest.method ? latest.phases : []) ?? [];
  $("phase-panel").hidden = phases.length === 0;
  if (!phases.length) return;
  const selector = $("view-method");
  selector.hidden = available.length < 2;
  options(selector, available.map((name) => [name, methodNames[name] + (timelines[name] ? "" : " (live)")]), selectedMethod);
  $("phase-list").replaceChildren(...phases.map((phase) => {
    const button = node("button", displayWords(phase.phase), "phase");
    button.type = "button";
    button.dataset.first = phase.first;
    button.disabled = !timeline;
    button.append(node("small", `Steps ${phase.first}–${phase.last}`));
    const gate = phase.selective;
    const activation = gate?.activation_step;
    if (gate) {
      const detail = activation != null ? `MPPI from step ${activation + 1}` :
        gate.mode === "REFERENCE_ONLY" ? "Reference only" : "Guarded phase action";
      button.append(node("small", detail));
      if (gate.reasons.length) button.title = gate.reasons.map(displayWords).join(", ");
    }
    button.addEventListener("click", () => selectStep(activation == null ? phase.first : activation + 1));
    return button;
  }));
  $("step-controls").hidden = !timeline?.steps.length;
  const liveDetail = $("live-phase-detail");
  const liveRows = timeline || selectedMethod !== latest.method || !["running", "stopping"].includes(latest.state) ?
    [] : planningRows(latest.current_plan);
  liveDetail.replaceChildren();
  liveDetail.hidden = !liveRows.length;
  if (liveRows.length) rows(liveDetail, liveRows);
  if (timeline?.steps.length) {
    $("step").max = timeline.steps.length;
    selectStep(Math.min(chosenStep, timeline.steps.length), false);
  }
}

function addVideo(name, timeline) {
  const card = node("section", undefined, "result");
  card.append(node("h3", methodNames[name]));
  const video = node("video");
  video.src = artifact(`${name}/video.mp4`);
  video.controls = true;
  video.preload = "metadata";
  video.addEventListener("timeupdate", () => {
    if (selectedMethod === name && !video.paused) {
      const step = Math.min(timeline.steps.length, Math.round(video.currentTime*timeline.fps));
      if (step && step !== chosenStep) selectStep(step, false);
    }
  });
  const speed = node("select");
  speed.setAttribute("aria-label", `${methodNames[name]} video speed`);
  options(speed, [[0.25, "0.25×"], [0.5, "0.5×"], [1, "1×"]], 1);
  speed.addEventListener("change", () => { video.playbackRate = Number(speed.value); });
  const speedLabel = node("label", "Playback speed", "playback-speed");
  speedLabel.append(speed);
  card.append(video, speedLabel);
  $("videos").append(card);
  videos[name] = video;
}

function showPlots(plots) {
  const names = {trajectory: "End-effector motion", planning: "MPPI planner diagnostics",
    geometry: "Live grasp and placement measurements",
    mppi_map: "MPPI before-and-after height maps", replay_map: "Replay before-and-after height maps",
    selective_map: "Selective MPPI before-and-after height maps"};
  $("plots").replaceChildren();
  for (const [key, path] of Object.entries(plots ?? {})) {
    const section = node("article", undefined, "plot");
    section.append(node("h2", names[key] ?? key));
    const image = node("img");
    image.src = artifact(path);
    image.alt = names[key] ?? key;
    image.loading = "lazy";
    section.append(image);
    $("plots").append(section);
  }
}

async function refresh(version) {
  const status = await request(`/api/run/${jobId}`);
  if (version !== requestVersion) return;
  if (status.method && status.method !== latest?.method) {
    selectedMethod = status.method;
    chosenStep = 1;
  }
  latest = status;
  $("empty").hidden = true;
  $("output").hidden = false;
  const {task_id: task, init_state_idx: init, variant_id: variant} = status.case;
  $("title").textContent = shiftedName(variant);
  $("case-id").textContent = `Task ${task} / Init ${init} / Seed ${status.case.seed}`;
  $("run-state").textContent = displayWords(status.state);
  $("current").textContent = status.state === "rendering" ? (status.rendering_video ? "Rendering MPPI video" : "Saving plots and maps") :
    status.state === "stopping" ? "Stopping after the current planning step" :
    status.state === "stopped" ? "Stopped by user" :
    status.state === "done" ? "Recording complete" :
      [methodNames[status.method], displayWords(status.phase)].filter(Boolean).join(" · ") || displayWords(status.state);
  $("count").textContent = `${status.step ?? 0} / ${status.limit} steps`;
  $("fill").style.width = `${status.state === "done" ? 100 : (status.step ?? 0)/status.limit*100}%`;
  updateRunActions();
  resultCards();
  const targets = [["Run record", "status.json"]];
  if (status.has_log) targets.push(["Run log", "run.log"]);
  for (const [name, result] of Object.entries(status.results ?? {})) {
    if ((["success", "failure"].includes(result.status) || result.reason === "stopped_by_user") && !timelines[name]) {
      try {
        const timeline = await request(artifact(`${name}/timeline.json`));
        if (version !== requestVersion) return;
        timelines[name] = timeline;
        if (!result.video_error) addVideo(name, timeline);
      } catch (error) {
        $("error").textContent = error.message;
      }
    }
    if (timelines[name]) {
      targets.push([`${methodNames[name]} timeline JSON`, `${name}/timeline.json`],
                   [`${methodNames[name]} trace NPZ`, `${name}/trace.npz`]);
    }
  }
  if (status.plots?.mppi_map) targets.push(["Final MPPI height map NPZ", "mppi/final.npz"]);
  if (status.plots?.selective_map) targets.push(["Final selective MPPI height map NPZ", "selective/final.npz"]);
  linksFor($("downloads"), targets);
  phasePanel();
  if (["done", "stopped"].includes(status.state)) showPlots(status.plots);
  updateCase();
  if (activeStates.includes(status.state)) poll = setTimeout(() => refresh(version).catch(reportError), 1800);
  else await loadHistory();
}

function reportError(error) {
  $("error").textContent = error.message;
  $("run").disabled = false;
}

function selectRecording(id) {
  clearTimeout(poll);
  requestVersion++;
  jobId = id;
  timelines = {};
  videos = {};
  latest = null;
  chosenStep = 1;
  selectedMethod = "";
  $("videos").replaceChildren();
  $("plots").replaceChildren();
  $("phase-map-panel").hidden = true;
  $("error").textContent = "";
  $("run-action-error").textContent = "";
  const url = new URL(location.href);
  if (id) url.searchParams.set("run", id);
  else url.searchParams.delete("run");
  window.history.replaceState(null, "", url);
  $("output").hidden = true;
  $("empty").hidden = false;
  if (!id) {
    $("title").textContent = "Inspect one trajectory";
    $("case-id").textContent = "Workspace";
    $("run-state").textContent = "Ready";
  }
  updateCase();
}

async function activate(id) {
  selectRecording(id);
  await refresh(requestVersion);
}

async function loadHistory() {
  const runs = await request("/api/runs");
  $("recent").replaceChildren(...runs.map((entry) => {
    const button = node("button", `Task ${entry.case.task_id} · ${shiftedName(entry.case.variant_id)} · ${entry.state}`);
    button.addEventListener("click", () => activate(entry.id).catch(reportError));
    return button;
  }));
}

function updateRunActions() {
  const canStop = catalog.run_controls && (latest?.can_stop || latest?.state === "stopping");
  const canDelete = catalog.run_controls && latest && !activeStates.includes(latest.state);
  $("stop-run").hidden = !canStop;
  $("stop-run").disabled = pendingAction === jobId || latest?.state === "stopping";
  $("stop-run").textContent = latest?.state === "stopping" ? "Stopping…" : "Stop run";
  $("delete-run").hidden = !canDelete;
  $("delete-run").disabled = pendingAction === jobId;
  $("run-actions").hidden = !canStop && !canDelete && !$("run-action-error").textContent;
}

async function manageRecording(action) {
  const id = jobId;
  if (!id || pendingAction === id) return;
  if (action === "delete" && !window.confirm(
    `Delete the recording for Task ${latest.case.task_id} · ${shiftedName(latest.case.variant_id)}?\n\nThis permanently deletes this run's videos, plots, traces, and log.`)) return;
  pendingAction = id;
  $("run-action-error").textContent = "";
  updateRunActions();
  try {
    if (action === "stop") {
      await request(`/api/run/${id}/stop`, {method: "POST", headers: {"Content-Type": "application/json"},
        body: "{}"});
      if (jobId === id) {
        clearTimeout(poll);
        await refresh(++requestVersion);
      }
    } else {
      await request(`/api/run/${id}`, {method: "DELETE", headers: {"Content-Type": "application/json"}});
      if (jobId === id) selectRecording(null);
      await loadHistory();
    }
  } catch (error) {
    if (jobId === id) $("run-action-error").textContent = error.message;
  } finally {
    if (pendingAction === id) pendingAction = null;
    updateRunActions();
  }
}

function setupTuning(defaults) {
  $("advanced-tuning").hidden = !defaults;
  if (!defaults) return;
  const phases = Object.entries(defaults.phases).map(([phase]) => [phase, displayWords(phase)]);
  options($("tuning-phase"), [["", "All phases"], ...phases], "");
  $("mppi-seed").placeholder = defaults.seed;
  for (const key of costKeys) $(`cost-${key}`).placeholder = defaults.costs[key];
  $("save-tuning").hidden = !defaults.multi_phase;
  if (defaults.multi_phase) {
    $("tuning-help").textContent = "Switch phases to edit different values. Save tuning keeps them in this browser.";
    try {
      const saved = JSON.parse(localStorage.getItem(tuningStorageKey) ?? "null");
      if (saved) {
        motionDrafts = {"": {temperature: saved.temperature, noise: saved.noise}, ...saved.phases};
        $("mppi-seed").value = saved.seed ?? "";
        for (const key of costKeys) $(`cost-${key}`).value = saved.costs?.[key] ?? "";
      }
    } catch {}
  }
  function showPhase() {
    const settings = defaults.phases[editingPhase] ?? defaults;
    const inherited = editingPhase ? motionDrafts[""] : undefined;
    const draft = motionDrafts[editingPhase];
    $("temperature").placeholder = inherited?.temperature ?? settings.temperature;
    $("temperature").value = draft?.temperature ?? "";
    noiseAxes.forEach((axis, i) => {
      const input = $(`noise-${axis}`);
      input.placeholder = inherited?.noise?.[axis] ?? settings.noise_std[i];
      input.value = draft?.noise?.[axis] ?? "";
    });
  }
  $("tuning-phase").addEventListener("change", () => {
    if (defaults.multi_phase) motionDrafts[editingPhase] = readMotion();
    editingPhase = $("tuning-phase").value;
    if (!defaults.multi_phase) motionDrafts[editingPhase] = readMotion();
    showPhase();
  });
  $("save-tuning").addEventListener("click", () => {
    if (!["temperature", "mppi-seed", ...noiseAxes.map(axis => `noise-${axis}`),
          ...costKeys.map(key => `cost-${key}`)].every(id => $(id).reportValidity())) return;
    try {
      localStorage.setItem(tuningStorageKey, JSON.stringify(tuningOverrides()));
      $("tuning-status").textContent = "Tuning saved in this browser.";
    } catch {
      $("tuning-status").textContent = "Browser storage is unavailable.";
    }
  });
  showPhase();
}

function collectTuning(keys, prefix) {
  return Object.fromEntries(keys.filter(key => $(prefix + key).value !== "")
    .map(key => [key, Number($(prefix + key).value)]));
}

function readMotion() {
  const motion = {};
  if ($("temperature").value !== "") motion.temperature = Number($("temperature").value);
  const noise = collectTuning(noiseAxes, "noise-");
  if (Object.keys(noise).length) motion.noise = noise;
  return motion;
}

function tuningOverrides() {
  motionDrafts[editingPhase] = readMotion();
  const multiPhase = catalog.mppi_defaults.tuning.multi_phase;
  const tuning = {...motionDrafts[multiPhase ? "" : editingPhase]};
  if (multiPhase) {
    const phases = Object.fromEntries(Object.entries(motionDrafts).filter(([phase, motion]) =>
      phase && (motion.temperature !== undefined || motion.noise)));
    if (Object.keys(phases).length) tuning.phases = phases;
  } else if (editingPhase && (tuning.noise || tuning.temperature !== undefined)) {
    tuning.phase = editingPhase;
  }
  if ($("mppi-seed").value !== "") tuning.seed = Number($("mppi-seed").value);
  const costs = collectTuning(costKeys, "cost-");
  if (Object.keys(costs).length) tuning.costs = costs;
  return tuning;
}

async function init() {
  catalog = await request("/api/catalog");
  const tasks = [...new Set(catalog.cases.map((c) => c.task_id))].sort((a, b) => a-b);
  options($("task"), tasks.map((task) => [task, `Task ${task}`]), 7);
  $("limit").max = catalog.cap;
  $("limit").value = catalog.cap;
  const defaults = catalog.mppi_defaults;
  $("defer-video-box").hidden = !catalog.deferred_video;
  setupTuning(defaults?.tuning);
  if (defaults) {
    $("samples").value = defaults.samples;
    $("horizon").value = defaults.horizon;
    options($("rollout-workers"), Array.from({length: defaults.max_rollout_workers}, (_, index) =>
      [index + 1, index === 0 ? "Serial (1 worker)" : `Parallel (${index + 1} workers)`]),
      defaults.rollout_workers);
  }
  for (const id of ["task", "init", "seed", "variant", "mode", "provisional"]) {
    $(id).addEventListener("change", updateCase);
  }
  $("view-method").addEventListener("change", () => {
    selectedMethod = $("view-method").value;
    chosenStep = 1;
    phasePanel();
  });
  $("step").addEventListener("input", () => selectStep(Number($("step").value)));
  $("stop-run").addEventListener("click", () => manageRecording("stop"));
  $("delete-run").addEventListener("click", () => manageRecording("delete"));
  $("case-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    $("run").disabled = true;
    try {
      const mppi = {};
      if (!$("mppi-parameters").disabled) {
        for (const name of ["samples", "horizon"]) {
          const value = Number($(name).value);
          if (value !== defaults[name]) mppi[name] = value;
        }
        mppi.rollout_workers = Number($("rollout-workers").value);
        if (catalog.deferred_video) mppi.defer_video = $("defer-video").checked;
        if (defaults.tuning) {
          const tuning = tuningOverrides();
          if (Object.keys(tuning).length) mppi.tuning = tuning;
        }
      }
      const result = await request("/api/run", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({task: Number($("task").value), init: Number($("init").value),
          seed: Number($("seed").value), variant: $("variant").value, mode: $("mode").value,
          limit: Number($("limit").value), provisional: !$("provisional-box").hidden && $("provisional").checked,
          ...mppi}),
      });
      await activate(result.id);
    } catch (error) {
      reportError(error);
    }
  });
  updateCase();
  await loadHistory();
  const saved = new URL(location.href).searchParams.get("run");
  if (saved && /^\d{8}-\d{6}-[a-f0-9]{8}$/.test(saved)) await activate(saved);
}

init().catch(reportError);
