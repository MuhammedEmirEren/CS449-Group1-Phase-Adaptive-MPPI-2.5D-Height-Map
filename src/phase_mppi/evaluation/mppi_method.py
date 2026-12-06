"""Shared live evaluator for phase-adaptive and full-space MPPI."""

import hashlib
from collections import Counter
from dataclasses import replace
from time import perf_counter

import numpy as np

from phase_mppi.controllers.config import load_config, with_run_settings
from phase_mppi.controllers.simulator import MAX_CPU_WORKERS
from phase_mppi.evaluation.methods import REPO, Decision, MethodSkip, NominalReplay
from phase_mppi.phases import Phase, PhaseStatus
from phase_mppi.phases.alignment import ELAPSED_STEPS
from phase_mppi.phases.masks import MaskPolicy

OBSERVATION_WAIT_REASONS = frozenset({
    "possession_loss_pending", "possession_unknown", "held_motion_unconfirmed",
    "grasp_evidence_unknown", "release_confirmation_pending",
})
REFERENCE_TAIL_REASONS = frozenset({"reference_horizon_exhausted", "reference_segment_unavailable"})
PICKUP_PHASES = frozenset({Phase.MOVE_ABOVE, Phase.APPROACH, Phase.GRASP, Phase.LIFT})


def _gripper_action(state, command):
    action = np.zeros(7)
    action[state.controller.order.index("gripper")] = command
    if np.any(action < state.controller.low) or np.any(action > state.controller.high):
        return None
    return action


def observation_hold(phase_output):
    state = phase_output.observation
    decision = phase_output.decision
    if (decision.status != PhaseStatus.RUNNING or state.official_success
            or decision.reason not in OBSERVATION_WAIT_REASONS or state.gripper_command is None):
        return None
    return _gripper_action(state, state.gripper_command)


def open_at_release_end(phase_output):
    state, decision = phase_output.observation, phase_output.decision
    if (decision.phase != Phase.RELEASE or decision.status != PhaseStatus.RUNNING
            or state.official_success or phase_output.planning_reason not in REFERENCE_TAIL_REASONS):
        return None
    metrics = decision.guard_metrics
    if (not metrics.get("placement_height_ready") or not metrics.get("placement_nonpenetrating")
            or metrics["placement_xy_error_m"] > metrics["release_xy_limit_m"]):
        return None
    command = state.controller.low[state.controller.order.index("gripper")]
    return _gripper_action(state, command) if command < 0 else None


def _move_up(action, state, distance):
    spec = state.controller
    z = spec.order.index("dz")
    arm_order = tuple(name for name in spec.order if name != "gripper")
    coord = arm_order.index("dz")
    if distance > 0:
        action[z] = np.interp(distance, (spec.output_low[coord], spec.output_high[coord]),
                              (spec.low[z], spec.high[z]))
    return action


def finish_reference_phase(phase_output):
    state, decision = phase_output.observation, phase_output.decision
    if (decision.status != PhaseStatus.RUNNING or state.official_success
            or phase_output.planning_reason not in REFERENCE_TAIL_REASONS):
        return None, None
    if decision.phase == Phase.RELEASE:
        return open_at_release_end(phase_output), "release_open_after_reference"
    metrics = decision.guard_metrics
    grip = state.controller.order.index("gripper")
    if decision.phase == Phase.GRASP:
        in_xy = metrics["grasp_xy_error_m"] <= metrics["grasp_xy_limit_m"]
        in_z = metrics["grasp_z_error_m"] <= metrics["grasp_z_limit_m"]
        contact = metrics["grasp_evidence"] is True
        command = state.controller.high[grip]
        # The pose gate locates the bowl before contact. A bilateral grip can
        # sit off that pose and still needs the FSM's upward co-motion check.
        if (contact or (in_xy and in_z)) and command > 0:
            action = _gripper_action(state, command)
            if action is not None and contact:
                lift = decision.target_pose.xyz[2] - state.ee_pose.xyz[2]
                _move_up(action, state, min(lift, metrics["verification_lift_m"]))
            return action, "grasp_close_after_reference"
    if decision.phase == Phase.RETREAT and state.gripper_command is not None and state.gripper_command < 0:
        action = _gripper_action(state, state.gripper_command)
        if action is not None:
            _move_up(action, state, decision.target_pose.xyz[2] - state.ee_pose.xyz[2])
        return action, "retreat_after_reference"
    return None, None


def recorded_pickup_action(phase_output, reference):
    """Keep Task 5's demonstrated ramekin extraction when only the plate moves."""
    state, decision = phase_output.observation, phase_output.decision
    variant = state.case.variant_id
    if (state.case.task_id != 5 or (variant != "nominal" and not variant.startswith("goal_only/"))
            or decision.phase not in PICKUP_PHASES or decision.status != PhaseStatus.RUNNING
            or state.official_success or not decision.planning_allowed
            or state.controller != reference.controller
            or state.state_index >= len(reference.actions)):
        return None
    action = np.array(reference.actions[state.state_index], dtype=float)
    grip = state.controller.order.index("gripper")
    if decision.phase == Phase.LIFT and action[grip] <= 0:
        return None
    return action


class PhaseAdaptiveMPPI(NominalReplay):
    name = "phase_adaptive_mppi"
    full_space = False
    reference_index = None  # The alignment configuration's physical-progress policy.
    use_height_map = True

    def __init__(self, run_id, *, config_path=None, allow_provisional=False, on_plan=None,
                 samples=None, horizon=None, rollout_workers=1, camera_free_worker=False, tuning=None,
                 reuse_forward=True, reuse_snapshot_decoding=False, cache_table_layer=False,
                 record_planning_calls=False, profile_timing=False):
        from phase_mppi.phases.configuration import load_configuration

        self.config = with_run_settings(load_config(config_path), samples=samples, horizon=horizon, tuning=tuning)
        if self.full_space:
            self.config.validate_full_space()
        super().__init__(run_id, allow_provisional=allow_provisional)
        if type(rollout_workers) is not int or not 1 <= rollout_workers <= MAX_CPU_WORKERS:
            raise ValueError(f"CPU workers must be an integer from 1 to {MAX_CPU_WORKERS}")
        self.rollout_workers = rollout_workers
        self.camera_free_worker = camera_free_worker
        self.reuse_forward = reuse_forward
        self.reuse_snapshot_decoding = reuse_snapshot_decoding
        self.cache_table_layer = cache_table_layer
        self.record_planning_calls = record_planning_calls
        self.profile_timing = profile_timing
        self.phase_config = load_configuration(REPO / "configs/phases")
        self.mask_mode = "full_arm" if self.full_space else "reduced"
        self.prior_mask_policy = (MaskPolicy.from_config(self.phase_config.components["masks"])
                                  if self.full_space else None)
        self.on_plan = on_plan
        self.worker = self.backend = self.reference = self.source = None

    def identity(self):
        identity = dict(name=self.name, nominal_run_id=self.run_id, backend="mujoco",
                    rollout_workers=self.rollout_workers, camera_free_worker=self.camera_free_worker,
                    reuse_forward=self.reuse_forward,
                    reuse_snapshot_decoding=self.reuse_snapshot_decoding,
                    cache_table_layer=self.cache_table_layer,
                    samples=self.config.samples, horizon=self.config.horizon,
                    controller_config_sha256=self.config.sha256,
                    phase_config_sha256=self.phase_config.sha256,
                    heightmap_config_sha256=hashlib.sha256(
                        (REPO / "configs/heightmaps/heightmap.json").read_bytes()).hexdigest(),
                    allow_provisional=self.allow_provisional)
        # Existing three-axis campaign shards compare method identities verbatim.
        if len(self.config.noise_std) == 6:
            identity.update(mask_mode=self.mask_mode, noise_std=self.config.noise_std)
        if self.reference_index is not None:
            identity.update(reference_index=self.reference_index)
        return identity

    def prepare(self, case):
        from phase_mppi.phases import NominalReference
        from phase_mppi.phases.guards import profile_from_config
        from phase_mppi.phases.observations import RecordedObservations
        from phase_mppi.vla.references import load_registered_reference

        nominal = replace(case, variant_id="nominal")
        status = self._status.get(nominal, "missing")
        if status in ("missing", "unavailable"):
            raise MethodSkip("nominal_reference_unavailable", status)
        if status == "provisional" and not self.allow_provisional:
            raise MethodSkip("nominal_reference_provisional")
        profile = profile_from_config(case.task_id, self.phase_config.components["fsm"],
                                      allow_provisional=self.allow_provisional)
        if profile.calibration["status"] == "unsupported":
            raise MethodSkip("phase_profile_unsupported")
        # Reuse one nominal trace across consecutive variants of the same initial state.
        if self.reference is None or self.reference.case != nominal:
            registered = load_registered_reference(REPO, self.run_id, nominal,
                                                   allow_provisional=self.allow_provisional)
            self.reference = NominalReference.from_registered(registered)
            self.source = RecordedObservations(registered.source_path, status,
                                               allow_provisional=self.allow_provisional)
        return dict(trajectory_sha256=self.reference.trajectory_sha256, validation_status=status)

    def start(self, env, case, world, obs):
        import random

        from phase_mppi.controllers import MPPI, LiberoRollouts
        from phase_mppi.controllers.simulator import ParallelLiberoRollouts, disable_candidate_cameras
        from phase_mppi.environment.nominal import reset_fixed
        from phase_mppi.heightmaps import TableLayerCache, task_from_sim
        from phase_mppi.phases import FSM
        from phase_mppi.phases.live import LivePhaseObservations
        from phase_mppi.phases.providers import build_components
        from robometer_mppi.libero.environment import LiberoEnvironment

        self.world, self.index, self.phase, self.height_map = world, 0, None, None
        self._table_cache = TableLayerCache() if self.cache_table_layer and self.use_height_map else None
        self.last_action = self.last_time = None
        # The height-map ablation never builds a map, so it needs no map task geometry.
        self.task = task_from_sim(env, case.task_id) if self.use_height_map else None
        self.observer = LivePhaseObservations(env, world, self.source)
        components = build_components(self.phase_config, allow_provisional=self.allow_provisional,
                                      mode=self.mask_mode, reference_sources=(self.source,),
                                      reference_index=self.reference_index)
        self.fsm = FSM(components, self.phase_config.sha256, allow_provisional=self.allow_provisional,
                       reference_hold_phases=self.config.reference_hold_phases,
                       full_arm=self.full_space)
        if self.rollout_workers > 1:
            self.backend = ParallelLiberoRollouts(
                env, case, self.rollout_workers, camera_free=self.camera_free_worker,
                reuse_forward=self.reuse_forward, reuse_snapshot_decoding=self.reuse_snapshot_decoding)
        else:
            py_rng, np_rng = random.getstate(), np.random.get_state()
            try:
                self.worker = LiberoEnvironment(env.config).open()
                reset_fixed(self.worker, case.init_state_idx, case.seed)
                if self.camera_free_worker:
                    disable_candidate_cameras(self.worker)
            finally:
                random.setstate(py_rng)
                np.random.set_state(np_rng)
            self.backend = LiberoRollouts(
                env, self.worker, reuse_forward=self.reuse_forward,
                reuse_snapshot_decoding=self.reuse_snapshot_decoding)
        self.controller = MPPI(self.backend, self.config, allow_provisional=self.allow_provisional,
                               full_space=self.full_space, use_height_map=self.use_height_map)
        self.performance = Counter() if self.profile_timing else None
        if self.profile_timing:
            self.rollout_timing = self.backend.timing = Counter()
        self.preflight = None
        self.planning_calls = 0
        self.reference_hold_actions = {}
        self.sampled_coordinates = []

    def _pickup_action(self):
        return recorded_pickup_action(self.phase, self.reference) if self.allow_provisional else None

    def _before_plan(self, state, timings, planning):
        return None

    def _refresh_map(self, state):
        from phase_mppi.heightmaps import build_map, refresh_map

        self.height_map = (build_map(self.world.scene, self.task, table_cache=self._table_cache)
                           if self.height_map is None else refresh_map(
                               self.height_map, self.world.scene, self.task,
                               table_cache=self._table_cache)[0])

    def _ensure_preflight(self, state):
        if self.preflight is not None:
            return {}
        aligned = self.phase.alignment
        if aligned.segment is None:
            command = self.reference.hold_gripper_command(self.phase.phase, None,
                                                          live_command=state.gripper_command)
            neutral = _gripper_action(state, command)
            if neutral is None:
                raise ValueError("Controller bounds do not permit a neutral reference.")
            prefix = [neutral]
        else:
            start = min(aligned.cursor, aligned.segment[1] - 1)
            prefix = self.reference.actions[start:min(start + 3, aligned.segment[1])]
        tick = perf_counter() if self.profile_timing else 0.0
        self.preflight = self.backend.preflight(state, prefix)
        if self.profile_timing:
            self.performance["preflight_wall_s"] += perf_counter() - tick
        return {"candidates": self.preflight["candidate_sequences"],
                "simulated_steps": self.preflight["simulator_steps"]}

    def _plan(self, state):
        prior_mask = (self.prior_mask_policy(state, self.phase.decision)
                      if self.prior_mask_policy is not None else None)
        return self.controller.act(state, self.reference, self.phase, self.height_map,
                                   previous_action=self.last_action, prior_mask=prior_mask)

    def _emit_plan(self, report):
        if self.profile_timing:
            self.performance["candidate_cost_s"] += report.get("candidate_cost_s", 0.0)
        if self.record_planning_calls and report.get("candidate_sequences", 0):
            self.planning_calls += 1
        if self.on_plan is not None:
            self.on_plan(self.phase, self.height_map, report)

    def trial_diagnostics(self, record):
        diagnostics = {}
        if self.record_planning_calls:
            diagnostics["mppi_planning_calls"] = self.planning_calls
        if self.profile_timing:
            diagnostics["performance"] = {**self.performance, **self.rollout_timing}
        return diagnostics

    def _advance(self, action, state):
        self.index += 1
        self.last_action, self.last_time = action, state.time_s

    def act(self, env, obs):
        from phase_mppi.environment.cases import read_world_state

        tick = perf_counter()
        if self.index:
            self.world = read_world_state(env, obs, self.world.case, self.world.reset_hash)
        state = self.observer.observe(env, self.world, self.index, self.last_action, self.last_time)
        if self.profile_timing:
            observed = perf_counter()
        self.phase = self.fsm.update(state, self.phase, self.reference)
        phase = self.phase.phase.value
        timings = {"fsm": perf_counter() - tick}
        if self.profile_timing:
            self.performance["live_observation_s"] += observed - tick
            self.performance["fsm_alignment_s"] += timings["fsm"] - (observed - tick)
        aligned = self.phase.alignment
        settings = self.config.for_phase(self.phase.phase)
        planning = dict(backend="mujoco", rollout_workers=self.rollout_workers, mask_mode=self.mask_mode,
                        samples=settings.samples, horizon=settings.horizon,
                        usable_horizon=aligned.usable_horizon, reference_segment=aligned.segment,
                        reference_cursor=aligned.cursor, alignment_reason=aligned.reason,
                        recorded_horizon=aligned.usable_horizon, preflight=self.preflight,
                        active_coordinates=[], noise_variances=[],
                        sampled_coordinates=self.sampled_coordinates,
                        reference_hold_actions=self.reference_hold_actions.copy())
        pickup = self._pickup_action()
        if pickup is not None or not self.phase.planning_allowed:
            reason = self.phase.planning_reason
            if reason in ("fallback_required", "failed", "unsupported", "invalid_input"):
                reason = self.phase.decision.reason
            if pickup is not None:
                action = pickup
                reason = mode = "task5_recorded_pickup"
            else:
                action = observation_hold(self.phase)
                mode = "observation_hold"
                if action is None:
                    action, mode = finish_reference_phase(self.phase)
                    if action is not None:
                        reason = mode
            if action is not None:
                self._advance(action, state)
                planning["reference_mode"] = mode
            self._emit_plan(dict(status="hold" if action is not None else "stopped", reason=reason,
                                 samples=0, horizon=0, effective_sample_size=0,
                                 active_coordinates=[], noise_variances=[],
                                 reference_mode=mode if action is not None else "recorded"))
            return Decision(action, reason, timings_s=timings, phase=phase, planning=planning)
        decision = self._before_plan(state, timings, planning)
        if decision is not None:
            return decision
        if self.use_height_map:
            tick = perf_counter()
            self._refresh_map(state)
            timings["map"] = timings.get("map", 0.0) + (perf_counter() - tick)
        tick = perf_counter()
        counters = self._ensure_preflight(state)
        action, report = self._plan(state)
        timings["planning"] = perf_counter() - tick
        self._emit_plan(report)
        counters["candidates"] = counters.get("candidates", 0) + report["candidate_sequences"]
        counters["simulated_steps"] = counters.get("simulated_steps", 0) + report["simulator_steps"]
        active_coordinates = report["active_coordinates"]
        if report["samples"] > 2:  # The first two candidates are deterministic.
            sampled = set(self.sampled_coordinates).union(active_coordinates)
            self.sampled_coordinates = [axis for axis in state.controller.order if axis in sampled]
        planning.update(usable_horizon=report["horizon"], preflight=self.preflight,
                        active_coordinates=active_coordinates, noise_variances=report["noise_variances"],
                        sampled_coordinates=self.sampled_coordinates,
                        reference_mode=report["reference_mode"],
                        reference_padding_steps=report["reference_padding_steps"],
                        valid_candidates=report.get("valid_candidates"),
                        exact_checks_required=sum(report.get("exact_check_required", ())),
                        effective_sample_size=report["effective_sample_size"])
        if report["status"] == "fallback":
            counters["fallbacks"] = 1
            return Decision(None, report["reason"], timings, counters, phase, planning)
        if action is None:
            return Decision(None, report["reason"], timings, counters, phase, planning)
        if report["reference_mode"] == "neutral_hold":
            count = self.reference_hold_actions.get(phase, 0) + 1
            self.reference_hold_actions[phase] = count
            planning["reference_hold_actions"][phase] = count
        self._advance(action, state)
        return Decision(action, report["reason"], timings, counters, phase, planning)

    def finish(self):
        try:
            if self.worker is not None:
                self.worker.close()
            elif self.backend is not None:
                self.backend.close()
        finally:
            self.worker = self.backend = None
            self._table_cache = None


class FullSpaceMPPI(PhaseAdaptiveMPPI):
    """Use all continuous arm coordinates on the same phase-eligible steps."""

    name = "full_space_mppi"
    full_space = True


ELAPSED_REFERENCE_METHOD = "phase_adaptive_mppi_elapsed_reference"


def alignment_step(phase_output, decision, report):
    """One real control step of reference-alignment evidence."""
    aligned, memory = phase_output.alignment, dict(phase_output.alignment.next_memory or {})
    step, phase = phase_output.observation.state_index, phase_output.phase.value
    own = memory.get("phase") == phase and "entry_index" in memory
    cursor, shadow = aligned.cursor, memory.get("progress_cursor") if own else None
    report = report or {}
    return dict(
        step=step, phase=phase, occurrence=memory.get("occurrence") if own else None,
        planning_allowed=phase_output.planning_allowed, planning_reason=phase_output.planning_reason,
        alignment_reason=aligned.reason,
        segment=None if aligned.segment is None else list(aligned.segment),
        reference_index=cursor, usable_horizon=aligned.usable_horizon,
        elapsed_phase_steps=step - memory["entry_index"] if own else None,
        entry_index=memory.get("entry_index") if own else None,
        entry_source=memory.get("entry_source") if own else None,
        segment_overrun_steps=memory.get("segment_overrun_steps") if own else None,
        progress_reference_index=shadow,
        index_minus_progress_index=(cursor - shadow if cursor is not None and shadow is not None
                                    else None),
        physical_progress=float(aligned.progress),
        reference_mode=report.get("reference_mode"),
        reference_padding_steps=report.get("reference_padding_steps"),
        warm_start_used=report.get("warm_start_used"),
        executed=decision.action is not None)


def summarize_alignment(steps):
    """Per phase occurrence: how the elapsed cursor used and exhausted its segment."""
    occurrences, current = [], None
    for row in steps:
        key = (row["phase"], row["occurrence"], row["entry_index"])
        if current is None or current["key"] != key:
            current = dict(key=key, phase=row["phase"], occurrence=row["occurrence"],
                           segment=row["segment"], first_step=row["step"], steps=0,
                           entry_source=row["entry_source"], first_reference_index=row["reference_index"],
                           last_reference_index=None, exhausted_steps=0, planning_steps=0,
                           warm_start_steps=0, offsets=[])
            occurrences.append(current)
        current["steps"] += 1
        if row["segment"] is not None:
            current["segment"] = row["segment"]
            current["last_reference_index"] = row["reference_index"]
            current["exhausted_steps"] += row["usable_horizon"] == 0
        current["planning_steps"] += bool(row["planning_allowed"])
        current["warm_start_steps"] += bool(row["warm_start_used"])
        if row["index_minus_progress_index"] is not None:
            current["offsets"].append(row["index_minus_progress_index"])
    for item in occurrences:
        offsets = item.pop("offsets")
        item.pop("key")
        item.update(mean_index_minus_progress_index=float(np.mean(offsets)) if offsets else None,
                    max_abs_index_minus_progress_index=int(np.max(np.abs(offsets))) if offsets else None)
    return dict(steps=len(steps), occurrences=occurrences,
                exhausted_steps=sum(item["exhausted_steps"] for item in occurrences),
                warm_start_steps=sum(item["warm_start_steps"] for item in occurrences),
                entry_sources=dict(Counter(item["entry_source"] for item in occurrences
                                           if item["entry_source"] is not None)))


class ElapsedReferencePhaseAdaptiveMPPI(PhaseAdaptiveMPPI):
    """Experiment 2: pick recorded VLA actions by elapsed real steps in the live phase.

    Everything else is the original phase-adaptive controller: the same recorded
    trajectory, live FSM, phase segments, masks, height map, targets, nominal
    deviation cost and warm-start checks. Only the reference index changes.
    """

    name = ELAPSED_REFERENCE_METHOD
    reference_index = ELAPSED_STEPS

    def start(self, env, case, world, obs):
        self.alignment_steps, self._last_report = [], None
        super().start(env, case, world, obs)

    def _emit_plan(self, report):
        self._last_report = report
        super()._emit_plan(report)

    def act(self, env, obs):
        self._last_report = None
        decision = super().act(env, obs)
        self.alignment_steps.append(alignment_step(self.phase, decision, self._last_report))
        return decision

    def trial_diagnostics(self, record):
        diagnostics = super().trial_diagnostics(record)
        diagnostics.update(reference_alignment=summarize_alignment(self.alignment_steps),
                           reference_alignment_steps=self.alignment_steps)
        return diagnostics


class NoHeightMapMPPI(PhaseAdaptiveMPPI):
    """Cost ablation: never build the 2.5D height map and drop the clearance cost.

    Everything else matches phase-adaptive MPPI: phases, masks, the VLA reference
    prior, warm starts, goal, smoothness and nominal-deviation costs.
    """

    name = "phase_adaptive_no_heightmap"
    use_height_map = False

    def __init__(self, run_id, **options):
        super().__init__(run_id, **options)
        if self.config.costs.clearance:
            raise ValueError(f"{self.name} requires an MPPI config with a zero clearance weight")

    def identity(self):
        identity = super().identity()
        del identity["heightmap_config_sha256"]
        identity.update(height_map=False, clearance_weight=0.0)
        return identity


class NoNominalCostMPPI(PhaseAdaptiveMPPI):
    """Cost ablation: drop the nominal-deviation term from the MPPI cost.

    Sampling still uses the phase-aligned VLA reference as its prior. Only the
    explicit regularizer leaves the cost; the importance correction stays.
    """

    name = "phase_adaptive_no_nominal_cost"

    def __init__(self, run_id, **options):
        super().__init__(run_id, **options)
        if self.config.costs.nominal:
            raise ValueError(f"{self.name} requires an MPPI config with a zero nominal weight")

    def identity(self):
        identity = super().identity()
        identity.update(nominal_deviation_cost=False, nominal_weight=0.0)
        return identity


COST_ABLATION_METHODS = {method.name: method for method in (NoHeightMapMPPI, NoNominalCostMPPI)}
