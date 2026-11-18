"""Adapter from the shared live evaluator to the phase-adaptive MPPI controller."""

import hashlib
from dataclasses import replace
from time import perf_counter

from phase_mppi.controllers.simulator import MAX_CPU_WORKERS
from phase_mppi.evaluation.methods import REPO, Decision, MethodSkip, NominalReplay


class PhaseAdaptiveMPPI(NominalReplay):
    name = "phase_adaptive_mppi"

    def __init__(self, run_id, *, config_path=None, allow_provisional=False, on_plan=None,
                 samples=None, horizon=None, rollout_workers=1, camera_free_worker=False):
        from phase_mppi.controllers import load_config
        from phase_mppi.phases.configuration import load_configuration

        super().__init__(run_id, allow_provisional=allow_provisional)
        self.config = load_config(config_path)
        overrides = {key: value for key, value in (("samples", samples), ("horizon", horizon))
                     if value is not None}
        if overrides:
            phase_overrides = {phase: {key: value for key, value in values.items() if key not in overrides}
                               for phase, values in self.config.phase_overrides.items()}
            self.config = replace(self.config, phase_overrides=phase_overrides, **overrides)
        if type(rollout_workers) is not int or not 1 <= rollout_workers <= MAX_CPU_WORKERS:
            raise ValueError(f"CPU workers must be an integer from 1 to {MAX_CPU_WORKERS}")
        self.rollout_workers = rollout_workers
        self.camera_free_worker = camera_free_worker
        self.phase_config = load_configuration(REPO / "configs/phases")
        self.on_plan = on_plan
        self.worker = self.backend = self.reference = self.source = None

    def identity(self):
        return dict(name=self.name, nominal_run_id=self.run_id, backend="mujoco",
                    rollout_workers=self.rollout_workers, camera_free_worker=self.camera_free_worker,
                    samples=self.config.samples, horizon=self.config.horizon,
                    controller_config_sha256=self.config.sha256,
                    phase_config_sha256=self.phase_config.sha256,
                    heightmap_config_sha256=hashlib.sha256(
                        (REPO / "configs/heightmaps/heightmap.json").read_bytes()).hexdigest(),
                    allow_provisional=self.allow_provisional)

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

        import numpy as np

        from phase_mppi.controllers import MPPI, LiberoRollouts
        from phase_mppi.controllers.simulator import ParallelLiberoRollouts, disable_candidate_cameras
        from phase_mppi.environment.nominal import reset_fixed
        from phase_mppi.heightmaps import task_from_sim
        from phase_mppi.phases import FSM
        from phase_mppi.phases.live import LivePhaseObservations
        from phase_mppi.phases.providers import build_components
        from robometer_mppi.libero.environment import LiberoEnvironment

        self.world, self.index, self.phase, self.height_map = world, 0, None, None
        self.last_action = self.last_time = None
        self.task = task_from_sim(env, case.task_id)
        self.observer = LivePhaseObservations(env, world, self.source)
        components = build_components(self.phase_config, allow_provisional=self.allow_provisional,
                                      reference_sources=(self.source,))
        self.fsm = FSM(components, self.phase_config.sha256, allow_provisional=self.allow_provisional,
                       reference_hold_phases=(p for p, steps in self.config.reference_hold_steps.items() if steps))
        if self.rollout_workers > 1:
            self.backend = ParallelLiberoRollouts(
                env, case, self.rollout_workers, camera_free=self.camera_free_worker)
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
            self.backend = LiberoRollouts(env, self.worker)
        self.controller = MPPI(self.backend, self.config, allow_provisional=self.allow_provisional)
        self.preflight = None
        self.reference_hold_actions = {}

    def act(self, env, obs):
        from phase_mppi.environment.cases import read_world_state
        from phase_mppi.heightmaps import build_map, refresh_map

        tick = perf_counter()
        if self.index:
            self.world = read_world_state(env, obs, self.world.case, self.world.reset_hash)
        state = self.observer.observe(env, self.world, self.index, self.last_action, self.last_time)
        self.phase = self.fsm.update(state, self.phase, self.reference)
        phase = self.phase.phase.value
        timings = {"fsm": perf_counter() - tick}
        aligned = self.phase.alignment
        settings = self.config.for_phase(self.phase.phase)
        planning = dict(backend="mujoco", rollout_workers=self.rollout_workers,
                        samples=settings.samples, horizon=settings.horizon,
                        usable_horizon=aligned.usable_horizon, reference_segment=aligned.segment,
                        reference_cursor=aligned.cursor, alignment_reason=aligned.reason,
                        recorded_horizon=aligned.usable_horizon, preflight=self.preflight,
                        reference_hold_actions=self.reference_hold_actions.copy())
        if not self.phase.planning_allowed:
            reason = self.phase.planning_reason
            if reason in ("fallback_required", "failed", "unsupported", "invalid_input"):
                reason = self.phase.decision.reason
            return Decision(None, reason, timings_s=timings, phase=phase, planning=planning)
        tick = perf_counter()
        self.height_map = (build_map(self.world.scene, self.task) if self.height_map is None else
                           refresh_map(self.height_map, self.world.scene, self.task)[0])
        timings["map"] = perf_counter() - tick
        counters = {}
        tick = perf_counter()
        if self.preflight is None:
            start = min(aligned.cursor, aligned.segment[1] - 1)
            end = min(start + 3, aligned.segment[1])
            self.preflight = self.backend.preflight(state, self.reference.actions[start:end])
            counters = {"candidates": self.preflight["candidate_sequences"],
                        "simulated_steps": self.preflight["simulator_steps"]}
        action, report = self.controller.act(state, self.reference, self.phase, self.height_map)
        timings["planning"] = perf_counter() - tick
        if self.on_plan is not None:
            self.on_plan(self.phase, self.height_map, report)
        counters["candidates"] = counters.get("candidates", 0) + report["candidate_sequences"]
        counters["simulated_steps"] = counters.get("simulated_steps", 0) + report["simulator_steps"]
        planning.update(usable_horizon=report["horizon"], preflight=self.preflight,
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
        self.index += 1
        self.last_action, self.last_time = action, state.time_s
        return Decision(action, report["reason"], timings, counters, phase, planning)

    def finish(self):
        try:
            if self.worker is not None:
                self.worker.close()
            elif self.backend is not None:
                self.backend.close()
        finally:
            self.worker = self.backend = None
