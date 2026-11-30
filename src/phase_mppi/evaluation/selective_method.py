"""Experimental execution adapter for the phase adaptation gate."""

from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from phase_mppi.controllers.config import NOISE_AXES
from phase_mppi.controllers.simulator import ProbeContacts
from phase_mppi.evaluation.adaptation_gate import (
    CARRYING, MOTION, MPPI_ACTIVE, REFERENCE_ONLY, PhaseAdaptationGate, guarded_prefix,
    load_gate_config,
)
from phase_mppi.evaluation.methods import REPO, Decision
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI
from phase_mppi.phases import Phase

SELECTIVE_METHOD = "selective_phase_adaptive_mppi"
DEFAULT_GATE_CONFIG = REPO / "configs/mppi/selective.json"


class SelectivePhaseAdaptiveMPPI(PhaseAdaptiveMPPI):
    name = SELECTIVE_METHOD

    def __init__(self, run_id, *, gate_config_path=None, **kwargs):
        super().__init__(run_id, **kwargs)
        self.gate_config, self.gate_config_sha256 = load_gate_config(
            Path(gate_config_path or DEFAULT_GATE_CONFIG))
        self.gate = None

    def identity(self):
        return dict(super().identity(), gate_config=asdict(self.gate_config),
                    gate_config_sha256=self.gate_config_sha256)

    def start(self, env, case, world, obs):
        self.gate = None
        super().start(env, case, world, obs)
        if self.gate_config.enabled:
            self.gate = PhaseAdaptationGate(self.gate_config, self.source, profile_timing=self.profile_timing)
            self._occurrences, self._current = [], None
            self._map_index = None

    def _pickup_action(self):
        if self.gate is not None:
            self._begin_phase()
            if self.phase.phase in MOTION:
                # Generalize the provisional pickup shortcut to measured evidence.
                return None
        return super()._pickup_action()

    def _begin_phase(self):
        phase, state = self.phase.phase, self.phase.observation
        if self._current is not None:
            previous = self._current["phase"]
            if phase == previous:
                return
            status = "recovering" if phase == Phase.RECOVER else (
                "recovered" if previous == Phase.RECOVER else
                "failed" if phase == Phase.DONE and not state.official_success else "completed")
            self._end_phase(state.state_index, self._step_started, status, self.phase.decision.reason)
        self.gate.reset(state.state_index)
        self._phase_started = self._step_started
        self._current = dict(
            phase=phase.value, occurrence=len(self._occurrences) + 1,
            start_step=state.state_index, eligible=False, initial_decision=None,
            activation_step=None, activation_reasons=[], activation_measurements={},
            reference_steps=0, mppi_steps=0, guarded_steps=0,
            detector_rollouts=0, detector_simulated_steps=0, mppi_planning_calls=0,
            mppi_candidate_rollouts=0, mppi_simulated_steps=0, preflight_rollouts=0,
            preflight_simulated_steps=0, reused_reference_anchors=0,
            detection_s=0.0, detector_geometry_s=0.0, detector_reference_comparison_s=0.0,
            detector_prediction_s=0.0, detector_prediction_checks_s=0.0, detector_preflight_s=0.0,
            mppi_planning_s=0.0, map_s=0.0)
        if self.gate_config.diagnostics == "steps":
            self._current["detector_events"] = []
        self._occurrences.append(self._current)

    def _end_phase(self, index, now, status, reason):
        row = self._current
        row.update(end_step=index, wall_s=now - self._phase_started, status=status, reason=reason)
        if row["initial_decision"] is None:
            row["initial_decision"] = "guarded"

    def _refresh_map(self, state):
        if self.gate is None or self._map_index != state.state_index:
            super()._refresh_map(state)
            self._map_index = state.state_index

    def _ensure_preflight(self, state):
        counts = super()._ensure_preflight(state)
        if self.gate is not None and counts:
            self._current["preflight_rollouts"] += counts["candidates"]
            self._current["preflight_simulated_steps"] += counts["simulated_steps"]
        return counts

    def _probe_contacts(self):
        _, excluded = self.world.scene.layer_geoms()
        observer, phase = self.observer, self.phase.phase
        targets = []
        if phase != Phase.MOVE_ABOVE:
            targets.extend(observer.fingers)
        if phase == Phase.LIFT:
            targets.append(observer.support)
        if phase == Phase.PLACE:
            targets.append(observer.plate)
        allowed = frozenset(tuple(sorted((a, b))) for a in observer.bowl
                            for group in targets for b in group)
        return ProbeContacts(frozenset(excluded["robot"]), frozenset(observer.bowl),
                             tuple(map(frozenset, observer.fingers)), frozenset(excluded["plane"]),
                             allowed, phase in CARRYING, self.gate_config.contact_penetration_m)

    def _before_plan(self, state, timings, planning):
        if self.gate is None:
            return None
        if (self.gate_config.skip_zero_mask_map and not any(self.phase.action_mask)
                and self.phase.phase in (Phase.GRASP, Phase.RELEASE, Phase.RETREAT)
                and self.phase.alignment.usable_horizon):
            # The controller's zero-mask path returns exactly this aligned action.
            # The base driver still handles vetoes, missing references and recovery.
            action = np.asarray(self.reference.actions[self.phase.alignment.cursor], dtype=float)
            self.controller._clear_warm_start()
            self._advance(action, state)
            horizon = min(self.phase.alignment.usable_horizon, planning["horizon"])
            planning.update(reference_mode="recorded", preflight=self.preflight, usable_horizon=horizon)
            self._emit_plan(dict(status="nominal", reason="no_active_perturbations",
                                 samples=0, horizon=horizon, effective_sample_size=0,
                                 reference_mode="recorded", nominal_action=action.tolist()))
            return Decision(action, "no_active_perturbations", timings_s=timings,
                            phase=self.phase.phase.value, planning=planning)
        if self.phase.phase not in MOTION:
            return None
        noise = self.config.for_phase(self.phase.phase).noise_std
        if not any(allowed and name in NOISE_AXES and noise[NOISE_AXES.index(name)] > 0
                   for name, allowed in zip(state.controller.order, self.phase.action_mask)):
            return None
        row, cfg = self._current, self.gate_config
        row["eligible"] = True
        if self.gate.mode == MPPI_ACTIVE:
            self._execution_mode = MPPI_ACTIVE
            return None
        tick = perf_counter()
        actions, blocked = guarded_prefix(self.phase, self.reference, cfg.prediction_horizon)
        reasons, measurements, probe = self.gate.inspect(self.phase, self.world, actions, blocked)
        if self.profile_timing:
            comparison = self.gate.reference_comparison_s
            row["detector_reference_comparison_s"] += comparison
            row["detector_geometry_s"] += perf_counter() - tick - comparison
        if probe:
            map_tick = perf_counter()
            self._refresh_map(state)
            timings["map"] = perf_counter() - map_tick
            preflight_tick = perf_counter()
            self._probe_counts = self._ensure_preflight(state)
            if self._probe_counts:
                row["detector_preflight_s"] += perf_counter() - preflight_tick
            prediction_tick = perf_counter()
            prediction = self.backend.probe_reference(state, actions, self._probe_contacts())
            row["detector_prediction_s"] += perf_counter() - prediction_tick
            length = int(prediction.lengths[0])
            row["detector_rollouts"] += 1
            row["detector_simulated_steps"] += length
            self._probe_counts["candidates"] = self._probe_counts.get("candidates", 0) + 1
            self._probe_counts["simulated_steps"] = self._probe_counts.get("simulated_steps", 0) + length
            checks_tick = perf_counter()
            reasons, predicted = self.gate.assess_prediction(self.phase, prediction, self.height_map)
            row["detector_prediction_checks_s"] += perf_counter() - checks_tick
            measurements.update(predicted)
            if reasons:
                self._prediction = (state, actions, prediction)
        row["detection_s"] += perf_counter() - tick - timings.get("map", 0.0)
        if "detector_events" in row:
            row["detector_events"].append(dict(step=state.state_index, probe=probe,
                                                reasons=reasons, measurements=measurements))
        exhausted_stop = reasons == ["reference_exhausted"] and cfg.reference_exhaustion == "stop"
        if row["initial_decision"] is None:
            row["initial_decision"] = "stop" if exhausted_stop else MPPI_ACTIVE if reasons else REFERENCE_ONLY
            row["initial_measurements"] = measurements
        if reasons:
            if exhausted_stop:
                self._emit_plan(dict(status="stopped", reason="selective_reference_exhausted",
                                     samples=0, horizon=0, effective_sample_size=0,
                                     reference_mode="recorded"))
                return Decision(None, "selective_reference_exhausted", timings_s=timings,
                                phase=self.phase.phase.value, planning=planning)
            self.gate.activate()
            row.update(activation_step=state.state_index, activation_reasons=reasons,
                       activation_measurements=measurements)
            self.controller._clear_warm_start()
            self._execution_mode = MPPI_ACTIVE
            return None
        action = actions[0].copy()
        self._execution_mode = REFERENCE_ONLY
        self._advance(action, state)
        planning.update(reference_mode="guarded_reference", preflight=self.preflight)
        self._emit_plan(dict(status="nominal", reason="selective_reference_only",
                             samples=0, horizon=0, effective_sample_size=0,
                             nominal_action=action.tolist(), reference_mode="guarded_reference"))
        return Decision(action, "selective_reference_only", timings_s=timings,
                        phase=self.phase.phase.value, planning=planning)

    def _plan(self, state):
        if self.gate is None:
            return super()._plan(state)
        return self.controller.act(state, self.reference, self.phase, self.height_map,
                                   previous_action=self.last_action, reference_prediction=self._prediction)

    def _emit_plan(self, report):
        if self.gate is not None and self._current is not None:
            row = self._current
            if self._execution_mode == MPPI_ACTIVE:
                row["mppi_planning_calls"] += 1
                row["mppi_candidate_rollouts"] += report["candidate_sequences"]
                row["mppi_simulated_steps"] += report["simulator_steps"]
                row["reused_reference_anchors"] += int(report.get("reused_reference_anchor", False))
            report = dict(report, selective=dict(
                mode=self._execution_mode, occurrence=row["occurrence"],
                activation_step=row["activation_step"], reasons=row["activation_reasons"],
                map_current=self._map_index == self.phase.observation.state_index))
        super()._emit_plan(report)

    def act(self, env, obs):
        if self.gate is None:
            return super().act(env, obs)
        self._step_started = perf_counter()
        self._prediction, self._probe_counts = None, {}
        self._execution_mode = "guarded"
        try:
            decision = super().act(env, obs)
        finally:
            self._prediction = None
        row = self._current
        row["map_s"] += decision.timings_s.get("map", 0.0)
        if self._execution_mode == MPPI_ACTIVE:
            row["mppi_planning_s"] += decision.timings_s["planning"]
        counters = decision.counters.copy()
        for name, value in self._probe_counts.items():
            counters[name] = counters.get(name, 0) + value
        return replace(decision, counters=counters)

    def record_execution(self):
        if self.gate is not None:
            counts = {REFERENCE_ONLY: "reference_steps", MPPI_ACTIVE: "mppi_steps", "guarded": "guarded_steps"}
            self._current[counts[self._execution_mode]] += 1

    def finish(self):
        self._execution_finished = perf_counter()
        super().finish()

    def trial_diagnostics(self, record):
        diagnostics = super().trial_diagnostics(record)
        if self.gate is None or not self._occurrences:
            return diagnostics
        status = record["status"]
        reason = record["reason"] or record["end_reason"]
        last = self._current
        self._end_phase(record["steps"], self._execution_finished, status, reason)
        totals = {key: sum(row[key] for row in self._occurrences) for key in (
            "reference_steps", "mppi_steps", "guarded_steps", "detector_rollouts",
            "detector_simulated_steps", "mppi_planning_calls", "mppi_candidate_rollouts",
            "mppi_simulated_steps", "preflight_rollouts", "preflight_simulated_steps",
            "reused_reference_anchors", "detection_s", "detector_geometry_s",
            "detector_reference_comparison_s", "detector_prediction_s", "detector_prediction_checks_s",
            "detector_preflight_s", "mppi_planning_s", "map_s")}
        eligible = sum(row["eligible"] for row in self._occurrences)
        activated = sum(row["activation_step"] is not None for row in self._occurrences)
        steps = totals["reference_steps"] + totals["mppi_steps"]
        diagnostics["selective"] = dict(
            schema_version=1, thresholds=asdict(self.gate_config), phases=self._occurrences,
            eligible_phases=eligible, activated_phases=activated,
            activated_phase_percent=100 * activated / eligible if eligible else None,
            mppi_step_percent=100 * totals["mppi_steps"] / steps if steps else None,
            terminal_phase=last["phase"], termination_reason=reason, **totals)
        return diagnostics
