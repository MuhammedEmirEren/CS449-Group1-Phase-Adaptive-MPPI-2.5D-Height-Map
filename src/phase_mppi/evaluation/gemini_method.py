"""An alternative selector; the selective execution adapter and live FSM are unchanged."""

from dataclasses import asdict
from time import perf_counter

import numpy as np

from phase_mppi.evaluation.adaptation_gate import PhaseAdaptationGate, _error, _objective
from phase_mppi.evaluation.gemini_decision import DEV_CONFIG, METHOD, READINESS, SelectorFailure, load_selector, query
from phase_mppi.evaluation.ledger import finite
from phase_mppi.phases.contracts import Phase
from phase_mppi.evaluation.selective_method import SelectivePhaseAdaptiveMPPI
from phase_mppi.evaluation.transition_readiness import readiness_due

OBJECTIVES = dict(MOVE_ABOVE="Center above the live bowl before descending.",
                  APPROACH="Reach a centered grasp at the correct height.",
                  LIFT="Lift clear of the support while maintaining possession.",
                  TRANSPORT="Carry the bowl above the live plate before descending.",
                  PLACE="Lower the centered bowl into the release height band.")
LIVE_VETOES = {"descent_outside_live_alignment", "reference_exhausted", "repeated_unexpected_live_contact"}
# LIFT has no goal band: it lasts until the bowl clears its support, and running out of recorded
# lift is itself a live veto (reference_exhausted). A zero "band" would make any projected
# shortfall read as a miss, so LIFT reports the height still needed instead.
LIFT_HANDOVER = ("LIFT has no goal band: it continues until the bowl clears its support. If the recorded lift "
                 "runs out first, a mandatory safeguard hands control to MPPI at that moment, so a height "
                 "shortfall at the end of the recorded lift does not by itself require earlier correction.")
PROBE_VETOES = {"reference_prediction_failed", "predicted_clearance_violation", "predicted_unexpected_contact",
                "predicted_possession_loss", "place_predicted_penetration"}


class GeminiGate(PhaseAdaptationGate):
    def __init__(self, config, source, selector, request, **kwargs):
        self.selector, self.request = selector, request
        super().__init__(config, source, **kwargs)

    def reset(self, index=0):
        super().reset(index)
        self.events = []
        self.last_query = None
        self.queried_handoff = False
        # fallback: this step's decision comes from the full rule detector.
        # degraded: the last query failed, so rules decide until a query succeeds.
        self.fallback = self.degraded = False

    def replay_projection(self, output):
        """Where the remaining recorded motion would leave the live end effector."""
        alignment = output.alignment
        if self.source is None or alignment.cursor is None:
            return {}
        ee = self.source.trace.arrays["ee_xyz"]
        end = min(alignment.cursor + alignment.usable_horizon, len(ee) - 1)
        projected = np.asarray(output.observation.ee_pose.xyz) + ee[end] - ee[alignment.cursor]
        axes, band = _objective(output, self.config)
        error = float(_error(projected, np.asarray(output.target_pose.xyz), axes, output.phase))
        if output.phase == Phase.LIFT:
            return dict(replay_end_lift_shortfall_m=error)
        return dict(replay_end_error_m=error, replay_end_margin_m=float(band) - error)

    def packet(self, output, measures, near):
        delta = np.subtract(output.observation.ee_pose.xyz, output.target_pose.xyz)
        packet = dict(phase=output.phase.value, phase_step=output.observation.state_index - self.entry_index,
                      near_handoff=near, xy_error_m=float(np.linalg.norm(delta[:2])),
                      z_above_target_m=float(delta[2]), **{key: measures[key] for key in (
                          "remaining_reference_steps", "goal_error_m", "goal_band_m", "progress_window_gain_m",
                          "reference_deviation_m") if key in measures}, **self.replay_projection(output))
        if self.selector.measurements == "phase_specific":
            packet.update(measures, objective=OBJECTIVES[output.phase], progress_samples=len(self.errors))
        if output.phase == Phase.LIFT:
            packet.pop("goal_band_m", None)
            packet["lift_rule"] = LIFT_HANDOVER
            guards = output.decision.guard_metrics
            packet["physical_guards"] = {key: guards[key] for key in (
                "grasp_xy_error_m", "grasp_height_error_m", "finger_contacts", "native_grasped", "support_clearance_m",
                "placement_xy_error_m", "plate_gap_m", "release_xy_limit_m", "placement_height_ready") if key in guards}
        return finite(packet)

    def _check_due(self, rules, now):
        # Rule evidence on a replay step buys a reference preview, at most as often as the rule detector would.
        return bool(rules) and (self.last_probe is None
                                or now - self.last_probe >= self.config.prediction_min_interval_steps)

    def inspect(self, output, world, actions, blocked):
        # Keep observation history current so a fallback uses the real detector, including its probe.
        rules, measurements, probe = super().inspect(output, world, actions, blocked)
        self.fallback = False
        vetoes = [reason for reason in rules if reason in LIVE_VETOES]
        if vetoes:
            return vetoes, measurements, False
        now = output.observation.state_index
        near = readiness_due(output, self.config.prediction_horizon)
        since = None if self.last_query is None else now - self.last_query
        reason = ("phase_entry" if since is None else
                  "retry" if self.degraded and since >= self.selector.fallback_retry_steps else
                  "handoff" if near and self.selector.query_at_handoff and not self.queried_handoff else
                  "periodic" if self.selector.interval_steps and since >= self.selector.interval_steps
                  else None)
        if reason is None:
            if self.degraded:
                self.fallback = True
                return rules, measurements, probe
            return [], measurements, probe or self._check_due(rules, now)
        self.last_query = now
        self.queried_handoff |= near
        packet = self.packet(output, measurements, near)
        event = dict(step=now, trigger=reason, input=packet, fallback=False, adaptation_score=None)
        tick = perf_counter()
        try:
            event.update(self.request(self.selector, packet))
        except SelectorFailure as error:
            self.fallback = self.degraded = True
            event.update(fallback=True, reason=str(error), attempts=getattr(error, "attempts", 1),
                         rule_reasons=rules)
            return rules, measurements, probe
        finally:
            event["latency_s"] = perf_counter() - tick
            self.events.append(event)
        self.degraded = False
        if event["adaptation_score"] >= self.selector.threshold:
            return ["gemini_threshold"], measurements, False
        # The original detector skips its physical preview when it would immediately
        # activate. If Gemini elects to replay instead, still check that prefix.
        return [], measurements, probe or bool(rules)

    def assess_prediction(self, output, prediction, height_map):
        rules, measurements = super().assess_prediction(output, prediction, height_map)
        if self.fallback:
            if self.events and self.events[-1]["step"] == output.observation.state_index:
                self.events[-1]["rule_reasons"] = rules
            return rules, measurements
        return [reason for reason in rules if reason in PROBE_VETOES], measurements


class GeminiDecisionMPPI(SelectivePhaseAdaptiveMPPI):
    name = METHOD

    def __init__(self, run_id, *, selector_path=DEV_CONFIG, request=query, **kwargs):
        super().__init__(run_id, gate_config_path=READINESS, **kwargs)
        self.selector, self.selector_sha = load_selector(selector_path)
        self.request = request

    def identity(self):
        return dict(super().identity(), selector=asdict(self.selector), selector_sha256=self.selector_sha)

    def start(self, env, case, world, obs):
        super().start(env, case, world, obs)
        self.gate = GeminiGate(self.gate_config, self.source, self.selector, self.request,
                               profile_timing=self.profile_timing)

    def _begin_phase(self):
        super()._begin_phase()
        self._current["gemini_queries"] = self.gate.events
        self._current.setdefault("gemini_fallback_steps", 0)

    def _before_plan(self, state, timings, planning):
        if self.gate is not None:
            self.gate.fallback = False
        result = super()._before_plan(state, timings, planning)
        if self.gate is not None and self.gate.fallback:
            self._current["gemini_fallback_steps"] += 1
        return result

    def trial_diagnostics(self, record):
        result = super().trial_diagnostics(record)
        phases = result.get("selective", {}).get("phases", [])
        events = [e for phase in phases for e in phase["gemini_queries"]]
        result["gemini"] = dict(queries=len(events), fallbacks=sum(e["fallback"] for e in events),
                                fallback_steps=sum(phase.get("gemini_fallback_steps", 0) for phase in phases),
                                attempts=sum(e.get("attempts", 1) for e in events),
                                input_tokens=sum(e.get("input_tokens") or 0 for e in events),
                                latency_s=sum(e["latency_s"] for e in events), threshold=self.selector.threshold,
                                model_versions=sorted({e["model_version"] for e in events if not e["fallback"]}))
        return result
