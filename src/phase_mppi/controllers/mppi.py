"""One readable projected MPPI update around a phase-aligned VLA reference."""

from copy import deepcopy
from time import perf_counter

import numpy as np

from phase_mppi.controllers.config import MPPIConfig
from phase_mppi.controllers.costs import trajectory_costs
from phase_mppi.controllers.rollouts import RolloutBatch
from phase_mppi.heightmaps import HeightMap
from phase_mppi.phases import NominalReference, Phase, PhaseObservation, PhaseOutput, PhaseStatus
from phase_mppi.phases.contracts import content_hash, nominal_case

TRANSLATIONS = ("dx", "dy", "dz")


def softmin_weights(costs, temperature):
    """Ignore invalid candidates; return all zeros when none can be used."""
    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 1 or not len(costs):
        raise ValueError("costs must be a nonempty vector")
    if isinstance(temperature, bool) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    valid = np.isfinite(costs)
    weights = np.zeros_like(costs)
    if valid.any():
        with np.errstate(over="ignore", under="ignore"):
            weights[valid] = np.exp(-(costs[valid] - costs[valid].min()) / temperature)
        weights /= weights.sum()  # At least one exp(0) exists, even for extreme costs.
    return weights


def _json_numbers(values):
    return [float(value) if np.isfinite(value) else None for value in values]


class MPPI:
    """Plan one action; the caller executes it and supplies a fresh phase/map.

    ``rollout(state, sequences)`` is the only prediction dependency. It must not
    mutate the real episode or the live FSM. Reset at every environment reset.
    """

    def __init__(self, rollout, config=None, *, allow_provisional=False):
        self.config = config or MPPIConfig()
        if not callable(rollout) or not isinstance(self.config, MPPIConfig):
            raise ValueError("MPPI requires a callable rollout backend and MPPIConfig")
        if type(allow_provisional) is not bool:
            raise ValueError("allow_provisional must be explicit boolean policy")
        self.rollout = rollout
        self.allow_provisional = allow_provisional
        self.reset()

    def reset(self):
        """Clear corrections, previous action and cached result; reseed for repeatability."""
        self.rng = np.random.default_rng(self.config.seed)
        self._identity = self._cache = self._fingerprint = self._previous_action = None
        self._last_index = -1
        self._hold_start = None
        self._clear_warm_start()

    def _clear_warm_start(self):
        self._residual = self._warm_key = self._next_cursor = None

    def _finish(self, state, fingerprint, action, diagnostics, started):
        diagnostics["planning_seconds"] = perf_counter() - started
        self._last_index, self._fingerprint = state.state_index, fingerprint
        self._previous_action = None if action is None else action.copy()
        self._cache = (None if action is None else action.copy(), deepcopy(diagnostics))
        return action, diagnostics

    def act(self, state, nominal_ref, phase_output, height_map, *, previous_action=None):
        """Return ``(action_or_None, diagnostics)`` using the portable phase contract.

        None means do not step: completion, recovery, unsupported operation or no
        permitted reference. All-invalid candidate costs instead return a bounded
        nominal action with an explicit fallback status for the driver to handle.
        """
        started = perf_counter()
        if not isinstance(state, PhaseObservation) or not isinstance(phase_output, PhaseOutput):
            raise ValueError("MPPI consumes PhaseObservation and the agreed PhaseOutput")
        if state != phase_output.observation:
            raise ValueError("phase output does not describe the current observation")
        context = phase_output.next_context
        if context.case != state.case or context.reset_hash != state.reset_hash:
            raise ValueError("phase context belongs to a different episode/reset")
        reference_hash = None if nominal_ref is None else content_hash(nominal_ref)
        identity = (state.case, state.reset_hash, context.config_hash, reference_hash,
                    self.config.sha256)
        if self._identity is not None and self._identity != identity:
            raise ValueError("episode/reset/config/reference changed; call MPPI.reset()")
        if state.state_index < self._last_index:
            raise ValueError("state index moved backwards; call MPPI.reset()")
        fingerprint = content_hash((state, phase_output.decision, phase_output.alignment,
            phase_output.action_mask, phase_output.planning_allowed, phase_output.planning_reason,
            previous_action if previous_action is None else np.asarray(previous_action).tolist(),
            None if height_map is None else (dict(height_map.source), height_map.config.config_sha256,
                height_map.task_id, dict(height_map.roles), height_map.fidelity)))
        if state.state_index == self._last_index:
            if fingerprint != self._fingerprint:
                raise ValueError("same state index has different planning inputs")
            return deepcopy(self._cache)
        self._identity = identity
        diagnostics = dict(status="stopped", reason=phase_output.planning_reason,
            phase=phase_output.phase.value, case=state.case.to_dict(), reset_hash=state.reset_hash,
            config_sha256=self.config.sha256, phase_config_sha256=context.config_hash,
            reference_status=phase_output.reference_status,
            benchmark_eligible=phase_output.benchmark_eligible,
            samples=0, horizon=0, candidate_sequences=0, simulator_steps=0, surrogate_steps=0,
            step_unit="environment control steps",
            backend=None, active_coordinates=[], clipping_fraction=0.0,
            effective_sample_size=0.0, warm_start_used=False, reference_mode="recorded",
            reference_padding_steps=0)
        if state.official_success or not phase_output.planning_allowed:
            self._clear_warm_start()
            if state.official_success:
                diagnostics["reason"] = "native_task_complete"
            return self._finish(state, fingerprint, None, diagnostics, started)
        if (phase_output.decision.status != PhaseStatus.RUNNING or not phase_output.decision.planning_allowed
                or phase_output.phase.value in ("START", "RECOVER", "DONE")):
            raise ValueError("nonplanning phase/status cannot authorize MPPI")
        if not isinstance(nominal_ref, NominalReference):
            raise ValueError("planning requires the registered portable NominalReference")
        if (nominal_case(state.case) != nominal_ref.case or state.controller != nominal_ref.controller
                or context.reference_hash != reference_hash
                or phase_output.reference_status != nominal_ref.validation_status):
            raise ValueError("reference identity/controller/status disagrees with phase output")
        if nominal_ref.validation_status == "provisional" and not self.allow_provisional:
            raise ValueError("provisional reference requires explicit development opt-in")
        if phase_output.target_pose is None:
            raise ValueError("planning requires a live world target")
        if (phase_output.phase.value in ("LIFT", "TRANSPORT", "PLACE")
                and phase_output.decision.held_object is None):
            raise ValueError("held phases require confirmed carried-object geometry")
        if not isinstance(height_map, HeightMap) or height_map.frame != "world":
            raise ValueError("planning requires the current world-frame HeightMap")
        if (height_map.task_id != state.case.task_id
                or any(height_map.roles[role] != state.roles[role] for role in ("bowl", "plate"))
                or height_map.source["case"] not in (None, state.case.to_dict())):
            raise ValueError("height map belongs to a different case or target object")
        aligned = phase_output.alignment
        if (aligned.segment is None or aligned.cursor is None
                or aligned.segment[1] > len(nominal_ref.actions)):
            raise ValueError("planning requires an available, bounded reference horizon")
        config = self.config.for_phase(phase_output.phase)
        _, stop = aligned.segment
        exhausted = not aligned.usable_horizon
        grasp_verification = phase_output.phase == Phase.GRASP
        release_phase = phase_output.phase == Phase.RELEASE
        guards = phase_output.decision.guard_metrics
        seating = exhausted and release_phase and guards.get("release_seat_target_z_m") is not None
        pad_budget = (config.reference_hold_steps.get(phase_output.phase.value, 0)
                      if exhausted or not (grasp_verification or release_phase) else 0)
        hold_gripper = (nominal_ref.hold_gripper_command(phase_output.phase, aligned.segment)
                        if pad_budget and aligned.cursor + aligned.usable_horizon == stop else None)
        if hold_gripper is None:
            pad_budget = 0
        elif seating:
            hold_gripper = 1.0
        if exhausted:
            if not pad_budget or phase_output.planning_reason != "reference_hold":
                raise ValueError("zero recorded horizon requires explicit reference hold permission")
            hold_key = (phase_output.phase, aligned.segment)
            if self._hold_start is None or self._hold_start[0] != hold_key:
                self._hold_start = (hold_key, state.state_index)
            pad_budget = max(0, pad_budget - (state.state_index - self._hold_start[1]))
            diagnostics["reference_mode"] = "neutral_hold"
            if not pad_budget:
                self._clear_warm_start()
                diagnostics["reason"] = "reference_hold_limit"
                return self._finish(state, fingerprint, None, diagnostics, started)
        else:
            self._hold_start = None
        h = min(config.horizon, aligned.usable_horizon + pad_budget)
        n_recorded = min(h, aligned.usable_horizon)
        low, high = np.asarray(state.controller.low), np.asarray(state.controller.high)
        nominal = np.zeros((h, 7), dtype=float)
        if n_recorded:
            nominal[:n_recorded] = nominal_ref.actions[aligned.cursor:aligned.cursor+n_recorded]
        if n_recorded < h:
            # The prior halts relative translation and rotation. Carry the last same-phase
            # gripper command rather than borrowing a close/open from the next phase.
            grip = state.controller.order.index("gripper")
            nominal[n_recorded:, grip] = hold_gripper
            if np.any(nominal[n_recorded:] < low) or np.any(nominal[n_recorded:] > high):
                raise ValueError("controller bounds do not admit a neutral arm action")
            diagnostics["reference_padding_steps"] = h - n_recorded
            if not exhausted:
                diagnostics["reference_mode"] = "recorded_with_hold_padding"
        mask = np.array(phase_output.action_mask, dtype=bool)
        proposal_low, proposal_high = low, high
        if exhausted and release_phase:
            dz = state.controller.order.index("dz")
            if phase_output.decision.held_object is None:
                raise ValueError("release continuation requires the held bowl geometry")
            if seating:
                if tuple(np.flatnonzero(mask)) != (dz,) or guards.get("possession_evidence") is not True:
                    raise ValueError("seating requires possession evidence and a Z-only mask")
                proposal_low, proposal_high = low.copy(), high.copy()
                proposal_low[dz] = max(low[dz], -.15)
                proposal_high[dz] = min(high[dz], 0)
            elif mask.any() or guards.get("release_supported") is not True:
                raise ValueError("opening requires live plate support and a zero mask")
        if exhausted and grasp_verification:
            dz = state.controller.order.index("dz")
            if tuple(np.flatnonzero(mask)) != (dz,) or guards.get("grasp_evidence") is not True:
                raise ValueError("grasp verification requires live contact and a Z-only mask")
            proposal_low = low.copy()
            proposal_low[dz] = max(0, proposal_low[dz])
        sigma = np.array([config.noise_std[TRANSLATIONS.index(name)] if name in TRANSLATIONS
                          else 0.0 for name in state.controller.order])
        if any(mask[i] for i, name in enumerate(state.controller.order) if name not in TRANSLATIONS):
            raise ValueError("phase-adaptive MPPI preserves nominal rotation and gripper")
        active = np.flatnonzero(mask & (sigma > 0))
        warm_key = (phase_output.phase, aligned.segment, tuple(mask))
        reuse = (self._warm_key == warm_key and self._next_cursor == aligned.cursor
                 and state.state_index == self._last_index + 1)
        residual = np.zeros_like(nominal)
        if reuse:
            length = min(h, len(self._residual))
            residual[:length] = self._residual[:length]
        center = np.clip(nominal + residual * mask, proposal_low, proposal_high)
        center[:, ~mask] = nominal[:, ~mask]
        previous = previous_action
        if previous is None:
            previous = (self._previous_action if state.state_index == self._last_index + 1
                        and self._previous_action is not None else nominal[0])
        previous = np.asarray(previous, dtype=float)
        if (previous.shape != (7,) or not np.all(np.isfinite(previous))
                or np.any(previous < low) or np.any(previous > high)):
            raise ValueError("previous_action must be an executable seven-coordinate action")
        diagnostics.update(horizon=h, reference_cursor=aligned.cursor,
            reference_sha256=nominal_ref.trajectory_sha256, nominal_action=nominal[0].tolist(),
            temperature=config.temperature, warm_start_used=bool(reuse),
            active_coordinates=[state.controller.order[i] for i in active],
            noise_variances=(sigma[active]**2).tolist())
        if not len(active):
            self._clear_warm_start()
            diagnostics.update(status="nominal", reason="no_active_perturbations", delta_action=[0.0]*7)
            return self._finish(state, fingerprint, nominal[0].copy(), diagnostics, started)

        # Preserve candidate 0 = unmodified VLA and candidate 1 = warm proposal.
        candidates = np.broadcast_to(nominal, (config.samples, h, 7)).copy()
        noise = self.rng.normal(size=(config.samples, h, len(active))) * sigma[active]
        proposed = center[:, active] + noise
        bounded = np.clip(proposed, proposal_low[active], proposal_high[active])
        candidates[:, :, active] = bounded
        candidates[0] = nominal
        if config.samples > 1:
            candidates[1] = center
        diagnostics["clipping_fraction"] = (float(np.mean(proposed[2:] != bounded[2:]))
                                             if config.samples > 2 else 0.0)
        candidates.setflags(write=False)
        tick = perf_counter()
        try:
            rollouts = self.rollout(state, candidates)
            if not isinstance(rollouts, RolloutBatch):
                raise ValueError("rollout backend must return RolloutBatch")
            costs, terms, exact_required = trajectory_costs(
                rollouts, candidates, nominal, previous, phase_output, height_map, config)
        except Exception:
            self._clear_warm_start()
            raise  # Backend/schema errors are visible; they are not task failures.
        diagnostics["rollout_and_cost_seconds"] = perf_counter() - tick
        # Gaussian proposal-to-nominal-prior correction, up to a candidate-independent
        # constant. Bounds and the two deterministic candidates make this projected
        # update an approximation; see the controller guide for the exact convention.
        correction = config.temperature * np.sum(
            (center[:, active] - nominal[:, active]) / sigma[active]**2
            * (candidates[:, :, active] - center[:, active]), axis=(1, 2))
        terms["importance"] = correction
        scores = costs + correction
        weights = softmin_weights(scores, config.temperature)
        diagnostics.update(samples=config.samples, candidate_sequences=config.samples,
            backend=rollouts.backend, simulator_steps=(int(rollouts.lengths.sum())
                if rollouts.backend == "mujoco" else 0),
            surrogate_steps=(int(rollouts.lengths.sum()) if rollouts.backend == "surrogate" else 0),
            costs=_json_numbers(costs), scores=_json_numbers(scores), weights=weights.tolist(),
            cost_terms={name: _json_numbers(value) for name, value in terms.items()},
            exact_check_required=exact_required.tolist(), valid_candidates=int(np.isfinite(scores).sum()),
            effective_sample_size=float(1 / np.sum(weights**2)) if weights.any() else 0.0)
        if not weights.any():
            self._clear_warm_start()
            diagnostics.update(status="fallback", reason="all_candidates_invalid", delta_action=[0.0]*7)
            return self._finish(state, fingerprint, nominal[0].copy(), diagnostics, started)
        updated = center + np.einsum("k,khd->hd", weights, candidates - center)
        updated = np.clip(updated, proposal_low, proposal_high)
        updated[:, ~mask] = nominal[:, ~mask]
        correction = updated - nominal
        # Execute-prefix length is one. A changed phase/segment/cursor discards this
        # warm start on the next call; never repeat a final nonzero action as padding.
        self._residual = np.vstack((correction[1:], np.zeros((1, 7))))
        self._warm_key, self._next_cursor = warm_key, aligned.cursor + (not exhausted)
        diagnostics.update(status="optimized", reason="ready",
            delta_action=correction[0].tolist(), best_cost=float(costs[np.isfinite(costs)].min()))
        return self._finish(state, fingerprint, updated[0].copy(), diagnostics, started)
