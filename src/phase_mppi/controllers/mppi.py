"""One readable projected MPPI update around a phase-aligned VLA reference."""

from copy import deepcopy
from time import perf_counter

import numpy as np

from phase_mppi.controllers.config import MPPIConfig, NOISE_AXES
from phase_mppi.controllers.costs import trajectory_costs
from phase_mppi.controllers.rollouts import RolloutBatch
from phase_mppi.heightmaps import HeightMap
from phase_mppi.phases import NominalReference, PhaseObservation, PhaseOutput, PhaseStatus
from phase_mppi.phases.alignment import guard_recorded_gripper
from phase_mppi.phases.contracts import content_hash, nominal_case
from phase_mppi.phases.guards import descent_alignment
from phase_mppi.phases.masks import validate_mask
from phase_mppi.phases.service import NONPLANNING_PHASES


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

    def __init__(self, rollout, config=None, *, allow_provisional=False, full_space=False,
                 use_height_map=True):
        self.config = config or MPPIConfig()
        if not callable(rollout) or not isinstance(self.config, MPPIConfig):
            raise ValueError("MPPI requires a callable rollout backend and MPPIConfig")
        if type(allow_provisional) is not bool:
            raise ValueError("allow_provisional must be explicit boolean policy")
        if type(full_space) is not bool:
            raise ValueError("full_space must be an explicit boolean policy")
        if type(use_height_map) is not bool:
            raise ValueError("use_height_map must be an explicit boolean policy")
        if full_space:
            self.config.validate_full_space()
        if not use_height_map and self.config.costs.clearance:
            raise ValueError("the height-map ablation requires a zero clearance weight")
        self.rollout = rollout
        self.allow_provisional = allow_provisional
        self.full_space = full_space
        self.use_height_map = use_height_map
        self.reset()

    def reset(self):
        """Clear corrections, previous action and cached result; reseed for repeatability."""
        self.rng = np.random.default_rng(self.config.seed)
        self._identity = self._cache = self._fingerprint = self._previous_action = None
        self._last_index = -1
        self._clear_warm_start()

    def _clear_warm_start(self):
        self._residual = self._warm_key = self._next_cursor = None

    def _finish(self, state, fingerprint, action, diagnostics, started):
        diagnostics["planning_seconds"] = perf_counter() - started
        self._last_index, self._fingerprint = state.state_index, fingerprint
        self._previous_action = None if action is None else action.copy()
        self._cache = (None if action is None else action.copy(), deepcopy(diagnostics))
        return action, diagnostics

    def act(self, state, nominal_ref, phase_output, height_map, *, previous_action=None,
            prior_mask=None, reference_prediction=None):
        """Return ``(action_or_None, diagnostics)`` using the portable phase contract.

        None means do not step: completion, recovery, unsupported operation or no
        permitted reference. All-invalid candidate costs instead return a bounded
        nominal action with an explicit fallback status for the driver to handle.
        Supply the reduced ``prior_mask`` with a full-arm phase output to preserve
        the same phase prior and its bounds on a paired trial.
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
                    self.config.sha256, self.full_space, self.use_height_map)
        if self._identity is not None and self._identity != identity:
            raise ValueError("episode/reset/config/reference changed; call MPPI.reset()")
        if state.state_index < self._last_index:
            raise ValueError("state index moved backwards; call MPPI.reset()")
        if prior_mask is not None:
            prior_mask = validate_mask(prior_mask, state.controller)
        fingerprint = content_hash((state, phase_output.decision, phase_output.alignment,
            phase_output.action_mask, phase_output.planning_allowed, phase_output.planning_reason,
            previous_action if previous_action is None else np.asarray(previous_action).tolist(),
            None if prior_mask is None else prior_mask.tolist(),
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
            backend=None, active_coordinates=[], noise_variances=[], clipping_fraction=0.0,
            effective_sample_size=0.0, warm_start_used=False, reference_mode="recorded",
            reference_padding_steps=0)
        if state.official_success or not phase_output.planning_allowed:
            self._clear_warm_start()
            if state.official_success:
                diagnostics["reason"] = "native_task_complete"
            return self._finish(state, fingerprint, None, diagnostics, started)
        if (phase_output.decision.status != PhaseStatus.RUNNING or not phase_output.decision.planning_allowed
                or phase_output.phase in NONPLANNING_PHASES):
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
        if not self.use_height_map:
            if height_map is not None:
                raise ValueError("the height-map ablation must not receive a HeightMap")
        elif not isinstance(height_map, HeightMap) or height_map.frame != "world":
            raise ValueError("planning requires the current world-frame HeightMap")
        elif (height_map.task_id != state.case.task_id
                or any(height_map.roles[role] != state.roles[role] for role in ("bowl", "plate"))
                or height_map.source["case"] not in (None, state.case.to_dict())):
            raise ValueError("height map belongs to a different case or target object")
        aligned = phase_output.alignment
        if ((aligned.segment is None and phase_output.planning_reason != "reference_hold")
                or (aligned.segment is not None and
                    (aligned.cursor is None or aligned.segment[1] > len(nominal_ref.actions)))):
            raise ValueError("planning requires an available, bounded reference horizon")
        config = self.config.for_phase(phase_output.phase)
        exhausted = not aligned.usable_horizon
        motion_gripper = None
        if phase_output.phase.value in config.reference_hold_phases:
            motion_gripper = nominal_ref.hold_gripper_command(phase_output.phase, aligned.segment,
                                                             live_command=state.gripper_command)
        at_tail = aligned.segment is None or aligned.cursor + aligned.usable_horizon == aligned.segment[1]
        hold_gripper = motion_gripper if at_tail else None
        if exhausted:
            if hold_gripper is None or phase_output.planning_reason != "reference_hold":
                raise ValueError("zero recorded horizon requires explicit reference hold permission")
            diagnostics["reference_mode"] = "neutral_hold"
        h = config.horizon if hold_gripper is not None else min(config.horizon, aligned.usable_horizon)
        n_recorded = min(h, aligned.usable_horizon)
        low, high = np.asarray(state.controller.low), np.asarray(state.controller.high)
        nominal = np.zeros((h, 7), dtype=float)
        grip = state.controller.order.index("gripper")
        if n_recorded:
            nominal[:n_recorded] = nominal_ref.actions[aligned.cursor:aligned.cursor+n_recorded]
            guard_recorded_gripper(nominal[:n_recorded], state.controller.order, motion_gripper)
        if n_recorded < h:
            # The prior halts relative translation and rotation. Carry the last same-phase
            # gripper command rather than borrowing a close/open from the next phase.
            nominal[n_recorded:, grip] = hold_gripper
            if np.any(nominal[n_recorded:] < low) or np.any(nominal[n_recorded:] > high):
                raise ValueError("controller bounds do not admit a neutral arm action")
            diagnostics["reference_padding_steps"] = h - n_recorded
            if not exhausted:
                diagnostics["reference_mode"] = "recorded_with_hold_padding"
        mask = np.array(phase_output.action_mask, dtype=bool)
        expected_arm = np.array([name != "gripper" for name in state.controller.order])
        if self.full_space:
            if not np.array_equal(mask, expected_arm):
                raise ValueError("full-space MPPI requires all six arm coordinates and preserves gripper")
        elif any(mask[i] for i, name in enumerate(state.controller.order) if name not in NOISE_AXES):
            raise ValueError("phase-adaptive MPPI preserves nominal rotation and gripper")
        if prior_mask is None:
            prior_mask = mask
        elif np.any(prior_mask & ~mask):
            raise ValueError("prior_mask must be a subset of the planning mask")
        search_low = low.copy()
        aligning = False
        phase = phase_output.phase.value
        alignment = descent_alignment(phase, phase_output.decision.guard_metrics)
        live_transport = phase == "TRANSPORT" and config.transport_live_xy_prior
        if alignment is not None or live_transport:
            aligning = alignment is not None and alignment[0] > alignment[1]
            controller = state.controller
            arm_order = tuple(name for name in controller.order if name != "gripper")
            offset = np.asarray(phase_output.target_pose.xyz) - state.ee_pose.xyz
            for axis, error in zip(NOISE_AXES, offset):
                i = controller.order.index(axis)
                if not prior_mask[i]:
                    continue
                j = arm_order.index(axis)
                output = (controller.output_low[j], controller.output_high[j])
                if axis != "dz":
                    correction = error / h if aligning or phase == "PLACE" or live_transport else 0.0
                    nominal[:, i] = np.interp(correction, output, (low[i], high[i]))
                elif aligning:
                    # Keep the search horizontal or upward until the live target is aligned.
                    search_low[i] = np.interp(0.0, output, (low[i], high[i]))
                    if phase == "PLACE":
                        diagnostics["place_descent_prior_neutralized"] = bool(
                            np.any(nominal[:, i] < search_low[i]))
                    np.maximum(nominal[:, i], search_low[i], out=nominal[:, i])
        scales = dict(zip(config.action_axes, config.noise_std))
        sigma = np.array([scales.get(name, 0.0) for name in state.controller.order])
        active = np.flatnonzero(mask & (sigma > 0))
        warm_key = (phase_output.phase, aligned.segment, tuple(mask), tuple(prior_mask), aligning)
        reuse = (self._warm_key == warm_key and self._next_cursor == aligned.cursor
                 and state.state_index == self._last_index + 1)
        residual = np.zeros_like(nominal)
        if reuse:
            length = min(h, len(self._residual))
            residual[:length] = self._residual[:length]
        center = np.clip(nominal + residual * mask, search_low, high)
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
            temperature=config.temperature, noise_std=list(config.noise_std), warm_start_used=bool(reuse),
            active_coordinates=[state.controller.order[i] for i in active],
            noise_variances=(sigma[active]**2).tolist())
        if not len(active):
            self._clear_warm_start()
            diagnostics.update(status="nominal", reason="no_active_perturbations", delta_action=[0.0]*7)
            return self._finish(state, fingerprint, nominal[0].copy(), diagnostics, started)

        # Candidate 0 uses the phase prior and candidate 1 uses the warm proposal.
        candidates = np.broadcast_to(nominal, (config.samples, h, 7)).copy()
        noise = self.rng.normal(size=(config.samples, h, len(active))) * sigma[active]
        proposed = center[:, active] + noise
        bounded = np.clip(proposed, search_low[active], high[active])
        candidates[:, :, active] = bounded
        candidates[0] = nominal
        if config.samples > 1:
            candidates[1] = center
        diagnostics["clipping_fraction"] = (float(np.mean(proposed[2:] != bounded[2:]))
                                             if config.samples > 2 else 0.0)
        candidates.setflags(write=False)
        tick = perf_counter()
        reused_steps = reused_candidates = 0
        try:
            # Only an exact, same-live-state probe can stand in for the MPPI prior.
            if (reference_prediction is not None and reference_prediction[0] is state
                    and np.array_equal(reference_prediction[1], candidates[0])):
                anchor = reference_prediction[2]
                rollouts = (RolloutBatch.join((anchor, self.rollout(state, candidates[1:])))
                            if len(candidates) > 1 else anchor)
                reused_candidates, reused_steps = 1, int(anchor.lengths[0])
            else:
                rollouts = self.rollout(state, candidates)
            if not isinstance(rollouts, RolloutBatch):
                raise ValueError("rollout backend must return RolloutBatch")
            profile = getattr(self.rollout, "timing", None) is not None
            cost_tick = perf_counter() if profile else 0.0
            costs, terms, exact_required = trajectory_costs(
                rollouts, candidates, nominal, previous, phase_output, height_map, config)
            if profile:
                diagnostics["candidate_cost_s"] = perf_counter() - cost_tick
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
        if reused_candidates:
            diagnostics["reused_reference_anchor"] = True
        diagnostics.update(samples=config.samples, candidate_sequences=config.samples - reused_candidates,
            backend=rollouts.backend, simulator_steps=(int(rollouts.lengths.sum()) - reused_steps
                if rollouts.backend == "mujoco" else 0),
            surrogate_steps=(int(rollouts.lengths.sum()) - reused_steps
                             if rollouts.backend == "surrogate" else 0),
            costs=_json_numbers(costs), scores=_json_numbers(scores), weights=weights.tolist(),
            cost_terms={name: _json_numbers(value) for name, value in terms.items()},
            exact_check_required=exact_required.tolist(), valid_candidates=int(np.isfinite(scores).sum()),
            effective_sample_size=float(1 / np.sum(weights**2)) if weights.any() else 0.0)
        if not weights.any():
            self._clear_warm_start()
            diagnostics.update(status="fallback", reason="all_candidates_invalid", delta_action=[0.0]*7)
            return self._finish(state, fingerprint, nominal[0].copy(), diagnostics, started)
        updated = center + np.einsum("k,khd->hd", weights, candidates - center)
        updated = np.clip(updated, search_low, high)
        updated[:, ~mask] = nominal[:, ~mask]
        correction = updated - nominal
        # Execute-prefix length is one. A changed phase/segment/cursor discards this
        # warm start on the next call; never repeat a final nonzero action as padding.
        self._residual = np.vstack((correction[1:], np.zeros((1, 7))))
        self._warm_key = warm_key
        self._next_cursor = aligned.cursor if exhausted else aligned.cursor + 1
        diagnostics.update(status="optimized", reason="ready",
            delta_action=correction[0].tolist(), best_cost=float(costs[np.isfinite(costs)].min()))
        return self._finish(state, fingerprint, updated[0].copy(), diagnostics, started)
