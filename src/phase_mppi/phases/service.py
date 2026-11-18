"""Compose validated phase decisions, alignment and masks without choosing phases."""

from dataclasses import replace
from time import perf_counter

from phase_mppi.phases.contracts import (
    HELD_MOTION_PHASES, REFERENCE_HOLD_PHASES, AlignmentResult, NominalReference, Phase,
    PhaseComponents, PhaseContext,
    PhaseDecision, PhaseObservation, PhaseOutput, PhaseStatus, content_hash,
    nominal_case, sha256_identity, vector,
)

NONPLANNING_PHASES = frozenset((Phase.START, Phase.RECOVER, Phase.PRE_EXTRACT, Phase.DONE))
PROTECTED_COORDINATES = frozenset(("drot_x", "drot_y", "drot_z", "gripper"))


class FSM:
    """Stateless facade. Pass the last output; pass None after every episode reset."""

    def __init__(self, components, config_hash, *, allow_provisional=False, reference_hold_phases=()):
        if not isinstance(components, PhaseComponents) or not isinstance(allow_provisional, bool):
            raise ValueError("FSM requires PhaseComponents and explicit provisional policy")
        self.reference_hold_phases = frozenset(Phase(phase) for phase in reference_hold_phases)
        if not self.reference_hold_phases <= REFERENCE_HOLD_PHASES:
            raise ValueError("reference hold is unsupported for this phase")
        self.components = components
        self.config_hash = sha256_identity(config_hash, "config_hash")
        self.allow_provisional = allow_provisional

    @staticmethod
    def reset():
        return None

    def update(self, observation, previous=None, nominal_ref=None):
        started = perf_counter()
        if not isinstance(observation, PhaseObservation):
            raise ValueError("update requires a read-only PhaseObservation projection")
        if nominal_ref is not None:
            if not isinstance(nominal_ref, NominalReference):
                raise ValueError("reference requires the portable NominalReference contract")
            if nominal_case(observation.case) != nominal_ref.case:
                raise ValueError("reference must match the exact suite/task/init/seed")
            if nominal_ref.controller != observation.controller:
                raise ValueError("reference and live controller semantics do not match")
            if nominal_ref.validation_status == "provisional" and not self.allow_provisional:
                raise ValueError("provisional reference requires explicit development opt-in")
        observation_hash = content_hash(observation)
        reference_hash = content_hash(nominal_ref) if nominal_ref is not None else None
        memory, alignment_memory = {}, {}
        if previous is not None:
            if not isinstance(previous, PhaseOutput):
                raise ValueError("previous must be the prior PhaseOutput or None after reset")
            context = previous.next_context
            if (context.case != observation.case or context.reset_hash != observation.reset_hash
                    or context.config_hash != self.config_hash or context.reference_hash != reference_hash):
                raise ValueError("episode/reset/config/reference changed; explicitly reset the FSM")
            if (observation.state_index < previous.observation.state_index
                    or observation.time_s < previous.observation.time_s):
                raise ValueError("state index/time moved backwards")
            if observation.state_index == previous.observation.state_index:
                if context.observation_hash != observation_hash:
                    raise ValueError("same state index has different observations")
                return previous
            memory, alignment_memory = context.decision_memory, context.alignment_memory
        tick = perf_counter()
        decision = self.components.advance(observation, memory)
        decision_seconds = perf_counter() - tick
        if not isinstance(decision, PhaseDecision):
            raise ValueError("advance must return PhaseDecision")
        supported_release = (decision.phase == Phase.RELEASE and Phase.RELEASE in self.reference_hold_phases
                             and decision.guard_metrics.get("release_supported") is True)
        if (supported_release and decision.status == PhaseStatus.RUNNING and previous is not None
                and previous.phase == Phase.RELEASE and previous.planning_reason == "reference_hold"
                and previous.decision.guard_metrics.get("release_supported") is True
                and decision.held_object is not None):
            # During an intentional open the grasp evidence can disappear before release is confirmed.
            decision = replace(decision, planning_allowed=True)
        if decision.held_object is not None and decision.held_object.name != observation.roles["bowl"]:
            raise ValueError("held object must be the resolved target bowl")
        if decision.status == PhaseStatus.COMPLETE and not observation.official_success:
            raise ValueError("phase completion cannot invent native task success")
        if decision.phase == Phase.DONE and decision.status not in (PhaseStatus.COMPLETE, PhaseStatus.FAILED):
            raise ValueError("DONE requires complete or failed terminal status")
        if decision.status == PhaseStatus.RUNNING and decision.phase not in NONPLANNING_PHASES:
            if decision.target_pose is None:
                raise ValueError("running manipulation phase requires a world target")
            if decision.phase in HELD_MOTION_PHASES and decision.held_object is None:
                raise ValueError("held phase cannot proceed without confirmed carried-object geometry")
        aligned = AlignmentResult(segment=None, cursor=None, progress=0, usable_horizon=0,
                                  reason="no_permitted_reference")
        mask, alignment_seconds, mask_seconds = (0.0,)*7, 0.0, 0.0
        reason = (f"nonplanning_phase_{decision.phase.value}"
                  if decision.status == PhaseStatus.RUNNING else decision.status.value)
        eligible = (decision.status == PhaseStatus.RUNNING
                    and decision.planning_allowed
                    and decision.phase not in NONPLANNING_PHASES and not observation.official_success)
        if decision.status == PhaseStatus.RUNNING and not decision.planning_allowed:
            reason = decision.reason
            if previous is not None and previous.phase == decision.phase:
                before = previous.alignment
                aligned = AlignmentResult(segment=before.segment, cursor=before.cursor,
                    progress=before.progress, usable_horizon=0, reason=reason,
                    next_memory=alignment_memory)
        if observation.official_success:
            reason = "native_task_complete"
        if eligible and nominal_ref is None:
            reason = "no_permitted_reference"
        if eligible and nominal_ref is not None:
            tick = perf_counter()
            aligned = self.components.align(observation, decision, nominal_ref, alignment_memory)
            alignment_seconds = perf_counter() - tick
            if not isinstance(aligned, AlignmentResult):
                raise ValueError("align must return AlignmentResult")
            if aligned.segment is None:
                reason = "reference_segment_unavailable"
            else:
                if aligned.segment[1] > len(nominal_ref.actions):
                    raise ValueError("alignment segment exceeds the reference")
                if previous is not None and previous.phase == decision.phase:
                    before = previous.alignment
                    if before.segment is not None and (before.segment != aligned.segment
                            or aligned.cursor < before.cursor):
                        raise ValueError("same-phase alignment cannot change segment or move backwards")
                reason = "ready" if aligned.usable_horizon else "reference_horizon_exhausted"
            tick = perf_counter()
            proposed_mask = vector(self.components.mask(observation, decision), 7, "action mask")
            mask_seconds = perf_counter() - tick
            if any(value not in (0, 1) for value in proposed_mask):
                raise ValueError("mask must be binary")
            if any(proposed_mask[i] for i, name in enumerate(observation.controller.order)
                   if name in PROTECTED_COORDINATES):
                raise ValueError("version 1 mask must preserve nominal rotation and gripper")
            if (reason == "reference_horizon_exhausted" and decision.phase in self.reference_hold_phases
                    and aligned.reason == "segment_exhausted"
                    and aligned.segment[0] < aligned.cursor == aligned.segment[1]
                    and nominal_ref.hold_gripper_command(decision.phase, aligned.segment) is not None):
                # Keep the alignment truthful. The controller may now supply its own
                # bounded neutral arm prior, while the FSM still owns phase transitions.
                if decision.phase == Phase.GRASP:
                    verification_z = decision.guard_metrics.get("verification_target_z_m")
                    if decision.guard_metrics.get("grasp_evidence") is True and verification_z is not None:
                        target = replace(decision.target_pose,
                                         xyz=(*observation.ee_pose.xyz[:2], verification_z))
                        decision = replace(decision, target_pose=target)
                        proposed_mask = tuple(float(name == "dz") for name in observation.controller.order)
                        reason = "reference_hold"
                elif decision.phase == Phase.RELEASE:
                    if decision.held_object is not None:
                        seat_z = decision.guard_metrics.get("release_seat_target_z_m")
                        if supported_release:
                            proposed_mask = (0.,) * 7
                            reason = "reference_hold"
                        elif seat_z is not None:
                            target = replace(decision.target_pose, xyz=(*observation.ee_pose.xyz[:2], seat_z))
                            decision = replace(decision, target_pose=target)
                            proposed_mask = tuple(float(name == "dz") for name in observation.controller.order)
                            reason = "reference_hold"
                elif any(proposed_mask):
                    reason = "reference_hold"
            if reason in ("ready", "reference_hold"):
                mask = proposed_mask
        planning = eligible and reason in ("ready", "reference_hold")
        if "phase" in decision.next_memory and decision.next_memory["phase"] != decision.phase.value:
            raise ValueError("decision memory phase contradicts the selected phase")
        context = PhaseContext(case=observation.case, reset_hash=observation.reset_hash,
            config_hash=self.config_hash, observation_hash=observation_hash, reference_hash=reference_hash,
            decision_memory={**decision.next_memory, "phase": decision.phase.value},
            alignment_memory=aligned.next_memory)
        return PhaseOutput(observation=observation, decision=decision, alignment=aligned,
            action_mask=mask, reference_status=nominal_ref.validation_status if nominal_ref else "unavailable",
            planning_allowed=planning, planning_reason=reason, next_context=context,
            timings_seconds=dict(decision=decision_seconds, alignment=alignment_seconds,
                                 mask=mask_seconds, total=perf_counter()-started))
