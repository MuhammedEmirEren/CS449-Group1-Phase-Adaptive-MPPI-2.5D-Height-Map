"""Pure, observation-driven manipulation transitions."""

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from typing import Mapping

import numpy as np

from phase_mppi.phases.guards import (
    grasp_evidence, guard_metrics, hysteresis, in_descent_corridor, load_profile, motion_metrics,
    rotation_distance,
)
from phase_mppi.phases.targets import capture_held, phase_target, relative_transform


class Phase(str, Enum):
    START = "START"
    MOVE_ABOVE = "MOVE_ABOVE"
    APPROACH = "APPROACH"
    GRASP = "GRASP"
    LIFT = "LIFT"
    TRANSPORT = "TRANSPORT"
    PLACE = "PLACE"
    RELEASE = "RELEASE"
    RETREAT = "RETREAT"
    PRE_EXTRACT = "PRE_EXTRACT"
    RECOVER = "RECOVER"
    DONE = "DONE"


NORMAL_PATH = ("START", "MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT",
               "PLACE", "RELEASE", "RETREAT", "DONE")
HELD_PHASES = {"LIFT", "TRANSPORT", "PLACE"}
LEGAL_EDGES = {phase: {NORMAL_PATH[index + 1], "RECOVER", "DONE"}
               for index, phase in enumerate(NORMAL_PATH[:-1])}
LEGAL_EDGES.update(START={"MOVE_ABOVE", "DONE"}, RECOVER={"MOVE_ABOVE", "DONE"},
                   PRE_EXTRACT={"RECOVER", "DONE"}, DONE=set())


@dataclass(frozen=True)
class FSMMemory:
    case: object = None
    reset_id: str = ""
    config_hash: str = ""
    profile_fingerprint: str = ""
    observation_context_hash: str = ""
    phase: str = "START"
    history: tuple = ("START",)
    entered_at: float = 0.0
    last_state_index: int = -1
    last_time_s: float = 0.0
    fingerprint: str = ""
    held_object: object = None
    held_reference: tuple | None = None
    held_history: tuple = ()
    grasp_started_at: float | None = None
    loss_started_at: float | None = None
    release_started_at: float | None = None
    anchor_ee: tuple | None = None
    anchor_bowl: tuple | None = None
    anchor_relative: tuple | None = None
    best_error: float | None = None
    last_progress_at: float = 0.0
    retry_count: int = 0
    guard_active: bool = False
    target: object = None
    status: str = "running"
    reason: str = "reset"
    guard_metrics: tuple = ()
    intended_contacts: tuple = ()
    planning_allowed: bool = False
    unobserved_phases: tuple = ()
    reference_status: str = "diagnostic"
    profile_status: str = "uncalibrated"
    source_identity: str = ""
    release_observed: bool = False


@dataclass(frozen=True)
class PhaseDecision:
    phase: str
    target: object
    held_object: object
    intended_contacts: tuple
    status: str
    reason: str
    guard_metrics: Mapping
    next_memory: FSMMemory
    planning_allowed: bool = False
    unobserved_phases: tuple = ()
    reference_status: str = "diagnostic"
    profile_status: str = "uncalibrated"
    source_identity: str = ""


def reset_memory():
    return FSMMemory()


def _plain(value):
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True,
                                     allow_nan=False).encode()).hexdigest()


def _decision(memory):
    from types import MappingProxyType

    return PhaseDecision(memory.phase, memory.target, memory.held_object,
                         memory.intended_contacts, memory.status, memory.reason,
                         MappingProxyType(dict(memory.guard_metrics)), memory,
                         memory.planning_allowed, memory.unobserved_phases,
                         memory.reference_status, memory.profile_status, memory.source_identity)


def _invalid(memory, reason):
    return replace(_decision(memory), target=None, intended_contacts=(),
                   status="invalid_input", reason=reason, planning_allowed=False)


def _transition(memory, phase, time_s, reason):
    if phase not in LEGAL_EDGES[memory.phase]:
        raise ValueError(f"illegal transition {memory.phase} -> {phase}")
    return replace(memory, phase=phase, history=memory.history + (phase,), entered_at=time_s,
                   reason=reason, guard_active=False, best_error=None, last_progress_at=time_s,
                   grasp_started_at=None, loss_started_at=None, release_started_at=None, anchor_ee=None,
                   anchor_bowl=None, anchor_relative=None)


def _recover(memory, observation, profile, reason):
    memory = replace(memory, held_object=None, held_reference=None, held_history=(),
                     intended_contacts=(), planning_allowed=False)
    memory = _transition(memory, "RECOVER", observation.time_s, reason)
    if memory.retry_count >= profile.value("recovery_limit"):
        return replace(memory, status="fallback_required", reason=f"{reason}:retry_limit")
    return replace(memory, retry_count=memory.retry_count + 1)


def _phase_error(phase, metrics, observation, target, profile):
    if phase in {"MOVE_ABOVE", "APPROACH"}:
        return float(np.linalg.norm(np.asarray(observation.ee.xyz) - np.asarray(target.xyz)))
    if phase == "GRASP":
        return max(0.0, profile.value("motion_min_m") - metrics.get("verification_motion_m", 0))
    if phase == "LIFT":
        return max(0.0, profile.value("lift_clearance_m") - metrics["support_clearance_m"])
    if phase == "TRANSPORT":
        return metrics["placement_xy_error_m"]
    if phase == "PLACE":
        return abs(metrics["plate_gap_m"] - profile.value("placement_gap_m"))
    if phase == "RETREAT":
        return abs(observation.ee.xyz[2] - target.xyz[2])
    return 1.0


def _descent_handoff(observation, previous, metrics, profile, phase):
    """Confirm consecutive observed descent intervals toward the phase's live goal."""
    before = dict(previous.guard_metrics)
    approach = phase == "MOVE_ABOVE"
    height_key = "ee_z_m" if approach else "bowl_bottom_m"
    distance_key = "approach_distance_m" if approach else "placement_distance_m"
    streak_key = "approach_descent_steps" if approach else "placement_descent_steps"
    xy = metrics["grasp_xy_error_m" if approach else "placement_xy_error_m"]
    height = (metrics["grasp_height_error_m"] if approach else
              metrics["plate_gap_m"] - profile.value("placement_gap_m"))
    same_phase = previous.phase == phase and previous.status == "running"
    observed = height_key in before and distance_key in before
    descending = (same_phase and observed
                  and (before[height_key] - metrics[height_key]) / observation.dt + 1e-9
                  >= profile.value("descent_speed_m_s")
                  and metrics[distance_key] <= before[distance_key] + 1e-9
                  and in_descent_corridor(xy, height, profile))
    # A pending loss/unknown contact frame cannot contribute to a placement handoff.
    if not approach and not previous.planning_allowed:
        descending = False
    steps = int(before.get(streak_key, 0)) + 1 if descending else 0
    metrics[streak_key] = steps
    return steps >= profile.value("descent_confirm_steps")


def _held_motion(observation, memory, profile, metrics):
    """Compare with trusted poses spanning the loss-confirmation duration.

    Retain the sample just before the window, including across contact gaps.
    Rejected observations never become a new anchor for a displaced bowl.
    """
    history = memory.held_history
    cutoff = observation.time_s - profile.value("loss_confirm_s")
    while len(history) > 1 and history[1][0] < cutoff - 1e-9:
        history = history[1:]
    relative = relative_transform(observation.ee, observation.bowl)
    anchors = [np.asarray(transform) for _, transform in history]
    if not anchors:
        anchors = [np.asarray(memory.held_object.T_ee_bowl)]
    metrics["held_motion_translation_m"] = max(
        float(np.linalg.norm(relative[:3, 3] - anchor[:3, 3])) for anchor in anchors)
    metrics["held_motion_rotation_rad"] = max(
        rotation_distance(anchor[:3, :3], relative[:3, :3]) for anchor in anchors)
    consistent = (metrics["held_motion_translation_m"] <= profile.value("relative_translation_m")
                  and metrics["held_motion_rotation_rad"] <= profile.value("relative_rotation_rad"))
    return history, tuple(tuple(row) for row in relative), consistent


def _verify_grip_motion(observation, memory, profile, metrics, *, require_lift):
    if memory.anchor_relative is None:
        memory = replace(memory, grasp_started_at=observation.time_s,
                         anchor_ee=tuple(observation.ee.xyz),
                         anchor_bowl=tuple(observation.bowl.xyz),
                         anchor_relative=tuple(tuple(row) for row in relative_transform(
                             observation.ee, observation.bowl)))
    measured = motion_metrics(observation, memory.anchor_ee, memory.anchor_relative,
                              memory.anchor_bowl)
    metrics.update(measured)
    consistent = (measured["relative_translation_m"] <= profile.value("relative_translation_m")
                  and measured["relative_rotation_rad"] <= profile.value("relative_rotation_rad"))
    if not consistent:
        return replace(memory, grasp_started_at=None, anchor_relative=None,
                       anchor_ee=None, anchor_bowl=None), False
    confirmed = (observation.time_s - memory.grasp_started_at + 1e-9
                 >= profile.value("grasp_confirm_s")
                 and measured["verification_motion_m"] >= profile.value("motion_min_m")
                 and measured["verification_bowl_motion_m"] >= profile.value("motion_min_m")
                 and measured["relative_translation_m"] <= min(
                     profile.value("relative_translation_m"), max(profile.value("motion_min_m"),
                         profile.value("motion_drift_fraction")
                         * min(measured["verification_motion_m"],
                               measured["verification_bowl_motion_m"]))))
    if require_lift:
        confirmed = (confirmed
                     and measured["verification_ee_lift_m"] >= profile.value("motion_min_m")
                     and measured["verification_bowl_lift_m"] >= profile.value("motion_min_m"))
    return memory, confirmed


def advance(observation, memory=None, task_profile=None):
    """Consume one real state; candidate rollouts must use separate memory."""
    previous = reset_memory() if memory is None else memory
    if not isinstance(previous, FSMMemory):
        return _invalid(reset_memory(), "invalid_memory_type")
    try:
        observation.validate()
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return _invalid(previous, str(error))
    profile = task_profile or load_profile(observation.case.task_id)
    try:
        if profile.task_id != observation.case.task_id:
            raise ValueError("task_profile_mismatch")
        fingerprint = _digest(observation)
        profile_fingerprint = _digest(profile)
        context_hash = _digest((observation.bowl_name, observation.plate_name,
                               observation.support_name, observation.finger_names,
                               observation.source_identity, observation.reference_status,
                               observation.geometry_source, observation.bowl_points_local,
                               observation.action_metadata, round(observation.dt, 9)))
        if (not previous.history or previous.history[0] != "START"
                or previous.phase != previous.history[-1]
                or any(second not in LEGAL_EDGES.get(first, ())
                       for first, second in zip(previous.history, previous.history[1:]))
                or (previous.phase in HELD_PHASES and previous.held_object is None)
                or (previous.phase == "DONE" and previous.status not in {"complete", "failed"})):
            raise ValueError("invalid_phase_memory")
        if previous.case is not None:
            if observation.case != previous.case or observation.reset_id != previous.reset_id:
                raise ValueError("episode_changed:explicit_reset_required")
            if profile_fingerprint != previous.profile_fingerprint:
                raise ValueError("profile_changed:explicit_reset_required")
            if context_hash != previous.observation_context_hash:
                raise ValueError("observation_context_changed:explicit_reset_required")
            if observation.state_index == previous.last_state_index:
                if fingerprint != previous.fingerprint:
                    raise ValueError("same_state_changed")
                return _decision(previous)
            if (observation.state_index != previous.last_state_index + 1
                    or observation.time_s <= previous.last_time_s):
                raise ValueError("nonconsecutive_state_or_decreasing_time")
            elapsed = observation.time_s - previous.last_time_s
            if not np.isclose(elapsed, observation.dt, rtol=1e-3, atol=1e-7):
                raise ValueError("state_time_does_not_match_control_period")
        elif previous != reset_memory():
            raise ValueError("unbound_phase_memory")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return _invalid(previous, str(error))

    if (previous.status in {"complete", "failed", "fallback_required", "unsupported"}
            and not observation.success):
        return _decision(replace(previous, last_state_index=observation.state_index,
                                 last_time_s=observation.time_s, fingerprint=fingerprint))
    first = previous.case is None
    current = replace(previous, case=observation.case, reset_id=observation.reset_id,
                      config_hash=profile.config_hash, profile_fingerprint=profile_fingerprint,
                      observation_context_hash=context_hash,
                      last_state_index=observation.state_index, last_time_s=observation.time_s,
                      fingerprint=fingerprint, entered_at=observation.time_s if first
                      else previous.entered_at, last_progress_at=observation.time_s if first
                      else previous.last_progress_at, reference_status=observation.reference_status,
                      profile_status=profile.calibration.get("status", "uncalibrated"),
                      source_identity=observation.source_identity, status="running")
    metrics = guard_metrics(observation, profile, current.held_object,
                            held_reference=current.held_reference)
    metrics.update(approach_descent_steps=0, placement_descent_steps=0)
    if observation.success:
        unobserved = tuple(phase for phase in NORMAL_PATH[1:-1] if phase not in current.history
                           or (phase == "RELEASE" and not current.release_observed))
        if current.phase == "DONE":
            current = replace(current, reason="native_success")
        else:
            current = _transition(current, "DONE", observation.time_s, "native_success")
        return _decision(replace(current, target=None, status="complete", planning_allowed=False,
                                 intended_contacts=(), guard_metrics=tuple(metrics.items()),
                                 unobserved_phases=unobserved))
    unvalidated_variant = (observation.case.variant_id != "nominal"
                           and observation.variant_valid is not True)
    if not profile.supported or observation.variant_valid is False or unvalidated_variant:
        reason = (profile.support_reason if not profile.supported else
                  "invalid_scene_variant" if observation.variant_valid is False
                  else "variant_validation_required")
        return _decision(replace(current, target=None, status="fallback_required", reason=reason,
                                 planning_allowed=False, guard_metrics=tuple(metrics.items())))

    evidence = grasp_evidence(observation)
    penetration_limit = profile.value("penetration_limit_m")
    plate_gap = metrics["plate_gap_m"]
    within_placement = (-penetration_limit <= plate_gap
                        <= profile.value("placement_gap_m") + profile.value("placement_tolerance_m")
                        and metrics["placement_xy_error_m"] <= profile.value("xy_enter_m"))
    release_supported = observation.plate_contact is True and within_placement
    opening_on_plate = (current.phase == "RELEASE" and release_supported
                        and observation.gripper_command is not None and observation.gripper_command < 0)
    metrics["release_supported"] = release_supported
    releasing = (current.phase == "RELEASE" and observation.finger_contacts == (False, False)
                 and observation.target_grasped is not True
                 and observation.gripper_command is not None and observation.gripper_command < 0
                 and observation.plate_contact is True
                 and metrics["plate_gap_m"] >= -profile.value("penetration_limit_m")
                 and metrics["placement_xy_error_m"] <= profile.value("xy_exit_m"))
    if current.phase == "RELEASE":
        current = (replace(current, loss_started_at=None) if releasing else
                   replace(current, release_started_at=None))
    if current.held_object is not None and current.phase in HELD_PHASES | {"RELEASE"}:
        history, relative, consistent = _held_motion(observation, current, profile, metrics)
        current = replace(current, held_history=history)
        if evidence is not True or consistent:
            current = replace(current, grasp_started_at=None, anchor_relative=None,
                              anchor_ee=None, anchor_bowl=None)
        if not consistent and evidence is True and observation.target_grasped is True:
            # Strong restored contacts can indicate a regrip. Verify it with fresh
            # co-motion before accepting a transform outside the trusted window.
            current, confirmed = _verify_grip_motion(
                observation, current, profile, metrics, require_lift=False)
            metrics["held_motion_reconfirmed"] = confirmed
            evidence = True if confirmed else None
            if confirmed:
                history = ((current.grasp_started_at, current.anchor_relative),)
        elif not consistent and evidence is not None:
            evidence = False
            current = replace(current, grasp_started_at=None, anchor_relative=None,
                              anchor_ee=None, anchor_bowl=None)
        if evidence is False and not (releasing or opening_on_plate):
            loss_start = current.loss_started_at
            loss_start = observation.time_s if loss_start is None else loss_start
            current = replace(current, loss_started_at=loss_start, reason="possession_loss_pending")
            if observation.time_s - loss_start + 1e-9 >= profile.value("loss_confirm_s"):
                current = _recover(current, observation, profile, "possession_lost")
        elif evidence is None:
            reason = ("held_motion_unconfirmed" if current.anchor_relative is not None
                      else "possession_unknown")
            current = replace(current, loss_started_at=None, reason=reason)
        elif evidence is True:
            reason = ("possession_reconfirmed" if current.loss_started_at is not None
                      or current.reason in {"possession_unknown", "held_motion_unconfirmed"}
                      else current.reason)
            current = replace(current, loss_started_at=None, reason=reason,
                              held_object=replace(current.held_object, T_ee_bowl=relative),
                              held_history=history + ((observation.time_s, relative),),
                              grasp_started_at=None, anchor_relative=None, anchor_ee=None,
                              anchor_bowl=None)
        elif opening_on_plate:
            current = replace(current, loss_started_at=None)
    metrics["possession_evidence"] = evidence

    dwell = observation.time_s - current.entered_at
    ready = dwell + 1e-9 >= profile.value("min_dwell_s")
    phase = current.phase
    if phase == "START":
        if not metrics["reachable"]:
            current = replace(current, status="fallback_required", reason="outside_reach_filter")
        else:
            current = _transition(current, "MOVE_ABOVE", observation.time_s, "roles_and_reach_valid")
    elif phase == "RECOVER":
        safe = (observation.support_contact is True and evidence is False
                and metrics["reachable"]
                and metrics["support_clearance_m"] >= -profile.value("penetration_limit_m"))
        if ready and safe:
            current = _transition(current, "MOVE_ABOVE", observation.time_s, "safe_supported_recovery")
        elif dwell + 1e-9 >= profile.value("recovery_timeout_s"):
            current = replace(current, status="fallback_required", reason="recovery_not_safe")
    elif phase == "PRE_EXTRACT":
        current = replace(current, status="fallback_required", reason="drawer_extraction_unvalidated")
    elif phase == "MOVE_ABOVE":
        aligned = hysteresis(metrics["grasp_xy_error_m"], profile.value("xy_enter_m"),
                             profile.value("xy_exit_m"), current.guard_active)
        current = replace(current, guard_active=aligned)
        descending = _descent_handoff(observation, previous, metrics, profile, phase)
        if (ready and (aligned or descending)
                and metrics["grasp_height_error_m"] >= -profile.value("grasp_z_enter_m")):
            reason = "approach_descent_corridor" if descending and not aligned else "aligned_for_approach"
            current = _transition(current, "APPROACH", observation.time_s, reason)
    elif phase == "APPROACH":
        aligned = hysteresis(metrics["grasp_xy_error_m"], profile.value("xy_enter_m"),
                             profile.value("xy_exit_m"), current.guard_active)
        z_aligned = hysteresis(metrics["grasp_z_error_m"], profile.value("grasp_z_enter_m"),
                               profile.value("grasp_z_exit_m"), current.guard_active)
        current = replace(current, guard_active=aligned and z_aligned)
        if ready and current.guard_active:
            current = _transition(current, "GRASP", observation.time_s, "at_live_grasp")
    elif phase == "GRASP":
        if evidence is True:
            current, confirmed = _verify_grip_motion(
                observation, current, profile, metrics, require_lift=True)
            if ready and confirmed:
                held = capture_held(observation)
                current = replace(current, held_object=held, held_reference=held.T_ee_bowl,
                                  held_history=((observation.time_s, held.T_ee_bowl),))
                current = _transition(current, "LIFT", observation.time_s, "target_grasp_and_comotion")
        else:
            current = replace(current, grasp_started_at=None, anchor_relative=None, anchor_ee=None,
                              anchor_bowl=None,
                              reason="grasp_evidence_unknown" if evidence is None else "grasp_unconfirmed")
    elif phase in HELD_PHASES and evidence is True:
        if (phase == "LIFT" and ready and metrics["support_clearance_m"] + 1e-9
                >= profile.value("lift_clearance_m")):
            current = _transition(current, "TRANSPORT", observation.time_s, "support_cleared_while_held")
        elif phase == "TRANSPORT":
            aligned = hysteresis(metrics["placement_xy_error_m"], profile.value("xy_enter_m"),
                                 profile.value("xy_exit_m"), current.guard_active)
            current = replace(current, guard_active=aligned)
            descending = _descent_handoff(observation, previous, metrics, profile, phase)
            # LIFT already verified source clearance. Destination descent must not
            # require climbing back above the source's old support height.
            nonpenetrating = metrics["plate_gap_m"] >= -profile.value("penetration_limit_m")
            if ready and (aligned or descending) and nonpenetrating:
                reason = "placement_descent_corridor" if descending and not aligned else "above_live_plate"
                current = _transition(current, "PLACE", observation.time_s, reason)
        elif phase == "PLACE":
            if metrics["plate_gap_m"] < -profile.value("penetration_limit_m"):
                current = replace(current, status="fallback_required", reason="plate_penetration")
            elif (ready and metrics["placement_xy_error_m"] <= profile.value("xy_enter_m")
                  and abs(metrics["plate_gap_m"] - profile.value("placement_gap_m"))
                  <= profile.value("placement_tolerance_m")):
                current = _transition(current, "RELEASE", observation.time_s, "at_plate_surface")
    elif phase == "RELEASE":
        if releasing:
            start = current.release_started_at
            start = observation.time_s if start is None else start
            current = replace(current, release_started_at=start)
            if ready and observation.time_s - start + 1e-9 >= profile.value("loss_confirm_s"):
                current = replace(current, held_object=None, held_reference=None, held_history=(),
                                  release_observed=True)
                current = _transition(current, "RETREAT", observation.time_s, "release_observed")
    elif phase == "RETREAT":
        target = phase_target(phase, observation, None, profile)
        if ready and observation.ee.xyz[2] >= target.xyz[2] - profile.value("grasp_z_enter_m"):
            current = _transition(current, "DONE", observation.time_s, "retreat_without_native_success")
            current = replace(current, status="failed")

    target = phase_target(current.phase, observation, current.held_object, profile)
    if current.phase == "GRASP" and current.anchor_ee is not None and evidence is True:
        metrics["verification_target_z_m"] = current.anchor_ee[2] + profile.value("verification_lift_m")
    if (current.phase == "RELEASE" and within_placement and observation.plate_contact is False
            and evidence is True and current.held_object is not None
            and observation.gripper_command is not None and observation.gripper_command > 0):
        # Leave headroom for error between the map's top surface and actual contact.
        travel = min(profile.value("verification_lift_m"), plate_gap + penetration_limit)
        if travel > 1e-6:
            metrics["release_seat_target_z_m"] = observation.ee.xyz[2] - travel
    if current.phase not in {"START", "RECOVER", "PRE_EXTRACT", "DONE"} and current.status == "running":
        error = _phase_error(current.phase, metrics, observation, target, profile)
        if current.best_error is None or error < current.best_error - profile.value("progress_epsilon_m"):
            current = replace(current, best_error=error, last_progress_at=observation.time_s)
        elapsed = observation.time_s - current.entered_at
        stalled = observation.time_s - current.last_progress_at >= profile.value("stall_timeout_s")
        if elapsed >= profile.value("phase_timeout_s") or stalled:
            reason = "phase_stalled" if stalled else "phase_timeout"
            if current.held_object is not None:
                current = replace(current, status="fallback_required", reason=reason)
            else:
                current = _recover(current, observation, profile, reason)
            target = phase_target(current.phase, observation, current.held_object, profile)

    allowed = current.status == "running" and target is not None
    if current.phase in HELD_PHASES | {"RELEASE"} and evidence is not True:
        allowed = False
    if current.phase == "GRASP" and evidence is None:
        allowed = False
    intended = []
    if current.phase in {"APPROACH", "GRASP", "LIFT", "TRANSPORT", "PLACE", "RELEASE"}:
        intended.extend((observation.bowl_name, finger)
                        for finger in observation.finger_names)
    if current.phase in {"PLACE", "RELEASE"}:
        intended.append((observation.bowl_name, observation.plate_name))
    if not allowed:
        intended = []
    if current.status != "running":
        target = None
    if target is not None:
        if not np.all(np.isfinite(target.xyz)) or not np.all(np.isfinite(target.quat_xyzw)):
            return _invalid(previous, "nonfinite_target")
    current = replace(current, target=target, intended_contacts=tuple(intended),
                      planning_allowed=allowed, guard_metrics=tuple(metrics.items()))
    return _decision(current)
