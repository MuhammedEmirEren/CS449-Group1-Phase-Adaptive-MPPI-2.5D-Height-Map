import json
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.fsm import advance, reset_memory
from phase_mppi.phases.guards import grasp_evidence, hysteresis, load_profile
from phase_mppi.phases.observations import PhaseObservation, Pose, rotation_matrix
from phase_mppi.phases.targets import relative_transform


def observation():
    return PhaseObservation(
        case=CaseKey(0, 0, 0), reset_id="episode-0", state_index=0, time_s=0.0, dt=0.05,
        ee=Pose((0.1, 0.0, 0.88), (0.0, 0.0, 0.0, 1.0)),
        bowl=Pose((0.1, 0.0, 0.82), (0.0, 0.0, 0.0, 1.0)),
        plate=Pose((0.4, 0.1, 0.8), (0.0, 0.0, 0.0, 1.0)),
        bowl_name="bowl", plate_name="plate", support_name="table",
        bowl_points_local=tuple(product((-0.04, 0.04), (-0.03, 0.03), (-0.02, 0.02))),
        support_height_m=0.8, plate_height_m=0.8, finger_contacts=(False, False),
        target_grasped=False, gripper_qpos=(0.04, -0.04), gripper_command=-1.0,
        action_metadata={"order": ["dx", "dy", "dz", "drot_x", "drot_y", "drot_z",
                                   "gripper"], "frame": "world (relative OSC_POSE)",
                         "units": "normalized controller inputs", "ee_quaternion": "xyzw",
                         "object_quaternion": "wxyz", "control_freq": 20,
                         "gripper": "+1 closes / -1 opens; inherited OFT conversion applied once",
                         "low": [-1] * 7, "high": [1] * 7},
        contact_pairs=(), support_contact=True, geometry_source="collision",
        finger_names=("left_finger", "right_finger"),
    )


def next_frame(obs, **changes):
    return replace(obs, state_index=obs.state_index + 1, time_s=obs.time_s + obs.dt, **changes)


def shift(pose, delta):
    return replace(pose, xyz=tuple(np.asarray(pose.xyz) + delta))


def profile(**parameters):
    original = load_profile(0)
    return replace(original, parameters={**original.parameters, **parameters},
                   grasp_offset_bowl=(0.0, 0.0, 0.05),
                   grasp_orientation_bowl_xyzw=(0.0, 0.0, 0.0, 1.0))


def at_grasp(task_profile=None):
    task_profile = task_profile or profile()
    obs = observation()
    decision = advance(obs, task_profile=task_profile)
    for expected in ("APPROACH", "GRASP"):
        obs = next_frame(obs, ee=decision.target)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == expected
    return obs, decision, task_profile


def while_held(task_profile=None):
    obs, decision, task_profile = at_grasp(task_profile)
    return confirm_grasp(obs, decision, task_profile)


def confirm_grasp(obs, decision, task_profile, *, native=True):
    obs = next_frame(obs, finger_contacts=(True, True), target_grasped=native,
                     gripper_command=1.0, gripper_qpos=(0.01, -0.01),
                     contact_pairs=(("left_finger", "bowl"), ("right_finger", "bowl")))
    decision = advance(obs, decision.next_memory, task_profile)
    for _ in range(2):
        obs = next_frame(obs, ee=shift(obs.ee, [0, 0, 0.002]),
                         bowl=shift(obs.bowl, [0, 0, 0.002]))
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "LIFT"
    return obs, decision, task_profile


def at_release(task_profile=None):
    obs, decision, task_profile = while_held(task_profile)
    for _ in range(3):
        target = decision.target
        obs = next_frame(obs, ee=target,
                         bowl=shift(obs.bowl, np.asarray(target.xyz) - obs.ee.xyz),
                         support_contact=False, plate_contact=True)
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "RELEASE"
    return obs, decision, task_profile


def finish(obs, decision, task_profile, native_success=False):
    for _ in range(20):
        phase = decision.phase
        if phase == "DONE":
            break
        target = decision.target
        changes = {"ee": target, "support_contact": False}
        if phase in {"LIFT", "TRANSPORT", "PLACE"}:
            changes["bowl"] = shift(obs.bowl, np.asarray(target.xyz) - obs.ee.xyz)
            changes["plate_contact"] = phase == "PLACE"
        elif phase == "RELEASE":
            changes.update(finger_contacts=(False, False), target_grasped=False,
                           gripper_command=-1.0, gripper_qpos=(0.04, -0.04),
                           contact_pairs=(), plate_contact=True)
        elif phase == "RETREAT":
            changes["success"] = native_success
        obs = next_frame(obs, **changes)
        decision = advance(obs, decision.next_memory, task_profile)
    return obs, decision, task_profile


@pytest.mark.parametrize("contacts,native,expected", [
    ((True, True), True, True), ((True, True), None, True),
    ((True, True), False, True), ((False, False), True, False),
    ((True, False), True, False), ((None, True), True, None),
    ((None, None), None, None),
])
def test_grasp_evidence_requires_known_target_contacts_independently_of_native_flag(
        contacts, native, expected):
    assert grasp_evidence(replace(observation(), finger_contacts=contacts,
                                  target_grasped=native)) is expected


def test_task_support_and_hysteresis_have_explicit_boundaries():
    profiles = [load_profile(task) for task in range(10)]
    assert not profiles[4].supported
    assert not profiles[5].supported
    assert load_profile(5, allow_provisional=True).supported
    profile = profiles[0]
    between = (profile.value("xy_enter_m") + profile.value("xy_exit_m")) / 2
    assert not hysteresis(between, profile.value("xy_enter_m"), profile.value("xy_exit_m"))
    assert hysteresis(between, profile.value("xy_enter_m"), profile.value("xy_exit_m"), True)
    assert not hysteresis(profile.value("xy_exit_m") + 1e-6,
                          profile.value("xy_enter_m"), profile.value("xy_exit_m"), True)


@pytest.mark.parametrize("native_success", [False, True])
def test_normal_progression_uses_observed_grasp_release_and_native_success(native_success):
    obs, decision, task_profile = while_held()
    assert decision.guard_metrics["support_clearance_m"] < task_profile.value("lift_clearance_m")
    assert decision.held_object is not None
    obs, decision, task_profile = finish(obs, decision, task_profile, native_success)
    assert decision.phase == "DONE"
    assert decision.next_memory.history == (
        "START", "MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT",
        "PLACE", "RELEASE", "RETREAT", "DONE",
    )
    assert decision.status == ("complete" if native_success else "failed")
    assert decision.held_object is None
    assert not decision.planning_allowed
    assert not decision.unobserved_phases


@pytest.mark.parametrize("mode", ["empty_close", "distractor", "moving_bowl", "stationary_grasp",
                                  "moving_ee_only", "supported_push"])
def test_closing_or_incidental_motion_does_not_confirm_grasp(mode):
    obs, decision, task_profile = at_grasp()
    for _ in range(4):
        changes = dict(gripper_command=1.0, gripper_qpos=(0.005, -0.005))
        if mode == "distractor":
            changes["contact_pairs"] = (("left_finger", "other_bowl"),
                                        ("right_finger", "other_bowl"))
        elif mode == "moving_bowl":
            changes["bowl"] = shift(obs.bowl, [0.002, 0, 0])
        elif mode in {"stationary_grasp", "moving_ee_only"}:
            changes.update(finger_contacts=(True, True), target_grasped=True)
            if mode == "moving_ee_only":
                changes["ee"] = shift(obs.ee, [0, 0, 0.002])
        elif mode == "supported_push":
            changes.update(finger_contacts=(True, True), target_grasped=False,
                           ee=shift(obs.ee, [0.002, 0, 0]),
                           bowl=shift(obs.bowl, [0.002, 0, 0]))
        obs = next_frame(obs, **changes)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == "GRASP"
        assert decision.held_object is None


@pytest.mark.parametrize("native", [False, None])
def test_sustained_contacts_and_upward_comotion_confirm_grasp_without_native_flag(native):
    obs, decision, task_profile = at_grasp()
    _, decision, _ = confirm_grasp(obs, decision, task_profile, native=native)
    assert decision.held_object is not None and decision.planning_allowed
    assert decision.guard_metrics["native_grasped"] is native


def test_gradual_in_hand_rotation_updates_carried_pose_without_losing_possession():
    obs, decision, task_profile = while_held(profile(stall_timeout_s=10.0))
    held = decision.held_object
    offset = np.asarray(obs.bowl.xyz) - obs.ee.xyz
    for step in range(1, 41):
        angle = step * 0.015
        quaternion = (0, np.sin(angle / 2), 0, np.cos(angle / 2))
        bowl = Pose(tuple(np.asarray(obs.ee.xyz) + rotation_matrix(quaternion) @ offset),
                    quaternion)
        obs = next_frame(obs, bowl=bowl, target_grasped=step % 2 == 0)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.status == "running" and decision.planning_allowed
        assert decision.held_object.confirmed_state_index == held.confirmed_state_index
        assert decision.held_object.geometry_source == held.geometry_source
        assert decision.held_object.points_local == held.points_local
        np.testing.assert_allclose(decision.held_object.T_ee_bowl,
                                   relative_transform(obs.ee, obs.bowl), atol=1e-12)
        assert len(decision.next_memory.held_history) <= 5
    assert decision.guard_metrics["held_translation_drift_m"] > task_profile.value("relative_translation_m")
    assert decision.guard_metrics["held_rotation_drift_rad"] > task_profile.value("relative_rotation_rad")
    assert advance(obs, decision.next_memory, task_profile).next_memory is decision.next_memory


@pytest.mark.parametrize("increment_m", [0.03, 0.006])
def test_large_or_accumulated_relative_separation_cannot_refresh_carried_pose(increment_m):
    obs, decision, task_profile = while_held()
    trusted = decision.held_object.T_ee_bowl
    pending = 0
    for index in range(6):
        delta = increment_m if increment_m < 0.03 or index == 0 else 0
        obs = next_frame(obs, bowl=shift(obs.bowl, [delta, 0, 0]), target_grasped=False)
        decision = advance(obs, decision.next_memory, task_profile)
        if decision.phase == "RECOVER":
            break
        if decision.planning_allowed:
            trusted = decision.held_object.T_ee_bowl
        else:
            pending += 1
            assert decision.held_object.T_ee_bowl == trusted
            assert decision.intended_contacts == ()
    assert pending == 2 and decision.phase == "RECOVER"
    assert decision.reason == "possession_lost" and decision.held_object is None
    assert decision.next_memory.held_history == () and decision.next_memory.held_reference is None


def test_static_displaced_bowl_cannot_reconfirm_a_grip_from_contacts_alone():
    obs, decision, task_profile = while_held(profile(stall_timeout_s=0.2))
    held = decision.held_object
    obs = next_frame(obs, bowl=shift(obs.bowl, [0.03, 0, 0]))
    for _ in range(6):
        decision = advance(obs, decision.next_memory, task_profile)
        assert not decision.planning_allowed and decision.intended_contacts == ()
        assert decision.held_object == held
        if decision.status == "fallback_required":
            break
        assert decision.reason == "held_motion_unconfirmed"
        obs = next_frame(obs)
    assert decision.status == "fallback_required" and decision.reason == "phase_stalled"


def test_restored_contacts_need_fresh_comotion_before_a_displaced_regrip_is_accepted():
    obs, decision, task_profile = while_held()
    held = decision.held_object
    obs = next_frame(obs, finger_contacts=(False, True), target_grasped=False)
    decision = advance(obs, decision.next_memory, task_profile)
    assert not decision.planning_allowed
    obs = next_frame(obs, bowl=shift(obs.bowl, [0.02, 0, 0]),
                     finger_contacts=(True, True), target_grasped=True)
    for step in range(3):
        if step:
            obs = next_frame(obs, ee=shift(obs.ee, [0, 0, 0.003]),
                             bowl=shift(obs.bowl, [0, 0, 0.003]))
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.held_object.confirmed_state_index == held.confirmed_state_index
        if step < 2:
            assert not decision.planning_allowed and decision.held_object == held
    assert decision.phase == "LIFT" and decision.planning_allowed
    assert decision.guard_metrics["held_motion_reconfirmed"]
    assert decision.reason == "possession_reconfirmed"
    np.testing.assert_allclose(decision.held_object.T_ee_bowl,
                               relative_transform(obs.ee, obs.bowl), atol=1e-12)


@pytest.mark.parametrize("contacts", [(False, False), (None, True)])
def test_transient_contact_gap_keeps_last_trusted_pose_and_can_reconfirm(contacts):
    obs, decision, task_profile = while_held()
    held, history = decision.held_object, decision.next_memory.held_history
    obs = next_frame(obs, finger_contacts=contacts, target_grasped=False,
                     bowl=shift(obs.bowl, [0.003, 0, 0]))
    decision = advance(obs, decision.next_memory, task_profile)
    assert not decision.planning_allowed and decision.held_object == held
    assert decision.next_memory.held_history == history
    obs = next_frame(obs, finger_contacts=(True, True), target_grasped=False)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "LIFT" and decision.planning_allowed
    assert decision.next_memory.loss_started_at is None
    assert decision.held_object.confirmed_state_index == held.confirmed_state_index
    np.testing.assert_allclose(decision.held_object.T_ee_bowl,
                               relative_transform(obs.ee, obs.bowl), atol=1e-12)


def test_unknown_evidence_suspends_grasp_and_breaks_a_loss_streak():
    obs, decision, task_profile = at_grasp()
    obs = next_frame(obs, finger_contacts=(None, True), target_grasped=None)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "GRASP"
    assert not decision.planning_allowed
    assert decision.next_memory.grasp_started_at is None

    obs, decision, task_profile = while_held(task_profile)
    obs = next_frame(obs, finger_contacts=(False, False), target_grasped=False)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "LIFT" and decision.held_object is not None
    assert not decision.planning_allowed
    obs = next_frame(obs, finger_contacts=(None, True), target_grasped=None)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "LIFT" and decision.held_object is not None
    assert decision.next_memory.loss_started_at is None
    assert not decision.planning_allowed
    for _ in range(3):
        obs = next_frame(obs, finger_contacts=(False, False), target_grasped=False,
                         support_contact=False)
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "RECOVER"
    assert decision.held_object is None
    assert decision.intended_contacts == ()
    assert not decision.planning_allowed
    assert decision.next_memory.retry_count == 1


def test_native_success_can_finish_while_held_without_inventing_release_or_retreat():
    obs, decision, task_profile = while_held()
    obs = next_frame(obs, success=True)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "DONE" and decision.status == "complete"
    assert {"RELEASE", "RETREAT"} <= set(decision.unobserved_phases)
    assert "RELEASE" not in decision.next_memory.history
    assert decision.target is None and not decision.planning_allowed
    previous = decision.next_memory
    invalid = advance(next_frame(obs, ee=Pose((np.nan, 0, 0), (0, 0, 0, 1))),
                      previous, task_profile)
    assert invalid.status == "invalid_input" and invalid.next_memory is previous


def test_release_requires_observed_separation_open_command_and_plate_contact():
    for contacts, native, command, plate_contact in [((True, True), False, -1.0, True),
                                                     ((False, False), False, 1.0, True),
                                                     ((None, None), None, -1.0, None)]:
        obs, decision, task_profile = at_release()
        for _ in range(3):
            obs = next_frame(obs, finger_contacts=contacts, target_grasped=native,
                             gripper_command=command, plate_contact=plate_contact)
            decision = advance(obs, decision.next_memory, task_profile)
            assert "RETREAT" not in decision.next_memory.history
            assert decision.planning_allowed == (contacts == (True, True))
        assert (decision.held_object is not None) == (contacts != (False, False))


def test_release_drop_clears_possession_without_claiming_a_supported_release():
    obs, decision, task_profile = at_release()
    obs = next_frame(obs, finger_contacts=(None, None), target_grasped=None,
                     plate_contact=None)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "RELEASE" and decision.held_object is not None
    assert not decision.planning_allowed
    for index in range(3):
        obs = next_frame(obs, finger_contacts=(False, False), target_grasped=False,
                         gripper_command=-1.0, plate_contact=False)
        decision = advance(obs, decision.next_memory, task_profile)
        assert not decision.planning_allowed
        if index == 0:
            assert decision.held_object is not None
    assert decision.phase == "RECOVER" or decision.status == "fallback_required"
    assert decision.held_object is None and decision.intended_contacts == ()
    assert "RETREAT" not in decision.next_memory.history


@pytest.mark.parametrize("first_plate_contact", [False, True])
def test_release_and_loss_confirmation_restart_when_support_evidence_changes(first_plate_contact):
    obs, decision, task_profile = at_release()
    for _ in range(2):
        obs = next_frame(obs, finger_contacts=(False, False), target_grasped=False,
                         gripper_command=-1.0, plate_contact=first_plate_contact)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == "RELEASE" and decision.held_object is not None
    for index in range(3):
        obs = next_frame(obs, plate_contact=not first_plate_contact)
        decision = advance(obs, decision.next_memory, task_profile)
        if index < 2:
            assert decision.phase == "RELEASE" and decision.held_object is not None
    assert decision.held_object is None
    if first_plate_contact:
        assert decision.phase == "RECOVER" or decision.status == "fallback_required"
        assert "RETREAT" not in decision.next_memory.history
    else:
        assert decision.phase == "RETREAT"


def test_native_success_during_release_leaves_release_and_retreat_unobserved():
    obs, decision, task_profile = at_release()
    completed = advance(next_frame(obs, success=True), decision.next_memory, task_profile)
    assert completed.status == "complete" and completed.phase == "DONE"
    assert {"RELEASE", "RETREAT"} <= set(completed.unobserved_phases)


def test_second_loss_returns_a_stable_fallback_after_one_observed_recovery():
    obs, decision, task_profile = while_held()
    for _ in range(3):
        obs = next_frame(obs, finger_contacts=(False, False), target_grasped=False,
                         gripper_command=-1.0)
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "RECOVER"
    obs = next_frame(obs, support_contact=True)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "MOVE_ABOVE"
    for _ in range(2):
        obs = next_frame(obs, ee=decision.target)
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "GRASP"
    obs, decision, task_profile = confirm_grasp(obs, decision, task_profile)
    for _ in range(3):
        obs = next_frame(obs, finger_contacts=(False, False), target_grasped=False,
                         support_contact=False)
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.status == "fallback_required" and decision.held_object is None
    assert decision.intended_contacts == () and not decision.planning_allowed
    assert decision.next_memory.retry_count == 1
    assert advance(obs, decision.next_memory, task_profile) == decision
    for _ in range(2):
        obs = next_frame(obs)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.status == "fallback_required" and decision.held_object is None


@pytest.mark.parametrize("previous_status", ["fallback_required", "failed"])
def test_native_success_supersedes_an_earlier_terminal_outcome(previous_status):
    if previous_status == "failed":
        obs, decision, task_profile = finish(*while_held())
    else:
        obs, decision, task_profile = while_held(profile(stall_timeout_s=0.2))
        for _ in range(6):
            obs = next_frame(obs)
            decision = advance(obs, decision.next_memory, task_profile)
            if decision.status == "fallback_required":
                break
    assert decision.status == previous_status
    history = decision.next_memory.history
    completed = advance(next_frame(obs, success=True), decision.next_memory, task_profile)
    assert completed.status == "complete" and completed.phase == "DONE"
    assert completed.next_memory.history == (history if history[-1] == "DONE"
                                             else history + ("DONE",))
    if "RELEASE" not in history:
        assert "RELEASE" not in completed.next_memory.history
        assert "RELEASE" in completed.unobserved_phases


def test_one_recovery_attempt_requires_a_safely_supported_bowl():
    task_profile = profile(stall_timeout_s=0.2)
    obs, decision, _ = at_grasp(task_profile)
    for _ in range(8):
        obs = next_frame(obs)
        decision = advance(obs, decision.next_memory, task_profile)
        if decision.phase == "RECOVER":
            break
    assert decision.phase == "RECOVER" and decision.next_memory.retry_count == 1
    assert decision.target is None
    obs = next_frame(obs, support_contact=True)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "MOVE_ABOVE"
    for _ in range(12):
        changes = {"ee": decision.target} if decision.phase in {"MOVE_ABOVE", "APPROACH"} else {}
        obs = next_frame(obs, **changes)
        decision = advance(obs, decision.next_memory, task_profile)
        if decision.status == "fallback_required":
            break
    assert decision.status == "fallback_required"
    assert decision.next_memory.retry_count == 1
    assert decision.held_object is None and decision.target is None


def test_unsafe_recovery_and_stalled_held_motion_require_fallback():
    task_profile = profile(stall_timeout_s=0.2, recovery_timeout_s=0.2)
    obs, decision, _ = at_grasp(task_profile)
    for _ in range(12):
        obs = next_frame(obs, support_contact=False)
        decision = advance(obs, decision.next_memory, task_profile)
        if decision.status == "fallback_required":
            break
    assert decision.status == "fallback_required" and decision.reason == "recovery_not_safe"
    obs, decision, _ = while_held(task_profile)
    for _ in range(6):
        obs = next_frame(obs)
        decision = advance(obs, decision.next_memory, task_profile)
        if decision.status == "fallback_required":
            break
    assert decision.status == "fallback_required" and decision.reason == "phase_stalled"
    assert decision.held_object is not None
    assert decision.next_memory.retry_count == 0


def test_phase_timeout_is_bounded_even_when_stall_timeout_is_longer():
    task_profile = profile(phase_timeout_s=0.15, stall_timeout_s=10.0)
    obs, decision, _ = at_grasp(task_profile)
    for _ in range(4):
        obs = next_frame(obs)
        decision = advance(obs, decision.next_memory, task_profile)
        if decision.phase == "RECOVER":
            break
    assert decision.phase == "RECOVER" and decision.reason == "phase_timeout"
    assert decision.next_memory.retry_count == 1 and not decision.planning_allowed


def test_unsupported_task_falls_back_and_initial_native_success_terminates():
    obs = replace(observation(), case=CaseKey(4, 0, 0))
    unsupported = advance(obs, task_profile=load_profile(4))
    assert unsupported.status == "fallback_required" and unsupported.target is None
    obs = replace(observation(), case=CaseKey(8, 0, 0), success=True)
    complete = advance(obs, task_profile=load_profile(8))
    assert complete.phase == "DONE" and complete.status == "complete"
    assert {"RELEASE", "RETREAT"} <= set(complete.unobserved_phases)


def test_minimum_dwell_and_idempotence_do_not_count_duplicate_frames():
    task_profile = profile()
    obs = replace(observation(), dt=0.01,
                  action_metadata={**observation().action_metadata, "control_freq": 100})
    decision = advance(obs, task_profile=task_profile)
    before = repr(obs)
    for _ in range(5):
        duplicate = advance(obs, decision.next_memory, task_profile)
        assert duplicate == decision
        assert duplicate.next_memory is decision.next_memory
    assert repr(obs) == before
    for index in range(1, 6):
        obs = next_frame(obs, ee=decision.target)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == ("APPROACH" if index == 5 else "MOVE_ABOVE")


@pytest.mark.parametrize("problem", [
    "same_state_changed", "skipped_index", "decreasing_time", "wrong_dt", "wrong_reset",
    "wrong_case", "nan", "quaternion", "controller_frame", "quaternion_convention",
    "gripper_bounds", "bowl_role", "plate_role", "support_role", "source_identity",
    "geometry_source", "controller_changed",
])
def test_invalid_observations_preserve_memory(problem):
    obs, task_profile = observation(), profile()
    first = advance(obs, task_profile=task_profile)
    candidate = next_frame(obs)
    if problem == "same_state_changed":
        candidate = replace(obs, bowl=shift(obs.bowl, [0.01, 0, 0]))
    elif problem == "skipped_index":
        candidate = replace(candidate, state_index=2)
    elif problem == "decreasing_time":
        candidate = replace(candidate, time_s=0.0)
    elif problem == "wrong_dt":
        candidate = replace(candidate, dt=0.1)
    elif problem == "wrong_reset":
        candidate = replace(candidate, reset_id="episode-1")
    elif problem == "wrong_case":
        candidate = replace(candidate, case=CaseKey(0, 1, 0))
    elif problem == "nan":
        candidate = replace(candidate, bowl=Pose((np.nan, 0, 0), (0, 0, 0, 1)))
    elif problem == "quaternion":
        candidate = replace(candidate, ee=Pose(obs.ee.xyz, (0, 0, 0, 0)))
    elif problem == "controller_frame":
        candidate = replace(candidate, action_metadata={**obs.action_metadata, "frame": "body"})
    elif problem == "quaternion_convention":
        candidate = replace(candidate,
                            action_metadata={**obs.action_metadata, "ee_quaternion": "wxyz"})
    elif problem == "gripper_bounds":
        candidate = replace(candidate, gripper_command=2.0)
    elif problem in {"bowl_role", "plate_role", "support_role"}:
        role = problem.removesuffix("_role")
        candidate = replace(candidate, **{f"{role}_name": f"different_{role}"})
    elif problem == "source_identity":
        candidate = replace(candidate, source_identity="different_trace")
    elif problem == "geometry_source":
        candidate = replace(candidate, geometry_source="different_collision_geometry")
    elif problem == "controller_changed":
        candidate = replace(candidate, action_metadata={**obs.action_metadata, "high": [0.9] * 7})
    decision = advance(candidate, first.next_memory, task_profile)
    assert decision.status == "invalid_input"
    assert decision.next_memory is first.next_memory
    assert decision.target is None and not decision.planning_allowed


def test_profile_changes_require_reset_and_a_new_episode_accepts_explicit_reset():
    obs, task_profile = observation(), profile()
    decision = advance(obs, task_profile=task_profile)
    changed = replace(task_profile, config_hash="changed")
    rejected = advance(next_frame(obs), decision.next_memory, changed)
    assert rejected.status == "invalid_input"
    assert rejected.next_memory is decision.next_memory
    new_episode = replace(obs, case=CaseKey(0, 1, 0), reset_id="episode-1")
    restarted = advance(new_episode, reset_memory(), changed)
    assert restarted.phase == "MOVE_ABOVE" and restarted.status == "running"


def test_observations_copy_mutable_geometry_and_controller_inputs():
    obs = observation()
    points = np.array(obs.bowl_points_local)
    metadata = {**obs.action_metadata, "low": [-1] * 7}
    copied = replace(obs, bowl_points_local=points, action_metadata=metadata)
    points[:] = np.nan
    metadata["low"][-1] = 4
    copied.validate()
    assert copied.action_metadata["low"][-1] == -1
    assert np.isfinite(copied.bowl_points_local).all()


@pytest.mark.parametrize("problem", ["schema", "units", "grasp_quaternion", "support_flag",
                                    "hysteresis_alias", "timeout_alias", "retry_alias",
                                    "grasp_confirmation_alias", "loss_confirmation_alias"])
def test_malformed_configuration_is_rejected(tmp_path, problem):
    path = Path(__file__).resolve().parents[1] / "configs/phases/fsm.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if problem == "schema":
        config["schema_version"] = 100
    elif problem == "units":
        config["parameters"]["lift_clearance_m"]["unit"] = "cm"
    elif problem == "grasp_quaternion":
        config["task_overrides"]["0"]["task_profile"]["value"]["grasp_orientation_bowl_xyzw"] = [0, 0, 0, 0]
    elif problem == "support_flag":
        config["task_overrides"]["0"]["task_profile"]["value"]["supported"] = "false"
    elif problem == "hysteresis_alias":
        config["parameters"]["hysteresis"]["value"]["xy"]["enter"] = 0.03
    elif problem == "timeout_alias":
        config["parameters"]["timeout_s"]["value"] = 9.0
    elif problem == "retry_alias":
        config["parameters"]["max_retries"]["value"] = 2
    else:
        prefix = problem.split("_")[0]
        config["parameters"][f"{prefix}_confirm_steps"]["value"] = 4
    malformed = tmp_path / "fsm.json"
    malformed.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        load_profile(0, malformed)


def at_transport(source_height_m=0.8):
    obs, decision, task_profile = while_held()
    if source_height_m != obs.support_height_m:
        obs = next_frame(obs, support_height_m=source_height_m)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == "LIFT"
    assert decision.guard_metrics["support_clearance_m"] < task_profile.value("lift_clearance_m")
    target = decision.target
    obs = next_frame(obs, ee=target, support_contact=False,
                     bowl=shift(obs.bowl, np.asarray(target.xyz) - obs.ee.xyz))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "TRANSPORT"
    return obs, decision, task_profile


def descent_case(phase):
    if phase == "MOVE_ABOVE":
        task_profile = profile()
        obs = replace(observation(), ee=Pose((0.18, 0.0, 0.98), (0, 0, 0, 1)))
        decision = advance(obs, task_profile=task_profile)
    else:
        obs, decision, task_profile = at_transport()
        delta = np.array([0.48, 0.1, 0.94]) - obs.bowl.xyz
        obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == phase
    return obs, decision, task_profile


@pytest.mark.parametrize("phase,following", [("MOVE_ABOVE", "APPROACH"), ("TRANSPORT", "PLACE")])
def test_two_goal_directed_descents_handoff_before_tight_xy_alignment(phase, following):
    obs, decision, task_profile = descent_case(phase)
    previous_target_z = decision.target.xyz[2]
    for index in range(2):
        changes = {"ee": shift(obs.ee, [-0.005, 0, -0.004])}
        if phase == "TRANSPORT":
            changes["bowl"] = shift(obs.bowl, [-0.005, 0, -0.004])
        obs = next_frame(obs, **changes)
        decision = advance(obs, decision.next_memory, task_profile)
        metric = "grasp_xy_error_m" if phase == "MOVE_ABOVE" else "placement_xy_error_m"
        assert decision.guard_metrics[metric] > task_profile.value("xy_enter_m")
        if index == 0:
            assert decision.phase == phase
            duplicate = advance(obs, decision.next_memory, task_profile)
            assert duplicate == decision and duplicate.next_memory is decision.next_memory
    assert decision.phase == following
    assert decision.target.xyz[2] < previous_target_z


@pytest.mark.parametrize("phase", ["MOVE_ABOVE", "TRANSPORT"])
@pytest.mark.parametrize("problem", ["outside_corridor", "moving_away"])
def test_descent_outside_the_corridor_or_away_from_the_goal_does_not_handoff(phase, problem):
    obs, decision, task_profile = descent_case(phase)
    if problem == "outside_corridor":
        changes = {"ee": shift(obs.ee, [0.1, 0, 0])}
        if phase == "TRANSPORT":
            changes["bowl"] = shift(obs.bowl, [0.1, 0, 0])
        obs = next_frame(obs, **changes)
        decision = advance(obs, decision.next_memory, task_profile)
    delta = [0, 0, -0.004] if problem == "outside_corridor" else [0.008, 0, -0.002]
    for _ in range(3):
        changes = {"ee": shift(obs.ee, delta)}
        if phase == "TRANSPORT":
            changes["bowl"] = shift(obs.bowl, delta)
        obs = next_frame(obs, **changes)
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == phase


@pytest.mark.parametrize("plate_gap_m", [0.02, -0.01])
def test_placement_handoff_uses_plate_height_after_source_clearance(plate_gap_m):
    obs, decision, task_profile = at_transport(source_height_m=1.0)
    destination = np.array([*obs.plate.xyz[:2], obs.plate_height_m + 0.02 + plate_gap_m])
    delta = destination - obs.bowl.xyz
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.guard_metrics["support_clearance_m"] < 0
    assert decision.held_object is not None
    if plate_gap_m >= 0:
        assert decision.phase == "PLACE"
    else:
        assert decision.phase != "PLACE"


def test_move_above_handoff_leaves_fine_alignment_to_approach():
    task_profile = profile()
    obs = replace(observation(), ee=Pose((0.141, 0.0, 0.94), (0, 0, 0, 1)))
    decision = advance(obs, task_profile=task_profile)
    assert decision.phase == "MOVE_ABOVE"
    decision = advance(next_frame(obs), decision.next_memory, task_profile)
    assert decision.phase == "APPROACH"
    obs = next_frame(next_frame(obs), ee=Pose((0.141, 0.0, 0.87), (0, 0, 0, 1)))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "APPROACH"
    assert decision.guard_metrics["grasp_xy_error_m"] > task_profile.value("xy_enter_m")


@pytest.mark.parametrize("offset, contact, phase", [
    (0.027, False, "PLACE"), (0.027, True, "RELEASE"), (0.032, True, "PLACE"),
])
def test_place_widens_the_release_gate_only_with_plate_contact(offset, contact, phase):
    obs, decision, task_profile = at_transport()
    delta = np.asarray((*obs.plate.xyz[:2], obs.plate_height_m + 0.07)) - obs.bowl.xyz
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "PLACE"
    gap = task_profile.value("placement_gap_m")
    delta = [offset, 0, obs.plate_height_m + 0.02 + gap - obs.bowl.xyz[2]]
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta), plate_contact=contact)
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == phase


def test_place_counts_lateral_progress_at_plate_height():
    obs, decision, task_profile = at_transport()
    destination = (*obs.plate.xyz[:2], obs.plate_height_m + 0.07)
    delta = np.asarray(destination) - obs.bowl.xyz
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "PLACE"

    gap = task_profile.value("placement_gap_m")
    delta = [0.06, 0, obs.plate_height_m + 0.02 + gap - obs.bowl.xyz[2]]
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    for _ in range(int(task_profile.value("stall_timeout_s") / obs.dt) + 2):
        delta = [-0.0005, 0, 0]
        obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == "PLACE" and decision.planning_allowed

    delta = [obs.plate.xyz[0] - obs.bowl.xyz[0], 0, 0]
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "RELEASE"


def test_place_counts_centering_progress_even_when_the_bowl_rises():
    obs, decision, task_profile = at_transport()
    delta = np.asarray((*obs.plate.xyz[:2], obs.plate_height_m + 0.14)) - obs.bowl.xyz
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.phase == "PLACE"

    delta = [0.07, 0, 0]
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    initial_distance = decision.guard_metrics["placement_distance_m"]
    frames = int(task_profile.value("stall_timeout_s") / obs.dt) + 2
    for _ in range(frames):
        delta = [-0.0005, 0, 0.001]
        obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
        decision = advance(obs, decision.next_memory, task_profile)
        assert decision.phase == "PLACE" and decision.planning_allowed
    assert decision.guard_metrics["placement_distance_m"] > initial_distance

    delta = [obs.plate.xyz[0] - obs.bowl.xyz[0], 0, 0]
    obs = next_frame(obs, ee=shift(obs.ee, delta), bowl=shift(obs.bowl, delta))
    decision = advance(obs, decision.next_memory, task_profile)
    assert decision.next_memory.best_error == decision.guard_metrics["placement_distance_m"]
    assert decision.next_memory.last_progress_at == obs.time_s

    for _ in range(frames):
        obs = next_frame(obs)
        decision = advance(obs, decision.next_memory, task_profile)
    assert decision.status == "fallback_required" and decision.reason == "phase_stalled"


@pytest.mark.parametrize("possession", ["missing", "lost", "unknown"])
def test_diagonal_placement_handoff_requires_current_possession(possession):
    obs, decision, task_profile = descent_case("TRANSPORT")
    if possession == "missing":
        missing = replace(decision.next_memory, held_object=None)
        rejected = advance(next_frame(obs), missing, task_profile)
        assert rejected.status == "invalid_input" and rejected.next_memory is missing
        assert not rejected.planning_allowed
        return
    evidence = (False, False) if possession == "lost" else (None, None)
    for _ in range(3):
        obs = next_frame(obs, ee=shift(obs.ee, [-0.005, 0, -0.004]),
                         bowl=shift(obs.bowl, [-0.005, 0, -0.004]),
                         finger_contacts=evidence, target_grasped=evidence[0])
        decision = advance(obs, decision.next_memory, task_profile)
        assert "PLACE" not in decision.next_memory.history
        assert not decision.planning_allowed
    assert (decision.held_object is None) == (possession == "lost")
