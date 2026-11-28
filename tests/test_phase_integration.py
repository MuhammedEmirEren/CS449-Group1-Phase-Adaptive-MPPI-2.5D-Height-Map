import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases import AlignmentResult, FSM, IntendedContact, Phase, PhaseDecision, PhaseStatus
from phase_mppi.phases.configuration import load_configuration
from phase_mppi.phases.contracts import Contact, NominalReference, content_hash, plain
from phase_mppi.phases.observations import Pose as CorePose
from phase_mppi.phases.providers import build_components, core_observation, project_observation
from phase_mppi.vla.references import load_registered_reference
from phase_fixtures import components, held_object, observation, reference
from test_phase_fsm import next_frame, observation as core_fixture, shift

REPO = Path(__file__).resolve().parents[1]
RUN_ID = "20261019T210917210892Z"
RECORDED_TASK0 = REPO / "data/nominal" / RUN_ID / "task00_init000_seed0"


@pytest.fixture(scope="module")
def provider_config():
    config = load_configuration(REPO / "configs/phases")
    component_values = plain(config.components)
    profile = component_values["fsm"]["task_overrides"]["0"]["task_profile"]["value"]
    profile.update(grasp_offset_bowl=[0, 0, 0.05], grasp_orientation_bowl_xyzw=[0, 0, 0, 1])
    profile["calibration"]["status"] = "synthetic"
    hashes = {**config.file_hashes, "fsm.json": content_hash(component_values["fsm"])}
    return replace(config, components=component_values, file_hashes=hashes)


def enriched_observation():
    obs = core_fixture()
    return replace(obs, reset_id="0"*64, action_metadata={
        **obs.action_metadata, "input_min": [-1]*6, "input_max": [1]*6,
        "output_min": [-0.05]*3 + [-0.5]*3, "output_max": [0.05]*3 + [0.5]*3,
    })


def provider_at_lift(config, align=None):
    production = build_components(config)
    if align is not None:
        production = replace(production, align=align)
    fsm = FSM(production, config.sha256)
    core = enriched_observation()
    shared = project_observation(core)
    ref = (NominalReference(case=core.case, trajectory_sha256="a"*64,
                           validation_status="verified", actions=[(0,)*7]*100,
                           controller=shared.controller) if align is not None else None)
    output = fsm.update(shared, None, ref)
    for expected in (Phase.APPROACH, Phase.GRASP):
        target = output.target_pose
        core = next_frame(core, ee=CorePose(target.xyz, target.quat_xyzw))
        output = fsm.update(project_observation(core), output, ref)
        assert output.phase == expected
    core = next_frame(core, finger_contacts=(True, True), target_grasped=True,
                      gripper_command=1.0, gripper_qpos=(0.01, -0.01),
                      contact_pairs=(("left_finger", "bowl"), ("right_finger", "bowl")))
    output = fsm.update(project_observation(core), output, ref)
    for _ in range(2):
        core = next_frame(core, ee=shift(core.ee, [0, 0, 0.002]),
                          bowl=shift(core.bowl, [0, 0, 0.002]))
        output = fsm.update(project_observation(core), output, ref)
    assert output.phase == Phase.LIFT
    return core, output, fsm, ref


def facade(**kwargs):
    return FSM(components(), "f"*64, **kwargs)


def test_generic_consumer_preserves_nominal_commands_and_carries_geometry():
    def advance(obs, memory):
        return PhaseDecision(phase=Phase.PLACE, status=PhaseStatus.RUNNING, reason="synthetic",
                             target_pose=obs.ee_pose, held_object=held_object(),
                             intended_contacts=(IntendedContact("bowl", "plate", 0.001),))

    ref = reference()
    output = FSM(components(advance=advance), "f"*64).update(observation(), None, ref)
    assert output.planning_allowed and output.benchmark_eligible
    candidate = np.array(ref.actions[0]) + np.array(output.action_mask)*np.ones(7)*0.2
    np.testing.assert_array_equal(candidate[[0, 1, 3, 4, 5, 6]], np.array(ref.actions[0])[[0, 1, 3, 4, 5, 6]])
    assert candidate[2] == 0.5 and ref.actions[0][2] == 0.3
    assert output.decision.held_object.lower_surface_ee_xyz_m[2] == -0.08
    assert output.decision.intended_contacts[0].object_b == "plate"


def test_duplicate_observation_is_idempotent_and_reset_clears_all_context():
    fsm, ref = facade(), reference()
    first = fsm.update(observation(), None, ref)
    assert fsm.update(observation(), first, ref) is first
    second = fsm.update(observation(1), first, ref)
    assert second.next_context.decision_memory["calls"] == 2
    assert fsm.update(observation(), fsm.reset(), ref).next_context.decision_memory["calls"] == 1
    with pytest.raises(TypeError):
        first.next_context.decision_memory["calls"] = 100


@pytest.mark.parametrize("change", [
    dict(reset_hash="1"*64), dict(time_s=-0.1), dict(state_index=0, time_s=0.02),
    dict(case=CaseKey(0, 1, 0)),
])
def test_stale_or_cross_episode_context_cannot_be_reused(change):
    fsm, ref = facade(), reference()
    first = fsm.update(observation(), None, ref)
    with pytest.raises(ValueError):
        fsm.update(replace(observation(1), **change), first, ref)


def test_backwards_time_config_and_reference_changes_require_explicit_reset():
    fsm, ref = facade(), reference()
    first = fsm.update(observation(1), None, ref)
    with pytest.raises(ValueError, match="backwards"):
        fsm.update(observation(), first, ref)
    with pytest.raises(ValueError, match="reset"):
        FSM(components(), "e"*64).update(observation(2), first, ref)
    with pytest.raises(ValueError, match="reset"):
        fsm.update(observation(2), first, replace(ref, trajectory_sha256="b"*64))


def test_shifted_case_uses_exact_nominal_init_and_provisional_requires_opt_in():
    shifted = observation(case=CaseKey(0, 0, 0, variant_id="object_only_x+0.05"))
    assert facade().update(shifted, None, reference()).planning_allowed
    with pytest.raises(ValueError, match="exact"):
        facade().update(shifted, None, reference(case=CaseKey(0, 1, 0)))
    with pytest.raises(ValueError, match="opt-in"):
        facade().update(observation(), None, reference(status="provisional"))
    result = facade(allow_provisional=True).update(observation(), None, reference(status="provisional"))
    assert result.planning_allowed and not result.benchmark_eligible
    diagnostic = facade().update(observation(), None, None)
    assert not diagnostic.planning_allowed and diagnostic.action_mask == (0,)*7
    assert diagnostic.planning_reason == "no_permitted_reference"


def test_named_coordinate_mask_is_checked_in_actual_order():
    obs = observation(order=("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y"))
    ref = reference(controller=obs.controller)
    result = facade().update(obs, None, ref)
    assert result.action_mask == (0, 0, 0, 0, 0, 1, 0)
    with pytest.raises(ValueError, match="semantics"):
        facade().update(obs, None, reference())


@pytest.mark.parametrize("mask", [(0, 0, 1, 0, 0, 0, 1), (0, 0, 1, 1, 0, 0, 0),
                                  (0, 0, 0.5, 0, 0, 0, 0), (0, 0, float("nan"), 0, 0, 0, 0)])
def test_invalid_or_gripper_rotation_masks_never_reach_consumers(mask):
    with pytest.raises(ValueError):
        FSM(components(mask=lambda o, d: mask), "f"*64).update(observation(), None, reference())


def test_full_arm_requires_opt_in_and_respects_planning_veto(provider_config):
    production = build_components(provider_config, mode="full_arm")
    obs = observation(order=("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y"))
    ref = reference(controller=obs.controller)

    def advance(state, memory):
        return PhaseDecision(phase="MOVE_ABOVE", status="running", target_pose=state.ee_pose,
                             reason="running" if not memory else "guard_veto",
                             planning_allowed=not memory)

    fixture = components(advance=advance, mask=production.mask)
    default = FSM(fixture, provider_config.sha256)
    with pytest.raises(ValueError, match="rotation"):
        default.update(obs, None, ref)

    fsm = FSM(fixture, provider_config.sha256, full_arm=True)
    output = fsm.update(obs, None, ref)
    assert output.planning_allowed
    assert output.action_mask == (0, 1, 1, 1, 1, 1, 1)
    with pytest.raises(ValueError, match="explicitly reset"):
        default.update(obs, output, ref)

    paused = fsm.update(replace(obs, state_index=1, time_s=0.05), output, ref)
    assert not paused.planning_allowed and paused.planning_reason == "guard_veto"
    assert paused.action_mask == (0,)*7
    assert paused.alignment.cursor == output.alignment.cursor


def test_full_arm_rejects_gripper_perturbations():
    fsm = FSM(components(mask=lambda o, d: (1,)*7), "f"*64, full_arm=True)
    with pytest.raises(ValueError, match="preserve the gripper"):
        fsm.update(observation(), None, reference())


def test_no_grasp_cannot_appear_as_transport_and_native_success_is_not_invented():
    def missed_grasp(obs, memory):
        return PhaseDecision(phase="TRANSPORT", status="running", reason="bad provider",
                             target_pose=obs.ee_pose)

    with pytest.raises(ValueError, match="carried-object"):
        FSM(components(advance=missed_grasp), "f"*64).update(observation(), None, reference())
    def false_success(obs, memory):
        return PhaseDecision(phase="DONE", status="complete", reason="bad provider")

    fsm = FSM(components(advance=false_success), "f"*64)
    with pytest.raises(ValueError, match="native"):
        fsm.update(observation(), None, reference())
    result = fsm.update(observation(official_success=True), None, reference())
    assert not result.planning_allowed and result.phase == Phase.DONE


def test_drop_recovery_clears_carried_geometry_and_unsupported_tasks_are_nonplanning():
    def advance(obs, memory):
        return PhaseDecision(phase="RECOVER", status="fallback_required", reason="confirmed_drop",
                             next_memory={"attempts": 1})

    result = FSM(components(advance=advance), "f"*64).update(observation(), None, reference())
    assert result.decision.held_object is None and result.decision.intended_contacts == ()
    assert not result.planning_allowed and result.action_mask == (0,)*7
    for task_id in range(10):
        def unsupported(obs, memory):
            return PhaseDecision(phase="START", status="unsupported", reason="profile_unavailable")

        obs = observation(case=CaseKey(task_id, 0, 0))
        output = FSM(components(advance=unsupported), "f"*64).update(obs)
        assert not output.planning_allowed and output.action_mask == (0,)*7


def test_alignment_rejects_backwards_cursor_and_does_not_pad_end_actions():
    def align(obs, decision, ref, memory):
        cursor = 2 if obs.state_index == 0 else 1
        return AlignmentResult(segment=(0, 5), cursor=cursor, progress=0.5,
                               usable_horizon=1, reason="bad cursor fixture")

    fsm, ref = FSM(components(align=align), "f"*64), reference()
    first = fsm.update(observation(), None, ref)
    with pytest.raises(ValueError, match="backwards"):
        fsm.update(observation(1), first, ref)
    last = facade().update(observation(5), None, ref)
    assert not last.planning_allowed and last.planning_reason == "reference_horizon_exhausted"
    assert last.alignment.usable_horizon == 0


def test_native_success_stops_planning_even_if_provider_has_not_changed_phase_yet():
    result = facade().update(observation(official_success=True), None, reference())
    assert not result.planning_allowed and result.action_mask == (0,)*7
    assert result.planning_reason == "native_task_complete"


@pytest.mark.parametrize("native_success", [False, True])
def test_real_provider_reaches_terminal_state_without_inventing_success(provider_config, native_success):
    core, output, fsm, ref = provider_at_lift(provider_config)
    for _ in range(20):
        phase, target = output.phase, output.target_pose
        if phase == Phase.DONE:
            break
        changes = dict(ee=CorePose(target.xyz, target.quat_xyzw), support_contact=False)
        if phase in (Phase.LIFT, Phase.TRANSPORT, Phase.PLACE):
            changes.update(bowl=shift(core.bowl, np.asarray(target.xyz) - core.ee.xyz),
                           plate_contact=phase == Phase.PLACE)
        elif phase == Phase.RELEASE:
            changes.update(finger_contacts=(False, False), target_grasped=False,
                           gripper_command=-1.0, gripper_qpos=(0.04, -0.04),
                           contact_pairs=(), plate_contact=True)
        elif phase == Phase.RETREAT:
            changes["success"] = native_success
        core = next_frame(core, **changes)
        output = fsm.update(project_observation(core), output, ref)
    assert output.phase == Phase.DONE
    assert output.decision.status == (PhaseStatus.COMPLETE if native_success else PhaseStatus.FAILED)
    assert output.decision.held_object is None and not output.planning_allowed
    assert output.next_context.decision_memory["core"]["history"] == (
        "START", "MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT",
        "PLACE", "RELEASE", "RETREAT", "DONE",
    )


def test_real_provider_preserves_held_geometry_contacts_and_json_memory(provider_config):
    core, output, fsm, _ = provider_at_lift(provider_config)
    held = output.decision.held_object
    assert held.collision_points_local_m == core.bowl_points_local
    np.testing.assert_allclose(held.ee_to_object.xyz, [0, 0, -0.05], atol=1e-12)
    np.testing.assert_allclose(np.ptp(held.footprint_xy_m, axis=0), [0.08, 0.06])
    assert held.lower_surface_ee_xyz_m[2] == pytest.approx(-0.07)
    assert {(c.object_a, c.object_b) for c in output.decision.intended_contacts} == {
        ("bowl", "left_finger"), ("bowl", "right_finger"),
    }
    memory = output.next_context.decision_memory
    encoded = json.loads(json.dumps(plain(memory), allow_nan=False))
    assert encoded["schema_version"] == 1 and encoded["core"]["held_history"]
    following = next_frame(core, ee=shift(core.ee, [0, 0, 0.001]),
                           bowl=shift(core.bowl, [0, 0, 0.001]))
    projected = project_observation(following)
    assert fsm.components.advance(projected, encoded) == fsm.components.advance(projected, memory)
    supplied = (Contact("left_collision", "bowl_collision", -0.0002),)
    measured = project_observation(core, contacts=supplied)
    assert measured.contacts == supplied and output.observation.contacts is None
    assert core_observation(measured) == core


def test_real_provider_veto_pauses_and_resumes_the_existing_cursor(provider_config):
    calls = []

    def align(obs, decision, ref, memory):
        cursor = memory.get("cursor", 0) + 1
        calls.append(cursor)
        return AlignmentResult(segment=(0, len(ref.actions)), cursor=cursor, progress=cursor/100,
                               usable_horizon=1, reason="alignment seam",
                               next_memory={"cursor": cursor})

    core, output, fsm, ref = provider_at_lift(provider_config, align)
    before, call_count = output.alignment, len(calls)
    uncertain = next_frame(core, finger_contacts=(None, None), target_grasped=None)
    paused = fsm.update(project_observation(uncertain), output, ref)
    assert paused.decision.status == PhaseStatus.RUNNING
    assert not paused.decision.planning_allowed and not paused.planning_allowed
    assert paused.action_mask == (0,)*7 and len(calls) == call_count
    assert paused.alignment.cursor == before.cursor and paused.alignment.usable_horizon == 0
    assert paused.next_context.alignment_memory == output.next_context.alignment_memory
    resumed_core = next_frame(uncertain, finger_contacts=(True, True), target_grasped=True)
    resumed = fsm.update(project_observation(resumed_core), paused, ref)
    assert resumed.planning_allowed and resumed.alignment.cursor == before.cursor + 1
    assert len(calls) == call_count + 1


@pytest.mark.parametrize("reason", ["possession_unknown", "ready"])
def test_false_core_planning_flag_cannot_be_overridden_by_a_ready_reason(reason):
    def paused(obs, memory):
        return PhaseDecision(phase=Phase.LIFT, status=PhaseStatus.RUNNING, reason=reason,
                             planning_allowed=False, target_pose=obs.ee_pose,
                             held_object=held_object())

    output = FSM(components(advance=paused), "f"*64).update(observation(), None, reference())
    assert not output.planning_allowed and output.action_mask == (0,)*7


def test_real_provider_reset_duplicate_and_rejected_state_preserve_context(provider_config):
    fsm = FSM(build_components(provider_config), provider_config.sha256)
    core = enriched_observation()
    first = fsm.update(project_observation(core))
    assert fsm.update(project_observation(core), first) is first
    changed = replace(core, bowl=shift(core.bowl, [0.001, 0, 0]))
    with pytest.raises(ValueError, match="different observations"):
        fsm.update(project_observation(changed), first)
    skipped = replace(next_frame(core), state_index=2)
    rejected = fsm.update(project_observation(skipped), first)
    assert rejected.decision.status == PhaseStatus.INVALID_INPUT and not rejected.planning_allowed
    assert rejected.next_context.decision_memory["core"] == first.next_context.decision_memory["core"]
    reset_core = replace(core, reset_id="1"*64)
    with pytest.raises(ValueError, match="reset"):
        fsm.update(project_observation(reset_core), first)
    restarted = fsm.update(project_observation(reset_core), fsm.reset())
    assert restarted.phase == Phase.MOVE_ABOVE
    changed_memory = plain(first.next_context.decision_memory)
    changed_memory["provider_version"] = "b"*64
    with pytest.raises(ValueError, match="reset"):
        fsm.components.advance(project_observation(next_frame(core)), changed_memory)


def test_real_provider_targets_follow_live_bowl_and_plate_shifts(provider_config):
    production = build_components(provider_config)
    core = enriched_observation()
    initial = production.advance(project_observation(core), {})
    shifted = replace(core, bowl=shift(core.bowl, [0.05, 0, 0]))
    shifted_decision = production.advance(project_observation(shifted), {})
    np.testing.assert_allclose(np.asarray(shifted_decision.target_pose.xyz) - initial.target_pose.xyz,
                               [0.05, 0, 0], atol=1e-12)
    core, output, fsm, ref = provider_at_lift(provider_config)
    target = output.target_pose
    core = next_frame(core, ee=CorePose(target.xyz, target.quat_xyzw), support_contact=False,
                      bowl=shift(core.bowl, np.asarray(target.xyz) - core.ee.xyz))
    transported = fsm.update(project_observation(core), output, ref)
    assert transported.phase == Phase.TRANSPORT
    core = next_frame(core, plate=shift(core.plate, [0.05, 0, 0]))
    shifted_output = fsm.update(project_observation(core), transported, ref)
    np.testing.assert_allclose(np.asarray(shifted_output.target_pose.xyz) - transported.target_pose.xyz,
                               [0.05, 0, 0], atol=1e-12)


@pytest.mark.parametrize("task,allow_provisional,expected", [
    (4, False, PhaseStatus.FALLBACK_REQUIRED), (4, True, PhaseStatus.FALLBACK_REQUIRED),
    (5, False, PhaseStatus.FALLBACK_REQUIRED), (5, True, PhaseStatus.RUNNING),
])
def test_real_provider_respects_drawer_and_provisional_task_profiles(
        provider_config, task, allow_provisional, expected):
    production = build_components(provider_config, allow_provisional=allow_provisional)
    core = replace(enriched_observation(), case=CaseKey(task, 0, 0))
    decision = production.advance(project_observation(core), {})
    assert decision.status == expected
    if task == 4:
        assert decision.reason == "drawer_extraction_unvalidated"
    elif not allow_provisional:
        assert decision.reason == "provisional_profile_requires_opt_in"
    else:
        assert decision.phase == Phase.MOVE_ABOVE


@pytest.mark.parametrize("problem", ["absent", "schema", "missing_field"])
def test_real_provider_rejects_missing_or_incomplete_core_projection(provider_config, problem):
    production = build_components(provider_config)
    projected = project_observation(enriched_observation())
    data = plain(projected.support_geometry)
    if problem == "absent":
        data = {}
    elif problem == "schema":
        data["phase_core"]["schema_version"] = 2
    else:
        del data["phase_core"]["bowl_points_local"]
    with pytest.raises(ValueError, match="projection"):
        production.advance(replace(projected, support_geometry=data), {})


def test_real_provider_canonicalizes_permuted_controller_coordinates(provider_config):
    core = enriched_observation()
    shared = project_observation(core)
    order = ("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y")
    canonical = shared.controller.order
    data = plain(shared.support_geometry)
    metadata = data["phase_core"]["action_metadata"]
    metadata["order"] = order
    for key in ("low", "high"):
        metadata[key] = [metadata[key][canonical.index(name)] for name in order]
    arm_order = [name for name in order if name != "gripper"]
    for key in ("input_min", "input_max", "output_min", "output_max"):
        metadata[key] = [metadata[key][canonical[:-1].index(name)] for name in arm_order]
    controller = replace(shared.controller, order=order, low=metadata["low"],
                         high=metadata["high"], output_low=metadata["output_min"],
                         output_high=metadata["output_max"])
    permuted = replace(shared, controller=controller, support_geometry=data)
    assert core_observation(permuted) == core
    production = build_components(provider_config)
    decision = production.advance(permuted, {})
    assert decision.phase == Phase.MOVE_ABOVE
    assert production.mask(permuted, decision) == (0, 0, 1, 1, 0, 0, 0)


@pytest.mark.skipif(not (RECORDED_TASK0 / "trajectory.npz").is_file()
                    or (RECORDED_TASK0 / "trajectory.npz").stat().st_size < 10_000,
                    reason="Git LFS nominal data not downloaded")
def test_real_recorded_provider_composes_core_alignment_and_masks():
    config = load_configuration(REPO / "configs/phases")
    production = build_components(config)
    registered = load_registered_reference(REPO, RUN_ID, CaseKey(0, 0, 0))
    nominal = NominalReference.from_registered(registered)
    fsm, previous, planned = FSM(production, config.sha256), None, []
    for index in range(len(nominal.actions) + 1):
        shared = production.observe(RECORDED_TASK0, index)
        previous = fsm.update(shared, previous, nominal)
        if previous.planning_allowed:
            planned.append(previous)
            start, stop = previous.alignment.segment
            assert start <= previous.alignment.cursor < stop
            assert previous.alignment.cursor + previous.alignment.usable_horizon <= stop
    assert planned and previous.phase == Phase.DONE
    assert previous.decision.status == PhaseStatus.COMPLETE and not previous.planning_allowed
    assert any(step.decision.held_object is not None for step in planned)
    assert any(step.observation.contacts for step in planned)
