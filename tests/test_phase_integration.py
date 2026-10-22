from dataclasses import replace

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases import AlignmentResult, FSM, IntendedContact, Phase, PhaseDecision, PhaseStatus
from phase_fixtures import components, held_object, observation, reference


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
