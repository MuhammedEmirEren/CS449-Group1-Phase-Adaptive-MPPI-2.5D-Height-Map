from dataclasses import FrozenInstanceError, replace

import pytest

from phase_mppi.phases.contracts import (
    AlignmentResult, HeldObject, IntendedContact, PhaseDecision, Pose, content_hash, plain,
)
from phase_fixtures import observation, reference


def test_observation_copies_mutable_inputs_and_retains_explicit_quaternion_order():
    objects = {"bowl": [0, 0, 0.4, 1, 0, 0, 0], "plate": [0.2, 0, 0.4, 1, 0, 0, 0]}
    obs = observation(object_poses_wxyz=objects, support_geometry={"height_m": [0.4]})
    objects["bowl"][0] = 999
    assert obs.object_poses_wxyz["bowl"][0] == 0
    assert Pose.from_wxyz(obs.object_poses_wxyz["bowl"]).quat_xyzw == (0, 0, 0, 1)
    with pytest.raises(TypeError):
        obs.roles["bowl"] = "plate"
    with pytest.raises(FrozenInstanceError):
        obs.state_index = 2
    assert plain(obs)["support_geometry"] == {"height_m": [0.4]}
    assert content_hash(obs) == content_hash(obs)


@pytest.mark.parametrize("changes", [
    {"time_s": float("nan")}, {"state_index": -1}, {"official_success": 1},
    {"roles": {"bowl": "missing", "plate": "plate"}},
    {"ee_pose": Pose((0, 0, 0), (0, 0, 0, 1), "ee")},
    {"gripper_command": 2}, {"support_geometry": {"height_m": float("nan")}},
])
def test_invalid_observation_is_rejected(changes):
    with pytest.raises(ValueError):
        observation(**changes)


def test_controller_semantics_resolve_names_and_reject_duplicate_coordinates():
    obs = observation(order=("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y"))
    assert obs.controller.order.index("dz") == 5
    with pytest.raises(ValueError, match="unique"):
        replace(obs.controller, order=("dx",)*7)


@pytest.mark.parametrize("segment,cursor,horizon", [((0, 3), 2, 2), ((2, 1), 1, 0),
                                                      (None, 1, 0), ((0, 2), 3, 0)])
def test_alignment_cannot_cross_phase_boundaries(segment, cursor, horizon):
    with pytest.raises(ValueError):
        AlignmentResult(segment=segment, cursor=cursor, usable_horizon=horizon,
                        progress=0.5, reason="boundary fixture")


def test_terminal_cursor_is_explicit_and_provisional_is_not_benchmark_eligible():
    aligned = AlignmentResult(segment=(0, 5), cursor=5, usable_horizon=0,
                              progress=1, reason="end of reference")
    assert aligned.usable_horizon == 0
    assert not reference(status="provisional").benchmark_eligible
    with pytest.raises(ValueError):
        reference(status="unavailable")


def test_held_geometry_and_contacts_require_explicit_frames_and_bounds():
    held = HeldObject("bowl", Pose((0, 0, -0.05), (0, 0, 0, 1), "ee"),
                      ((-0.01, -0.01), (0.01, -0.01), (0, 0.01)), (0, 0, -0.08), "fixture")
    assert held.lower_surface_ee_xyz_m[2] < 0
    with pytest.raises(ValueError, match="EE-relative"):
        replace(held, ee_to_object=Pose((0, 0, 0), (0, 0, 0, 1)))
    with pytest.raises(ValueError):
        IntendedContact("bowl", "plate", -0.1)
    with pytest.raises(ValueError, match="world"):
        PhaseDecision(phase="PLACE", status="running", reason="fixture",
                      target_pose=held.ee_to_object)
