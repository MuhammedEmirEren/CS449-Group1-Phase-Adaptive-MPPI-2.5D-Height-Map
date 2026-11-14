from dataclasses import FrozenInstanceError, replace
from itertools import product

import numpy as np
import pytest

from phase_mppi.heightmaps.clearance import held_points_ee
from phase_mppi.phases.contracts import (
    AlignmentResult, HeldObject, IntendedContact, PhaseDecision, Pose, content_hash, plain,
)
from phase_mppi.phases.observations import rotation_matrix
from phase_mppi.phases.targets import HeldObject as CoreHeldObject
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


def test_decision_preserves_explicit_planning_veto_and_rejects_nonboolean_permission():
    decision = PhaseDecision(phase="GRASP", status="running", reason="fixture")
    assert decision.planning_allowed
    assert not replace(decision, planning_allowed=False).planning_allowed
    for value in (None, 0, 1, "false"):
        with pytest.raises(ValueError, match="planning_allowed"):
            replace(decision, planning_allowed=value)


@pytest.mark.parametrize("points", [[], [[0, 0, 0]] * 3, [[0, 0]] * 4,
                                   [[0, 0, float("nan")]] * 4,
                                   [[0, 0, float("inf")]] * 4])
def test_held_collision_points_require_finite_object_local_geometry(points):
    held = HeldObject("bowl", Pose((0, 0, 0.1), (0, 0, 0, 1), "ee"),
                      ((0, 0), (0.01, 0), (0, 0.01)), (0, 0, 0.08), "fixture")
    assert held.collision_points_local_m is None
    with pytest.raises(ValueError):
        replace(held, collision_points_local_m=points)


@pytest.mark.parametrize("ee_quaternion", [(1, 0, 0, 0),
                                          (np.sin(0.6), 0, 0, np.cos(0.6))])
def test_full_carried_geometry_matches_core_for_downward_and_tilted_ee(ee_quaternion):
    local = [list(point) for point in product((-0.03, 0.03), (-0.04, 0.04), (-0.025, 0.025))]
    pose = Pose((0.01, -0.02, 0.1), (0, np.sin(0.15), 0, np.cos(0.15)), "ee")
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix(pose.quat_xyzw)
    transform[:3, 3] = pose.xyz
    core = CoreHeldObject("bowl", transform, local, "fixture", 7)
    points_ee = np.asarray(local) @ transform[:3, :3].T + transform[:3, 3]
    low = points_ee[points_ee[:, 2].argmin()]
    x0, y0 = points_ee[:, :2].min(axis=0)
    x1, y1 = points_ee[:, :2].max(axis=0)
    held = HeldObject("bowl", pose, ((x0, y0), (x1, y0), (x1, y1), (x0, y1)),
                      low, "fixture", collision_points_local_m=local)
    local[0][0] = 999
    assert held.collision_points_local_m[0][0] == -0.03
    actual, expected = held_points_ee(held, 0.01), held_points_ee(core, 0.01)
    np.testing.assert_allclose(actual, expected, atol=1e-9)
    rotation = rotation_matrix(ee_quaternion)
    np.testing.assert_allclose(actual @ rotation.T, expected @ rotation.T, atol=1e-9)
    if ee_quaternion == (1, 0, 0, 0):
        legacy = held_points_ee(replace(held, collision_points_local_m=None), 0.01)
        assert (legacy @ rotation.T)[:, 2].min() > (expected @ rotation.T)[:, 2].min() + 0.04
