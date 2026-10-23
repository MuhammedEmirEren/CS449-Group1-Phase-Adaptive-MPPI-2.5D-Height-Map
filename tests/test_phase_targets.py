from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.guards import load_profile
from phase_mppi.phases.observations import PhaseObservation, Pose, rotation_matrix
from phase_mppi.phases.targets import (
    bowl_world_points, capture_held, phase_target, relative_transform,
)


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
                                   "gripper"], "ee_quaternion": "xyzw",
                         "frame": "world (relative OSC_POSE)",
                         "units": "normalized controller inputs",
                         "object_quaternion": "wxyz", "control_freq": 20,
                         "gripper": "+1 closes / -1 opens; inherited OFT conversion applied once",
                         "low": [-1] * 7, "high": [1] * 7},
        contact_pairs=(), support_contact=True, geometry_source="collision",
        finger_names=("left_finger", "right_finger"),
    )


def matrix(pose):
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix(pose.quat_xyzw)
    transform[:3, 3] = pose.xyz
    return transform


@pytest.mark.parametrize("phase,role", [("MOVE_ABOVE", "bowl"), ("APPROACH", "bowl"),
                                         ("TRANSPORT", "plate"), ("PLACE", "plate")])
def test_targets_follow_live_object_and_plate_translations(phase, role):
    obs, profile = observation(), load_profile(0)
    held = capture_held(obs)
    initial = phase_target(phase, obs, held, profile)
    pose = getattr(obs, role)
    shifted = replace(obs, **{role: replace(pose, xyz=(pose.xyz[0] + 0.05, *pose.xyz[1:]))})
    target = phase_target(phase, shifted, held, profile)
    np.testing.assert_allclose(np.asarray(target.xyz) - initial.xyz, [0.05, 0, 0], atol=1e-12)


def test_grasp_offset_and_orientation_are_in_the_live_bowl_frame():
    profile = load_profile(0)
    q = (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))
    obs = replace(observation(), bowl=Pose((0.1, 0.0, 0.85), q))
    target = phase_target("APPROACH", obs, None, profile)
    np.testing.assert_allclose(
        target.xyz, np.asarray(obs.bowl.xyz)
        + rotation_matrix(q) @ np.asarray(profile.grasp_offset_bowl), atol=1e-12,
    )
    np.testing.assert_allclose(rotation_matrix(target.quat_xyzw),
                               rotation_matrix(q)
                               @ rotation_matrix(profile.grasp_orientation_bowl_xyzw),
                               atol=1e-12)


def test_captured_transform_maps_bowl_coordinates_into_the_ee_frame():
    q = (0.0, 0.0, np.sqrt(0.5), np.sqrt(0.5))
    obs = replace(observation(), ee=Pose((0.12, -0.03, 0.9), q))
    held = capture_held(obs)
    np.testing.assert_allclose(matrix(obs.ee) @ np.asarray(held.T_ee_bowl), matrix(obs.bowl),
                               atol=1e-12)
    np.testing.assert_allclose(relative_transform(obs.ee, obs.bowl), held.T_ee_bowl,
                               atol=1e-12)


@pytest.mark.parametrize("phase,height_name,clearance_name", [
    ("LIFT", "support_height_m", "lift_clearance_m"),
    ("PLACE", "plate_height_m", "placement_gap_m"),
    ("RELEASE", "plate_height_m", "placement_gap_m"),
])
def test_held_targets_use_bowl_bottom_and_inverse_grasp_transform(
        phase, height_name, clearance_name):
    q = (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))
    obs = replace(observation(), bowl=Pose((0.1, 0.0, 0.85), q),
                  ee=Pose((0.12, -0.03, 0.94), (0, 0, 0, 1)))
    profile, held = load_profile(0), capture_held(obs)
    target = phase_target(phase, obs, held, profile)
    placed_bowl = matrix(target) @ np.asarray(held.T_ee_bowl)
    local = np.asarray(obs.bowl_points_local)
    world = local @ placed_bowl[:3, :3].T + placed_bowl[:3, 3]
    expected_bottom = getattr(obs, height_name) + profile.value(clearance_name)
    assert world[:, 2].min() == pytest.approx(expected_bottom)
    if phase != "LIFT":
        np.testing.assert_allclose(placed_bowl[:2, 3], obs.plate.xyz[:2], atol=1e-12)
    raised = replace(obs, **{height_name: getattr(obs, height_name) + 0.05})
    raised_target = phase_target(phase, raised, held, profile)
    np.testing.assert_allclose(np.asarray(raised_target.xyz) - target.xyz, [0, 0, 0.05],
                               atol=1e-12)


def test_rotated_collision_points_define_the_bottom_and_footprint():
    q = (np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5))
    obs = replace(observation(), bowl=Pose((0.1, 0.0, 0.85), q))
    points = bowl_world_points(obs)
    assert points[:, 2].min() == pytest.approx(0.82)
    np.testing.assert_allclose(np.ptp(points[:, :2], axis=0), [0.08, 0.04], atol=1e-12)


def test_targets_leave_observations_unchanged_and_do_not_invent_recovery_actions():
    obs, profile = observation(), load_profile(0)
    before = repr(obs)
    held = capture_held(obs)
    for phase in ("MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT", "PLACE",
                  "RELEASE", "RETREAT"):
        assert phase_target(phase, obs, held, profile) is not None
    for phase in ("START", "RECOVER", "DONE", "PRE_EXTRACT"):
        assert phase_target(phase, obs, held, profile) is None
    assert repr(obs) == before
