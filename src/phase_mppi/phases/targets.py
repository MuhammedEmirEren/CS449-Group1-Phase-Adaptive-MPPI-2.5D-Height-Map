"""Live manipulation targets in metres, with explicit held-object transforms."""

from dataclasses import dataclass

import numpy as np

from phase_mppi.phases.observations import PhaseObservation, Pose, rotation_matrix


def _transform(pose):
    pose.validate()
    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix(pose.quat_xyzw)
    transform[:3, 3] = pose.xyz
    return transform


def _quaternion(rotation):
    # The largest eigenvector gives XYZW without a singular 180-degree branch.
    r = np.asarray(rotation, dtype=float)
    matrix = np.array([
        [r[0, 0]-r[1, 1]-r[2, 2], r[0, 1]+r[1, 0], r[0, 2]+r[2, 0], r[2, 1]-r[1, 2]],
        [r[0, 1]+r[1, 0], r[1, 1]-r[0, 0]-r[2, 2], r[1, 2]+r[2, 1], r[0, 2]-r[2, 0]],
        [r[0, 2]+r[2, 0], r[1, 2]+r[2, 1], r[2, 2]-r[0, 0]-r[1, 1], r[1, 0]-r[0, 1]],
        [r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1], np.trace(r)]]) / 3
    values, vectors = np.linalg.eigh(matrix)
    quaternion = vectors[:, np.argmax(values)]
    if quaternion[3] < 0:
        quaternion = -quaternion
    return tuple(float(value) for value in quaternion)


def relative_transform(ee: Pose, bowl: Pose):
    """Return T_ee_bowl: bowl-local points expressed in the EE frame."""
    return np.linalg.inv(_transform(ee)) @ _transform(bowl)


@dataclass(frozen=True)
class HeldObject:
    name: str
    T_ee_bowl: tuple
    points_local: tuple
    geometry_source: str
    confirmed_state_index: int

    def __post_init__(self):
        object.__setattr__(self, "T_ee_bowl", tuple(tuple(float(x) for x in row)
                                                   for row in self.T_ee_bowl))
        object.__setattr__(self, "points_local", tuple(tuple(float(x) for x in row)
                                                      for row in self.points_local))
        transform = np.asarray(self.T_ee_bowl)
        if (transform.shape != (4, 4) or not np.all(np.isfinite(transform))
                or not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9)
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(transform[:3, :3]), 1, atol=1e-6)):
            raise ValueError("T_ee_bowl must be a finite rigid transform")
        points = np.asarray(self.points_local)
        if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4
                or not np.all(np.isfinite(points))):
            raise ValueError("held object requires finite collision points")


def capture_held(observation: PhaseObservation):
    """Capture geometry only after the caller has confirmed possession."""
    observation.validate()
    return HeldObject(observation.bowl_name, relative_transform(observation.ee, observation.bowl),
                      observation.bowl_points_local, observation.geometry_source,
                      observation.state_index)


def bowl_world_points(observation: PhaseObservation):
    return (np.asarray(observation.bowl_points_local) @
            rotation_matrix(observation.bowl.quat_xyzw).T + np.asarray(observation.bowl.xyz))


def _grasp_pose(observation, profile, z_offset):
    rotation = rotation_matrix(observation.bowl.quat_xyzw)
    xyz = np.asarray(observation.bowl.xyz) + rotation @ np.asarray(profile.grasp_offset_bowl)
    xyz[2] += z_offset
    orientation = rotation @ rotation_matrix(profile.grasp_orientation_bowl_xyzw)
    return Pose(tuple(float(value) for value in xyz), _quaternion(orientation))


def phase_target(phase: str, observation: PhaseObservation, held: HeldObject | None,
                 profile) -> Pose | None:
    """Calculate an EE pose from current object/support poses and collision bottoms.

    The profile supplies bowl-frame grasp pose and named clearances through ``value``.
    Place/transport poses solve T_world_ee = T_world_bowl @ inverse(T_ee_bowl).
    """
    phase = getattr(phase, "value", phase)
    if phase in ("START", "RECOVER", "DONE", "PRE_EXTRACT"):
        return None
    if phase == "MOVE_ABOVE":
        return _grasp_pose(observation, profile, profile.value("approach_clearance_m"))
    if phase == "APPROACH":
        return _grasp_pose(observation, profile, 0.)
    if phase == "GRASP":
        lift = (profile.value("verification_lift_m")
                if observation.finger_contacts == (True, True) else 0.)
        return _grasp_pose(observation, profile, lift)
    if phase == "RETREAT":
        return _grasp_pose(observation, profile, profile.value("retreat_clearance_m"))
    if phase not in ("LIFT", "TRANSPORT", "PLACE", "RELEASE"):
        raise ValueError(f"unknown manipulation phase: {phase}")
    if held is None:
        return None
    if held.name != observation.bowl_name:
        raise ValueError("held object does not match live target bowl")
    bowl = _transform(observation.bowl)
    points = np.asarray(held.points_local) @ bowl[:3, :3].T
    bottom_relative = float(points[:, 2].min())
    if phase == "LIFT":
        bottom_height = observation.support_height_m + profile.value("lift_clearance_m")
    elif phase == "TRANSPORT":
        bottom_height = (max(observation.support_height_m, observation.plate_height_m)
                         + profile.value("transport_clearance_m"))
        bowl[:2, 3] = observation.plate.xyz[:2]
    else:
        bottom_height = observation.plate_height_m + profile.value("placement_gap_m")
        bowl[:2, 3] = observation.plate.xyz[:2]
    bowl[2, 3] = bottom_height - bottom_relative
    ee = bowl @ np.linalg.inv(np.asarray(held.T_ee_bowl))
    return Pose(tuple(float(value) for value in ee[:3, 3]), _quaternion(ee[:3, :3]))
