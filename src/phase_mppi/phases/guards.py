"""Configurable geometry and contact guards for the manipulation core."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import numpy as np

from phase_mppi.phases.configuration import read_config, validate_component_config
from phase_mppi.phases.contracts import content_hash, plain
from phase_mppi.phases.targets import bowl_world_points, phase_target, relative_transform


PHASE_XY_TOLERANCES = ("move_above_xy_m", "place_contact_xy_m")
PARAMETER_UNITS = {
    "xy_enter_m": "m", "xy_exit_m": "m",
    **dict.fromkeys(PHASE_XY_TOLERANCES, "m"),
    "grasp_z_enter_m": "m", "grasp_z_exit_m": "m",
    "approach_clearance_m": "m", "lift_clearance_m": "m",
    "transport_clearance_m": "m", "retreat_clearance_m": "m",
    "verification_lift_m": "m", "placement_gap_m": "m",
    "placement_tolerance_m": "m", "penetration_limit_m": "m",
    "relative_translation_m": "m", "relative_rotation_rad": "rad",
    "motion_min_m": "m", "motion_drift_fraction": "ratio",
    "min_dwell_s": "s", "grasp_confirm_s": "s",
    "loss_confirm_s": "s", "phase_timeout_s": "s", "stall_timeout_s": "s",
    "recovery_timeout_s": "s", "progress_epsilon_m": "m",
    "recovery_limit": "count", "reach_xy_m": "m",
    "reach_z_min_m": "m", "reach_z_max_m": "m",
    "descent_corridor_slope": "ratio", "descent_speed_m_s": "m/s",
    "descent_confirm_steps": "steps",
}


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class TaskProfile:
    task_id: int
    parameters: Mapping
    grasp_offset_bowl: tuple
    grasp_orientation_bowl_xyzw: tuple
    config_hash: str
    supported: bool = True
    support_reason: str = "supported"
    calibration: Mapping = None

    def __post_init__(self):
        if (type(self.task_id) is not int or not 0 <= self.task_id <= 9
                or type(self.supported) is not bool or not self.support_reason
                or not isinstance(self.config_hash, str) or not self.config_hash):
            raise ValueError("invalid task profile identity or support status")
        for name in PARAMETER_UNITS:
            if name in PHASE_XY_TOLERANCES and name not in self.parameters:
                continue
            value = self.parameters.get(name)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f"invalid FSM parameter: {name}")
        if (self.parameters["xy_enter_m"] >= self.parameters["xy_exit_m"]
                or self.parameters["grasp_z_enter_m"] >= self.parameters["grasp_z_exit_m"]
                or self.parameters["reach_z_min_m"] >= self.parameters["reach_z_max_m"]
                or self.parameters["recovery_limit"] != int(self.parameters["recovery_limit"])
                or self.parameters["relative_translation_m"] <= 0
                or self.parameters["relative_rotation_rad"] <= 0
                or self.parameters["motion_min_m"] <= 0
                or not 0 < self.parameters["motion_drift_fraction"] < 1
                or self.parameters["grasp_confirm_s"] <= 0
                or self.parameters["loss_confirm_s"] <= 0
                or self.parameters["descent_corridor_slope"] <= 0
                or self.parameters["descent_speed_m_s"] <= 0
                or self.parameters["descent_confirm_steps"] < 1
                or self.parameters["descent_confirm_steps"]
                != int(self.parameters["descent_confirm_steps"])
                or self.parameters["phase_timeout_s"] <= 0
                or self.parameters["stall_timeout_s"] <= 0
                or self.parameters["recovery_timeout_s"] <= 0):
            raise ValueError("invalid hysteresis, confirmation or timeout policy")
        offset = np.asarray(self.grasp_offset_bowl, dtype=float)
        quaternion = np.asarray(self.grasp_orientation_bowl_xyzw, dtype=float)
        if (offset.shape != (3,) or not np.all(np.isfinite(offset))
                or quaternion.shape != (4,) or not np.all(np.isfinite(quaternion))
                or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-3, rtol=0)):
            raise ValueError("invalid grasp prior")
        calibration = self.calibration or {"status": "uncalibrated"}
        if calibration.get("status") not in {
                "verified", "provisional", "unsupported", "uncalibrated", "synthetic"}:
            raise ValueError("invalid profile calibration status")
        object.__setattr__(self, "parameters", _freeze(dict(self.parameters)))
        object.__setattr__(self, "grasp_offset_bowl", tuple(self.grasp_offset_bowl))
        object.__setattr__(self, "grasp_orientation_bowl_xyzw",
                           tuple(self.grasp_orientation_bowl_xyzw))
        object.__setattr__(self, "calibration", _freeze(dict(calibration)))

    def value(self, name):
        if name in PHASE_XY_TOLERANCES and name not in self.parameters:
            return self.parameters["xy_enter_m"]
        return self.parameters[name]


def load_profile(task_id, config_path=None, *, allow_provisional=False):
    if isinstance(task_id, bool) or not isinstance(task_id, int) or not 0 <= task_id <= 9:
        raise ValueError("task_id must be an integer in 0-9")
    path = Path(config_path) if config_path is not None else (
        Path(__file__).resolve().parents[3] / "configs/phases/fsm.json")
    content = path.read_bytes()
    config = read_config(path)
    config_hash = hashlib.sha256(content + f"/{task_id}/{allow_provisional}".encode()).hexdigest()
    return profile_from_config(task_id, config, allow_provisional=allow_provisional,
                               config_hash=config_hash)


def profile_from_config(task_id, config, *, allow_provisional=False, config_hash=None):
    """Build a task profile from the effective portable configuration, without file IO."""
    if isinstance(task_id, bool) or not isinstance(task_id, int) or not 0 <= task_id <= 9:
        raise ValueError("task_id must be an integer in 0-9")
    if not isinstance(allow_provisional, bool):
        raise ValueError("allow_provisional must be boolean")
    config = plain(config)
    validate_component_config(config, "fsm")
    if str(task_id) not in config["task_overrides"]:
        raise ValueError(f"missing FSM task profile for task {task_id}")
    entries = {**config["parameters"], **config["task_overrides"][str(task_id)]}
    ranges_entry = entries.get("admissible_ranges", {})
    ranges = ranges_entry.get("value")
    if not isinstance(ranges, dict) or ranges_entry.get("unit") != "parameter-specific":
        raise ValueError("admissible_ranges requires parameter-specific bounds")
    parameters = {}
    for name, unit in PARAMETER_UNITS.items():
        entry = entries.get(name)
        if name in PHASE_XY_TOLERANCES and name not in entries:
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"missing FSM parameter: {name}")
        value = entry.get("value")
        bounds = ranges.get(name, [])
        if (isinstance(value, bool) or not isinstance(value, (float, int))
                or not np.isfinite(value) or len(bounds) != 2
                or not all(not isinstance(v, bool) and isinstance(v, (int, float))
                           and np.isfinite(v) for v in bounds)
                or not bounds[0] <= value <= bounds[1]
                or entry.get("unit") != unit or not entry.get("rationale")):
            raise ValueError(f"invalid FSM parameter: {name}")
        parameters[name] = value
    if (parameters["xy_enter_m"] >= parameters["xy_exit_m"]
            or parameters["grasp_z_enter_m"] >= parameters["grasp_z_exit_m"]
            or parameters["reach_z_min_m"] >= parameters["reach_z_max_m"]
            or parameters["recovery_limit"] != int(parameters["recovery_limit"])):
        raise ValueError("invalid hysteresis, reach bounds or retry count")
    _validate_aliases(entries, parameters)
    profile_entry = entries.get("task_profile", {})
    item = profile_entry.get("value")
    if not isinstance(item, dict) or profile_entry.get("unit") != "profile":
        raise ValueError("task_profile requires a documented profile")
    offset = np.asarray(item["grasp_offset_bowl"], dtype=float)
    quaternion = np.asarray(item["grasp_orientation_bowl_xyzw"], dtype=float)
    if (offset.shape != (3,) or not np.all(np.isfinite(offset))
            or quaternion.shape != (4,) or not np.all(np.isfinite(quaternion))
            or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-3, rtol=0)):
        raise ValueError("invalid grasp prior")
    supported, reason = item["supported"], item["reason"]
    if type(supported) is not bool:
        raise ValueError("supported must be boolean")
    calibration = item["calibration"]
    if calibration.get("status") == "provisional" and not allow_provisional:
        supported, reason = False, "provisional_profile_requires_opt_in"
    if config_hash is None:
        config_hash = content_hash(dict(configuration=config, task_id=task_id,
                                        allow_provisional=allow_provisional))
    return TaskProfile(task_id, parameters, tuple(offset), tuple(quaternion), config_hash,
                       supported, reason, calibration)


def _validate_aliases(entries, parameters):
    expected = {"xy": {"enter": parameters["xy_enter_m"],
                       "exit": parameters["xy_exit_m"], "unit": "m"},
                "grasp_z": {"enter": parameters["grasp_z_enter_m"],
                            "exit": parameters["grasp_z_exit_m"], "unit": "m"}}
    if entries["hysteresis"]["value"] != expected:
        raise ValueError("hysteresis aliases differ from core thresholds")
    if (entries["timeout_s"]["value"] != parameters["phase_timeout_s"]
            or entries["max_retries"]["value"] != parameters["recovery_limit"]):
        raise ValueError("timeout/retry aliases differ from core parameters")
    frequency = entries.get("calibration_control_hz", {}).get("value")
    if (isinstance(frequency, bool) or not isinstance(frequency, (int, float))
            or not np.isfinite(frequency) or frequency <= 0
            or entries["calibration_control_hz"].get("unit") != "Hz"):
        raise ValueError("calibration_control_hz must use positive finite Hz")
    for prefix in ("grasp", "loss"):
        steps = entries[f"{prefix}_confirm_steps"]["value"]
        if not np.isclose((steps - 1) / frequency, parameters[f"{prefix}_confirm_s"],
                          rtol=0, atol=1e-9):
            raise ValueError(f"{prefix} confirmation steps differ from core duration")


def hysteresis(value, enter, exit, active=False):
    return bool(value <= (exit if active else enter))


def in_descent_corridor(xy_error_m, height_above_goal_m, profile):
    """Destination-relative phase region; obstacle clearance remains a separate check."""
    radius = max(profile.value("xy_enter_m"),
                 profile.value("descent_corridor_slope") * max(0.0, height_above_goal_m))
    return bool(xy_error_m <= radius + 1e-9)


def descent_alignment(phase, metrics):
    """Return the live XY error and limit for a phase that centers before descent."""
    if phase == "APPROACH":
        error_key, limit_key = "grasp_xy_error_m", "grasp_xy_limit_m"
    elif phase == "PLACE":
        error_key, limit_key = "placement_xy_error_m", "release_xy_limit_m"
    else:
        return None
    error, limit = metrics.get(error_key), metrics.get(limit_key)
    return (error, limit) if error is not None and limit is not None else None


def rotation_distance(first, second):
    cosine = (np.trace(np.asarray(first).T @ np.asarray(second)) - 1) / 2
    return float(np.arccos(np.clip(cosine, -1, 1)))


def grasp_evidence(observation):
    """Target-specific contacts; native grasp flags may miss valid finger geometry.

    Bilateral contact alone is not possession: acquisition also requires sustained
    upward co-motion, and held phases independently check relative motion.
    """
    contacts = observation.finger_contacts
    if any(value is False for value in contacts):
        return False
    if any(value is None for value in contacts):
        return None
    return True


def motion_metrics(observation, anchor_ee, anchor_relative, anchor_bowl):
    current = relative_transform(observation.ee, observation.bowl)
    anchor = np.asarray(anchor_relative)
    return {
        "verification_motion_m": float(np.linalg.norm(
            np.asarray(observation.ee.xyz) - np.asarray(anchor_ee))),
        "verification_bowl_motion_m": float(np.linalg.norm(
            np.asarray(observation.bowl.xyz) - np.asarray(anchor_bowl))),
        "verification_ee_lift_m": float(observation.ee.xyz[2] - anchor_ee[2]),
        "verification_bowl_lift_m": float(observation.bowl.xyz[2] - anchor_bowl[2]),
        "relative_translation_m": float(np.linalg.norm(current[:3, 3] - anchor[:3, 3])),
        "relative_rotation_rad": rotation_distance(anchor[:3, :3], current[:3, :3]),
    }


def guard_metrics(observation, profile, held_object=None, *, held_reference=None):
    grasp = phase_target("APPROACH", observation, None, profile)
    points = bowl_world_points(observation)
    bottom = float(np.min(points[:, 2]))
    relative = relative_transform(observation.ee, observation.bowl)
    approach_delta = np.asarray(observation.ee.xyz) - np.asarray(grasp.xyz)
    plate_xy = float(np.linalg.norm(
        np.asarray(observation.bowl.xyz)[:2] - np.asarray(observation.plate.xyz)[:2]))
    placement_height = bottom - observation.plate_height_m - profile.value("placement_gap_m")
    values = {
        "grasp_xy_error_m": float(np.linalg.norm(approach_delta[:2])),
        "grasp_xy_limit_m": profile.value("xy_enter_m"),
        "grasp_z_error_m": abs(float(observation.ee.xyz[2] - grasp.xyz[2])),
        "grasp_z_limit_m": profile.value("grasp_z_enter_m"),
        "verification_lift_m": profile.value("verification_lift_m"),
        "grasp_height_error_m": float(approach_delta[2]),
        "approach_distance_m": float(np.linalg.norm(approach_delta)),
        "ee_z_m": float(observation.ee.xyz[2]),
        "bowl_bottom_m": bottom,
        "support_clearance_m": bottom - observation.support_height_m,
        "plate_gap_m": bottom - observation.plate_height_m,
        "placement_xy_error_m": plate_xy,
        "move_above_xy_limit_m": profile.value("move_above_xy_m"),
        "release_xy_limit_m": max(profile.value("xy_enter_m"), profile.value("place_contact_xy_m"))
        if observation.plate_contact is True else profile.value("xy_enter_m"),
        "placement_height_ready": abs(placement_height) <= profile.value("placement_tolerance_m"),
        "placement_nonpenetrating": bottom - observation.plate_height_m >= -profile.value("penetration_limit_m"),
        "placement_distance_m": float(np.hypot(plate_xy, placement_height)),
        "grasp_evidence": grasp_evidence(observation),
        "native_grasped": observation.target_grasped,
        "finger_contacts": observation.finger_contacts,
        "reachable": bool(
            np.linalg.norm(np.asarray(grasp.xyz)[:2]) <= profile.value("reach_xy_m")
            and profile.value("reach_z_min_m") <= grasp.xyz[2]
            <= profile.value("reach_z_max_m")),
    }
    if held_object is not None:
        anchor = np.asarray(held_object.T_ee_bowl if held_reference is None else held_reference)
        values["held_translation_drift_m"] = float(np.linalg.norm(
            relative[:3, 3] - anchor[:3, 3]))
        values["held_rotation_drift_rad"] = rotation_distance(
            anchor[:3, :3], relative[:3, :3])
    return values
