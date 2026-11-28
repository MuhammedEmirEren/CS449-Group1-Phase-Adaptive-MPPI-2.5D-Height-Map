"""Immutable, simulator-independent phase integration contracts, version 1."""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Callable

from phase_mppi.common.contracts import CaseKey

SCHEMA_VERSION = 1
ARM_COORDINATES = ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z")
ACTION_NAMES = frozenset((*ARM_COORDINATES, "gripper"))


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


HELD_MOTION_PHASES = frozenset((Phase.LIFT, Phase.TRANSPORT, Phase.PLACE))
REFERENCE_HOLD_PHASES = HELD_MOTION_PHASES | frozenset((Phase.MOVE_ABOVE, Phase.APPROACH))


class PhaseStatus(str, Enum):
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"
    INVALID_INPUT = "invalid_input"
    FALLBACK_REQUIRED = "fallback_required"


def finite(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be numeric, not boolean")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def natural(value, label):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def vector(value, length, label):
    result = tuple(finite(x, label) for x in value)
    if len(result) != length:
        raise ValueError(f"{label} must have length {length}")
    return result


def sha256_identity(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def freeze(value):
    """Copy JSON-like component memory so caller-owned buffers cannot be mutated."""
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("memory/diagnostic keys must be strings")
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(freeze(v) for v in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return finite(value, "memory/diagnostic value")
    raise ValueError(f"unsupported mutable or non-JSON value: {type(value).__name__}")


def plain(value):
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def content_hash(value):
    payload = json.dumps(plain(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def nominal_case(case):
    return CaseKey(case.task_id, case.init_state_idx, case.seed, suite=case.suite)


@dataclass(frozen=True)
class Pose:
    xyz: tuple
    quat_xyzw: tuple
    frame: str = "world"

    def __post_init__(self):
        object.__setattr__(self, "xyz", vector(self.xyz, 3, "pose XYZ"))
        q = vector(self.quat_xyzw, 4, "pose quaternion XYZW")
        if not math.isclose(sum(x*x for x in q), 1.0, rel_tol=0, abs_tol=0.002):
            raise ValueError("pose quaternion must be unit XYZW")
        object.__setattr__(self, "quat_xyzw", q)
        if self.frame not in ("world", "ee"):
            raise ValueError("pose frame must be world or ee")

    @classmethod
    def from_wxyz(cls, pose, frame="world"):
        x, y, z, qw, qx, qy, qz = vector(pose, 7, "object pose XYZ/WXYZ")
        return cls((x, y, z), (qx, qy, qz, qw), frame)


@dataclass(frozen=True)
class ControllerSpec:
    order: tuple
    low: tuple
    high: tuple
    output_low: tuple
    output_high: tuple
    control_hz: float
    frame: str = "world"

    def __post_init__(self):
        order = tuple(self.order)
        if len(order) != 7 or set(order) != ACTION_NAMES:
            raise ValueError("controller requires seven unique named OSC_POSE coordinates")
        object.__setattr__(self, "order", order)
        for field, length in (("low", 7), ("high", 7), ("output_low", 6), ("output_high", 6)):
            object.__setattr__(self, field, vector(getattr(self, field), length, field))
        if any(a >= b for a, b in zip(self.low, self.high)):
            raise ValueError("controller input bounds must be increasing")
        if any(a >= b for a, b in zip(self.output_low, self.output_high)):
            raise ValueError("controller output bounds must be increasing")
        hz = finite(self.control_hz, "control_hz")
        if hz <= 0 or self.frame != "world":
            raise ValueError("controller requires positive frequency and world frame")
        object.__setattr__(self, "control_hz", hz)

    @classmethod
    def from_metadata(cls, metadata):
        if not metadata["frame"].startswith("world"):
            raise ValueError("unsupported controller frame")
        if not metadata["gripper"].startswith("+1 closes / -1 opens"):
            raise ValueError("unsupported gripper conversion")
        if "normalized controller inputs" not in metadata["units"]:
            raise ValueError("unsupported action units")
        return cls(metadata["order"], metadata["low"], metadata["high"],
                   metadata["output_min"], metadata["output_max"], metadata["control_freq"])


@dataclass(frozen=True)
class Contact:
    geom_a: str
    geom_b: str
    distance_m: float

    def __post_init__(self):
        if not self.geom_a or not self.geom_b or self.geom_a == self.geom_b:
            raise ValueError("contact requires two distinct named geometries")
        object.__setattr__(self, "distance_m", finite(self.distance_m, "contact distance"))


@dataclass(frozen=True, kw_only=True)
class PhaseObservation:
    case: CaseKey
    reset_hash: str
    state_index: int
    time_s: float
    controller: ControllerSpec
    ee_pose: Pose
    object_poses_wxyz: Mapping
    roles: Mapping
    official_success: bool
    gripper_qpos: tuple | None = None
    gripper_command: float | None = None
    grasped: bool | None = None
    contacts: tuple | None = None
    support_geometry: Mapping | None = None

    def __post_init__(self):
        if not isinstance(self.case, CaseKey) or not isinstance(self.controller, ControllerSpec):
            raise ValueError("observation requires CaseKey and ControllerSpec")
        sha256_identity(self.reset_hash, "reset_hash")
        natural(self.state_index, "state_index")
        time = finite(self.time_s, "time_s")
        if time < 0 or not isinstance(self.ee_pose, Pose) or self.ee_pose.frame != "world":
            raise ValueError("observation requires nonnegative time and world EE pose")
        object.__setattr__(self, "time_s", time)
        poses = {name: vector(pose, 7, "object pose")
                 for name, pose in self.object_poses_wxyz.items()}
        for pose in poses.values():
            Pose.from_wxyz(pose)
        if any(role not in self.roles for role in ("bowl", "plate")):
            raise ValueError("bowl and plate roles are required")
        if any(name not in poses for name in self.roles.values()):
            raise ValueError("role references a missing object")
        object.__setattr__(self, "object_poses_wxyz", freeze(poses))
        object.__setattr__(self, "roles", freeze(self.roles))
        if (not isinstance(self.official_success, bool)
                or (self.grasped is not None and not isinstance(self.grasped, bool))):
            raise ValueError("success/grasp flags must be booleans or unknown grasp")
        if self.gripper_qpos is not None:
            object.__setattr__(self, "gripper_qpos", vector(self.gripper_qpos, 2, "gripper_qpos"))
        if self.gripper_command is not None:
            command = finite(self.gripper_command, "gripper_command")
            idx = self.controller.order.index("gripper")
            if not self.controller.low[idx] <= command <= self.controller.high[idx]:
                raise ValueError("gripper command outside controller bounds")
            object.__setattr__(self, "gripper_command", command)
        if self.contacts is not None:
            if any(not isinstance(c, Contact) for c in self.contacts):
                raise ValueError("contacts must contain named Contact records")
            object.__setattr__(self, "contacts", tuple(self.contacts))
        if self.support_geometry is not None:
            object.__setattr__(self, "support_geometry", freeze(self.support_geometry))


@dataclass(frozen=True)
class HeldObject:
    name: str
    ee_to_object: Pose
    footprint_xy_m: tuple
    lower_surface_ee_xyz_m: tuple
    geometry_source: str
    collision_points_local_m: tuple | None = None

    def __post_init__(self):
        if not self.name or not self.geometry_source or self.ee_to_object.frame != "ee":
            raise ValueError("held object requires named geometry and an EE-relative transform")
        polygon = tuple(vector(p, 2, "footprint point") for p in self.footprint_xy_m)
        if len(polygon) < 3:
            raise ValueError("held footprint requires at least three points")
        object.__setattr__(self, "footprint_xy_m", polygon)
        object.__setattr__(self, "lower_surface_ee_xyz_m",
                           vector(self.lower_surface_ee_xyz_m, 3, "lower surface EE point"))
        if self.collision_points_local_m is not None:
            points = tuple(vector(p, 3, "object-local collision point")
                           for p in self.collision_points_local_m)
            if len(points) < 4:
                raise ValueError("held collision geometry requires at least four points")
            object.__setattr__(self, "collision_points_local_m", points)


@dataclass(frozen=True)
class IntendedContact:
    object_a: str
    object_b: str
    max_penetration_m: float

    def __post_init__(self):
        value = finite(self.max_penetration_m, "intended-contact penetration")
        if not self.object_a or not self.object_b or self.object_a == self.object_b or value < 0:
            raise ValueError("intended contact requires a named pair and nonnegative bound")
        object.__setattr__(self, "max_penetration_m", value)


@dataclass(frozen=True, kw_only=True)
class NominalReference:
    case: CaseKey
    trajectory_sha256: str
    validation_status: str
    actions: tuple
    controller: ControllerSpec

    def __post_init__(self):
        if self.case.variant_id != "nominal" or self.validation_status not in ("verified", "provisional"):
            raise ValueError("reference must be an explicitly verified or provisional nominal")
        sha256_identity(self.trajectory_sha256, "trajectory_sha256")
        actions = tuple(vector(a, 7, "reference action") for a in self.actions)
        if not actions:
            raise ValueError("reference must contain actions")
        if not isinstance(self.controller, ControllerSpec):
            raise ValueError("reference requires controller semantics")
        if any(not lo <= value <= hi for action in actions
               for value, lo, hi in zip(action, self.controller.low, self.controller.high)):
            raise ValueError("reference action outside controller bounds")
        object.__setattr__(self, "actions", actions)

    def hold_gripper_command(self, phase, segment, *, live_command=None):
        """Use the last phase-compatible gripper command, then the live command."""
        if phase not in REFERENCE_HOLD_PHASES:
            return None
        expected = 1 if phase in HELD_MOTION_PHASES else -1
        if segment is not None:
            start, stop = segment
            grip = self.controller.order.index("gripper")
            for index in range(stop - 1, start - 1, -1):
                command = self.actions[index][grip]
                if expected * command > 0:
                    return command
        return live_command if live_command is not None and expected * live_command > 0 else None

    @classmethod
    def from_registered(cls, reference):
        metadata = reference.trajectory.metadata
        return cls(case=CaseKey(**metadata["case"]),
                   trajectory_sha256=metadata["trajectory_sha256"],
                   validation_status=reference.validation_status, actions=reference.actions,
                   controller=ControllerSpec.from_metadata(metadata["action_metadata"]))

    @property
    def benchmark_eligible(self):
        return self.validation_status == "verified"


@dataclass(frozen=True, kw_only=True)
class PhaseDecision:
    phase: Phase
    status: PhaseStatus
    reason: str
    target_pose: Pose | None = None
    held_object: HeldObject | None = None
    intended_contacts: tuple = ()
    guard_metrics: Mapping = None
    next_memory: Mapping = None
    planning_allowed: bool = True

    def __post_init__(self):
        object.__setattr__(self, "phase", Phase(self.phase))
        object.__setattr__(self, "status", PhaseStatus(self.status))
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("a decision requires an explicit reason")
        if type(self.planning_allowed) is not bool:
            raise ValueError("planning_allowed must be boolean")
        if self.target_pose is not None and self.target_pose.frame != "world":
            raise ValueError("target must be a world pose")
        if any(not isinstance(c, IntendedContact) for c in self.intended_contacts):
            raise ValueError("intended contacts require bounded named pairs")
        object.__setattr__(self, "intended_contacts", tuple(self.intended_contacts))
        object.__setattr__(self, "guard_metrics", freeze(self.guard_metrics or {}))
        object.__setattr__(self, "next_memory", freeze(self.next_memory or {}))


@dataclass(frozen=True, kw_only=True)
class AlignmentResult:
    segment: tuple | None
    cursor: int | None
    progress: float
    usable_horizon: int
    reason: str
    next_memory: Mapping = None

    def __post_init__(self):
        progress = finite(self.progress, "phase progress")
        if not 0 <= progress <= 1 or not self.reason:
            raise ValueError("alignment requires bounded progress and a reason")
        natural(self.usable_horizon, "usable_horizon")
        if self.segment is not None:
            segment = tuple(self.segment)
            if len(segment) != 2:
                raise ValueError("segment requires [start, stop)")
            start, stop = (natural(x, "segment endpoint") for x in segment)
            if start > stop or self.cursor is None:
                raise ValueError("invalid segment/cursor")
            natural(self.cursor, "reference cursor")
            if not start <= self.cursor <= stop or self.cursor + self.usable_horizon > stop:
                raise ValueError("cursor/horizon crosses phase segment boundary")
            object.__setattr__(self, "segment", segment)
        elif self.cursor is not None or self.usable_horizon:
            raise ValueError("missing segment cannot provide a cursor or horizon")
        object.__setattr__(self, "progress", progress)
        object.__setattr__(self, "next_memory", freeze(self.next_memory or {}))


@dataclass(frozen=True, kw_only=True)
class PhaseContext:
    case: CaseKey
    reset_hash: str
    config_hash: str
    observation_hash: str
    reference_hash: str | None
    decision_memory: Mapping
    alignment_memory: Mapping

    def __post_init__(self):
        for name in ("reset_hash", "config_hash", "observation_hash"):
            sha256_identity(getattr(self, name), name)
        if self.reference_hash is not None:
            sha256_identity(self.reference_hash, "reference_hash")
        object.__setattr__(self, "decision_memory", freeze(self.decision_memory))
        object.__setattr__(self, "alignment_memory", freeze(self.alignment_memory))


@dataclass(frozen=True, kw_only=True)
class PhaseOutput:
    observation: PhaseObservation
    decision: PhaseDecision
    alignment: AlignmentResult
    action_mask: tuple
    reference_status: str
    planning_allowed: bool
    planning_reason: str
    next_context: PhaseContext
    timings_seconds: Mapping

    def __post_init__(self):
        mask = vector(self.action_mask, 7, "action mask")
        if any(x not in (0, 1) for x in mask):
            raise ValueError("action mask must be binary")
        if self.reference_status not in ("verified", "provisional", "unavailable"):
            raise ValueError("invalid output reference status")
        if not isinstance(self.planning_allowed, bool) or not self.planning_reason:
            raise ValueError("planning permission requires a boolean and reason")
        if any(finite(v, "component duration") < 0 for v in self.timings_seconds.values()):
            raise ValueError("component duration must be nonnegative")
        object.__setattr__(self, "action_mask", mask)
        object.__setattr__(self, "timings_seconds", freeze(self.timings_seconds))

    @property
    def phase(self):
        return self.decision.phase

    @property
    def target_pose(self):
        return self.decision.target_pose

    @property
    def benchmark_eligible(self):
        return self.reference_status == "verified"


@dataclass(frozen=True)
class PhaseComponents:
    """Pure component callables; observe is needed only by the offline runner."""
    advance: Callable
    align: Callable
    mask: Callable
    name: str
    version: str
    observe: Callable | None = None

    def __post_init__(self):
        if not all(callable(f) for f in (self.advance, self.align, self.mask)):
            raise ValueError("advance, align and mask must be callable")
        if not self.name or not self.version:
            raise ValueError("components require an implementation name/version")
        if self.observe is not None and not callable(self.observe):
            raise ValueError("observe must be callable")
