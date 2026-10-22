"""Immutable live observations and portable projections of recorded scene evidence."""

import gzip
import itertools
import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.dataset import file_hash
from phase_mppi.vla.trajectory import ACTION_FIELDS, STATE_FIELDS, Trajectory


def _frozen(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _frozen(item) for key, item in value.items()})
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_frozen(item) for item in value)
    return value.item() if isinstance(value, np.generic) else value


def _vector(value, count, name):
    array = np.asarray(value, dtype=float)
    if array.shape != (count,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain {count} finite numbers")
    return array


def rotation_matrix(quat_xyzw):
    """World-from-local rotation for a unit XYZW quaternion."""
    x, y, z, w = _vector(quat_xyzw, 4, "quaternion")
    if not np.isclose(x*x + y*y + z*z + w*w, 1, atol=1e-3, rtol=0):
        raise ValueError("quaternion must have unit norm")
    norm = np.sqrt(x*x + y*y + z*z + w*w)
    x, y, z, w = np.array([x, y, z, w]) / norm
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


@dataclass(frozen=True)
class Pose:
    xyz: tuple
    quat_xyzw: tuple

    def __post_init__(self):
        object.__setattr__(self, "xyz", _frozen(self.xyz))
        object.__setattr__(self, "quat_xyzw", _frozen(self.quat_xyzw))

    def validate(self):
        _vector(self.xyz, 3, "pose.xyz")
        rotation_matrix(self.quat_xyzw)
        return self


@dataclass(frozen=True)
class PhaseObservation:
    case: CaseKey
    reset_id: str
    state_index: int
    time_s: float
    dt: float
    ee: Pose
    bowl: Pose
    plate: Pose
    bowl_name: str
    plate_name: str
    support_name: str
    bowl_points_local: tuple
    support_height_m: float
    plate_height_m: float
    finger_contacts: tuple
    target_grasped: bool | None
    gripper_qpos: tuple
    gripper_command: float | None
    action_metadata: Mapping
    contact_pairs: tuple
    support_contact: bool | None
    geometry_source: str
    reference_status: str = "diagnostic"
    variant_valid: bool | None = None
    success: bool = False
    source_identity: str = ""
    plate_contact: bool | None = None
    finger_names: tuple = ()

    def __post_init__(self):
        for name in ("bowl_points_local", "finger_contacts", "gripper_qpos", "contact_pairs",
                     "action_metadata", "finger_names"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))

    def validate(self):
        if not isinstance(self.case, CaseKey):
            raise ValueError("case must be a CaseKey")
        if not isinstance(self.reset_id, str) or not self.reset_id.strip():
            raise ValueError("reset_id must identify the current episode")
        if (isinstance(self.state_index, bool) or not isinstance(self.state_index, int)
                or self.state_index < 0):
            raise ValueError("state_index must be a nonnegative integer")
        if (not np.isfinite(self.time_s) or self.time_s < 0
                or not np.isfinite(self.dt) or self.dt <= 0):
            raise ValueError("time_s and positive dt must be finite seconds")
        for pose in (self.ee, self.bowl, self.plate):
            if not isinstance(pose, Pose):
                raise ValueError("poses must be Pose values")
            pose.validate()
        for name in ("bowl_name", "plate_name", "support_name", "geometry_source"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"{name} must be nonempty")
        if len({self.bowl_name, self.plate_name, self.support_name}) != 3:
            raise ValueError("bowl, plate and source support must be distinct")
        points = np.asarray(self.bowl_points_local, dtype=float)
        if (points.ndim != 2 or points.shape[1:] != (3,) or len(points) < 4
                or not np.all(np.isfinite(points))):
            raise ValueError("bowl_points_local must contain finite collision geometry")
        if not np.all(np.isfinite([self.support_height_m, self.plate_height_m])):
            raise ValueError("support heights must be finite metres")
        if len(self.finger_contacts) != 2:
            raise ValueError("finger_contacts must contain left and right evidence")
        if self.finger_names and (len(self.finger_names) != 2
                                  or len(set(self.finger_names)) != 2
                                  or any(not isinstance(name, str) or not name.strip()
                                         for name in self.finger_names)):
            raise ValueError("finger_names must identify two distinct finger bodies")
        for evidence in (*self.finger_contacts, self.target_grasped, self.support_contact,
                         self.plate_contact, self.variant_valid):
            if evidence is not None and type(evidence) is not bool:
                raise ValueError("contact and validity evidence must be bool or None")
        if type(self.success) is not bool:
            raise ValueError("success must be a native boolean flag")
        _vector(self.gripper_qpos, 2, "gripper_qpos")
        metadata = self.action_metadata
        if not isinstance(metadata, Mapping):
            raise ValueError("action_metadata must be a mapping")
        expected = ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper")
        if tuple(metadata.get("order", ())) != expected:
            raise ValueError("unsupported action component order")
        if ("world" not in str(metadata.get("frame", "")).lower()
                or "OSC_POSE" not in str(metadata.get("frame", ""))
                or "normalized" not in str(metadata.get("units", "")).lower()
                or "+1 closes" not in str(metadata.get("gripper", ""))
                or "-1 opens" not in str(metadata.get("gripper", ""))
                or metadata.get("ee_quaternion") != "xyzw"
                or metadata.get("object_quaternion") != "wxyz"):
            raise ValueError("unsupported controller frame, units, gripper or quaternion semantics")
        low = _vector(metadata.get("low"), 7, "action low")
        high = _vector(metadata.get("high"), 7, "action high")
        if np.any(low >= high):
            raise ValueError("action bounds must be ordered")
        frequency = metadata.get("control_freq")
        if (not isinstance(frequency, (int, float)) or isinstance(frequency, bool)
                or not np.isfinite(frequency) or frequency <= 0
                or not np.isclose(self.dt, 1/frequency, rtol=1e-5, atol=1e-9)):
            raise ValueError("dt must agree with the positive saved controller frequency")
        scale_names = ("input_min", "input_max", "output_min", "output_max")
        if any(name in metadata for name in scale_names):
            scales = {name: _vector(metadata.get(name), 6, name) for name in scale_names}
            if (np.any(scales["input_min"] >= scales["input_max"])
                    or np.any(scales["output_min"] >= scales["output_max"])):
                raise ValueError("six-component controller scales must be ordered")
        if self.gripper_command is not None:
            if (not np.isfinite(self.gripper_command)
                    or not low[-1] <= self.gripper_command <= high[-1]):
                raise ValueError("gripper_command is outside executable action bounds")
        for pair in self.contact_pairs:
            if len(pair) != 2 or any(not isinstance(item, str) or not item for item in pair):
                raise ValueError("contact_pairs must contain named geometry pairs")
        if self.reference_status not in ("diagnostic", "verified", "provisional", "live"):
            raise ValueError("unsupported reference_status")
        return self


def observation_from_mapping(mapping):
    """Copy a live adapter's named, world-frame values into the portable contract."""
    values = {field.name: mapping[field.name] for field in fields(PhaseObservation)
              if field.name in mapping}
    if isinstance(values.get("case"), Mapping):
        values["case"] = CaseKey(**values["case"])
    for name in ("ee", "bowl", "plate"):
        if isinstance(values.get(name), Mapping):
            values[name] = Pose(**values[name])
    try:
        return PhaseObservation(**values).validate()
    except TypeError as error:
        raise ValueError(f"incomplete observation: {error}") from error


_CORNERS = np.array(list(itertools.product((-1., 1.), repeat=3)))


class RecordedObservations:
    """Read saved evidence without loading camera frames or importing a simulator.

    State ``t`` precedes action ``t``; its previous gripper command is action ``t-1``.
    Reference status is diagnostic unless strict replay evidence or explicit provisional
    development use is requested and checked. No source reports are modified.
    """

    def __init__(self, episode_path, reference_status="diagnostic", *, allow_provisional=False):
        self.path = Path(episode_path).resolve()
        metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        required = ("scene_geometry.npz", "scene_geometry.json", "scene_states.npz",
                    "contacts.jsonl.gz")
        hashes = metadata.get("artifact_sha256", {})
        if any(name not in hashes for name in required):
            raise ValueError("hashed scene geometry, state and contact sidecars are required")
        if metadata.get("trajectory_sha256") != file_hash(self.path / "trajectory.npz"):
            raise ValueError("trajectory checksum mismatch")
        for name, expected in hashes.items():
            path = (self.path / name).resolve()
            if not path.is_relative_to(self.path) or file_hash(path) != expected:
                raise ValueError(f"artifact checksum mismatch: {name}")
        with np.load(self.path / "trajectory.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in STATE_FIELDS + ACTION_FIELDS}
        self.trace = Trajectory(arrays, metadata).validate()
        self.metadata = metadata
        self.case = CaseKey(**metadata["case"])
        self.reference_status = reference_status
        if reference_status not in ("diagnostic", "verified", "provisional"):
            raise ValueError("recorded reference status must be diagnostic, verified or provisional")
        if reference_status != "diagnostic":
            replay = json.loads((self.path / "replay.json").read_text(encoding="utf-8"))
            if (metadata.get("status") != "complete" or not metadata.get("success")
                    or self.case.variant_id != "nominal"
                    or replay.get("trajectory_sha256") != metadata["trajectory_sha256"]):
                raise ValueError("reference requires a complete successful exact nominal trace")
            if reference_status == "verified" and replay.get("passed") is not True:
                raise ValueError("strict replay did not pass for this exact trace")
            if reference_status == "provisional":
                if not allow_provisional:
                    raise ValueError("provisional development requires allow_provisional=True")
                from phase_mppi.vla.references import load_registered_reference
                if (self.path.parent.parent.name != "nominal"
                        or self.path.parent.parent.parent.name != "data"):
                    raise ValueError("provisional episode must belong to a registered nominal run")
                repo = self.path.parents[3]
                reference = load_registered_reference(repo, self.path.parent.name, self.case,
                                                       allow_provisional=True)
                if (reference.source_path != self.path
                        or reference.validation_status != "provisional"):
                    raise ValueError("registered provisional authorization does not match episode")
                del reference
        self.geometry_metadata = json.loads((self.path / "scene_geometry.json").read_text(
            encoding="utf-8"))
        if (self.geometry_metadata.get("schema_version") != 1
                or self.geometry_metadata.get("frame") != "world"
                or self.geometry_metadata.get("units") != "metres"):
            raise ValueError("unsupported geometry schema, frame or units")
        with np.load(self.path / "scene_geometry.npz", allow_pickle=False) as archive:
            names = ("body_parentid", "geom_type", "geom_bodyid", "geom_size", "geom_dataid",
                     "geom_contype", "geom_conaffinity", "mesh_vertadr", "mesh_vertnum",
                     "mesh_vert")
            self.geometry = {name: archive[name] for name in names}
        with np.load(self.path / "scene_states.npz", allow_pickle=False) as archive:
            self.scene = {name: archive[name] for name in ("geom_xpos", "geom_xmat", "time_s")}
        with gzip.open(self.path / "contacts.jsonl.gz", "rt", encoding="utf-8") as stream:
            self.contacts = [json.loads(line) for line in stream]
        count = len(arrays["time_s"])
        geom_count = len(self.geometry_metadata["geom_names"])
        if (self.geometry["geom_size"].shape != (geom_count, 3)
                or self.scene["geom_xpos"].shape != (count, geom_count, 3)
                or self.scene["geom_xmat"].shape != (count, geom_count, 9)
                or any(not np.all(np.isfinite(value)) for value in self.geometry.values())
                or any(not np.all(np.isfinite(value)) for value in self.scene.values())
                or np.any(self.geometry["geom_size"] < 0)):
            raise ValueError("invalid or nonfinite saved scene geometry/state arrays")
        if (len(self.contacts) != count or len(self.scene["time_s"]) != count
                or metadata.get("scene_archive", {}).get("state_count") != count
                or not np.allclose(self.scene["time_s"], arrays["time_s"], rtol=0, atol=1e-9)):
            raise ValueError("scene sidecars are not aligned with the trajectory")
        for index, row in enumerate(self.contacts):
            if (row.get("state_index") != index
                    or not np.isclose(row.get("time_s", np.nan), arrays["time_s"][index],
                                      rtol=0, atol=1e-9)):
                raise ValueError("contact rows are not aligned with state indices")
            if len(row["contacts"]) != arrays["contact_count"][index]:
                raise ValueError("saved contact count differs from the trajectory")
            for contact in row["contacts"]:
                ids = (contact.get("geom1"), contact.get("geom2"))
                if (any(type(value) is not int or not 0 <= value < geom_count for value in ids)
                        or not np.isfinite(contact.get("dist", np.nan))):
                    raise ValueError("invalid saved contact geometry IDs/distance")
                _vector(contact.get("pos"), 3, "contact position")
                _vector(contact.get("frame"), 9, "contact frame")
        self._resolve_roles()
        self._bowl_points, provenance = self._local_bowl_geometry()
        self.geometry_source = "saved collision geometry: " + "; ".join(sorted(provenance))
        self._support_geoms = self._initial_support_geoms()

    def __len__(self):
        return len(self.trace.arrays["time_s"])

    def _body_geoms(self, body_name):
        bodies = self.geometry_metadata["body_names"]
        if bodies.count(body_name) != 1:
            raise ValueError(f"body missing or ambiguous: {body_name}")
        root = bodies.index(body_name)
        descendants = {root}
        parents = self.geometry["body_parentid"]
        for _ in range(len(parents)):
            expanded = descendants | {i for i, parent in enumerate(parents)
                                       if int(parent) in descendants}
            if expanded == descendants:
                break
            descendants = expanded
        return {i for i, body in enumerate(self.geometry["geom_bodyid"])
                if int(body) in descendants and (self.geometry["geom_contype"][i]
                                                 or self.geometry["geom_conaffinity"][i])}

    def _resolve_roles(self):
        goals = [goal for goal in self.metadata.get("scene_goal", [])
                 if len(goal) == 3 and goal[0].lower() == "on"
                 and "bowl" in goal[1] and "plate" in goal[2]]
        if len(goals) != 1:
            raise ValueError("scene needs one explicit bowl-on-plate goal")
        self.bowl_name, self.plate_name = goals[0][1:]
        roles = self.metadata.get("scene_roles", {})
        if roles != {"bowl": self.bowl_name, "plate": self.plate_name}:
            raise ValueError("saved scene roles disagree with the goal")
        bodies = self.metadata["object_bodies"]
        self.bowl_geoms = self._body_geoms(bodies[self.bowl_name])
        self.plate_geoms = self._body_geoms(bodies[self.plate_name])
        initial = [item for item in self.metadata.get("scene_initial", [])
                   if len(item) == 3 and item[0].lower() in ("on", "in")
                   and item[1] == self.bowl_name]
        if len(initial) != 1:
            raise ValueError("target bowl needs one explicit initial support predicate")
        support = initial[0][2]
        candidates = [name for name in bodies if support == name or support.startswith(name+"_")]
        if len(candidates) == 1:
            self.support_name = candidates[0]
            self.support_geoms = self._body_geoms(bodies[self.support_name])
        elif not candidates and support.startswith("main_table_"):
            self.support_name = "table"
            self.support_geoms = self._body_geoms("table")
        else:
            raise ValueError(f"cannot uniquely resolve support predicate: {support}")
        body_names = self.geometry_metadata["body_names"]
        self.finger_geoms = []
        self.finger_names = []
        for suffix in ("leftfinger", "rightfinger"):
            matches = [name for name in body_names if name and name.endswith("_"+suffix)]
            if len(matches) != 1:
                raise ValueError(f"cannot uniquely resolve {suffix} body")
            self.finger_names.append(matches[0])
            self.finger_geoms.append(self._body_geoms(matches[0]))
        if not self.bowl_geoms or not self.plate_geoms or any(not g for g in self.finger_geoms):
            raise ValueError("required role has no collision geometry")

    def _vertices(self, geom, index):
        kind = int(self.geometry["geom_type"][geom])
        size = self.geometry["geom_size"][geom]
        if kind == 6:
            points, provenance = _CORNERS * size, "exact boxes"
        elif kind == 7:
            mesh = int(self.geometry["geom_dataid"][geom])
            start, count = self.geometry["mesh_vertadr"][mesh], self.geometry["mesh_vertnum"][mesh]
            points = self.geometry["mesh_vert"][start:start+count]
            provenance = "compiled mesh vertices"
        elif kind in (2, 3, 4, 5):
            if kind == 2:
                extent = np.repeat(size[0], 3)
            elif kind == 3:
                extent = np.array([size[0], size[0], size[1]+size[0]])
            elif kind == 4:
                extent = size
            else:
                extent = np.array([size[0], size[0], size[1]])
            points, provenance = _CORNERS * extent, "conservative primitive bounding boxes"
        else:
            raise ValueError(f"unsupported collision geometry type {kind} for geom {geom}")
        rotation = self.scene["geom_xmat"][index, geom].reshape(3, 3)
        return points @ rotation.T + self.scene["geom_xpos"][index, geom], provenance

    def _pose(self, name, index):
        names = self.metadata["object_names"]
        if names.count(name) != 1:
            raise ValueError(f"object pose missing or ambiguous: {name}")
        pose = self.trace.arrays["object_poses_wxyz"][index, names.index(name)]
        return Pose(tuple(pose[:3]), tuple(pose[[4, 5, 6, 3]]))

    def _local_bowl_geometry(self):
        bowl = self._pose(self.bowl_name, 0)
        pieces, provenance = [], set()
        for geom in sorted(self.bowl_geoms):
            vertices, source = self._vertices(geom, 0)
            pieces.extend((vertices-np.asarray(bowl.xyz)) @ rotation_matrix(bowl.quat_xyzw))
            provenance.add(source)
        return tuple(tuple(float(x) for x in row) for row in pieces), provenance

    def _initial_support_geoms(self):
        # Only upward-facing contacts with the declared support identify its surface.
        # This excludes a stove knob, cabinet side or unrelated higher collision box.
        geoms = {}
        for contact in self.contacts[0]["contacts"]:
            a, b = int(contact["geom1"]), int(contact["geom2"])
            if abs(float(contact["frame"][2])) < .5:
                continue
            geom = None
            if a in self.bowl_geoms and b in self.support_geoms:
                geom = b
            if b in self.bowl_geoms and a in self.support_geoms:
                geom = a
            if geom is not None:
                rotation = self.scene["geom_xmat"][0, geom].reshape(3, 3)
                local = rotation.T @ (np.asarray(contact["pos"])
                                       - self.scene["geom_xpos"][0, geom])
                geoms.setdefault(geom, []).append(local)
        if not geoms:
            raise ValueError("initial target bowl has no upward contact with declared support")
        return geoms

    def _box_height(self, geom, index, xy):
        if int(self.geometry["geom_type"][geom]) != 6:
            raise ValueError("support surfaces require exact box collision geometry")
        rotation = self.scene["geom_xmat"][index, geom].reshape(3, 3)
        centre = self.scene["geom_xpos"][index, geom]
        origin = rotation.T @ (np.array([*xy, 0.])-centre)
        direction = rotation.T @ np.array([0., 0., 1.])
        size = self.geometry["geom_size"][geom]
        low, high = -np.inf, np.inf
        for axis in range(3):
            if abs(direction[axis]) < 1e-12:
                if abs(origin[axis]) > size[axis]+1e-10:
                    return None
            else:
                bounds = sorted(((-size[axis]-origin[axis])/direction[axis],
                                 (size[axis]-origin[axis])/direction[axis]))
                low, high = max(low, bounds[0]), min(high, bounds[1])
        return float(high) if low <= high and np.isfinite(high) else None

    def _support_height(self, index):
        heights = []
        for geom, samples in self._support_geoms.items():
            rotation = self.scene["geom_xmat"][index, geom].reshape(3, 3)
            centre = self.scene["geom_xpos"][index, geom]
            for point in samples:
                live_sample = rotation @ point + centre
                height = self._box_height(geom, index, live_sample[:2])
                if height is not None:
                    heights.append(height)
        if not heights:
            raise ValueError("no live source support surface beneath initial contact footprint")
        return max(heights)

    def _plate_height(self, index, plate):
        heights = [height for geom in self.plate_geoms
                   if (height := self._box_height(geom, index, plate.xyz[:2])) is not None]
        if not heights:
            raise ValueError("no plate collision surface beneath its live centre")
        return max(heights)

    def at(self, index):
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(self):
            raise IndexError(index)
        arrays = self.trace.arrays
        row = self.contacts[index]
        pairs = [(int(item["geom1"]), int(item["geom2"])) for item in row["contacts"]]

        def touches(first, second):
            return any((a in first and b in second) or (b in first and a in second)
                       for a, b in pairs)

        names = self.geometry_metadata["geom_names"]
        named_pairs = tuple((names[a] or f"geom:{a}", names[b] or f"geom:{b}") for a, b in pairs)
        plate = self._pose(self.plate_name, index)
        dt = 1 / float(self.metadata["action_metadata"]["control_freq"])
        if index:
            dt = float(arrays["time_s"][index]-arrays["time_s"][index-1])
        observation = PhaseObservation(
            case=self.case, reset_id=self.metadata["reset_hash"], state_index=index,
            time_s=float(arrays["time_s"][index]), dt=dt,
            ee=Pose(tuple(arrays["ee_xyz"][index]), tuple(arrays["ee_quat_xyzw"][index])),
            bowl=self._pose(self.bowl_name, index), plate=plate,
            bowl_name=self.bowl_name, plate_name=self.plate_name, support_name=self.support_name,
            bowl_points_local=self._bowl_points,
            support_height_m=self._support_height(index),
            plate_height_m=self._plate_height(index, plate),
            finger_contacts=tuple(touches(group, self.bowl_geoms) for group in self.finger_geoms),
            finger_names=tuple(self.finger_names),
            target_grasped=bool(arrays["grasped"][index]),
            gripper_qpos=tuple(arrays["gripper_qpos"][index]),
            gripper_command=float(arrays["actions"][index-1, -1]) if index else None,
            action_metadata=self.metadata["action_metadata"], contact_pairs=named_pairs,
            support_contact=touches(self.bowl_geoms, self.support_geoms),
            plate_contact=touches(self.bowl_geoms, self.plate_geoms),
            geometry_source=self.geometry_source, reference_status=self.reference_status,
            variant_valid=None, success=bool(arrays["success"][index]),
            source_identity=self.metadata["trajectory_sha256"])
        return observation.validate()
