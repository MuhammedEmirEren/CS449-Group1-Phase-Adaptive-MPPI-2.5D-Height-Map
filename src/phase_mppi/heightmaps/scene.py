"""Read-only world collision geometry for map building; no simulator import at module load.

``SceneGeometry`` is the geometry projection of step 2's planned WorldState: current
world-frame collision geom poses plus the object/body naming needed to form layers.
It can be produced from a recorded scene archive or, lazily, from a live robosuite env.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.dataset import file_hash

GEOM_TYPES = {"plane": 0, "hfield": 1, "sphere": 2, "capsule": 3, "ellipsoid": 4,
              "cylinder": 5, "box": 6, "mesh": 7}
TABLE = "table"


def _readonly(value, dtype=None):
    array = np.array(value, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class TaskSpec:
    """Roles resolved from the task's own goal/initial predicates, not from task ID."""
    task_id: int
    bowl: str
    plate: str
    support: str
    instruction: str = ""

    def __post_init__(self):
        if isinstance(self.task_id, bool) or not isinstance(self.task_id, int) \
                or not 0 <= self.task_id <= 9:
            raise ValueError("task_id must be an integer in 0-9")
        if len({self.bowl, self.plate, self.support}) != 3 or not all(
                isinstance(v, str) and v for v in (self.bowl, self.plate, self.support)):
            raise ValueError("bowl, plate and support must be distinct nonempty names")

    def role(self, name):
        if name not in ("bowl", "plate", "support"):
            raise ValueError(f"unknown role: {name}")
        return getattr(self, name)

    @classmethod
    def from_metadata(cls, metadata):
        goals = [goal for goal in metadata.get("scene_goal", [])
                 if len(goal) == 3 and goal[0].lower() == "on"
                 and "bowl" in goal[1] and "plate" in goal[2]]
        if len(goals) != 1:
            raise ValueError("scene needs one explicit bowl-on-plate goal")
        bowl, plate = goals[0][1:]
        roles = metadata.get("scene_roles")
        if roles is not None and roles != {"bowl": bowl, "plate": plate}:
            raise ValueError("saved scene roles disagree with the goal")
        initial = [item for item in metadata.get("scene_initial", [])
                   if len(item) == 3 and item[0].lower() in ("on", "in") and item[1] == bowl]
        if len(initial) != 1:
            raise ValueError("target bowl needs one explicit initial support predicate")
        region = initial[0][2]
        names = list(metadata["object_bodies"])
        candidates = [n for n in names if region == n or region.startswith(n + "_")]
        if len(candidates) == 1:
            support = candidates[0]
        elif not candidates and region.startswith("main_table_"):
            support = TABLE
        else:
            raise ValueError(f"cannot uniquely resolve support predicate: {region}")
        return cls(int(metadata["case"]["task_id"]), bowl, plate, support,
                   metadata.get("instruction", ""))


@dataclass(frozen=True, eq=False)
class SceneGeometry:
    """Current world collision geometry. Arrays are read-only copies.

    ``geom_xmat`` is world-from-geom rotation, shape (N, 3, 3). Positions are metres.
    ``object_bodies`` maps scene object names to their root body name.
    """
    geom_names: tuple
    geom_type: np.ndarray
    geom_size: np.ndarray
    geom_bodyid: np.ndarray
    geom_collides: np.ndarray
    geom_xpos: np.ndarray
    geom_xmat: np.ndarray
    body_names: tuple
    body_parentid: np.ndarray
    object_bodies: Mapping
    robot_root_bodies: tuple
    case: CaseKey | None = None
    state_index: int | None = None
    time_s: float | None = None
    source: str = "unspecified"
    cameras: Mapping = None

    def __post_init__(self):
        n = len(self.geom_names)
        object.__setattr__(self, "geom_names", tuple(self.geom_names))
        object.__setattr__(self, "body_names", tuple(self.body_names))
        object.__setattr__(self, "robot_root_bodies", tuple(self.robot_root_bodies))
        for name, dtype in (("geom_type", int), ("geom_bodyid", int), ("body_parentid", int),
                            ("geom_size", float), ("geom_xpos", float), ("geom_xmat", float),
                            ("geom_collides", bool)):
            object.__setattr__(self, name, _readonly(getattr(self, name), dtype))
        object.__setattr__(self, "geom_xmat", _readonly(self.geom_xmat.reshape(-1, 3, 3)))
        shapes = dict(geom_type=(n,), geom_bodyid=(n,), geom_collides=(n,), geom_size=(n, 3),
                      geom_xpos=(n, 3), geom_xmat=(n, 3, 3),
                      body_parentid=(len(self.body_names),))
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
        for name in ("geom_size", "geom_xpos", "geom_xmat"):
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"nonfinite scene geometry: {name}")
        if np.any(self.geom_size < 0):
            raise ValueError("geom sizes must be nonnegative")
        if np.any((self.geom_bodyid < 0) | (self.geom_bodyid >= len(self.body_names))):
            raise ValueError("geom body IDs out of range")
        bodies = {}
        for name, body in dict(self.object_bodies).items():
            if self.body_names.count(body) != 1:
                raise ValueError(f"object body missing or ambiguous: {name} -> {body}")
            bodies[str(name)] = str(body)
        if TABLE in bodies or self.body_names.count(TABLE) != 1:
            raise ValueError("scene needs exactly one 'table' body and no object named table")
        object.__setattr__(self, "object_bodies", MappingProxyType(bodies))
        object.__setattr__(self, "cameras", MappingProxyType(dict(self.cameras or {})))

    def descendants(self, body_name):
        root = self.body_names.index(body_name)
        found = {root}
        while True:
            grown = found | {i for i, parent in enumerate(self.body_parentid)
                             if int(parent) in found and i != 0}
            if grown == found:
                return found
            found = grown

    def layer_geoms(self):
        """Group collision geoms into table/object layers; robot and floor are excluded.

        Returns (layers: name -> geom IDs, excluded: reason -> geom IDs). Any colliding
        geom that is neither robot, floor, table nor a named object becomes its own
        conservative ``unassigned:<body>`` layer rather than being dropped.
        """
        robot = set()
        for root in self.robot_root_bodies:
            robot |= self.descendants(root)
        owner = {}
        for name in (TABLE, *self.object_bodies):
            body = TABLE if name == TABLE else self.object_bodies[name]
            for b in self.descendants(body):
                owner[b] = name
        layers, excluded = {}, {"robot": [], "plane": []}
        for g in np.flatnonzero(self.geom_collides):
            body = int(self.geom_bodyid[g])
            if body in robot:
                excluded["robot"].append(int(g))
            elif int(self.geom_type[g]) == GEOM_TYPES["plane"]:
                excluded["plane"].append(int(g))
            else:
                name = owner.get(body, f"unassigned:{self.body_names[body]}")
                layers.setdefault(name, []).append(int(g))
        if TABLE not in layers:
            raise ValueError("table has no collision geometry")
        return layers, excluded

    def identity(self):
        digest = hashlib.sha256()
        digest.update(json.dumps([self.geom_names, self.body_names,
                                  sorted(self.object_bodies.items())]).encode())
        for array in (self.geom_type, self.geom_size, self.geom_xpos, self.geom_xmat):
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()

    def replace_poses(self, geom_xpos, geom_xmat=None, *, source=None):
        """Copy with updated world poses, e.g. for a shifted variant or a test."""
        return SceneGeometry(
            self.geom_names, self.geom_type, self.geom_size, self.geom_bodyid,
            self.geom_collides, geom_xpos, self.geom_xmat if geom_xmat is None else geom_xmat,
            self.body_names, self.body_parentid, self.object_bodies, self.robot_root_bodies,
            self.case, self.state_index, self.time_s, source or self.source, self.cameras)

    def translate_object(self, name, offset_xyz):
        """Rigidly translate every geom of one object layer (diagnostic shifts)."""
        layers, _ = self.layer_geoms()
        if name not in layers:
            raise ValueError(f"unknown layer: {name}")
        xpos = np.array(self.geom_xpos)
        xpos[layers[name]] += np.asarray(offset_xyz, dtype=float)
        return self.replace_poses(xpos, source=f"{self.source}; translated {name}")


class ArchiveScenes:
    """Per-state scene geometry from a recorded episode's checksummed scene archive."""

    FILES = ("metadata.json", "scene_geometry.json", "scene_geometry.npz", "scene_states.npz")

    def __init__(self, episode_path):
        self.path = Path(episode_path).resolve()
        self.metadata = json.loads((self.path / "metadata.json").read_text(encoding="utf-8"))
        hashes = self.metadata.get("artifact_sha256", {})
        for name in self.FILES[1:]:
            if name not in hashes or file_hash(self.path / name) != hashes[name]:
                raise ValueError(f"missing or mismatched scene artifact checksum: {name}")
        info = json.loads((self.path / "scene_geometry.json").read_text(encoding="utf-8"))
        if (info.get("schema_version") != 1 or info.get("frame") != "world"
                or info.get("units") != "metres" or info.get("geom_type_codes") != GEOM_TYPES):
            raise ValueError("unsupported scene geometry schema, frame, units or type codes")
        self.info = info
        with np.load(self.path / "scene_geometry.npz", allow_pickle=False) as archive:
            self.static = {key: archive[key] for key in archive.files}
        with np.load(self.path / "scene_states.npz", allow_pickle=False) as archive:
            self.states = {key: archive[key] for key in archive.files}
        self.case = CaseKey(**self.metadata["case"])
        self.task = TaskSpec.from_metadata(self.metadata)
        count = self.metadata.get("scene_archive", {}).get("state_count")
        if count is None or len(self.states["geom_xpos"]) != count:
            raise ValueError("scene state count disagrees with metadata")

    def __len__(self):
        return len(self.states["geom_xpos"])

    def at(self, index):
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("state index must be an integer")
        if not 0 <= index < len(self):
            raise IndexError(index)
        s, st = self.static, self.states
        cameras = {name: dict(pos=st["cam_xpos"][index, i], xmat=st["cam_xmat"][index, i],
                              fovy_deg=float(s["cam_fovy"][i]))
                   for i, name in enumerate(self.info["camera_names"])}
        return SceneGeometry(
            self.info["geom_names"], s["geom_type"], s["geom_size"], s["geom_bodyid"],
            (s["geom_contype"] != 0) | (s["geom_conaffinity"] != 0),
            st["geom_xpos"][index], st["geom_xmat"][index], self.info["body_names"],
            s["body_parentid"], self.metadata["object_bodies"], self.info["robot_root_bodies"],
            self.case, index, float(st["time_s"][index]),
            f"archive:{self.metadata['trajectory_sha256']}:state{index}", cameras)


def scene_from_sim(env, case=None, state_index=None):
    """Copy the live simulator's current collision geometry (requires LIBERO/robosuite)."""
    from phase_mppi.environment.archive import model_name
    from phase_mppi.environment.nominal import scene_roles

    base = env._get_robosuite_environment()
    model, data = base.sim.model, base.sim.data
    roles = scene_roles(env)
    cameras = {model_name(model, "camera", i): dict(
        pos=np.asarray(data.cam_xpos[i]).copy(), xmat=np.asarray(data.cam_xmat[i]).copy(),
        fovy_deg=float(model.cam_fovy[i])) for i in range(model.ncam)}
    return SceneGeometry(
        [model_name(model, "geom", i) for i in range(model.ngeom)],
        model.geom_type, model.geom_size, model.geom_bodyid,
        (np.asarray(model.geom_contype) != 0) | (np.asarray(model.geom_conaffinity) != 0),
        data.geom_xpos, data.geom_xmat, [model_name(model, "body", i) for i in range(model.nbody)],
        model.body_parentid, roles["bodies"], [r.robot_model.root_body for r in base.robots],
        case, state_index, float(data.time), "live simulator", cameras)


def task_from_sim(env, task_id, instruction=""):
    from phase_mppi.environment.nominal import scene_roles

    roles = scene_roles(env)
    metadata = dict(case=dict(task_id=task_id), scene_goal=roles["goal_state"],
                    scene_initial=roles["initial_state"], object_bodies=roles["bodies"],
                    instruction=instruction)
    return TaskSpec.from_metadata(metadata)
