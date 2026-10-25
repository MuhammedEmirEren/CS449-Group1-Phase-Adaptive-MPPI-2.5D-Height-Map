"""Validated height-map/clearance configuration; same parameter envelope as phase configs."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs/heightmaps/heightmap.json"
PHASES = ("START", "MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT", "PLACE",
          "RELEASE", "RETREAT", "PRE_EXTRACT", "RECOVER", "DONE")
ROLES = ("bowl", "plate", "support")
FIDELITY = ("tabletop", "cavity_fallback_required")
UNITS = dict(resolution_m="m", bounds="m", supersample="count", max_object_height_m="m",
             overhang_min_gap_m="m", query_mode="enum", xy_inflation_m="m",
             out_of_bounds_policy="enum", out_of_bounds_violation_m="m",
             gripper_points_ee_m="m", gripper_disk_radius_m="m",
             gripper_lowest_below_ee_m="m", footprint_spacing_m="m", carried_base_band_m="m",
             phase_profiles="m", fidelity="enum")


def _number(value, label, low=0.0, high=math.inf, *, integer=False, open_low=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if value < low or value > high or (open_low and value == low):
        raise ValueError(f"{label} outside admissible range")
    return value


@dataclass(frozen=True)
class PhaseProfile:
    margin_m: float
    weight: float
    gripper_contacts: MappingProxyType  # role -> max penetration (m)
    carried_contacts: MappingProxyType


@dataclass(frozen=True)
class HeightMapConfig:
    task_id: int
    resolution_m: float
    bounds: object
    supersample: int
    max_object_height_m: float
    overhang_min_gap_m: float
    query_mode: str
    xy_inflation_m: float
    out_of_bounds_policy: str
    out_of_bounds_violation_m: float
    gripper_finger_x: tuple
    gripper_finger_thickness_y: float
    gripper_finger_bottom_z: float
    gripper_open_qpos: float
    gripper_hand_box: tuple
    gripper_disk_radius_m: float
    gripper_lowest_below_ee_m: float
    footprint_spacing_m: float
    carried_base_band_m: float
    phase_profiles: MappingProxyType
    fidelity: str
    config_sha256: str

    def profile(self, phase):
        phase = getattr(phase, "value", phase)
        if phase not in self.phase_profiles:
            raise ValueError(f"no clearance profile for phase {phase!r}")
        return self.phase_profiles[phase]

    def to_dict(self):
        result = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "phase_profiles"}
        result["phase_profiles"] = {p: dict(margin_m=v.margin_m, weight=v.weight,
                                            gripper_contacts=dict(v.gripper_contacts),
                                            carried_contacts=dict(v.carried_contacts))
                                    for p, v in self.phase_profiles.items()}
        return json.loads(json.dumps(result))


def _box(value, label):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be [[xmin,xmax],[ymin,ymax],z]")
    (x0, x1), (y0, y1), z = value
    for v in (x0, x1, y0, y1, z):
        _number(v, label, -1.0, 1.0)
    if x0 > x1 or y0 > y1:
        raise ValueError(f"{label} ranges must be ordered")
    return ((float(x0), float(x1)), (float(y0), float(y1)), float(z))


def _contacts(value, label):
    if not isinstance(value, dict) or any(role not in ROLES for role in value):
        raise ValueError(f"{label} must map roles {ROLES} to penetration bounds")
    return MappingProxyType({role: float(_number(v, label, 0.0, 0.1)) for role, v in value.items()})


def load_config(task_id, path=None):
    """Merge base parameters with task overrides and validate every effective value."""
    if isinstance(task_id, bool) or not isinstance(task_id, int) or not 0 <= task_id <= 9:
        raise ValueError("task_id must be an integer in 0-9")
    path = Path(path) if path is not None else DEFAULT_PATH
    content = path.read_bytes()
    raw = json.loads(content.decode("utf-8"))
    if set(raw) != {"schema_version", "kind", "parameters", "task_overrides", "provenance"}:
        raise ValueError("height-map config must have exactly the version-1 envelope keys")
    if raw["schema_version"] != 1 or raw["kind"] != "heightmap":
        raise ValueError("unsupported height-map config schema/kind")
    overrides = raw["task_overrides"]
    if any(key not in [str(i) for i in range(10)] for key in overrides):
        raise ValueError("task overrides use string task IDs 0-9")
    entries = {**raw["parameters"], **overrides.get(str(task_id), {})}
    entries.setdefault("fidelity", {"value": "tabletop", "unit": "enum",
                                     "rationale": "default", "evidence": ["default"]})
    values = {}
    for name, unit in UNITS.items():
        entry = entries.get(name)
        if not isinstance(entry, dict) or set(entry) != {"value", "unit", "rationale", "evidence"}:
            raise ValueError(f"parameter {name} needs exactly value, unit, rationale, evidence")
        if entry["unit"] != unit or not entry["rationale"] or not entry["evidence"]:
            raise ValueError(f"parameter {name} needs unit {unit}, rationale and evidence")
        values[name] = entry["value"]
    unknown = set(entries) - set(UNITS)
    if unknown:
        raise ValueError(f"unknown height-map parameters: {sorted(unknown)}")
    bounds = values["bounds"]
    if bounds != "table":
        if not isinstance(bounds, list) or len(bounds) != 4:
            raise ValueError("bounds must be 'table' or [xmin, xmax, ymin, ymax]")
        for v in bounds:
            _number(v, "bounds", -5.0, 5.0)
        if bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            raise ValueError("bounds must be increasing")
        bounds = tuple(float(v) for v in bounds)
    if values["query_mode"] not in ("cell", "bilinear"):
        raise ValueError("query_mode must be cell or bilinear")
    if values["out_of_bounds_policy"] not in ("penalty", "reject"):
        raise ValueError("out_of_bounds_policy must be penalty or reject")
    if values["fidelity"] not in FIDELITY:
        raise ValueError(f"fidelity must be one of {FIDELITY}")
    gripper = values["gripper_points_ee_m"]
    keys = {"finger_x", "finger_thickness_y", "finger_bottom_z", "open_qpos", "hand_box"}
    if not isinstance(gripper, dict) or set(gripper) != keys:
        raise ValueError(f"gripper_points_ee_m needs exactly {sorted(keys)}")
    finger_x = gripper["finger_x"]
    if (not isinstance(finger_x, list) or len(finger_x) != 2
            or _number(finger_x[0], "finger_x", -0.1, 0.1) > _number(finger_x[1], "finger_x",
                                                                      -0.1, 0.1)):
        raise ValueError("finger_x must be an ordered [xmin, xmax] pair")
    resolution = _number(values["resolution_m"], "resolution_m", 0.001, 0.05)
    spacing = _number(values["footprint_spacing_m"], "footprint_spacing_m", 0, resolution,
                      open_low=True)
    profiles = values["phase_profiles"]
    if not isinstance(profiles, dict) or set(profiles) != set(PHASES):
        raise ValueError("phase_profiles must define every phase exactly once")
    parsed = {}
    for phase in PHASES:
        p = profiles[phase]
        if set(p) != {"margin_m", "weight", "gripper_contacts", "carried_contacts"}:
            raise ValueError(f"profile {phase} has unexpected keys")
        parsed[phase] = PhaseProfile(float(_number(p["margin_m"], f"{phase} margin", 0, 0.2)),
                                     float(_number(p["weight"], f"{phase} weight", 0, 1e6)),
                                     _contacts(p["gripper_contacts"], f"{phase} gripper"),
                                     _contacts(p["carried_contacts"], f"{phase} carried"))
    return HeightMapConfig(
        task_id=task_id,
        resolution_m=float(resolution),
        bounds=bounds,
        supersample=int(_number(values["supersample"], "supersample", 1, 9, integer=True)),
        max_object_height_m=float(_number(values["max_object_height_m"], "max height", 0.05, 2,
                                          open_low=True)),
        overhang_min_gap_m=float(_number(values["overhang_min_gap_m"], "overhang gap", 0, 0.5,
                                         open_low=True)),
        query_mode=values["query_mode"],
        xy_inflation_m=float(_number(values["xy_inflation_m"], "inflation", 0, 0.1)),
        out_of_bounds_policy=values["out_of_bounds_policy"],
        out_of_bounds_violation_m=float(_number(values["out_of_bounds_violation_m"],
                                                "oob violation", 0, 1, open_low=True)),
        gripper_finger_x=(float(finger_x[0]), float(finger_x[1])),
        gripper_finger_thickness_y=float(_number(gripper["finger_thickness_y"], "thickness",
                                                 0, 0.1, open_low=True)),
        gripper_finger_bottom_z=float(_number(gripper["finger_bottom_z"], "finger z", -0.1, 0.1)),
        gripper_open_qpos=float(_number(gripper["open_qpos"], "open qpos", 0, 0.1)),
        gripper_hand_box=_box(gripper["hand_box"], "hand_box"),
        gripper_disk_radius_m=float(_number(values["gripper_disk_radius_m"], "disk", 0, 0.3)),
        gripper_lowest_below_ee_m=float(_number(values["gripper_lowest_below_ee_m"], "lowest",
                                                0, 0.1)),
        footprint_spacing_m=float(spacing),
        carried_base_band_m=float(_number(values["carried_base_band_m"], "base band", 0, 0.1)),
        phase_profiles=MappingProxyType(parsed),
        fidelity=values["fidelity"],
        config_sha256=hashlib.sha256(content).hexdigest())
