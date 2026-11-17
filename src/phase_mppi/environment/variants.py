"""Controlled scene variants: families, IDs, movable groups and language relations.

Portable (NumPy only). Groups and relations come from the task's own BDDL initial
predicates and region names, never from task IDs. ``cases.py`` applies and validates
variants in the live simulator.
"""

import hashlib
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs/environment/variants.json"
FAMILIES = ("object_only", "goal_only", "coordinated_layout")
AXES = ("x", "y")
NOMINAL = "nominal"
TABLE = "table"
TABLE_PREFIX = "main_table_"
_ID = re.compile(r"(?P<family>[a-z_]+)/(?P<axis>[xy])(?P<shift>[+-]\d+\.\d+)")


def _number(value, label, low=0.0, high=math.inf, *, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    if integer and not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{label} outside admissible range")
    return value


@dataclass(frozen=True)
class VariantConfig:
    families: tuple
    shifts_m: tuple
    axes: tuple
    region_aliases: MappingProxyType
    table_margin_m: float
    penetration_tolerance_m: float
    max_realization_error_m: float
    max_bystander_displacement_m: float
    settle_steps: int
    settle_max_displacement_m: float
    settle_max_tilt_deg: float
    max_reach_xy_m: float
    between_projection_margin: float
    between_max_offset_m: float
    next_to_max_m: float
    center_max_m: float
    uniqueness_margin_m: float
    config_sha256: str

    def to_dict(self):
        result = {k: getattr(self, k) for k in self.__dataclass_fields__}
        result["region_aliases"] = dict(self.region_aliases)
        return json.loads(json.dumps(result))


def load_variant_config(path=None):
    path = Path(path or DEFAULT_PATH)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema_version") != 1 or data.get("kind") != "scene_variants":
        raise ValueError("unsupported variant configuration schema")
    params = {k: v["value"] for k, v in data["parameters"].items()}
    missing = set(VariantConfig.__dataclass_fields__) - set(params) - {"config_sha256"}
    if missing:
        raise ValueError(f"variant configuration lacks {sorted(missing)}")
    families = tuple(params["families"])
    if not families or set(families) - set(FAMILIES) or len(set(families)) != len(families):
        raise ValueError("families must be distinct known variant families")
    axes = tuple(params["axes"])
    if not axes or set(axes) - set(AXES) or len(set(axes)) != len(axes):
        raise ValueError("axes must be distinct world axes x/y")
    shifts = tuple(VariantSpec("goal_only", "x", s).shift_m for s in params["shifts_m"])
    if len(set(shifts)) != len(shifts) or not shifts:
        raise ValueError("shifts must be distinct")
    aliases = params["region_aliases"]
    if not isinstance(aliases, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) and k and v for k, v in aliases.items()):
        raise ValueError("region_aliases must map nouns to object names")
    lengths = {k: float(_number(params[k], k, 0.0, 1.0)) for k in (
        "table_margin_m", "penetration_tolerance_m", "max_realization_error_m",
        "max_bystander_displacement_m", "settle_max_displacement_m",
        "max_reach_xy_m", "between_max_offset_m", "next_to_max_m", "center_max_m",
        "uniqueness_margin_m")}
    return VariantConfig(
        families=families, shifts_m=shifts, axes=axes,
        region_aliases=MappingProxyType(dict(aliases)),
        settle_steps=_number(params["settle_steps"], "settle_steps", 1, 1000, integer=True),
        settle_max_tilt_deg=float(_number(params["settle_max_tilt_deg"], "tilt", 0.0, 90.0)),
        between_projection_margin=float(_number(params["between_projection_margin"],
                                                "between_projection_margin", 0.0, 0.49)),
        config_sha256=hashlib.sha256(raw).hexdigest(), **lengths)


@dataclass(frozen=True)
class VariantSpec:
    family: str
    axis: str
    shift_m: float

    def __post_init__(self):
        if self.family not in FAMILIES or self.axis not in AXES:
            raise ValueError("unknown variant family or axis")
        shift = float(_number(self.shift_m, "shift_m", -0.5, 0.5))
        if shift == 0.0:
            raise ValueError("a variant needs a nonzero shift; use the nominal case instead")
        if abs(round(shift, 2) - shift) > 1e-12:
            raise ValueError("shifts are whole centimetres, as written in the variant ID")
        object.__setattr__(self, "shift_m", shift)

    @property
    def variant_id(self):
        return f"{self.family}/{self.axis}{self.shift_m:+.2f}"

    @property
    def offset_xyz(self):
        offset = [0.0, 0.0, 0.0]
        offset[AXES.index(self.axis)] = self.shift_m
        return tuple(offset)

    @classmethod
    def parse(cls, variant_id):
        """Spec for a variant ID; None for the nominal case."""
        if variant_id == NOMINAL:
            return None
        match = _ID.fullmatch(variant_id)
        if match is None:
            raise ValueError(f"malformed variant ID: {variant_id!r}")
        spec = cls(match["family"], match["axis"], float(match["shift"]))
        if spec.variant_id != variant_id:
            raise ValueError(f"non-canonical variant ID: {variant_id!r}")
        return spec


def enumerate_specs(config: VariantConfig):
    return [VariantSpec(f, a, s) for f in config.families for a in config.axes
            for s in config.shifts_m]


def _base_name(name):
    return re.sub(r"_\d+$", "", name)


@dataclass(frozen=True)
class SceneLayout:
    """Initial support tree of a scene, resolved from its BDDL predicates."""
    bowl: str
    plate: str
    objects: tuple
    fixtures: frozenset
    support: Mapping          # object -> supporting object or TABLE
    support_region: Mapping   # object -> BDDL region/object named by its predicate
    region_centers: Mapping   # table region name -> (x, y) centre

    @classmethod
    def from_predicates(cls, bowl, plate, objects, fixtures, initial, region_centers=None):
        objects, fixtures = tuple(objects), frozenset(fixtures)
        if bowl not in objects or plate not in objects or not fixtures <= set(objects):
            raise ValueError("bowl, plate and fixtures must be scene objects")
        support, region_of = {}, {}
        for predicate in initial:
            if len(predicate) != 3 or str(predicate[0]).lower() not in ("on", "in"):
                continue
            _, name, region = predicate
            if name not in objects:
                continue
            if name in support:
                raise ValueError(f"{name} has more than one initial support predicate")
            owners = [o for o in objects if region == o or region.startswith(o + "_")]
            if owners:
                support[name] = max(owners, key=len)
            elif region.startswith(TABLE_PREFIX):
                support[name] = TABLE
            else:
                raise ValueError(f"cannot resolve support region {region!r} of {name}")
            region_of[name] = region
        if set(support) != set(objects):
            raise ValueError(f"objects without a support predicate: "
                             f"{sorted(set(objects) - set(support))}")
        layout = cls(bowl, plate, objects, fixtures, MappingProxyType(support),
                     MappingProxyType(region_of),
                     MappingProxyType({k: tuple(v) for k, v in (region_centers or {}).items()}))
        for name in objects:
            layout.table_root(name)   # rejects support cycles
        return layout

    def subtree(self, name):
        found = {name}
        while True:
            grown = found | {o for o, s in self.support.items() if s in found}
            if grown == found:
                return tuple(sorted(found))
            found = grown

    def table_root(self, name):
        """Lowest movable ancestor resting on the table, or None when a fixture holds it."""
        seen = set()
        while True:
            if name in seen:
                raise ValueError("support predicates form a cycle")
            seen.add(name)
            if name in self.fixtures:
                return None
            parent = self.support[name]
            if parent == TABLE:
                return name
            name = parent

    def movable_group(self, family):
        """(objects moved together, None) or ((), reason) when the family cannot apply."""
        bowl_root = self.table_root(self.bowl)
        if family == "object_only":
            if bowl_root is None:
                return (), "target_support_is_fixture"
            return self.subtree(bowl_root), None
        if family == "goal_only":
            plate_root = self.table_root(self.plate)
            if plate_root is None:
                return (), "goal_support_is_fixture"
            return self.subtree(plate_root), None
        if family == "coordinated_layout":
            if bowl_root is None:
                return (), "target_support_is_fixture"
            roots = [o for o in self.objects if self.support[o] == TABLE and o not in self.fixtures]
            return tuple(sorted({m for r in roots for m in self.subtree(r)})), None
        raise ValueError(f"unknown variant family: {family}")

    def peers(self):
        """Other objects of the target bowl's category (the instruction must still pick it)."""
        return tuple(o for o in self.objects
                     if o != self.bowl and _base_name(o) == _base_name(self.bowl))

    def relation(self, aliases):
        """The target bowl's language relation from its initial region name."""
        if self.support[self.bowl] != TABLE:
            return dict(kind="support", anchors=[self.support[self.bowl]],
                        region=self.support_region[self.bowl])
        region = self.support_region[self.bowl]
        name = region[len(TABLE_PREFIX):]

        def resolve(noun):
            if noun not in aliases or aliases[noun] not in self.objects:
                raise ValueError(f"no scene object for region noun {noun!r} in {region}")
            return aliases[noun]

        if match := re.fullmatch(r"between_([a-z]+)_([a-z]+)_region", name):
            return dict(kind="between", anchors=[resolve(match[1]), resolve(match[2])],
                        region=region)
        if match := re.fullmatch(r"next_to_([a-z]+)_region", name):
            return dict(kind="next_to", anchors=[resolve(match[1])], region=region)
        if name == "table_center":
            if region not in self.region_centers:
                raise ValueError(f"centre of {region} is unknown")
            return dict(kind="center", anchors=[], region=region,
                        center_xy=list(self.region_centers[region]))
        return dict(kind="unchecked", anchors=[], region=region)


def _relation_score(relation, point, positions, config):
    point = np.asarray(point, dtype=float)
    if relation["kind"] == "between":
        a, b = (np.asarray(positions[n], dtype=float) for n in relation["anchors"])
        axis = b - a
        t = float(np.dot(point - a, axis) / np.dot(axis, axis))
        offset = float(abs(axis[0] * (point - a)[1] - axis[1] * (point - a)[0])
                       / np.linalg.norm(axis))
        margin = config.between_projection_margin
        return offset if margin <= t <= 1 - margin else math.inf
    if relation["kind"] == "next_to":
        return float(np.linalg.norm(point - np.asarray(positions[relation["anchors"][0]])))
    if relation["kind"] == "center":
        return float(np.linalg.norm(point - np.asarray(relation["center_xy"])))
    raise ValueError(f"no geometric score for relation {relation['kind']!r}")


def relation_check(layout: SceneLayout, positions_xy, config: VariantConfig):
    """Does the target bowl still satisfy its language relation, uniquely?

    ``positions_xy`` maps object names to current world XY. Support relations ('on' an
    object or fixture) are checked in the simulator with LIBERO's own predicates.
    """
    relation = layout.relation(config.region_aliases)
    result = dict(relation)
    if relation["kind"] in ("support", "unchecked"):
        result.update(ok=True, checked=False)
        return result
    limit = dict(between=config.between_max_offset_m, next_to=config.next_to_max_m,
                 center=config.center_max_m)[relation["kind"]]
    score = _relation_score(relation, positions_xy[layout.bowl], positions_xy, config)
    peers = {p: _relation_score(relation, positions_xy[p], positions_xy, config)
             for p in layout.peers()}
    unique = all(s >= score + config.uniqueness_margin_m for s in peers.values())
    result.update(checked=True, score_m=score, limit_m=limit, peer_scores_m=peers,
                  unique=unique, ok=bool(score <= limit and unique))
    if not result["ok"]:
        result["reason"] = (f"relation_{relation['kind']}_lost" if score > limit
                            else f"relation_{relation['kind']}_ambiguous")
    return result
