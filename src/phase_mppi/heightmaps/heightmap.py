"""2.5D world height grid with per-object layers, validity and undercut flags.

Index convention: ``layers[l, i, j]`` covers the world cell
``[x0 + i*res, x0 + (i+1)*res) x [y0 + j*res, y0 + (j+1)*res)`` where ``(x0, y0)``
is ``origin_xy`` (lower-left corner). Heights are absolute world Z in metres, -inf
where a layer is absent. Each cell stores the maximum top surface over its samples.
"""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from phase_mppi.heightmaps.config import HeightMapConfig, load_config
from phase_mppi.heightmaps.scene import GEOM_TYPES, TABLE, SceneGeometry, TaskSpec

BOX, MESH, HFIELD = GEOM_TYPES["box"], GEOM_TYPES["mesh"], GEOM_TYPES["hfield"]


def _frozen_array(array, dtype=None):
    result = np.array(array, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def primitive_box(kind, size):
    """Exact half-extents for boxes; conservative bounding boxes for other primitives."""
    if kind == BOX:
        return np.asarray(size, dtype=float), "exact box"
    if kind == GEOM_TYPES["sphere"]:
        return np.repeat(size[0], 3), "sphere bounding box"
    if kind == GEOM_TYPES["capsule"]:
        return np.array([size[0], size[0], size[1] + size[0]]), "capsule bounding box"
    if kind == GEOM_TYPES["ellipsoid"]:
        return np.asarray(size, dtype=float), "ellipsoid bounding box"
    if kind == GEOM_TYPES["cylinder"]:
        return np.array([size[0], size[0], size[1]]), "cylinder bounding box"
    raise ValueError(f"geom type {kind} needs mesh/height-field data that the map does not "
                     "rasterize; add an explicit approximation before using this scene")


def box_column(center, rotation, half, x, y):
    """Vertical-line intersection with an oriented box at world XY samples.

    Returns (z_low, z_high, hit). ``rotation`` is world-from-box.
    """
    p = np.stack([x - center[0], y - center[1], np.full_like(x, -center[2])], axis=-1)
    origin = p @ rotation            # R^T (p - c) in box coordinates
    direction = rotation[2]          # R^T e_z
    low = np.full(x.shape, -np.inf)
    high = np.full(x.shape, np.inf)
    hit = np.ones(x.shape, dtype=bool)
    for axis in range(3):
        o, d, s = origin[..., axis], direction[axis], half[axis]
        if abs(d) < 1e-12:
            hit &= np.abs(o) <= s + 1e-12
        else:
            a, b = (-s - o) / d, (s - o) / d
            low = np.maximum(low, np.minimum(a, b))
            high = np.minimum(high, np.maximum(a, b))
    hit &= low <= high
    return low, high, hit


@dataclass(frozen=True, eq=False)
class HeightMap:
    origin_xy: tuple
    resolution_m: float
    shape: tuple
    table_z: float
    layer_names: tuple
    layers: np.ndarray
    valid: np.ndarray
    overhang: np.ndarray
    roles: Mapping
    task_id: int
    fidelity: str
    source: Mapping
    layer_geom_xpos: Mapping
    layer_geom_xmat: Mapping
    provenance: Mapping
    config: HeightMapConfig
    frame: str = "world"
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # ----- grid geometry -------------------------------------------------------------------
    @property
    def extent(self):
        x0, y0 = self.origin_xy
        return (x0, x0 + self.shape[0] * self.resolution_m,
                y0, y0 + self.shape[1] * self.resolution_m)

    def cell_centers(self):
        x0, y0 = self.origin_xy
        r = self.resolution_m
        return x0 + (np.arange(self.shape[0]) + .5) * r, y0 + (np.arange(self.shape[1]) + .5) * r

    def layer_index(self, name):
        if name not in self.layer_names:
            raise ValueError(f"unknown map layer: {name}")
        return self.layer_names.index(name)

    def resolve(self, names_or_roles):
        """Map role names (bowl/plate/support) or layer names to layer names."""
        result = set()
        for name in names_or_roles:
            name = self.roles.get(name, name)
            self.layer_index(name)
            result.add(name)
        return frozenset(result)

    # ----- composites ----------------------------------------------------------------------
    def composite(self, exclude=(), include=None, inflate=False):
        """(height, label) over selected layers; label -1 where no selected layer exists."""
        exclude = self.resolve(exclude)
        selected = (frozenset(self.layer_names) if include is None else self.resolve(include))
        selected = tuple(n for n in self.layer_names if n in selected and n not in exclude)
        radius = self.config.xy_inflation_m if inflate else 0.0
        key = (selected, radius)
        if key not in self._cache:
            if not selected:
                height = np.full(self.shape, -np.inf)
                label = np.full(self.shape, -1)
            else:
                ids = [self.layer_index(n) for n in selected]
                stack = self.layers[ids]
                if radius > 0:
                    stack = np.stack([_dilate(layer, radius / self.resolution_m)
                                      for layer in stack])
                height = stack.max(axis=0)
                label = np.where(np.isfinite(height), np.asarray(ids)[stack.argmax(axis=0)], -1)
            height.setflags(write=False)
            label.setflags(write=False)
            self._cache[key] = (height, label)
        return self._cache[key]

    @property
    def height(self):
        return self.composite()[0]

    @property
    def label(self):
        return self.composite()[1]

    # ----- queries -------------------------------------------------------------------------
    def cells(self, xy):
        xy = np.asarray(xy, dtype=float)
        if xy.shape[-1:] != (2,) or not np.all(np.isfinite(xy)):
            raise ValueError("query XY must be finite with trailing dimension 2")
        i = np.floor((xy[..., 0] - self.origin_xy[0]) / self.resolution_m).astype(int)
        j = np.floor((xy[..., 1] - self.origin_xy[1]) / self.resolution_m).astype(int)
        inside = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        ic, jc = np.clip(i, 0, self.shape[0] - 1), np.clip(j, 0, self.shape[1] - 1)
        inside &= self.valid[ic, jc]
        return ic, jc, inside

    def query_height(self, xy, exclude=(), include=None, mode=None, inflate=False):
        """Height at world XY. Returns (z, label, i, j, inside).

        Outside the grid or on invalid (unsupported) cells, ``inside`` is False and z is NaN;
        callers must apply the configured out-of-bounds policy. ``cell`` mode returns the
        conservative cell maximum; ``bilinear`` interpolates cell centres for plotting.
        """
        mode = mode or self.config.query_mode
        height, label = self.composite(exclude, include, inflate)
        i, j, inside = self.cells(xy)
        if mode == "cell":
            z = height[i, j].astype(float)
        elif mode == "bilinear":
            xy = np.asarray(xy, dtype=float)
            fx = (xy[..., 0] - self.origin_xy[0]) / self.resolution_m - .5
            fy = (xy[..., 1] - self.origin_xy[1]) / self.resolution_m - .5
            i0 = np.clip(np.floor(fx).astype(int), 0, self.shape[0] - 2)
            j0 = np.clip(np.floor(fy).astype(int), 0, self.shape[1] - 2)
            tx, ty = np.clip(fx - i0, 0, 1), np.clip(fy - j0, 0, 1)
            corners = np.stack([height[i0, j0], height[i0 + 1, j0],
                                height[i0, j0 + 1], height[i0 + 1, j0 + 1]])
            weights = np.stack([(1-tx)*(1-ty), tx*(1-ty), (1-tx)*ty, tx*ty])
            finite = np.isfinite(corners)
            with np.errstate(invalid="ignore"):
                z = np.where(finite.all(axis=0), (np.where(finite, corners, 0)*weights).sum(0),
                             np.max(corners, axis=0))
        else:
            raise ValueError("mode must be cell or bilinear")
        z = np.where(inside, z, np.nan)
        return z, np.where(inside, label[i, j], -1), i, j, inside

    def overhang_at(self, i, j, exclude=()):
        """True where a selected layer has a free undercut gap at the cell."""
        exclude = self.resolve(exclude)
        keep = [k for k, n in enumerate(self.layer_names) if n not in exclude]
        return self.overhang[keep][:, i, j].any(axis=0) if keep else np.zeros(np.shape(i), bool)

    # ----- staleness -----------------------------------------------------------------------
    def displacement(self, scene: SceneGeometry):
        """Maximum per-layer geom displacement (m) between the map source and a scene."""
        layers, _ = scene.layer_geoms()
        result = {}
        for name, (ids, xpos) in self.layer_geom_xpos.items():
            if sorted(layers.get(name, [])) != list(ids):
                result[name] = math.inf
            else:
                result[name] = float(np.max(np.linalg.norm(scene.geom_xpos[list(ids)] - xpos,
                                                           axis=1)))
        for name in set(layers) - set(self.layer_geom_xpos):
            result[name] = math.inf
        return result

    def changed_layers(self, scene: SceneGeometry):
        """Layers whose geoms differ from the map source at all, with their displacement.

        Exact comparison of membership, positions and orientations: a sub-millimetre move
        can still flip a cell, so any tolerance would make the map depend on history.
        """
        xmat = np.asarray(scene.geom_xmat).reshape(-1, 9)
        changed = {}
        for name, moved in self.displacement(scene).items():
            if moved > 0 or not np.array_equal(
                    xmat[list(self.layer_geom_xpos[name][0])], self.layer_geom_xmat[name]):
                changed[name] = moved
        return changed

    def footprint_centroid(self, name, min_height_m=0.001):
        """XY centroid of cells where a layer rises above the table (diagnostics)."""
        top = self.layers[self.layer_index(name)]
        mask = np.isfinite(top) & (top > self.table_z + min_height_m)
        if not mask.any():
            return None
        xs, ys = self.cell_centers()
        i, j = np.nonzero(mask)
        return float(xs[i].mean()), float(ys[j].mean())

    def summary(self):
        return dict(frame=self.frame, origin_xy=list(self.origin_xy),
                    resolution_m=self.resolution_m, shape=list(self.shape),
                    table_z=self.table_z, layers=list(self.layer_names), roles=dict(self.roles),
                    task_id=self.task_id, fidelity=self.fidelity, source=dict(self.source),
                    provenance=json.loads(json.dumps(dict(self.provenance))),
                    valid_cells=int(self.valid.sum()),
                    overhang_cells={n: int(self.overhang[k].sum())
                                    for k, n in enumerate(self.layer_names)
                                    if self.overhang[k].any()},
                    max_height_above_table_m=float(np.max(self.height[self.valid]) - self.table_z),
                    config_sha256=self.config.config_sha256)

    def save(self, path):
        """Write arrays (NPZ) plus the map summary and the effective configuration (JSON)."""
        path = Path(path)
        np.savez_compressed(path.with_suffix(".npz"), layers=self.layers, valid=self.valid,
                            overhang=self.overhang, height=self.height, label=self.label)
        record = dict(self.summary(), config=self.config.to_dict())
        path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n",
                                             encoding="utf-8")
        return record


def _dilate(layer, radius_cells):
    """Grey dilation by a disk; -inf (absent) cells stay absent unless a neighbour exists."""
    r = int(math.ceil(radius_cells))
    out = layer.copy()
    nx, ny = layer.shape
    for di in range(-r, r + 1):
        for dj in range(-r, r + 1):
            if di * di + dj * dj > radius_cells * radius_cells + 1e-9:
                continue
            src = layer[max(0, -di):nx - max(0, di), max(0, -dj):ny - max(0, dj)]
            dst = out[max(0, di):nx - max(0, -di), max(0, dj):ny - max(0, -dj)]
            np.maximum(dst, src, out=dst)
    return out


def _table_frame(scene, geoms):
    tops, boxes = [], []
    for g in geoms:
        if int(scene.geom_type[g]) != BOX:
            raise ValueError("table support must be box collision geometry")
        rotation = scene.geom_xmat[g]
        if rotation[2, 2] < 0.999:
            # Also catches an inverted Z axis: a flipped frame cannot have a +Z table normal.
            raise ValueError("table is not horizontal in world Z; check frame and Z sign")
        half = scene.geom_size[g]
        corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * half
        world = corners @ rotation.T + scene.geom_xpos[g]
        tops.append(world[:, 2].max())
        boxes.append((world[:, 0].min(), world[:, 0].max(), world[:, 1].min(),
                      world[:, 1].max()))
    best = int(np.argmax(tops))
    return float(tops[best]), boxes[best]


@dataclass(frozen=True)
class _TableLayer:
    key: tuple
    heights: np.ndarray
    counts: tuple
    fallback: tuple
    outside: tuple


class TableLayerCache:
    """Keep one exact table raster for the current episode."""

    def __init__(self):
        self._entry: _TableLayer | None = None


def build_map(scene: SceneGeometry, task: TaskSpec, config: HeightMapConfig | None = None, *,
              table_cache: TableLayerCache | None = None):
    """Rasterize the current collision geometry into a layered 2.5D height map."""
    if not isinstance(scene, SceneGeometry) or not isinstance(task, TaskSpec):
        raise TypeError("build_map requires SceneGeometry and TaskSpec")
    if scene.case is not None and scene.case.task_id != task.task_id:
        raise ValueError("scene case and task specification disagree")
    config = config or load_config(task.task_id)
    if config.task_id != task.task_id:
        raise ValueError("configuration was loaded for a different task")
    groups, excluded = scene.layer_geoms()
    for role in ("bowl", "plate", "support"):
        if task.role(role) not in groups:
            raise ValueError(f"{role} '{task.role(role)}' has no collision geometry")
    names = (TABLE,) + tuple(sorted(n for n in groups if n != TABLE))
    table_z, table_box = _table_frame(scene, groups[TABLE])
    bounds = table_box if config.bounds == "table" else config.bounds
    res, S = config.resolution_m, config.supersample
    nx = int(math.ceil((bounds[1] - bounds[0]) / res - 1e-9))
    ny = int(math.ceil((bounds[3] - bounds[2]) / res - 1e-9))
    x0, y0 = bounds[0], bounds[2]
    table_key, cached_table = None, None
    if table_cache is not None:
        geoms = groups[TABLE]
        table_key = (nx, ny, S, np.array([x0, y0, res]).tobytes(),
                     tuple(scene.geom_names[g] for g in geoms),
                     *(data[geoms].tobytes() for data in (
                         scene.geom_type, scene.geom_size, scene.geom_xpos, scene.geom_xmat)))
        if table_cache._entry is not None and table_cache._entry.key == table_key:
            cached_table = table_cache._entry
    nbins = int(math.ceil(config.max_object_height_m / res))
    gap_bins = int(math.ceil(config.overhang_min_gap_m / res - 1e-9))
    layers = np.full((len(names), nx, ny), -np.inf)
    overhang = np.zeros((len(names), nx, ny), dtype=bool)
    offsets = (np.arange(S) + .5) / S
    centre = S // 2
    counts = {"exact box": 0}
    fallback, outside = [], []
    # Occupancy volume from the table top upwards; each bin keeps its occupying layer.
    owner = np.full((nx, ny, nbins), -1, dtype=np.int16)
    bins = np.arange(nbins)
    for li, name in enumerate(names):
        if name == TABLE and cached_table is not None:
            layers[li] = cached_table.heights
            counts.update(cached_table.counts)
            fallback.extend(cached_table.fallback)
            outside.extend(cached_table.outside)
            continue
        for g in groups[name]:
            half, how = primitive_box(int(scene.geom_type[g]), scene.geom_size[g])
            counts[how] = counts.get(how, 0) + 1
            rotation, center = scene.geom_xmat[g], scene.geom_xpos[g]
            reach = np.abs(rotation[:2]) @ half
            i0 = max(0, int(math.floor((center[0] - reach[0] - x0) / res)))
            i1 = min(nx, int(math.ceil((center[0] + reach[0] - x0) / res)))
            j0 = max(0, int(math.floor((center[1] - reach[1] - y0) / res)))
            j1 = min(ny, int(math.ceil((center[1] + reach[1] - y0) / res)))
            if i0 >= i1 or j0 >= j1:
                outside.append(scene.geom_names[g])
                continue
            xs = x0 + (np.arange(i0, i1)[:, None] + offsets).reshape(-1) * res
            ys = y0 + (np.arange(j0, j1)[:, None] + offsets).reshape(-1) * res
            X, Y = np.meshgrid(xs, ys, indexing="ij")
            low, high, hit = box_column(center, rotation, half, X, Y)
            if not hit.any():
                # Thinner than the sample spacing: keep it conservatively in its centre cell.
                i = min(max(int((center[0] - x0) / res), 0), nx - 1)
                j = min(max(int((center[1] - y0) / res), 0), ny - 1)
                top = center[2] + float(np.abs(rotation[2]) @ half)
                layers[li, i, j] = max(layers[li, i, j], top)
                fallback.append(scene.geom_names[g])
                continue
            top = np.where(hit, high, -np.inf).reshape(i1 - i0, S, j1 - j0, S).max(axis=(1, 3))
            region = layers[li, i0:i1, j0:j1]
            np.maximum(region, top, out=region)
            if name != TABLE:
                shape = (i1 - i0, S, j1 - j0, S)
                c_low = low.reshape(shape)[:, centre, :, centre, None]
                c_high = high.reshape(shape)[:, centre, :, centre, None]
                c_hit = hit.reshape(shape)[:, centre, :, centre, None]
                inside = (c_hit & (bins >= np.floor((c_low - table_z) / res))
                          & (bins <= np.ceil((c_high - table_z) / res) - 1))
                block = owner[i0:i1, j0:j1]
                block[inside] = li
        if name == TABLE and table_cache is not None:
            table_cache._entry = _TableLayer(table_key, _frozen_array(layers[li]),
                                             tuple(counts.items()), tuple(fallback), tuple(outside))
    # An undercut is a free gap of at least gap_bins, bounded below by the table or other
    # geometry, directly beneath occupied bins; the layer owning that ceiling is flagged.
    # Free space under an object resting on another layer is not a gap.
    run = np.zeros((nx, ny), dtype=int)
    for b in range(nbins - 1):
        free = owner[..., b] < 0
        run = np.where(free, run + 1, 0)
        ceiling = owner[..., b + 1]
        mark = free & (ceiling >= 0) & (run >= gap_bins)
        if mark.any():
            i, j = np.nonzero(mark)
            overhang[ceiling[i, j], i, j] = True
    table = layers[0]
    valid = np.isfinite(table) & (np.abs(table - table_z) < 1e-6)
    above = np.where(np.isfinite(layers), layers - table_z, -np.inf).max(axis=(1, 2))
    for name, rise in zip(names, above):
        if rise > config.max_object_height_m:
            raise ValueError(f"layer {name} rises {rise:.3f} m above the table; exceeds "
                             "max_object_height_m (corrupt pose, units or Z sign?)")
    if not valid.any():
        raise ValueError("map has no supported cells")
    layer_xpos = {n: (tuple(sorted(groups[n])), _frozen_array(scene.geom_xpos[sorted(groups[n])]))
                  for n in names}
    xmat = np.asarray(scene.geom_xmat).reshape(-1, 9)
    layer_xmat = {n: _frozen_array(xmat[sorted(groups[n])]) for n in names}
    source = dict(scene_identity=scene.identity(), scene_source=scene.source,
                  case=None if scene.case is None else scene.case.to_dict(),
                  state_index=scene.state_index, time_s=scene.time_s)
    provenance = dict(geometry=counts, subsample_fallback=fallback, outside_grid=outside,
                      excluded_geoms={k: len(v) for k, v in excluded.items()},
                      unassigned_layers=[n for n in names if n.startswith("unassigned:")],
                      rasterization_error_bound_m=res / (2 * S),
                      limitations=["single top height per cell: undercuts, drawer interiors "
                                   "and overhangs read as solid",
                                   "robot links and self-collision are not represented",
                                   "privileged simulator geometry, not perception"])
    return HeightMap(
        origin_xy=(float(x0), float(y0)), resolution_m=res, shape=(nx, ny), table_z=table_z,
        layer_names=names, layers=_frozen_array(layers), valid=_frozen_array(valid),
        overhang=_frozen_array(overhang),
        roles=MappingProxyType(dict(bowl=task.bowl, plate=task.plate, support=task.support)),
        task_id=task.task_id, fidelity=config.fidelity, source=MappingProxyType(source),
        layer_geom_xpos=MappingProxyType(layer_xpos),
        layer_geom_xmat=MappingProxyType(layer_xmat), provenance=MappingProxyType(provenance),
        config=config)


def refresh_map(height_map: HeightMap, scene: SceneGeometry, task: TaskSpec | None = None, *,
                table_cache: TableLayerCache | None = None):
    """Rebuild when any layer pose changed or the scene changed; never keep stale cells.

    Robot motion alone does not trigger a rebuild. Returns (map, report); the same map
    object is returned only when every layer geom pose is unchanged, so the result always
    equals ``build_map(scene, task)``.
    """
    task = task or TaskSpec(height_map.task_id, height_map.roles["bowl"],
                            height_map.roles["plate"], height_map.roles["support"])
    if scene.case is not None and height_map.source["case"] not in (None, scene.case.to_dict()):
        return build_map(scene, task, height_map.config, table_cache=table_cache), dict(
            rebuilt=True, moved={}, reason="different case/variant")
    moved = height_map.changed_layers(scene)
    if not moved:
        return height_map, dict(rebuilt=False, moved={}, reason="no layer pose changed")
    return build_map(scene, task, height_map.config, table_cache=table_cache), dict(
        rebuilt=True, moved=moved, reason="layer pose change")
