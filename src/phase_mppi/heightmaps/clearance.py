"""Phase-aware footprint clearance features for batched MPPI rollouts.

For a lower-surface point (x, y, z) and the forbidden-obstacle height H(x, y):

    violation = max(0, H(x, y) + margin_phase - z)        # metres
    clearance term per step = max over footprint points of violation**2   # m^2

Intended contacts (target bowl for the fingers, plate/support for the carried bowl) are
removed from the forbidden surface but still checked for excessive penetration:
``max(0, H_contact(x, y) - max_penetration - z)``. The held bowl is never an obstacle.
Lower cost is better; step 5 owns weights/normalization against its other terms.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from phase_mppi.heightmaps.heightmap import HeightMap


def quat_xyzw_to_matrix(quat):
    """Vectorized world-from-local rotation for unit XYZW quaternions (..., 4)."""
    q = np.asarray(quat, dtype=float)
    if q.shape[-1:] != (4,) or not np.all(np.isfinite(q)):
        raise ValueError("quaternions must be finite XYZW with trailing dimension 4")
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(np.abs(norm - 1) > 1e-3):
        raise ValueError("EE quaternions must have unit norm (XYZW)")
    x, y, z, w = np.moveaxis(q / norm, -1, 0)
    return np.stack([
        np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1),
        np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
        np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], -2)


def _axis(low, high, spacing):
    return np.linspace(low, high, int(np.ceil((high - low) / spacing - 1e-9)) + 1)


def gripper_points_ee(config, gripper_qpos=None):
    """Bottom-face samples of finger and hand collision bounds in the EE frame.

    Samples are at most ``footprint_spacing_m`` apart. With ``gripper_qpos`` (..., 2) the
    finger inner faces follow the measured opening and the result has shape (..., P, 3);
    otherwise the recorded open width is used and the shape is (P, 3).
    """
    spacing = config.footprint_spacing_m
    q = (np.array([config.gripper_open_qpos, -config.gripper_open_qpos])
         if gripper_qpos is None else np.asarray(gripper_qpos, dtype=float))
    if q.shape[-1:] != (2,) or not np.all(np.isfinite(q)):
        raise ValueError("gripper_qpos must be finite with trailing dimension 2")
    xs = _axis(*config.gripper_finger_x, spacing)
    u = _axis(0.0, config.gripper_finger_thickness_y, spacing)
    finger_y = np.concatenate([q[..., :1] + u, q[..., 1:] - u], axis=-1)   # (..., 2*len(u))
    fy = np.repeat(finger_y[..., None, :], len(xs), axis=-2).reshape(q.shape[:-1] + (-1,))
    fx = np.broadcast_to(np.repeat(xs, finger_y.shape[-1]), fy.shape)
    fingers = np.stack([fx, fy, np.full(fy.shape, config.gripper_finger_bottom_z)], axis=-1)
    (x0, x1), (y0, y1), z = config.gripper_hand_box
    X, Y = np.meshgrid(_axis(x0, x1, spacing), _axis(y0, y1, spacing), indexing="ij")
    hand = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], axis=1)
    hand = np.broadcast_to(hand, fingers.shape[:-2] + hand.shape)
    return np.concatenate([fingers, hand], axis=-2)


def gripper_disk_offsets(config):
    """Rotation-invariant world offsets: a filled disk of the finger half-span."""
    r, spacing = config.gripper_disk_radius_m, config.footprint_spacing_m
    grid = _axis(-r, r, spacing)
    X, Y = np.meshgrid(grid, grid, indexing="ij")
    keep = X ** 2 + Y ** 2 <= r * r + 1e-12
    return np.stack([X[keep], Y[keep], np.full(keep.sum(), -config.gripper_lowest_below_ee_m)],
                    axis=1)


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _convex_hull(points):
    """Counter-clockwise 2D hull (monotone chain)."""
    points = np.unique(np.round(points, 9), axis=0)
    if len(points) < 3:
        return points

    def half(sequence):
        hull = []
        for p in sequence:
            while len(hull) >= 2 and _cross(hull[-1] - hull[-2], p - hull[-2]) <= 0:
                hull.pop()
            hull.append(p)
        return hull[:-1]

    return np.array(half(points) + half(points[::-1]))


def fill_polygon(polygon, z, spacing):
    """Grid samples inside a convex polygon (plus its vertices) at height z."""
    hull = _convex_hull(np.asarray(polygon, dtype=float))
    if len(hull) < 3:
        raise ValueError("footprint polygon is degenerate")
    X, Y = np.meshgrid(_axis(hull[:, 0].min(), hull[:, 0].max(), spacing),
                       _axis(hull[:, 1].min(), hull[:, 1].max(), spacing), indexing="ij")
    grid = np.stack([X.ravel(), Y.ravel()], axis=1)
    edges = np.roll(hull, -1, axis=0) - hull
    inside = np.all(edges[:, 0] * (grid[:, None, 1] - hull[:, 1])
                    - edges[:, 1] * (grid[:, None, 0] - hull[:, 0]) >= -1e-12, axis=1)
    xy = np.vstack([grid[inside], hull])
    return np.column_stack([xy, np.full(len(xy), z)])


def held_points_ee(held, spacing, base_band=0.01):
    """Carried-object collision points in the EE frame from either held-object contract.

    The object's base (points within ``base_band`` of its lowest point, in its own frame)
    is filled at ``spacing`` so narrow obstacles cannot slip between box corners.
    """
    local = None
    if hasattr(held, "T_ee_bowl"):            # phases.targets.HeldObject (live FSM)
        transform = np.asarray(held.T_ee_bowl, dtype=float)
        local = np.asarray(held.points_local, dtype=float)
    elif getattr(held, "collision_points_local_m", None) is not None:
        transform = np.eye(4)
        transform[:3, :3] = quat_xyzw_to_matrix(held.ee_to_object.quat_xyzw)
        transform[:3, 3] = held.ee_to_object.xyz
        local = np.asarray(held.collision_points_local_m, dtype=float)
    elif hasattr(held, "footprint_xy_m"):     # phases.contracts.HeldObject (portable)
        low = np.asarray(held.lower_surface_ee_xyz_m, dtype=float)
        points = np.vstack([fill_polygon(held.footprint_xy_m, low[2], spacing), low])
    else:
        raise ValueError("held object exposes no EE-frame geometry")
    if local is not None:
        bottom = local[:, 2].min()
        base = fill_polygon(local[local[:, 2] <= bottom + base_band, :2], bottom, spacing)
        local = np.vstack([local, base])
        points = local @ transform[:3, :3].T + transform[:3, 3]
    points = np.unique(np.round(points, 9), axis=0)
    if len(points) < 3 or not np.all(np.isfinite(points)):
        raise ValueError("held object needs at least three finite EE-frame points")
    return points


@dataclass(frozen=True)
class ClearanceContext:
    """What the map must treat as obstacle, intended contact or carried geometry."""
    phase: str
    margin_m: float
    weight: float
    held_name: str | None
    held_points_ee: np.ndarray | None
    gripper_contacts: Mapping      # layer -> max penetration (m)
    carried_contacts: Mapping


def clearance_context(phase_output, height_map: HeightMap, config=None):
    """Read phase, held geometry and intended contacts from a phase result.

    Accepts the live FSM ``PhaseDecision``, a contracts ``PhaseOutput`` (via .decision),
    or a bare phase name. FSM intended pairs are added to the configured role contacts:
    a (layer, finger) pair permits gripper contact, a (held, layer) pair carried contact.
    """
    config = config or height_map.config
    decision = getattr(phase_output, "decision", phase_output)
    phase = getattr(decision, "phase", decision)
    phase = str(getattr(phase, "value", phase))
    profile = config.profile(phase)
    held = getattr(decision, "held_object", None)
    held_name = getattr(held, "name", None) if held is not None else None
    points = None
    if held is not None:
        height_map.layer_index(held_name)
        points = held_points_ee(held, config.footprint_spacing_m, config.carried_base_band_m)
    gripper = {height_map.roles[r]: tol for r, tol in profile.gripper_contacts.items()}
    carried = {height_map.roles[r]: tol for r, tol in profile.carried_contacts.items()}
    for pair in getattr(decision, "intended_contacts", ()) or ():
        if hasattr(pair, "object_a"):
            a, b, tol = pair.object_a, pair.object_b, pair.max_penetration_m
        else:
            (a, b), tol = pair, None
        layers = [n for n in (a, b) if n in height_map.layer_names]
        if len(layers) == 1:
            name = layers[0]
            if name != held_name:
                gripper[name] = gripper.get(name, 0.0) if tol is None else tol
        elif len(layers) == 2 and held_name in layers:
            name = b if a == held_name else a
            carried[name] = carried.get(name, 0.0) if tol is None else tol
    for contacts in (gripper, carried):
        contacts.pop(held_name, None)
    return ClearanceContext(phase, profile.margin_m, profile.weight, held_name, points,
                            MappingProxyType(gripper), MappingProxyType(carried))


@dataclass(frozen=True, eq=False)
class ClearanceFeatures:
    """Per-candidate clearance diagnostics; arrays have the rollout's candidate shape."""
    phase: str
    margin_m: float
    weight: float
    cost: np.ndarray
    weighted_cost: np.ndarray
    step_cost: np.ndarray
    terms: Mapping
    max_violation: np.ndarray
    min_clearance: np.ndarray
    worst_step: np.ndarray
    worst_xyz: np.ndarray
    worst_cell: np.ndarray
    worst_object: np.ndarray
    out_of_bounds_points: np.ndarray
    undercut_points: np.ndarray
    requires_exact_check: np.ndarray
    context: ClearanceContext
    units: str = "m^2 (violation squared, summed over horizon steps)"
    sign: str = "lower is better"

    def candidate(self, index=()):
        """JSON-ready diagnostics for one candidate index."""
        index = index if isinstance(index, tuple) else (index,)
        value = lambda a: np.asarray(a)[index]  # noqa: E731
        return dict(
            phase=self.phase, margin_m=self.margin_m, weight=self.weight,
            cost=float(value(self.cost)), weighted_cost=float(value(self.weighted_cost)),
            terms={k: float(value(v)) for k, v in self.terms.items()},
            max_violation_m=float(value(self.max_violation)),
            min_clearance_m=float(value(self.min_clearance)),
            worst_step=int(value(self.worst_step)), worst_xyz=value(self.worst_xyz).tolist(),
            worst_cell=value(self.worst_cell).tolist(), worst_object=str(value(self.worst_object)),
            out_of_bounds_points=int(value(self.out_of_bounds_points)),
            undercut_points=int(value(self.undercut_points)),
            requires_exact_check=bool(value(self.requires_exact_check)),
            gripper_contacts=dict(self.context.gripper_contacts),
            carried_contacts=dict(self.context.carried_contacts),
            held=self.context.held_name, units=self.units, sign=self.sign)


def _rollout_arrays(rollout):
    if isinstance(rollout, Mapping):
        xyz, quat, qpos = (rollout["ee_xyz"], rollout.get("ee_quat_xyzw"),
                           rollout.get("gripper_qpos"))
    elif hasattr(rollout, "ee_xyz"):
        xyz, quat, qpos = (rollout.ee_xyz, getattr(rollout, "ee_quat_xyzw", None),
                           getattr(rollout, "gripper_qpos", None))
    else:
        xyz, quat, qpos = rollout, None, None
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim < 2 or xyz.shape[-1] != 3 or not np.all(np.isfinite(xyz)):
        raise ValueError("ee_xyz must be finite with shape (..., horizon, 3)")
    if quat is not None:
        quat = np.broadcast_to(np.asarray(quat, dtype=float), xyz.shape[:-1] + (4,))
    if qpos is not None:
        qpos = np.broadcast_to(np.asarray(qpos, dtype=float), xyz.shape[:-1] + (2,))
    return xyz, quat, qpos


def _evaluate_group(height_map, points, forbidden_exclude, contacts, margin, occlude):
    """Violation arrays for world points (..., P, 3) against one exclusion/contact set.

    With ``occlude`` a forbidden surface lying under an intended-contact surface in the same
    cell (the table beneath the plate) is skipped: it cannot be reached without penetrating
    the contact, which the penetration term already bounds. Used for carried objects only;
    fingers keep the table forbidden even under the target bowl.
    """
    xy, z = points[..., :2], points[..., 2]
    hf, label, i, j, inside = height_map.query_height(xy, exclude=forbidden_exclude,
                                                       inflate=True)
    va = np.zeros_like(z)
    va_label = np.full(z.shape, -1)
    contact_top = np.full(z.shape, -np.inf)
    for name, tolerance in contacts.items():
        ha, la, *_ = height_map.query_height(xy, include=(name,))
        ha = np.where(inside & np.isfinite(ha), ha, -np.inf)
        v = np.maximum(0.0, ha - tolerance - z)
        va_label = np.where(v > va, la, va_label)
        va = np.maximum(va, v)
        contact_top = np.maximum(contact_top, ha)
    if occlude:
        hf = np.where(contact_top >= hf, -np.inf, hf)
    with np.errstate(invalid="ignore"):
        finite = inside & np.isfinite(hf)
        clearance = np.where(finite, z - hf, np.inf)
        vf = np.where(finite, np.maximum(0.0, hf + margin - z), 0.0)
    undercut = inside & height_map.overhang_at(i, j, exclude=forbidden_exclude) & (clearance < 0)
    label = np.where(vf >= va, label, va_label)
    return vf, va, clearance, label, np.stack([i, j], -1), ~inside, undercut


def _pick(array, flat_index, batch):
    """Select (..., H, P, *extra) entries at flattened H*P indices per candidate."""
    extra = array.shape[len(batch) + 2:]
    flat = array.reshape(batch + (-1,) + extra)
    index = flat_index.reshape(batch + (1,) + (1,) * len(extra))
    return np.take_along_axis(flat, index, axis=len(batch)).squeeze(axis=len(batch))


def clearance_features(rollout, phase_output, height_map: HeightMap, config=None):
    """Batch clearance features for candidate EE rollouts.

    ``rollout``: array (..., H, 3) of EE positions, or a mapping/object with ``ee_xyz``,
    optional ``ee_quat_xyzw`` ((..., H, 4) or broadcastable (4,)) and optional measured
    ``gripper_qpos`` ((..., H, 2) or (2,)). Orientation is required while an object is
    held; without it the gripper uses a conservative rotation-invariant disk.
    """
    config = config or height_map.config
    context = clearance_context(phase_output, height_map, config)
    xyz, quat, qpos = _rollout_arrays(rollout)
    rotation = None if quat is None else quat_xyzw_to_matrix(quat)
    if rotation is None:
        gripper = xyz[..., None, :] + gripper_disk_offsets(config)
    else:
        local = gripper_points_ee(config, qpos)
        local = np.broadcast_to(local, xyz.shape[:-1] + local.shape[-2:])
        gripper = xyz[..., None, :] + np.einsum("...ij,...pj->...pi", rotation, local)
    held_exclude = {context.held_name} if context.held_name else set()
    groups = [(gripper, held_exclude | set(context.gripper_contacts), context.gripper_contacts,
               False)]
    if context.held_name:
        if rotation is None:
            raise ValueError("carried-object clearance requires EE orientation (ee_quat_xyzw)")
        carried = xyz[..., None, :] + np.einsum("...ij,pj->...pi", rotation,
                                                  context.held_points_ee)
        groups.append((carried, held_exclude | set(context.carried_contacts),
                       context.carried_contacts, True))
    parts = [_evaluate_group(height_map, pts, excl, contacts, context.margin_m, occlude)
             for pts, excl, contacts, occlude in groups]
    # Footprint points of both groups share the last-but-one axis after concatenation.
    vf, va, clearance, label, cell, oob, undercut = (
        np.concatenate([part[k] for part in parts], axis=-2 if k == 4 else -1)
        for k in range(7))
    points = np.concatenate([g[0] for g in groups], axis=-2)
    oob_penalty = (np.inf if config.out_of_bounds_policy == "reject"
                   else config.out_of_bounds_violation_m ** 2)
    step_forbidden = vf.max(axis=-1) ** 2
    step_intended = va.max(axis=-1) ** 2
    step_oob = np.where(oob.any(axis=-1), oob_penalty, 0.0)
    step_cost = step_forbidden + step_intended + step_oob
    cost = step_cost.sum(axis=-1)
    batch, P = cost.shape, vf.shape[-1]
    score = np.maximum(vf, va).reshape(batch + (-1,))
    clear = np.where(oob, np.inf, clearance).reshape(batch + (-1,))
    # Worst point: the largest violation, else the smallest in-bounds clearance.
    worst = np.where(score.max(axis=-1) > 0, score.argmax(axis=-1), clear.argmin(axis=-1))
    worst_label = _pick(label, worst, batch)
    names = np.asarray(height_map.layer_names + ("",), dtype=object)
    worst_object = names[np.where(worst_label >= 0, worst_label, len(names) - 1)]
    undercut_points = undercut.reshape(batch + (-1,)).sum(axis=-1)
    requires_exact = undercut_points > 0
    if height_map.fidelity == "cavity_fallback_required":
        requires_exact = np.ones(batch, dtype=bool)
    return ClearanceFeatures(
        phase=context.phase, margin_m=context.margin_m, weight=context.weight,
        cost=cost, weighted_cost=context.weight * cost, step_cost=step_cost,
        terms=MappingProxyType(dict(forbidden=step_forbidden.sum(-1),
                                    intended_penetration=step_intended.sum(-1),
                                    out_of_bounds=step_oob.sum(-1))),
        max_violation=score.max(axis=-1), min_clearance=clear.min(axis=-1),
        worst_step=worst // P, worst_xyz=_pick(points, worst, batch),
        worst_cell=_pick(cell, worst, batch),
        worst_object=worst_object, out_of_bounds_points=oob.reshape(batch + (-1,)).sum(-1),
        undercut_points=undercut_points, requires_exact_check=np.asarray(requires_exact),
        context=context)
