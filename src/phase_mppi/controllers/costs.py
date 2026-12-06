"""Dimensionless goal, existing footprint clearance, smoothness and VLA deviation."""

import numpy as np

from phase_mppi.heightmaps import clearance_features
from phase_mppi.phases.guards import descent_alignment


def trajectory_costs(rollouts, actions, nominal, previous_action, phase_output, height_map, config):
    """Return K costs and per-candidate terms; invalid predictions receive +inf.

    Use the map's phase weight once, and average running terms over actually
    executed steps. Frozen phase/held geometry and the current map are shared by
    every candidate. An exact-check flag requires evidence from the backend.

    ``height_map=None`` is the height-map ablation: no map features are computed,
    the clearance term is zero and no candidate is rejected by the map. It
    requires a zero clearance weight so the ablation cannot run unnoticed.
    """
    if height_map is None and config.costs.clearance:
        raise ValueError("running without a height map requires a zero clearance weight")
    k, h = actions.shape[:2]
    if rollouts.ee_xyz.shape[:2] != (k, h):
        raise ValueError("backend candidate count/horizon does not match the action batch")
    if len(config.action_axes) == 6 and rollouts.ee_quat_xyzw is None:
        raise ValueError("six-axis MPPI costs require rollout EE orientation (ee_quat_xyzw)")
    terms = {name: np.full(k, np.inf) for name in ("goal", "clearance", "smoothness", "nominal")}
    valid = rollouts.finite_candidates()
    ids = np.flatnonzero(valid)
    exact_required = np.zeros(k, dtype=bool)
    if len(ids):
        positions = rollouts.ee_xyz[ids]
        lengths = rollouts.lengths[ids]
        used = np.arange(h)[None, :] < lengths[:, None]
        predicted = {"ee_xyz": positions}
        for name in ("ee_quat_xyzw", "gripper_qpos"):
            value = getattr(rollouts, name)
            if value is not None:
                predicted[name] = value[ids]
        features = None if height_map is None else clearance_features(predicted, phase_output, height_map)
        if features is not None:
            exact_required[ids] = features.requires_exact_check
            # A finite 2.5D cost cannot certify free space under a drawer/overhang.
            valid[ids] &= ~features.requires_exact_check | rollouts.exact_collision_checked[ids]
        axes = ["xyz".index(axis) for axis in config.goal_axes]
        phase = phase_output.phase.value
        target = np.array(phase_output.target_pose.xyz)
        alignment = descent_alignment(phase, phase_output.decision.guard_metrics)
        if phase == "PLACE" and alignment is not None and alignment[0] > alignment[1]:
            # Descent is blocked while centering. Score height relative to the live pose.
            target[2] = phase_output.observation.ee_pose.xyz[2]
        final = positions[np.arange(len(ids)), lengths - 1]
        error = final[:, axes] - target[axes]
        terms["goal"][ids] = np.sum(error**2, axis=1) / config.costs.goal_scale_m**2
        xy = [axis for axis in axes if axis < 2]
        if phase in ("APPROACH", "PLACE") and xy:
            lateral = positions[:, :, xy] - target[xy]
            lateral_cost = np.sum(lateral**2, axis=-1)
            limit = alignment[1] if alignment is not None else config.costs.goal_scale_m / 2
            terms["goal"][ids] += np.where(used, lateral_cost, 0).sum(axis=1) / (lengths * limit**2)
        if features is None:
            terms["clearance"][ids] = 0.0
        else:
            # np.where avoids 0 * inf for terminal padding and rejected map cells.
            terms["clearance"][ids] = (np.where(used, features.step_cost, 0).sum(axis=1)
                                        * features.weight / lengths / config.costs.clearance_scale_m**2)
            valid[ids] &= np.isfinite(terms["clearance"][ids])
        order = phase_output.observation.controller.order
        arm = [order.index(name) for name in config.action_axes]
        low = np.asarray(phase_output.observation.controller.low)[arm]
        high = np.asarray(phase_output.observation.controller.high)[arm]
        scale = (high - low) / 2
        selected = actions[ids][:, :, arm]
        before = np.broadcast_to(np.asarray(previous_action)[arm], (len(ids), 1, len(arm)))
        change = np.diff(np.concatenate((before, selected), axis=1), axis=1) / scale
        deviation = (selected - nominal[:, arm]) / scale
        terms["smoothness"][ids] = (np.sum(change**2, axis=-1) * used).sum(1) / lengths
        terms["nominal"][ids] = (np.sum(deviation**2, axis=-1) * used).sum(1) / lengths
    total = np.zeros(k)
    for name, value in terms.items():
        weight = getattr(config.costs, name)
        if weight:
            total += weight * value
    total[~valid | ~np.isfinite(total)] = np.inf
    return total, terms, exact_required
