"""Selective-only checks for the geometry of an approaching live phase handoff."""

import numpy as np

from phase_mppi.phases import Phase
from phase_mppi.phases.guards import rotation_distance
from phase_mppi.phases.observations import rotation_matrix


def readiness_due(output, horizon):
    """Look at the reference tail or a live phase that is near a physical handoff."""
    if output.alignment.usable_horizon <= horizon:
        return True
    m = output.decision.guard_metrics
    if output.phase in (Phase.MOVE_ABOVE, Phase.APPROACH):
        return (m["grasp_xy_error_m"] <= 1.5 * m["grasp_xy_limit_m"]
                and (output.phase == Phase.MOVE_ABOVE or
                     abs(m["grasp_height_error_m"]) <= 2 * m["grasp_z_limit_m"]))
    if output.phase == Phase.LIFT:
        return output.target_pose.xyz[2] - output.observation.ee_pose.xyz[2] <= .02
    return m["placement_xy_error_m"] <= 1.5 * m["release_xy_limit_m"]


def handoff(output, config, points, *, rotations=None, qpos=None, recorded_qpos=None):
    """Inspect a projected state sequence without updating or predicting FSM memory."""
    state, phase = output.observation, output.phase
    m = output.decision.guard_metrics
    points = np.asarray(points)
    delta = points - state.ee_pose.xyz
    target_error = points - output.target_pose.xyz
    xy = np.linalg.norm(target_error[:, :2], axis=1)
    drop = delta[-1, 2] < -config.handoff_descent_m
    reasons, quality = [], {}
    if phase == Phase.MOVE_ABOVE:
        limit = m["move_above_xy_limit_m"] * config.handoff_band_factor
        quality.update(terminal_grasp_xy_m=float(xy[-1]), handoff_xy_limit_m=limit,
                       preview_descent_m=float(-delta[-1, 2]))
        if drop and xy[-1] > limit:
            reasons.append("move_above_descent_before_ready")
    elif phase == Phase.APPROACH:
        z = np.abs(target_error[:, 2])
        crossing = np.flatnonzero((xy <= m["grasp_xy_limit_m"]) & (z <= m["grasp_z_limit_m"]))
        index = int(crossing[0]) if len(crossing) else -1
        limit = m["grasp_xy_limit_m"] * config.handoff_xy_fraction
        quality.update(grasp_band_reached=bool(len(crossing)), terminal_grasp_xy_m=float(xy[index]),
                       terminal_grasp_z_m=float(z[index]), handoff_xy_limit_m=limit)
        if len(crossing) and xy[index] > limit:
            reasons.append("approach_grasp_translation_margin")
        if rotations is not None:
            angle = rotation_distance(rotation_matrix(rotations[index]),
                                      rotation_matrix(output.target_pose.quat_xyzw))
            quality.update(grasp_rotation_error_rad=angle,
                           rotation_outside_readiness=angle > config.handoff_orientation_rad)
            bowl = np.asarray(state.object_poses_wxyz[state.roles["bowl"]])
            offset = (points[index] - bowl[:3]) @ rotation_matrix(bowl[[4, 5, 6, 3]])
            quality["bowl_relative_ee_m"] = offset.tolist()
        if qpos is not None and recorded_qpos is not None:
            drift = float(np.max(np.abs(qpos[index] - recorded_qpos)))
            quality.update(grasp_finger_deviation_m=drift,
                           fingers_outside_readiness=drift > config.handoff_finger_m)
    elif phase == Phase.LIFT:
        clearance = m["support_clearance_m"] + delta[-1, 2]
        required = m["support_clearance_m"] + output.target_pose.xyz[2] - state.ee_pose.xyz[2]
        quality.update(projected_support_clearance_m=float(clearance),
                       required_support_clearance_m=float(required),
                       live_bilateral_contact=tuple(m["finger_contacts"]) == (True, True))
        if drop and clearance < required:
            reasons.append("lift_loses_support_clearance")
    elif phase == Phase.TRANSPORT:
        limit = m["release_xy_limit_m"] * config.handoff_band_factor
        quality.update(terminal_plate_xy_m=float(xy[-1]), handoff_xy_limit_m=limit,
                       preview_descent_m=float(-delta[-1, 2]))
        if drop and xy[-1] > limit:
            reasons.append("transport_descent_before_ready")
    elif phase == Phase.PLACE:
        # Preserve the measured held transform over this short window.
        gap = m["plate_gap_m"] + delta[:, 2]
        limit = m["release_xy_limit_m"] * config.handoff_xy_fraction
        near = np.flatnonzero(np.abs(gap) <= config.placement_error_band_m)
        index = int(near[0]) if len(near) else -1
        quality.update(terminal_plate_xy_m=float(xy[index]), terminal_plate_gap_m=float(gap[index]),
                       handoff_xy_limit_m=limit, live_placement_nonpenetrating=m["placement_nonpenetrating"])
        if float(gap.min()) < -config.handoff_penetration_m:
            reasons.append("place_predicted_penetration")
        if len(near) and xy[index] > limit and drop:
            reasons.append("place_release_translation_margin")
    return reasons, quality
