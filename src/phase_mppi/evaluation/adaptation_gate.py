"""Experimental phase-local gating. The live FSM remains the transition authority."""

import hashlib
import json
from collections import deque
from dataclasses import dataclass, fields
from time import perf_counter

import numpy as np

from phase_mppi.heightmaps import clearance_features
from phase_mppi.evaluation.transition_readiness import handoff, readiness_due
from phase_mppi.phases.alignment import guard_recorded_gripper, reference_window
from phase_mppi.phases.contracts import Phase
from phase_mppi.phases.guards import descent_alignment, rotation_distance
from phase_mppi.phases.observations import rotation_matrix

REFERENCE_ONLY = "REFERENCE_ONLY"
MPPI_ACTIVE = "MPPI_ACTIVE"
PICKUP = frozenset({Phase.MOVE_ABOVE, Phase.APPROACH})
CARRYING = frozenset({Phase.LIFT, Phase.TRANSPORT, Phase.PLACE})
MOTION = PICKUP | CARRYING


@dataclass(frozen=True)
class GateConfig:
    enabled: bool
    target_shift_m: float
    target_rotation_rad: float
    support_height_shift_m: float
    held_offset_m: float
    reference_deviation_m: float
    obstacle_shift_m: float
    obstacle_watch_radius_m: float
    clearance_violation_m: float
    contact_penetration_m: float
    progress_window_steps: int
    progress_min_m: dict
    prediction_horizon: int
    prediction_on_entry: bool
    prediction_interval_steps: int
    prediction_min_interval_steps: int
    confirmation_steps: int
    reference_exhaustion: str
    diagnostics: str
    placement_error_band_m: float = 0.015
    prediction_min_gain_m: float = 0.001
    transition_readiness: bool = False
    transition_prediction: bool = False
    handoff_band_factor: float = 1.5
    handoff_xy_fraction: float = 0.75
    handoff_descent_m: float = 0.0015
    handoff_penetration_m: float = 0.005
    handoff_orientation_rad: float = 0.30
    handoff_finger_m: float = 0.004
    skip_zero_mask_map: bool = False

    def __post_init__(self):
        for field in fields(self):
            name, value = field.name, getattr(self, field.name)
            if name.endswith(("_m", "_rad")) and name != "progress_min_m":
                if type(value) not in (float, int) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be positive and finite")
        for name in ("progress_window_steps", "prediction_horizon", "prediction_interval_steps",
                     "prediction_min_interval_steps", "confirmation_steps"):
            value = getattr(self, name)
            minimum = 0 if name in ("prediction_interval_steps", "prediction_min_interval_steps") else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if any(type(flag) is not bool for flag in (self.enabled, self.prediction_on_entry,
                self.transition_readiness, self.transition_prediction, self.skip_zero_mask_map)):
            raise ValueError("gate feature switches must be boolean")
        if (type(self.handoff_band_factor) not in (int, float)
                or not np.isfinite(self.handoff_band_factor) or self.handoff_band_factor < 1
                or type(self.handoff_xy_fraction) not in (int, float)
                or not 0 < self.handoff_xy_fraction <= 1):
            raise ValueError("handoff_band_factor must be >= 1 and handoff_xy_fraction in (0,1]")
        if (not isinstance(self.progress_min_m, dict) or set(self.progress_min_m) != MOTION
                or any(type(v) not in (int, float) or not np.isfinite(v) or v <= 0
                       for v in self.progress_min_m.values())):
            raise ValueError("progress_min_m needs positive tolerances for all sampled motion phases")
        if self.reference_exhaustion not in ("activate_mppi", "stop"):
            raise ValueError("reference_exhaustion must be activate_mppi or stop")
        if self.diagnostics not in ("phase", "steps"):
            raise ValueError("diagnostics must be phase or steps")


def load_gate_config(path):
    data = path.read_bytes()
    values = json.loads(data)
    version = values.pop("schema_version", None)
    if type(version) is not int or version != 1:
        raise ValueError("unsupported phase adaptation gate schema")
    return GateConfig(**values), hashlib.sha256(data).hexdigest()


def guarded_prefix(output, reference, horizon):
    """Recorded rotations/translations with phase-compatible gripper and descent guards."""
    actions = reference_window(reference, output.alignment, horizon).copy()
    state = output.observation
    hold = reference.hold_gripper_command(output.phase, output.alignment.segment,
                                          live_command=state.gripper_command)
    guard_recorded_gripper(actions, state.controller.order, hold)
    if hold is None and len(actions):
        # The reference may be missing a compatible command in a short segment.
        grip = state.controller.order.index("gripper")
        expected = state.controller.high[grip] if output.phase in CARRYING else state.controller.low[grip]
        guard_recorded_gripper(actions, state.controller.order, expected)
        actions[actions[:, grip] == 0, grip] = expected
    alignment = descent_alignment(output.phase, output.decision.guard_metrics)
    blocked = False
    if alignment is not None and alignment[0] > alignment[1] and len(actions):
        spec = state.controller
        z = spec.order.index("dz")
        arm_z = [axis for axis in spec.order if axis != "gripper"].index("dz")
        neutral = np.interp(0, (spec.output_low[arm_z], spec.output_high[arm_z]),
                            (spec.low[z], spec.high[z]))
        descent = np.flatnonzero(actions[:, z] < neutral - 1e-9)
        if descent.size:
            blocked = descent[0] == 0
            actions = actions[:descent[0]]
    return actions, blocked


def _objective(output, config):
    metrics = output.decision.guard_metrics
    phase = output.phase
    alignment = descent_alignment(phase, metrics)
    if alignment is not None and alignment[0] > alignment[1]:
        return (0, 1), alignment[1]
    if phase == Phase.MOVE_ABOVE:
        return (0, 1), metrics["move_above_xy_limit_m"]
    if phase == Phase.TRANSPORT:
        return (0, 1), metrics["grasp_xy_limit_m"]
    if phase == Phase.LIFT:
        return (2,), 0.0
    band = metrics["grasp_z_limit_m"] if phase == Phase.APPROACH else config.placement_error_band_m
    return (0, 1, 2), band


def _delta_rotation(live, recorded):
    return rotation_distance(rotation_matrix(live), rotation_matrix(recorded))


def _relative_translation(ee, orientation, bowl):
    return (np.asarray(bowl) - ee) @ rotation_matrix(orientation)


def _error(points, target, axes, phase):
    delta = (np.asarray(points) - target)[..., list(axes)]
    if phase == Phase.LIFT:
        return np.maximum(0, -delta[..., 0])
    return np.linalg.norm(delta, axis=-1)


class PhaseAdaptationGate:
    def __init__(self, config, source, *, profile_timing=False):
        self.config, self.source = config, source
        self.profile_timing = profile_timing
        self.reference_comparison_s = 0.0
        self.reset()

    def reset(self, index=0):
        self.mode = REFERENCE_ONLY
        self.entry_index = index
        self.last_observed_step = None
        self.last_probe = None
        self.boundary_probe_done = False
        self._probe_at_boundary = False
        self._support_heights = {}
        self.contacted = 0
        self.errors = deque(maxlen=self.config.progress_window_steps + 1)
        self.axes = None

    def activate(self):
        self.mode = MPPI_ACTIVE

    def inspect(self, output, world, actions, blocked):
        """Cheap evidence and the decision whether to request a one-candidate probe."""
        cfg = self.config
        self.reference_comparison_s = 0.0
        state, phase = output.observation, output.phase
        alignment = output.alignment
        measurements = dict(reference_cursor=alignment.cursor,
                            remaining_reference_steps=alignment.usable_horizon)
        if blocked:
            lateral, limit = descent_alignment(phase, output.decision.guard_metrics)
            measurements.update(lateral_error_m=lateral, lateral_limit_m=limit)
            return ["descent_outside_live_alignment"], measurements, False
        if not len(actions):
            return ["reference_exhausted"], measurements, False
        now = state.state_index
        entry = self.last_observed_step is None
        if not entry and now != self.last_observed_step + 1:
            self.errors.clear()
            self.contacted = 0
        self.last_observed_step = now
        cursor = alignment.cursor
        axes, limit = _objective(output, cfg)
        target = np.asarray(output.target_pose.xyz)
        goal_error = float(_error(state.ee_pose.xyz, target, axes, phase))
        if axes != self.axes:
            self.errors.clear()
            self.axes = axes
        self.errors.append(goal_error)
        past = self.errors[0]
        measurements.update(goal_error_m=goal_error, goal_band_m=limit,
                            progress_window_gain_m=past - goal_error)
        reasons = []
        comparison_tick = perf_counter() if self.profile_timing else 0.0
        arrays = self.source.trace.arrays
        ee_path = arrays["ee_xyz"][cursor:cursor + len(actions) + 1]
        nominal = None if cfg.transition_readiness else self.source.at(cursor)
        nominal_ee = ee_path[0] if nominal is None else nominal.ee.xyz
        role = "bowl" if phase in PICKUP else "plate" if phase != Phase.LIFT else None
        if role:
            live = state.object_poses_wxyz[state.roles[role]]
            recorded = self._recorded_pose(state.roles[role], cursor) if nominal is None else (
                getattr(nominal, role).xyz, getattr(nominal, role).quat_xyzw)
            # Bowl/plate XY changes do not justify a vertical-only LIFT correction.
            shift = float(np.linalg.norm(np.subtract(live[:3], recorded[0])[list(axes)]))
            angle = _delta_rotation(np.asarray(live)[[4, 5, 6, 3]], recorded[1])
            measurements.update(target_shift_m=shift, target_rotation_rad=angle)
            if goal_error > limit and (shift > cfg.target_shift_m or angle > cfg.target_rotation_rad):
                reasons.append("phase_target_geometry_changed")
        if phase == Phase.LIFT:
            live_support = state.support_geometry["phase_core"]["support_height_m"]
            if cursor not in self._support_heights:
                self._support_heights[cursor] = (nominal or self.source.at(cursor)).support_height_m
            height = abs(live_support - self._support_heights[cursor])
            measurements["support_height_shift_m"] = height
            if goal_error > limit and height > cfg.support_height_shift_m:
                reasons.append("source_support_height_changed")
        bowl = state.roles["bowl"]
        plate = state.roles["plate"]
        if phase in CARRYING:
            relative = output.decision.held_object.ee_to_object.xyz
            orientation = arrays["ee_quat_xyzw"][cursor] if nominal is None else nominal.ee.quat_xyzw
            nominal_bowl = self._recorded_pose(bowl, cursor)[0] if nominal is None else nominal.bowl.xyz
            nominal_relative = _relative_translation(nominal_ee, orientation, nominal_bowl)
            offset = float(np.linalg.norm(np.subtract(relative, nominal_relative)))
            measurements["held_offset_m"] = offset
            if goal_error > limit and offset > cfg.held_offset_m:
                reasons.append("held_bowl_offset_changed")
        deviation = float(np.linalg.norm(np.subtract(state.ee_pose.xyz, nominal_ee)[list(axes)]))
        measurements["reference_deviation_m"] = deviation
        if goal_error > limit and deviation > cfg.reference_deviation_m:
            reasons.append("robot_off_reference")
        if self.profile_timing:
            self.reference_comparison_s = perf_counter() - comparison_tick
        obstacle = self._nearby_changed_object(state, ee_path, cursor, role)
        if obstacle:
            measurements["nearby_changed_object"] = obstacle
        ignored = {"floor", bowl} if phase != Phase.MOVE_ABOVE else {"floor"}
        support_name = state.support_geometry["phase_core"]["support_name"] if phase == Phase.LIFT else None
        supporting = {support_name} if phase == Phase.LIFT else {plate} if phase == Phase.PLACE else set()
        unexpected = any(
            depth < -cfg.contact_penetration_m and (
                ("robot" in (a, b) and not ({a, b} & ignored))
                or (phase in CARRYING and bowl in (a, b)
                    and not ({a, b} & (supporting | {"robot"}))))
            for a, b, depth in world.contacts)
        self.contacted = self.contacted + 1 if unexpected else 0
        measurements["unexpected_contact_streak"] = self.contacted
        if self.contacted >= cfg.confirmation_steps:
            reasons.append("repeated_unexpected_live_contact")
        if (len(self.errors) == self.errors.maxlen and goal_error > limit + cfg.progress_min_m[phase]
                and past - min(self.errors) < cfg.progress_min_m[phase]):
            reasons.append("insufficient_live_progress")
        since = None if self.last_probe is None else now - self.last_probe
        periodic = cfg.prediction_interval_steps and (
            (since if since is not None else now - self.entry_index) >= cfg.prediction_interval_steps)
        watch = obstacle or unexpected or deviation > cfg.reference_deviation_m / 2
        boundary = cfg.transition_readiness and readiness_due(output, cfg.prediction_horizon)
        if boundary:
            projected = np.asarray(state.ee_pose.xyz) + ee_path[1:] - ee_path[0]
            # Use the archived relative preview as an early warning only for
            # lateral axes that can correct a descending handoff.
            projected_reasons, quality = handoff(output, cfg, projected)
            measurements["archived_handoff"] = quality
            if phase in (Phase.MOVE_ABOVE, Phase.TRANSPORT):
                reasons += projected_reasons
        imminent = boundary and cfg.transition_prediction and not self.boundary_probe_done
        self._probe_at_boundary = bool(imminent)
        probe = (not reasons and (since is None or since >= cfg.prediction_min_interval_steps)
                 and (entry and cfg.prediction_on_entry or periodic or watch or imminent))
        return reasons, measurements, bool(probe)

    def _recorded_pose(self, name, cursor):
        i = self.source.metadata["object_names"].index(name)
        pose = self.source.trace.arrays["object_poses_wxyz"][cursor, i]
        return pose[:3], pose[[4, 5, 6, 3]]

    def _nearby_changed_object(self, state, ee_path, cursor, role):
        cfg = self.config
        positions = self.source.trace.arrays["object_poses_wxyz"][cursor]
        excluded = {state.roles["bowl"], state.roles.get(role)}
        for name, recorded in zip(self.source.metadata["object_names"], positions):
            if name in excluded or name not in state.object_poses_wxyz:
                continue
            live = np.asarray(state.object_poses_wxyz[name])
            moved = np.linalg.norm(live[:3] - recorded[:3]) > cfg.obstacle_shift_m
            if np.linalg.norm(ee_path - live[:3], axis=1).min() >= cfg.obstacle_watch_radius_m:
                continue
            if moved or _delta_rotation(live[[4, 5, 6, 3]], recorded[[4, 5, 6, 3]]) > cfg.target_rotation_rad:
                return name
        return None

    def assess_prediction(self, output, prediction, height_map):
        cfg = self.config
        phase, state = output.phase, output.observation
        self.last_probe = state.state_index
        self.boundary_probe_done |= self._probe_at_boundary
        length = prediction.lengths[0]
        if not prediction.finite_candidates()[0]:
            return ["reference_prediction_failed"], {}
        success = bool(prediction.probe_success is not None and prediction.probe_success[0, :length].any())
        axes, limit = _objective(output, cfg)
        target = np.asarray(output.target_pose.xyz)
        points = prediction.ee_xyz[0, :length]
        initial = float(_error(state.ee_pose.xyz, target, axes, phase))
        final = float(_error(points[-1], target, axes, phase))
        cursor = output.alignment.cursor
        ee = self.source.trace.arrays["ee_xyz"]
        expected_end = np.asarray(state.ee_pose.xyz) + ee[cursor + length] - ee[cursor]
        expected = max(0.0, initial - float(_error(expected_end, target, axes, phase)))
        required = min(cfg.progress_min_m[phase], expected / 2, max(0.0, initial - limit) / 2)
        clearance = clearance_features(
            dict(ee_xyz=points, ee_quat_xyzw=prediction.ee_quat_xyzw[0, :length],
                 gripper_qpos=prediction.gripper_qpos[0, :length]), output, height_map)
        reasons = []
        readiness = {}
        if cfg.transition_readiness and readiness_due(output, cfg.prediction_horizon):
            fingers = self.source.trace.arrays["gripper_qpos"][cursor + length]
            transitions, readiness = handoff(output, cfg, points,
                rotations=prediction.ee_quat_xyzw[0, :length], qpos=prediction.gripper_qpos[0, :length],
                recorded_qpos=fingers)
            reasons.extend(transitions)
        gain = initial - final
        if not success and final > limit and (gain < -cfg.progress_min_m[phase]
                                             or (required > cfg.prediction_min_gain_m and gain < required)):
            reasons.append("insufficient_predicted_progress")
        if (clearance.max_violation > cfg.clearance_violation_m or clearance.requires_exact_check
                or clearance.out_of_bounds_points):
            reasons.append("predicted_clearance_violation")
        if prediction.probe_contact is not None and prediction.probe_contact[0, :length].any():
            reasons.append("predicted_unexpected_contact")
        if phase in CARRYING and prediction.probe_possession is not None:
            held = prediction.probe_possession[0, :length]
            n = cfg.confirmation_steps
            lost = length >= n and np.any(np.convolve(~held, np.ones(n), mode="valid") == n)
            if lost:
                reasons.append("predicted_possession_loss")
        return reasons, dict(prediction_steps=int(length), predicted_native_success=success,
                             predicted_goal_error_m=final,
                             predicted_gain_m=gain, required_predicted_gain_m=required,
                             predicted_clearance_violation_m=float(clearance.max_violation),
                             predicted_worst_object=str(clearance.worst_object), predicted_handoff=readiness)
