"""Phase-adaptive MPPI with live geometry and no recorded action or pose trajectory."""

from collections import Counter
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from phase_mppi.controllers.config import NOISE_AXES, load_config
from phase_mppi.controllers.costs import trajectory_costs
from phase_mppi.controllers.mppi import softmin_weights
from phase_mppi.controllers.simulator import ParallelLiberoRollouts
from phase_mppi.environment.nominal import action_metadata
from phase_mppi.evaluation.methods import Decision, MethodSkip
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI, _gripper_action, _move_up
from phase_mppi.heightmaps import task_from_sim
from phase_mppi.heightmaps.scene import GEOM_TYPES
from phase_mppi.phases import FSM, Phase, Pose
from phase_mppi.phases.configuration import load_configuration
from phase_mppi.phases.contracts import HELD_MOTION_PHASES
from phase_mppi.phases.guards import descent_alignment, profile_from_config
from phase_mppi.phases.live import LivePhaseObservations
from phase_mppi.phases.masks import validate_mask
from phase_mppi.phases.observations import (
    _CORNERS, PhaseObservation as CoreObservation, Pose as CorePose, rotation_matrix,
)
from phase_mppi.phases.providers import build_components

from evaluation_campaign import REFERENCE_FREE_METHOD, REPO, ROLLOUT_WORKERS


def live_bowl_points(model, scene, geom_ids, bowl):
    bowl_rotation = rotation_matrix(bowl.quat_xyzw)
    local = []
    for geom in geom_ids:
        kind = scene.geom_type[geom]
        if kind == GEOM_TYPES["mesh"]:
            mesh = model.geom_dataid[geom]
            start = model.mesh_vertadr[mesh]
            points = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        elif kind == GEOM_TYPES["box"]:
            points = _CORNERS * scene.geom_size[geom]
        else:
            raise ValueError(f"Unsupported bowl collision geometry type {kind}")
        world_points = points @ scene.geom_xmat[geom].T + scene.geom_xpos[geom]
        local.extend((world_points - bowl.xyz) @ bowl_rotation)
    return tuple(tuple(point) for point in local)


def live_observer(env, world, task):
    model = env._get_robosuite_environment().sim.model
    scene = world.scene
    layers, _ = scene.layer_geoms()
    fingers = tuple(name for suffix in ("_leftfinger", "_rightfinger")
                    for name in scene.body_names if name and name.endswith(suffix))
    bowl = Pose.from_wxyz(world.object_poses_wxyz[task.bowl])
    plate = Pose.from_wxyz(world.object_poses_wxyz[task.plate])
    # LivePhaseObservations refreshes heights, contacts and poses on every step.
    static = CoreObservation(
        case=world.case, reset_id=world.reset_hash, state_index=0, time_s=world.time_s,
        dt=1 / world.controller.control_hz, ee=CorePose(world.ee_pose.xyz, world.ee_pose.quat_xyzw),
        bowl=CorePose(bowl.xyz, bowl.quat_xyzw), plate=CorePose(plate.xyz, plate.quat_xyzw),
        bowl_name=task.bowl, plate_name=task.plate, support_name=task.support,
        bowl_points_local=live_bowl_points(model, scene, layers[task.bowl], bowl),
        support_height_m=0., plate_height_m=0., finger_contacts=(None, None),
        target_grasped=world.grasped, gripper_qpos=world.gripper_qpos, gripper_command=None,
        action_metadata=action_metadata(env), contact_pairs=(), support_contact=None,
        geometry_source="live compiled collision geometry", reference_status="live",
        source_identity=world.reset_hash, finger_names=fingers,
    )
    return LivePhaseObservations(env, world, SimpleNamespace(at=lambda _: static))


class LivePlanningFSM(FSM):
    def update(self, observation, previous=None, nominal_ref=None):
        if nominal_ref is not None:
            raise ValueError("Reference-free phases require only live observations.")
        output = super().update(observation, previous)
        if output.planning_reason != "no_permitted_reference":
            return output
        mask = validate_mask(self.components.mask(observation, output.decision), observation.controller)
        return replace(output, action_mask=tuple(map(int, mask)), planning_allowed=True,
                       planning_reason="live_prior",
                       alignment=replace(output.alignment, reason="no_trajectory_alignment"))


def gripper_action(state, phase):
    grip = state.controller.order.index("gripper")
    command = state.controller.high[grip] if phase in HELD_MOTION_PHASES | {Phase.GRASP} else state.controller.low[grip]
    action = _gripper_action(state, command)
    if action is None:
        raise ValueError("Controller does not admit a neutral arm action and the live phase gripper command.")
    return action


def live_motion_prior(state, phase, config, mask):
    prior = np.broadcast_to(gripper_action(state, phase.phase), (config.horizon, 7)).copy()
    spec = state.controller
    low, high = np.asarray(spec.low).copy(), np.asarray(spec.high)
    alignment = descent_alignment(phase.phase.value, phase.decision.guard_metrics)
    centering = alignment is not None and alignment[0] > alignment[1]
    transport = phase.phase == Phase.TRANSPORT and config.transport_live_xy_prior
    if centering or phase.phase == Phase.PLACE or transport:
        arm_order = [name for name in spec.order if name != "gripper"]
        offset = np.asarray(phase.target_pose.xyz) - state.ee_pose.xyz
        for axis, error in zip(NOISE_AXES, offset):
            i, j = spec.order.index(axis), arm_order.index(axis)
            if not mask[i]:
                continue
            bounds = (spec.output_low[j], spec.output_high[j])
            if axis != "dz":
                prior[:, i] = np.interp(error / config.horizon, bounds, (low[i], high[i]))
            elif centering:
                low[i] = np.interp(0.0, bounds, (low[i], high[i]))
                prior[:, i] = max(prior[0, i], low[i])
    return prior, low, high, centering


class ReferenceFreeMPPI(PhaseAdaptiveMPPI):
    """Reuse the live driver and rollout costs with a reference-independent planner."""

    name = REFERENCE_FREE_METHOD

    def __init__(self, run_id, *, config_path, allow_provisional=False):
        self.run_id = run_id
        self.allow_provisional = allow_provisional
        self.config = load_config(config_path)
        self.phase_config = load_configuration(REPO / "configs/phases")
        self.mask_mode = "reduced"
        self.rollout_workers = ROLLOUT_WORKERS
        self.camera_free_worker = self.reuse_forward = self.profile_timing = True
        self.reuse_snapshot_decoding = self.cache_table_layer = False
        self.record_planning_calls = False
        self.reference = self.source = self.worker = self.backend = self.on_plan = None

    def identity(self):
        return dict(super().identity(), vla_reference=False, reference_alignment=False,
                    warm_start=True, action_prior="live_phase", nominal_deviation_weight=0.0)

    def prepare(self, case):
        profile = profile_from_config(case.task_id, self.phase_config.components["fsm"],
                                      allow_provisional=self.allow_provisional)
        if profile.calibration["status"] == "unsupported":
            raise MethodSkip("phase_profile_unsupported")
        return {"vla_reference": False, "phase_profile_status": profile.calibration["status"]}

    def start(self, env, case, world, obs):
        self.world, self.index, self.phase, self.height_map = world, 0, None, None
        self._table_cache = self.last_action = self.last_time = self.preflight = None
        self.sampled_coordinates, self.reference_hold_actions = [], {}
        self.task = task_from_sim(env, case.task_id)
        self.observer = live_observer(env, world, self.task)
        components = build_components(self.phase_config, allow_provisional=self.allow_provisional)
        self.fsm = LivePlanningFSM(components, self.phase_config.sha256,
                                   allow_provisional=self.allow_provisional)
        self.backend = ParallelLiberoRollouts(env, case, self.rollout_workers, camera_free=True,
                                              reuse_forward=self.reuse_forward)
        self.performance = Counter()
        self.rollout_timing = self.backend.timing = Counter()
        self.rng = np.random.default_rng(self.config.seed)
        self._warm = None

    def _pickup_action(self):
        return None

    def _before_plan(self, state, timings, planning):
        phase = self.phase.phase
        if phase not in (Phase.GRASP, Phase.RELEASE, Phase.RETREAT):
            return None
        metrics = self.phase.decision.guard_metrics
        action = gripper_action(state, phase)
        if phase == Phase.GRASP:
            contact = metrics["grasp_evidence"] is True
            aligned = (metrics["grasp_xy_error_m"] <= metrics["grasp_xy_limit_m"]
                       and metrics["grasp_z_error_m"] <= metrics["grasp_z_limit_m"])
            if not (contact or aligned):
                action = None
            elif contact:
                lift = self.phase.target_pose.xyz[2] - state.ee_pose.xyz[2]
                _move_up(action, state, min(lift, metrics["verification_lift_m"]))
        elif phase == Phase.RELEASE:
            if not (metrics.get("placement_height_ready") and metrics.get("placement_nonpenetrating")
                    and metrics["placement_xy_error_m"] <= metrics["release_xy_limit_m"]):
                action = None
        else:
            _move_up(action, state, self.phase.target_pose.xyz[2] - state.ee_pose.xyz[2])
        if action is not None:
            self._advance(action, state)
        planning["reference_mode"] = "live_gripper"
        return Decision(action, "live_gripper" if action is not None else "live_gripper_guard",
                        timings_s=timings, phase=phase.value, planning=planning)

    def _ensure_preflight(self, state):
        if self.preflight is not None:
            return {}
        start = perf_counter()
        action = gripper_action(state, self.phase.phase)
        self.preflight = self.backend.preflight(state, np.repeat(action[None, :], 3, axis=0))
        self.performance["preflight_wall_s"] += perf_counter() - start
        return {"candidates": self.preflight["candidate_sequences"],
                "simulated_steps": self.preflight["simulator_steps"]}

    def _plan(self, state):
        output = self.phase
        config = self.config.for_phase(output.phase)
        config = replace(config, costs=replace(config.costs, nominal=0.0))
        mask = np.asarray(output.action_mask, dtype=bool)
        prior, low, high, centering = live_motion_prior(state, output, config, mask)
        scales = dict(zip(config.action_axes, config.noise_std))
        sigma = np.array([scales.get(name, 0.0) for name in state.controller.order])
        active = np.flatnonzero(mask & (sigma > 0))
        key = (output.phase, tuple(mask), centering)
        warm = self._warm is not None and self._warm[:2] == (key, state.state_index - 1)
        center = prior.copy()
        if warm:
            center[:, active] += self._warm[2][:, active]
            np.clip(center, low, high, out=center)
        candidates = np.broadcast_to(prior, (config.samples, config.horizon, 7)).copy()
        noise = self.rng.normal(size=(config.samples, config.horizon, len(active))) * sigma[active]
        candidates[:, :, active] = np.clip(center[:, active] + noise, low[active], high[active])
        candidates[0] = prior
        if config.samples > 1:
            candidates[1] = center
        candidates.setflags(write=False)
        predictions = self.backend(state, candidates)
        tick = perf_counter()
        previous = self.last_action if self.last_action is not None else prior[0]
        costs, _, exact = trajectory_costs(predictions, candidates, prior, previous,
                                           output, self.height_map, config)
        cost_seconds = perf_counter() - tick
        importance = config.temperature * np.sum(
            (center[:, active] - prior[:, active]) / sigma[active]**2
            * (candidates[:, :, active] - center[:, active]), axis=(1, 2))
        scores = costs + importance
        weights = softmin_weights(scores, config.temperature)
        valid = bool(weights.any())
        report = dict(status="optimized" if valid else "fallback",
                      reason="live_prior" if valid else "all_candidates_invalid",
                      samples=config.samples, horizon=config.horizon, candidate_sequences=config.samples,
                      simulator_steps=int(predictions.lengths.sum()),
                      active_coordinates=[state.controller.order[i] for i in active],
                      noise_variances=(sigma[active]**2).tolist(), reference_mode="live_prior",
                      reference_padding_steps=0, valid_candidates=int(np.isfinite(scores).sum()),
                      exact_check_required=exact.tolist(), warm_start_used=warm,
                      effective_sample_size=float(1 / np.sum(weights**2)) if valid else 0.,
                      candidate_cost_s=cost_seconds)
        if not valid:
            self._warm = None
            return None, report
        updated = center + np.einsum("k,khd->hd", weights, candidates - center)
        np.clip(updated, low, high, out=updated)
        updated[:, ~mask] = prior[:, ~mask]
        residual = np.vstack((updated[1:] - prior[1:], np.zeros((1, 7))))
        self._warm = (key, state.state_index, residual)
        return updated[0].copy(), report
