"""Live case reset, controlled scene variants and their validation.

Needs the LIBERO/robosuite runtime, imported lazily through the step-1 helpers.
``reset_case`` is the one entry point every method uses to start a case: a fixed
init-state reset, then for a variant the requested rigid shift of its movable group
followed by the wrapper's own no-op settle steps, exactly as after a nominal reset.
"""

import math
import random
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.environment.variants import (
    SceneLayout, VariantConfig, VariantSpec, load_variant_config, relation_check,
)
from phase_mppi.phases.contracts import ControllerSpec, Pose, content_hash

NOOP_ACTION = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)  # LIBERO dummy action
TABLE_REGION = "main_table_"


@dataclass(frozen=True)
class WorldState:
    """Read-only copy of the live state at one instant, never a handle on the simulator."""
    case: CaseKey
    reset_hash: str
    time_s: float
    controller: ControllerSpec
    ee_pose: Pose
    joint_pos: tuple
    gripper_qpos: tuple
    object_poses_wxyz: Mapping    # object -> (x, y, z, qw, qx, qy, qz), world frame
    roles: Mapping
    official_success: bool
    grasped: bool
    contacts: tuple               # (layer_a, layer_b, min signed distance m), sorted
    scene: object                 # heightmaps.SceneGeometry for build_map


@dataclass(frozen=True)
class VariantReport:
    case: CaseKey
    status: str                   # "nominal", "applied" or "unsupported"
    moved: tuple
    requested_shift_m: tuple
    realized_shift_m: Mapping     # moved object -> realized XYZ displacement (m)
    max_realization_error_m: float | None
    object_poses_wxyz: Mapping    # every scene object after placement
    reset_hash: str | None
    reason: str | None = None

    def to_dict(self):
        result = {name: getattr(self, name) for name in self.__dataclass_fields__}
        result.update(case=self.case.to_dict(), moved=list(self.moved),
                      requested_shift_m=list(self.requested_shift_m),
                      realized_shift_m={k: list(v) for k, v in self.realized_shift_m.items()},
                      object_poses_wxyz={k: list(v) for k, v in self.object_poses_wxyz.items()})
        return result


def _base(env):
    return env._get_robosuite_environment()


def snapshot_hash(env):
    """Content hash of the full physics/controller/sensor/RNG snapshot, and the snapshot."""
    from phase_mppi.vla.recording import snapshot_metadata
    from task0_trial.state import capture_state

    snapshot = capture_state(env)
    return content_hash((snapshot.mujoco_state.tolist(), snapshot_metadata(snapshot))), snapshot


def _restore(env, snapshot, rng, expected_hash):
    from task0_trial.state import restore_state

    restore_state(env, snapshot, absolute_tolerance=1e-7)
    random.setstate(rng[0])
    np.random.set_state(deepcopy(rng[1]))
    if snapshot_hash(env)[0] != expected_hash:
        raise RuntimeError("restoring the case start did not reproduce its reset hash")


def scene_layout(env):
    from phase_mppi.environment.nominal import scene_roles

    base, roles = _base(env), scene_roles(env)
    centers = {}
    for name in base.parsed_problem["regions"]:
        if name.startswith(TABLE_REGION):
            centers[name] = tuple(float(v) for v in base.sim.data.get_site_xpos(name)[:2])
    return SceneLayout.from_predicates(roles["bowl"], roles["plate"], list(roles["bodies"]),
                                       set(base.fixtures_dict), roles["initial_state"], centers)


def _object_poses(env, bodies):
    data = _base(env).sim.data
    return {name: tuple(float(v) for v in np.concatenate((data.get_body_xpos(body),
                                                          data.get_body_xquat(body))))
            for name, body in bodies.items()}


def contacts(env, scene):
    """Current MuJoCo contacts between map layers, the robot and the floor."""
    data = _base(env).sim.data
    layers, excluded = scene.layer_geoms()
    owner = {g: name for name, ids in layers.items() for g in ids}
    owner.update({g: "robot" for g in excluded["robot"]})
    owner.update({g: "floor" for g in excluded["plane"]})
    pairs = {}
    for i in range(data.ncon):
        contact = data.contact[i]
        a, b = owner.get(int(contact.geom1)), owner.get(int(contact.geom2))
        if a is None or b is None or a == b:
            continue
        key = tuple(sorted((a, b)))
        pairs[key] = min(pairs.get(key, math.inf), float(contact.dist))
    return tuple((a, b, d) for (a, b), d in sorted(pairs.items()))


def _free_joint(sim, body):
    model = sim.model
    joint = model.body_jntadr[model.body_name2id(body)]
    if joint < 0 or model.jnt_type[joint] != 0:   # 0: mjJNT_FREE
        return None
    return int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])


def _settle(env, steps):
    """The wrapper's own post-reset no-op steps; returns the formatted observation."""
    if steps < 1:
        raise ValueError("settling needs at least one no-op step")
    raw_env = env._require_single_env()._env
    raw = None
    for _ in range(steps):
        raw, _, _, _ = raw_env.step(NOOP_ACTION.copy())
    return dict(env._format_raw_observation(raw))


def reset_seeded(env, case: CaseKey):
    """Fixed reset that does not depend on the process or on earlier episodes.

    LIBERO seeds only NumPy's global RNG; the snapshot (and so the reset hash) also
    contains Python's RNG state, which would otherwise differ per process. robosuite
    keeps each gripper's smoothed command across resets, so after an episode that
    ended closed the fingers would still be opening during the post-reset no-op
    steps (3 mm finger offset). It is cleared to its freshly constructed value first.
    """
    from phase_mppi.environment.nominal import reset_fixed

    if getattr(env._require_single_env(), "_env", None) is not None:   # built lazily
        for robot in _base(env).robots:
            if isinstance(robot.gripper, dict):
                raise RuntimeError("composite grippers require explicit handling")
            robot.gripper.current_action = np.zeros_like(robot.gripper.current_action)
    obs, _ = reset_fixed(env, case.init_state_idx, case.seed)
    random.seed(case.seed)
    return obs


def apply_variant(env, case: CaseKey, config: VariantConfig | None = None):
    """Fresh fixed reset, then the case's rigid shift; returns (observation, VariantReport).

    An unsupported family (its group rests on a fixture) leaves the nominal reset and
    reports why. Nothing from an earlier case is reused. A shifted case settles with
    the wrapper's no-op steps a second time, so it starts num_steps_wait control steps
    (0.5 s) later than the nominal case of the same init state.
    """
    from phase_mppi.environment.nominal import scene_roles

    config = config or load_variant_config()
    if env.config.task_id != case.task_id or env.config.suite != case.suite:
        raise ValueError("environment task does not match the case")
    spec = VariantSpec.parse(case.variant_id)
    if spec is not None and spec.family not in config.families:
        raise ValueError(f"family {spec.family} is not enabled in the variant configuration")
    obs = reset_seeded(env, case)
    bodies = scene_roles(env)["bodies"]
    zero = (0.0, 0.0, 0.0)
    if spec is None:
        return obs, VariantReport(case, "nominal", (), zero, MappingProxyType({}), None,
                                  MappingProxyType(_object_poses(env, bodies)),
                                  snapshot_hash(env)[0])
    group, reason = scene_layout(env).movable_group(spec.family)
    if reason is not None:
        return obs, VariantReport(case, "unsupported", (), spec.offset_xyz,
                                  MappingProxyType({}), None,
                                  MappingProxyType(_object_poses(env, bodies)), None, reason)
    sim = _base(env).sim
    before = {name: sim.data.get_body_xpos(bodies[name]).copy() for name in group}
    for name in group:
        joint = _free_joint(sim, bodies[name])
        if joint is None:
            raise RuntimeError(f"movable object {name} has no free joint")
        qpos, dof = joint
        sim.data.qpos[qpos:qpos + 3] += spec.offset_xyz
        sim.data.qvel[dof:dof + 6] = 0.0
    sim.forward()
    obs = _settle(env, env._require_single_env().num_steps_wait)
    offset = np.asarray(spec.offset_xyz)
    realized = {name: tuple(float(v) for v in sim.data.get_body_xpos(bodies[name]) - before[name])
                for name in group}
    error = max(float(np.linalg.norm(np.asarray(d) - offset)) for d in realized.values())
    return obs, VariantReport(case, "applied", group, spec.offset_xyz,
                              MappingProxyType(realized), error,
                              MappingProxyType(_object_poses(env, bodies)),
                              snapshot_hash(env)[0])


def read_world_state(env, observation, case: CaseKey, reset_hash):
    from phase_mppi.environment.nominal import action_metadata, read_state, scene_roles
    from phase_mppi.heightmaps import scene_from_sim

    roles = scene_roles(env)
    state = read_state(env, observation, roles)
    scene = scene_from_sim(env, case)
    poses = {name: tuple(float(v) for v in pose)
             for name, pose in zip(roles["bodies"], state["object_poses_wxyz"])}
    return WorldState(
        case=case, reset_hash=reset_hash, time_s=state["time_s"],
        controller=ControllerSpec.from_metadata(action_metadata(env)),
        ee_pose=Pose(state["ee_xyz"], state["ee_quat_xyzw"]),
        joint_pos=tuple(float(v) for v in state["joint_pos"]),
        gripper_qpos=tuple(float(v) for v in state["gripper_qpos"]),
        object_poses_wxyz=MappingProxyType(poses),
        roles=MappingProxyType(dict(bowl=roles["bowl"], plate=roles["plate"])),
        official_success=state["success"], grasped=state["grasped"],
        contacts=contacts(env, scene), scene=scene)


def reset_case(env, case: CaseKey, config: VariantConfig | None = None):
    """Start a case: returns (observation, WorldState, VariantReport)."""
    obs, report = apply_variant(env, case, config)
    if report.status == "unsupported":
        raise ValueError(f"variant {case.variant_id} is unsupported here: {report.reason}")
    return obs, read_world_state(env, obs, case, report.reset_hash), report


def _support_predicates(env):
    """Initial predicates LIBERO can evaluate that do not name a table placement region."""
    from phase_mppi.environment.nominal import scene_roles

    base = _base(env)
    result = {}
    for predicate in scene_roles(env)["initial_state"]:
        if len(predicate) == 3 and str(predicate[2]).startswith(TABLE_REGION):
            continue
        if len(predicate) in (2, 3):
            result[" ".join(map(str, predicate))] = bool(base._eval_predicate(predicate))
    return result


def _tilt_deg(q0, q1):
    dot = abs(float(np.dot(q0, q1) / (np.linalg.norm(q0) * np.linalg.norm(q1))))
    return math.degrees(2 * math.acos(min(1.0, dot)))


def _settle_drift(env, steps):
    """Per movable object displacement/tilt over ``steps`` no-op steps from the current state."""
    from phase_mppi.environment.nominal import scene_roles

    base = _base(env)
    bodies = {n: b for n, b in scene_roles(env)["bodies"].items() if n not in base.fixtures_dict}
    before = _object_poses(env, bodies)
    _settle(env, steps)
    after = _object_poses(env, bodies)
    return {name: dict(displacement_m=float(np.linalg.norm(np.subtract(after[name][:3],
                                                                        before[name][:3]))),
                       tilt_deg=_tilt_deg(before[name][3:], after[name][3:]))
            for name in bodies}


def nominal_baseline(env, case: CaseKey, config: VariantConfig | None = None):
    """Nominal reference for validating the variants of one task/init state/seed.

    Contact pairs and support predicates of the nominal reset; object poses after a
    second num_steps_wait no-op settle (the time a shifted case starts, used to check
    objects a variant did not move); and trial-settle drift from that time. Leaves
    the environment in an advanced nominal state; callers reset or restore.
    """
    from phase_mppi.environment.nominal import scene_roles
    from phase_mppi.heightmaps import scene_from_sim

    config = config or load_variant_config()
    nominal = CaseKey(case.task_id, case.init_state_idx, case.seed, suite=case.suite)
    reset_seeded(env, nominal)
    pairs = contacts(env, scene_from_sim(env, nominal))
    predicates = _support_predicates(env)
    _settle(env, env._require_single_env().num_steps_wait)
    base = _base(env)
    bodies = {n: b for n, b in scene_roles(env)["bodies"].items() if n not in base.fixtures_dict}
    return dict(case=nominal.to_dict(), contact_pairs=sorted([a, b] for a, b, _ in pairs),
                predicates=predicates, settled_poses_wxyz=_object_poses(env, bodies),
                settle_drift=_settle_drift(env, config.settle_steps))


def validate_variant(env, report: VariantReport, config: VariantConfig | None = None,
                     baseline=None):
    """Physical and semantic validity of the state ``apply_variant`` just produced.

    Checks placement realization, objects the variant did not move, table margin,
    interpenetration and new contacts, the language relation, reach, no starting
    success, and a private trial settle (stability, support predicates). The
    environment is restored to the case start, also when a check raises.
    Returns dict(status, valid, reasons, checks).
    """
    config = config or load_variant_config()
    if report.status == "unsupported":
        return dict(status="unsupported", valid=False, reasons=[report.reason], checks={})
    current, start = snapshot_hash(env)
    if current != report.reset_hash:
        raise RuntimeError("validate_variant must run on the state apply_variant produced")
    nominal_case = CaseKey(report.case.task_id, report.case.init_state_idx, report.case.seed,
                           suite=report.case.suite)
    rng = (random.getstate(), deepcopy(np.random.get_state()))
    if baseline is None:
        try:
            baseline = nominal_baseline(env, report.case, config)
        finally:
            _restore(env, start, rng, report.reset_hash)
    if baseline["case"] != nominal_case.to_dict():
        raise ValueError("baseline belongs to a different task, init state or seed")
    try:
        reasons, checks = _checks(env, report, config, baseline)
    finally:
        _restore(env, start, rng, report.reset_hash)
    checks["restore_exact"] = True
    reasons = sorted(set(reasons))
    return dict(status="invalid" if reasons else "valid", valid=not reasons, reasons=reasons,
                checks=checks)


def _checks(env, report, config, baseline):
    """Every validity check on the current case start; returns (reasons, checks)."""
    from phase_mppi.environment.nominal import scene_roles
    from phase_mppi.heightmaps import build_map, scene_from_sim, task_from_sim
    from phase_mppi.heightmaps.diagnostics import object_points

    base, roles = _base(env), scene_roles(env)
    bodies, moved = roles["bodies"], set(report.moved)
    reasons, checks = [], {}

    if report.max_realization_error_m is not None:
        checks["realization_error_m"] = report.max_realization_error_m
        if report.max_realization_error_m > config.max_realization_error_m:
            reasons.append("placement_unstable")

    settled = baseline["settled_poses_wxyz"]
    poses = _object_poses(env, {name: bodies[name] for name in settled})
    bystanders = {name: float(np.linalg.norm(np.subtract(poses[name][:3], settled[name][:3])))
                  for name in settled if name not in moved}
    checks["bystander_max_displacement_m"] = max(bystanders.values(), default=None)
    if bystanders and max(bystanders.values()) > config.max_bystander_displacement_m:
        reasons.append("bystander_displaced")

    scene = scene_from_sim(env, report.case)
    x0, x1, y0, y1 = build_map(scene, task_from_sim(env, report.case.task_id)).extent
    edge = [min(p[:, 0].min() - x0, x1 - p[:, 0].max(), p[:, 1].min() - y0, y1 - p[:, 1].max())
            for p in (object_points(scene, name) for name in sorted(moved))]
    checks["table_edge_clearance_m"] = min(edge) if edge else None
    if edge and min(edge) < config.table_margin_m:
        reasons.append("off_table")

    now = contacts(env, scene)
    involved = [c for c in now if c[0] in moved or c[1] in moved]
    checks["deepest_moved_contact_m"] = min((c[2] for c in involved), default=None)
    if any(c[2] < -config.penetration_tolerance_m for c in involved):
        reasons.append("penetration")
    known = {tuple(p) for p in baseline["contact_pairs"]}
    new = sorted([a, b] for a, b, _ in involved if (a, b) not in known)
    checks["new_contact_pairs"] = new
    if new:
        reasons.append("new_contact")

    positions = {name: base.sim.data.get_body_xpos(body)[:2].copy() for name, body in bodies.items()}
    relation = relation_check(scene_layout(env), positions, config)
    checks["relation"] = relation
    if not relation["ok"]:
        reasons.append(relation["reason"])

    robot_xy = base.sim.data.get_body_xpos(base.robots[0].robot_model.root_body)[:2]
    reach = {role: float(np.linalg.norm(positions[roles[role]] - robot_xy))
             for role in ("bowl", "plate")}
    checks["reach_xy_m"] = reach
    if max(reach.values()) > config.max_reach_xy_m:
        reasons.append("out_of_reach")

    checks["success_at_start"] = bool(base._check_success())
    if checks["success_at_start"]:
        reasons.append("starts_successful")

    drift, nominal = _settle_drift(env, config.settle_steps), baseline["settle_drift"]
    excess = {name: dict(
        displacement_m=d["displacement_m"] - nominal[name]["displacement_m"],
        tilt_deg=d["tilt_deg"] - nominal[name]["tilt_deg"]) for name, d in drift.items()}
    checks["settle_max_displacement_m"] = max(d["displacement_m"] for d in drift.values())
    checks["settle_max_tilt_deg"] = max(d["tilt_deg"] for d in drift.values())
    checks["settle_excess_over_nominal"] = dict(
        displacement_m=max(e["displacement_m"] for e in excess.values()),
        tilt_deg=max(e["tilt_deg"] for e in excess.values()))
    if (checks["settle_excess_over_nominal"]["displacement_m"] > config.settle_max_displacement_m
            or checks["settle_excess_over_nominal"]["tilt_deg"] > config.settle_max_tilt_deg):
        reasons.append("settle_unstable")
    predicates = _support_predicates(env)
    lost = sorted(p for p, held in baseline["predicates"].items() if held and not predicates[p])
    checks["support_predicates_lost"] = lost
    if lost:
        reasons.append("support_lost")
    if base._check_success():
        reasons.append("succeeds_while_settling")
    return reasons, checks
