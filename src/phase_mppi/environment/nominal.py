"""Nominal Colab integration, using the reviewed historical adapters lazily."""

import hashlib
import json
from pathlib import Path

import numpy as np


def list_tasks():
    from libero.libero import benchmark, get_libero_path

    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    if suite.n_tasks != 10:
        raise RuntimeError(f"expected ten Spatial tasks, found {suite.n_tasks}")
    result = []
    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        result.append(dict(task_id=task_id, name=task.name, language=task.language,
                           bddl=str(bddl), bddl_sha256=hashlib.sha256(bddl.read_bytes()).hexdigest(),
                           init_state_count=len(suite.get_task_init_states(task_id))))
    return result


def reset_fixed(env, init_state_idx, seed):
    from task0_trial.state import capture_state

    wrapper = env._require_single_env()
    if not hasattr(wrapper, "init_state_id"):
        raise RuntimeError("installed wrapper does not expose fixed init_state_id")
    wrapper.init_state_id = init_state_idx
    obs, _ = env.reset(seed=seed)
    return obs, capture_state(env)


def action_metadata(env):
    base = env._get_robosuite_environment()
    if len(base.robots) != 1 or env.action_low.shape != (7,):
        raise RuntimeError("expected one seven-action robot")
    c = base.robots[0].controller
    if (isinstance(c, dict) or c.name != "OSC_POSE" or not c.use_delta
            or c.impedance_mode != "fixed" or c.control_dim != 6):
        raise RuntimeError("expected relative fixed-impedance OSC_POSE controller")
    return dict(order=["dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"],
                frame="world (inherited relative OSC_POSE; inspect controller scales)",
                units="normalized controller inputs; not world displacements",
                low=env.action_low.tolist(), high=env.action_high.tolist(),
                output_min=np.asarray(c.output_min).tolist(),
                output_max=np.asarray(c.output_max).tolist(),
                input_min=np.asarray(c.input_min).tolist(),
                input_max=np.asarray(c.input_max).tolist(),
                gripper="+1 closes / -1 opens; inherited OFT conversion applied once",
                ee_quaternion="xyzw", object_quaternion="wxyz",
                camera="inherited rotate_images_180=True; video equals policy pre-processor input",
                fps=env.config.fps, control_freq=float(base.control_freq))


def scene_roles(env):
    base = env._get_robosuite_environment()
    goals = base.parsed_problem["goal_state"]
    matches = [g for g in goals if len(g) == 3 and str(g[0]).lower() == "on"
               and "bowl" in str(g[1]) and "plate" in str(g[2])]
    if len(matches) != 1:
        raise RuntimeError(f"cannot uniquely resolve bowl-on-plate goal: {goals}")
    objects = dict(base.objects_dict)
    objects.update(getattr(base, "fixtures_dict", {}))
    bodies = {name: obj.root_body for name, obj in objects.items()}
    if not all(name in bodies for name in matches[0][1:]):
        raise RuntimeError("goal roles absent from installed scene bodies")
    return dict(bowl=matches[0][1], plate=matches[0][2], bodies=bodies,
                goal_state=goals, initial_state=base.parsed_problem.get("initial_state", []))


def read_state(env, observation, roles):
    from task0_trial.state import capture_state

    base = env._get_robosuite_environment()
    robot = observation["robot_state"]
    poses = [np.concatenate((base.sim.data.get_body_xpos(body),
                             base.sim.data.get_body_xquat(body)))
             for body in roles["bodies"].values()]
    checker = getattr(base, "_check_grasp", None)
    if not callable(checker):
        raise RuntimeError("installed simulator has no contact grasp checker")
    gripper = base.robots[0].gripper
    if isinstance(gripper, dict):
        raise RuntimeError("composite grippers require explicit handling")
    return dict(ee_xyz=np.asarray(robot["eef"]["pos"]).copy(),
                ee_quat_xyzw=np.asarray(robot["eef"]["quat"]).copy(),
                joint_pos=np.asarray(robot["joints"]["pos"]).copy(),
                joint_vel=np.asarray(robot["joints"]["vel"]).copy(),
                gripper_qpos=np.asarray(robot["gripper"]["qpos"]).copy(),
                gripper_qvel=np.asarray(robot["gripper"]["qvel"]).copy(),
                proprio=env.proprioception(observation).copy(),
                object_poses_wxyz=np.asarray(poses), time_s=float(base.sim.data.time),
                sim_state=capture_state(env, include_runtime=False).mujoco_state.copy(),
                success=bool(base._check_success()),
                grasped=bool(checker(gripper, base.objects_dict[roles["bowl"]].contact_geoms)),
                contact_count=int(base.sim.data.ncon))


def verify_reset(env, init_state_idx, seed, atol=1e-7):
    roles = scene_roles(env)
    obs1, s1 = reset_fixed(env, init_state_idx, seed)
    state1 = read_state(env, obs1, roles)
    images1 = [env.agent_frame(obs1).copy(), env.wrist_frame(obs1).copy()]
    obs2, s2 = reset_fixed(env, init_state_idx, seed)
    state2 = read_state(env, obs2, roles)
    errors = {}
    for key in state1:
        a, b = np.asarray(state1[key], dtype=float), np.asarray(state2[key], dtype=float)
        errors[key] = float(np.max(np.abs(a - b)))
        np.testing.assert_allclose(a, b, rtol=0, atol=atol, err_msg=f"reset {key}")
    for a, b in zip(images1, [env.agent_frame(obs2), env.wrist_frame(obs2)]):
        np.testing.assert_array_equal(a, b, err_msg="reset policy camera mismatch")
    np.testing.assert_allclose(s1.mujoco_state, s2.mujoco_state, rtol=0, atol=atol)
    return dict(passed=True, atol=atol, maximum_errors=errors,
                init_state_idx=init_state_idx, seed=seed)


def verify_gripper(env, init_state_idx=0, seed=0):
    measured = {}
    for label, command in (("open", -1.0), ("closed", 1.0)):
        obs, _ = reset_fixed(env, init_state_idx, seed)
        # Always open first, then either keep open or close from the same start.
        for value in [-1.0] * 12 + [command] * 12:
            obs, _, terminated, truncated, _ = env.step([0, 0, 0, 0, 0, 0, value])
            if terminated or truncated:
                raise RuntimeError("unexpected termination during gripper validation")
        measured[label] = np.asarray(obs["robot_state"]["gripper"]["qpos"]).tolist()
    open_width = float(np.sum(np.abs(measured["open"])))
    closed_width = float(np.sum(np.abs(measured["closed"])))
    if open_width <= closed_width + 1e-4:
        raise RuntimeError(f"gripper sign/width ambiguous: {measured}")
    return dict(passed=True, measured_qpos=measured, open_width_proxy=open_width,
                closed_width_proxy=closed_width, commands={"open": -1, "close": 1})


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")

