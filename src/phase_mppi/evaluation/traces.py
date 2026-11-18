"""Compact optional benchmark traces. State t precedes action t."""

import numpy as np


class TrialTrace:
    def __init__(self, env, world, observation):
        self.roles = (world.roles["bowl"], world.roles["plate"])
        self.actions, self.phases, self.states = [], [], []
        self._observe(env, observation, world.official_success)

    def _observe(self, env, observation, success):
        robot = observation["robot_state"]
        base = env._get_robosuite_environment()
        self.states.append(dict(
            ee_xyz=np.array(robot["eef"]["pos"], dtype=float, copy=True),
            ee_quat_xyzw=np.array(robot["eef"]["quat"], dtype=float, copy=True),
            gripper_qpos=np.array(robot["gripper"]["qpos"], dtype=float, copy=True),
            bowl_pose_wxyz=np.array(env.object_pose(self.roles[0]), dtype=float, copy=True),
            plate_pose_wxyz=np.array(env.object_pose(self.roles[1]), dtype=float, copy=True),
            time_s=float(base.sim.data.time), official_success=success,
        ))

    def add(self, env, observation, action, success, phase):
        self._observe(env, observation, success)
        self.actions.append(np.array(action, dtype=float, copy=True))
        self.phases.append(phase or "")

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = {name: np.asarray([s[name] for s in self.states]) for name in self.states[0]}
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, schema_version=1, object_roles=np.asarray(self.roles),
                                actions=np.asarray(self.actions).reshape(-1, 7),
                                action_phase=np.asarray(self.phases, dtype=str), **fields)
        temporary.replace(path)
