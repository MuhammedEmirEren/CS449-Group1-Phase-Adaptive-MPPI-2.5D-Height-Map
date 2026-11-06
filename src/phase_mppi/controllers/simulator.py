"""Native LIBERO predictions in a separate environment, gated by a runtime preflight."""

import random
from copy import deepcopy

import numpy as np

from phase_mppi.controllers.rollouts import RolloutBatch
from phase_mppi.phases import ControllerSpec
from phase_mppi.phases.contracts import content_hash


def _capture(env):
    from task0_trial.state import capture_state
    return capture_state(env)


def _restore(env, snapshot, tolerance):
    from task0_trial.state import restore_state
    return restore_state(env, snapshot, absolute_tolerance=tolerance)


def _spec(env):
    from phase_mppi.environment.nominal import action_metadata
    return ControllerSpec.from_metadata(action_metadata(env))


def _fingerprint(snapshot):
    from phase_mppi.vla.recording import snapshot_metadata
    return content_hash((snapshot.mujoco_state.tolist(), snapshot_metadata(snapshot)))


class LiberoRollouts:
    """Reuse the reviewed full snapshot adapter; never step or restore the live env.

    Both environments must already be opened and reset in the same pinned runtime.
    Call preflight once per episode/reset before using this object as MPPI's backend.
    No camera-free stepping shortcuts or exact-collision certification are inferred.
    """

    def __init__(self, live_env, worker_env, *, tolerance=1e-7):
        if (live_env is worker_env or live_env._get_robosuite_environment().sim
                is worker_env._get_robosuite_environment().sim):
            raise ValueError("candidate rollouts require a separate private simulator")
        if (live_env.config != worker_env.config or _spec(live_env) != _spec(worker_env)):
            raise ValueError("live and private environment task/controller configurations must match")
        if not np.isfinite(tolerance) or not 0 < tolerance <= 1e-7:
            raise ValueError("rollout isolation tolerance must be positive and at most 1e-7")
        self.live, self.worker, self.tolerance = live_env, worker_env, tolerance
        self._validated_episode = None

    def _episode(self, state):
        if (state.case.task_id != self.live.config.task_id or state.case.suite != self.live.config.suite
                or state.controller != _spec(self.live)):
            raise ValueError("rollout state does not match the live task/controller")
        return state.case, state.reset_hash

    def preflight(self, state, actions):
        """Compare two short candidates in both orders, including full terminal snapshots."""
        self._validated_episode = None
        actions = np.asarray(actions, dtype=float)
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions):
            raise ValueError("preflight needs a nonempty (H,7) nominal prefix")
        sequences = np.stack([actions[:3], actions[:3]])
        axis = state.controller.order.index("dx")
        sequences[1, :, axis] = np.clip(sequences[1, :, axis] + .02,
            state.controller.low[axis], state.controller.high[axis])
        first, snapshots = self._predict(state, sequences, check_snapshots=True)
        reverse, reordered = self._predict(state, sequences[::-1], check_snapshots=True)
        for name in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos"):
            np.testing.assert_allclose(getattr(first, name), getattr(reverse, name)[::-1],
                                       atol=self.tolerance, rtol=0, equal_nan=False)
        np.testing.assert_array_equal(first.lengths, reverse.lengths[::-1])
        np.testing.assert_array_equal(first.failed, reverse.failed[::-1])
        if snapshots != reordered[::-1]:
            raise RuntimeError("candidate order changes full physics/controller/sensor/RNG state")
        self._validated_episode = self._episode(state)
        return dict(passed=True, backend="mujoco", tolerance=self.tolerance,
                    candidates=2, candidate_sequences=4,
                    step_unit="environment control steps",
                    simulator_steps=int(first.lengths.sum()+reverse.lengths.sum()),
                    full_snapshot_order_equal=True, live_state_unchanged=True)

    def __call__(self, state, sequences):
        if self._validated_episode != self._episode(state):
            raise RuntimeError("run LiberoRollouts.preflight for this episode/reset first")
        return self._predict(state, sequences)[0]

    def _predict(self, state, sequences, *, check_snapshots=False):
        self._episode(state)
        sequences = np.asarray(sequences, dtype=float)
        low, high = np.array(state.controller.low), np.array(state.controller.high)
        if (sequences.ndim != 3 or sequences.shape[-1] != 7 or min(sequences.shape[:2]) < 1
                or not np.all(np.isfinite(sequences))
                or np.any(sequences < low) or np.any(sequences > high)):
            raise ValueError("simulator candidates must have shape (K,H,7) within action bounds")
        python_rng, numpy_rng = random.getstate(), deepcopy(np.random.get_state())
        live, worker = _capture(self.live), _capture(self.worker)
        if live.runtime_state is None or worker.runtime_state is None:
            raise RuntimeError("full controller/sensor snapshots are required for rollouts")
        before = _fingerprint(live)
        k, h = sequences.shape[:2]
        xyz, quat, qpos = np.empty((k, h, 3)), np.empty((k, h, 4)), np.empty((k, h, 2))
        lengths, failed, snapshots = np.zeros(k, dtype=int), np.zeros(k, dtype=bool), []
        try:
            for index, sequence in enumerate(sequences):
                restored = _restore(self.worker, live, self.tolerance)
                np.testing.assert_allclose(restored["robot_state"]["eef"]["pos"], state.ee_pose.xyz,
                                           atol=self.tolerance, rtol=0)
                np.testing.assert_allclose(restored["robot_state"]["eef"]["quat"],
                                           state.ee_pose.quat_xyzw, atol=self.tolerance, rtol=0)
                if state.gripper_qpos is not None:
                    np.testing.assert_allclose(restored["robot_state"]["gripper"]["qpos"],
                                               state.gripper_qpos, atol=self.tolerance, rtol=0)
                random.setstate(python_rng)
                np.random.set_state(deepcopy(numpy_rng))
                for step, action in enumerate(sequence):
                    obs, _, terminated, truncated, info = self.worker.step(action.copy())
                    robot = obs["robot_state"]
                    xyz[index, step] = robot["eef"]["pos"]
                    quat[index, step] = robot["eef"]["quat"]
                    qpos[index, step] = robot["gripper"]["qpos"]
                    lengths[index] += 1
                    if "is_success" not in info:
                        raise RuntimeError("native LIBERO success is missing from rollout step")
                    if terminated or truncated or info["is_success"]:
                        failed[index] = bool((terminated or truncated) and not info["is_success"])
                        xyz[index, step+1:] = xyz[index, step]
                        quat[index, step+1:] = quat[index, step]
                        qpos[index, step+1:] = qpos[index, step]
                        break
                if check_snapshots:
                    snapshots.append(_fingerprint(_capture(self.worker)))
        except Exception:
            self._validated_episode = None
            raise
        finally:
            try:
                try:
                    _restore(self.worker, worker, self.tolerance)
                except Exception:
                    self._validated_episode = None
                    raise
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
            if _fingerprint(_capture(self.live)) != before:
                self._validated_episode = None
                raise RuntimeError("candidate evaluation changed the live simulator or host RNG")
        return RolloutBatch(xyz, "mujoco", quat, qpos, lengths, failed), snapshots
