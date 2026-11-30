"""Native LIBERO predictions in a separate environment, gated by a runtime preflight."""

import random
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from multiprocessing.util import Finalize
from time import perf_counter

import numpy as np

from phase_mppi.controllers.forward_reuse import candidate_step
from phase_mppi.controllers.rollouts import RolloutBatch
from phase_mppi.phases import ControllerSpec
from phase_mppi.phases.contracts import content_hash

MAX_CPU_WORKERS = 8
_process_worker = None


@dataclass(frozen=True)
class ProbeContacts:
    """Geom IDs from the matched live model, used only by a reference probe."""
    robot: frozenset
    bowl: frozenset
    fingers: tuple
    ignored: frozenset
    allowed: frozenset
    carrying: bool
    min_penetration: float

    def read(self, data):
        fingers = [False, False]
        unexpected = False
        moving = self.robot | (self.bowl if self.carrying else frozenset())
        for index in range(data.ncon):
            contact = data.contact[index]
            a, b = sorted((int(contact.geom1), int(contact.geom2)))
            if a in self.bowl or b in self.bowl:
                other = b if a in self.bowl else a
                for i, group in enumerate(self.fingers):
                    fingers[i] |= other in group
            if ((a in moving or b in moving)
                    and not (a in self.robot and b in self.robot)
                    and a not in self.ignored and b not in self.ignored
                    and (a, b) not in self.allowed
                    and contact.dist < -self.min_penetration):
                unexpected = True
        return unexpected, all(fingers)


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


def disable_candidate_cameras(env):
    """Skip RGB rendering inside a private rollout environment."""
    wrapper = env._require_single_env()
    simulator = env._get_robosuite_environment()
    for camera in wrapper.camera_name:
        simulator.modify_observable(camera, "enabled", False)
        simulator.modify_observable(camera, "active", False)
    wrapper.camera_name = []


def _predict_on_worker(worker, live, sequences, robot, rng, tolerance, check_snapshots,
                       reuse_forward=True, reuse_snapshot_decoding=False, probe=None, profile=False):
    """Evaluate a candidate batch using a full restore before each trajectory."""
    tick = perf_counter() if profile else 0.0
    worker_snapshot = _capture(worker)
    capture_s = perf_counter() - tick if profile else 0.0
    restore_s = steps_s = 0.0
    if worker_snapshot.runtime_state is None:
        raise RuntimeError("full controller/sensor snapshots are required for rollouts")
    previous_rng = random.getstate(), deepcopy(np.random.get_state())
    k, h = sequences.shape[:2]
    xyz, quat, qpos = np.empty((k, h, 3)), np.empty((k, h, 4)), np.empty((k, h, 2))
    lengths, failed, snapshots = np.zeros(k, dtype=int), np.zeros(k, dtype=bool), []
    evidence = {} if probe is None else {
        key: np.zeros((k, h), dtype=bool)
        for key in ("probe_contact", "probe_possession", "probe_success")}
    data = None if probe is None else worker._get_robosuite_environment().sim.data
    try:
        step_candidate = candidate_step(worker) if reuse_forward else worker.step
        if reuse_snapshot_decoding and not worker._require_single_env().camera_name:
            from phase_mppi.controllers.snapshot_decoding import prepare_restore
            restore_candidate = prepare_restore(live, absolute_tolerance=tolerance)
        else:
            restore_candidate = partial(_restore, snapshot=live, tolerance=tolerance)
        for index, sequence in enumerate(sequences):
            tick = perf_counter() if profile else 0.0
            restored = restore_candidate(worker)["robot_state"]
            if profile:
                restore_s += perf_counter() - tick
            np.testing.assert_allclose(restored["eef"]["pos"], robot[0], atol=tolerance, rtol=0)
            np.testing.assert_allclose(restored["eef"]["quat"], robot[1], atol=tolerance, rtol=0)
            if robot[2] is not None:
                np.testing.assert_allclose(restored["gripper"]["qpos"], robot[2], atol=tolerance, rtol=0)
            random.setstate(rng[0])
            np.random.set_state(deepcopy(rng[1]))
            tick = perf_counter() if profile else 0.0
            for step, action in enumerate(sequence):
                obs, _, terminated, truncated, info = step_candidate(action.copy())
                predicted = obs["robot_state"]
                xyz[index, step] = predicted["eef"]["pos"]
                quat[index, step] = predicted["eef"]["quat"]
                qpos[index, step] = predicted["gripper"]["qpos"]
                lengths[index] += 1
                if "is_success" not in info:
                    raise RuntimeError("native LIBERO success is missing from rollout step")
                if probe is not None:
                    contact, possession = probe.read(data)
                    evidence["probe_contact"][index, step] = contact
                    evidence["probe_possession"][index, step] = possession
                    evidence["probe_success"][index, step] = info["is_success"]
                if terminated or truncated or info["is_success"]:
                    failed[index] = bool((terminated or truncated) and not info["is_success"])
                    xyz[index, step+1:] = xyz[index, step]
                    quat[index, step+1:] = quat[index, step]
                    qpos[index, step+1:] = qpos[index, step]
                    break
            if profile:
                steps_s += perf_counter() - tick
            if check_snapshots:
                tick = perf_counter() if profile else 0.0
                snapshots.append(_fingerprint(_capture(worker)))
                if profile:
                    capture_s += perf_counter() - tick
    finally:
        try:
            tick = perf_counter() if profile else 0.0
            _restore(worker, worker_snapshot, tolerance)
            if profile:
                restore_s += perf_counter() - tick
        finally:
            random.setstate(previous_rng[0])
            np.random.set_state(previous_rng[1])
    elapsed = ((capture_s, restore_s, steps_s),) if profile else ()
    return RolloutBatch(xyz, "mujoco", quat, qpos, lengths, failed,
                        worker_elapsed_s=elapsed, **evidence), snapshots


def _open_process_worker(config, controller, init_state_idx, seed, camera_free):
    from phase_mppi.environment.nominal import reset_fixed
    from robometer_mppi.libero.environment import LiberoEnvironment

    global _process_worker
    worker = LiberoEnvironment(config).open()
    Finalize(None, worker.close, exitpriority=10)
    reset_fixed(worker, init_state_idx, seed)
    if _spec(worker) != controller:
        raise ValueError("live and private environment controller configurations must match")
    if camera_free:
        disable_candidate_cameras(worker)
    _process_worker = worker


def _predict_in_process(args):
    return _predict_on_worker(_process_worker, *args)


class _NativeRollouts:
    """Common validation and live-state isolation for native prediction."""

    def __init__(self, live_env, tolerance):
        if not np.isfinite(tolerance) or not 0 < tolerance <= 1e-7:
            raise ValueError("rollout isolation tolerance must be positive and at most 1e-7")
        self.live, self.tolerance = live_env, tolerance
        self._validated_episode = None
        self.timing = None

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

    def probe_reference(self, state, actions, contacts):
        if self._validated_episode != self._episode(state):
            raise RuntimeError("run LiberoRollouts.preflight for this episode/reset first")
        return self._predict(state, np.asarray(actions)[None], probe=contacts)[0]

    def _predict(self, state, sequences, *, check_snapshots=False, probe=None):
        self._episode(state)
        sequences = np.asarray(sequences, dtype=float)
        low, high = np.array(state.controller.low), np.array(state.controller.high)
        if (sequences.ndim != 3 or sequences.shape[-1] != 7 or min(sequences.shape[:2]) < 1
                or not np.all(np.isfinite(sequences))
                or np.any(sequences < low) or np.any(sequences > high)):
            raise ValueError("simulator candidates must have shape (K,H,7) within action bounds")
        tick = perf_counter() if self.timing is not None else 0.0
        rng = random.getstate(), deepcopy(np.random.get_state())
        live = _capture(self.live)
        if live.runtime_state is None:
            raise RuntimeError("full controller/sensor snapshots are required for rollouts")
        before = _fingerprint(live)
        if self.timing is not None:
            self.timing["snapshot_parent_s"] += perf_counter() - tick
        robot = state.ee_pose.xyz, state.ee_pose.quat_xyzw, state.gripper_qpos
        try:
            tick = perf_counter() if self.timing is not None else 0.0
            if probe is not None:
                result = self._roll_batch(live, sequences, robot, rng, check_snapshots, probe=probe)
            else:
                result = self._roll_batch(live, sequences, robot, rng, check_snapshots)
            if self.timing is not None:
                self.timing["worker_batch_wall_s"] += perf_counter() - tick
                for capture, restore, steps in result[0].worker_elapsed_s:
                    self.timing["worker_capture_elapsed_sum_s"] += capture
                    self.timing["worker_restore_elapsed_sum_s"] += restore
                    self.timing["worker_steps_elapsed_sum_s"] += steps
            return result
        except Exception:
            self._validated_episode = None
            raise
        finally:
            tick = perf_counter() if self.timing is not None else 0.0
            random.setstate(rng[0])
            np.random.set_state(rng[1])
            after = _fingerprint(_capture(self.live))
            if self.timing is not None:
                self.timing["snapshot_parent_s"] += perf_counter() - tick
            if after != before:
                self._validated_episode = None
                raise RuntimeError("candidate evaluation changed the live simulator or host RNG")


class LiberoRollouts(_NativeRollouts):
    """Run candidate trajectories serially in one private simulator."""

    def __init__(self, live_env, worker_env, *, tolerance=1e-7, reuse_forward=True,
                 reuse_snapshot_decoding=False):
        if (live_env is worker_env or live_env._get_robosuite_environment().sim
                is worker_env._get_robosuite_environment().sim):
            raise ValueError("candidate rollouts require a separate private simulator")
        if (live_env.config != worker_env.config or _spec(live_env) != _spec(worker_env)):
            raise ValueError("live and private environment task/controller configurations must match")
        super().__init__(live_env, tolerance)
        self.worker = worker_env
        self.reuse_forward = reuse_forward
        self.reuse_snapshot_decoding = reuse_snapshot_decoding

    def _roll_batch(self, live, sequences, robot, rng, check_snapshots, *, probe=None):
        return _predict_on_worker(self.worker, live, sequences, robot, rng, self.tolerance,
                                  check_snapshots, self.reuse_forward, self.reuse_snapshot_decoding,
                                  probe, self.timing is not None)


class ParallelLiberoRollouts(_NativeRollouts):
    """Reuse isolated simulator processes and return their results in candidate order."""

    def __init__(self, live_env, case, workers, *, camera_free=False, tolerance=1e-7,
                 reuse_forward=True, reuse_snapshot_decoding=False):
        if type(workers) is not int or not 2 <= workers <= MAX_CPU_WORKERS:
            raise ValueError(f"parallel prediction needs 2 to {MAX_CPU_WORKERS} workers")
        super().__init__(live_env, tolerance)
        self.workers = workers
        self.reuse_forward = reuse_forward
        self.reuse_snapshot_decoding = reuse_snapshot_decoding
        self.pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn"), initializer=_open_process_worker,
            initargs=(live_env.config, _spec(live_env), case.init_state_idx, case.seed, camera_free))

    def _roll_batch(self, live, sequences, robot, rng, check_snapshots, *, probe=None):
        chunks = np.array_split(sequences, min(self.workers, len(sequences)))
        tasks = ((live, chunk, robot, rng, self.tolerance, check_snapshots, self.reuse_forward,
                  self.reuse_snapshot_decoding, probe, self.timing is not None) for chunk in chunks)
        batches, fingerprints = zip(*self.pool.map(_predict_in_process, tasks))
        return RolloutBatch.join(batches), [item for group in fingerprints for item in group]

    def close(self):
        self.pool.shutdown(cancel_futures=True)
