"""Exercise private-environment/RNG isolation; these are not MuJoCo acceptance runs."""

import random
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from phase_fixtures import observation
from phase_mppi.controllers import LiberoRollouts
from phase_mppi.controllers import simulator


class Environment:
    def __init__(self):
        self.config = SimpleNamespace(task_id=0, suite="libero_spatial")
        self.base = SimpleNamespace(sim=object())
        self.position = np.array(observation().ee_pose.xyz)
        self.clock = 0
        self.sensor_memory = 0
        self.fail_step = False

    def _get_robosuite_environment(self):
        return self.base

    def obs(self):
        return {"robot_state": {"eef": {"pos": self.position.copy(), "quat": (0, 0, 0, 1)},
                                "gripper": {"qpos": (0.04, -0.04)}}}

    def step(self, action):
        self.clock += 1
        self.sensor_memory += 1
        self.position += np.asarray(action)[:3]*.05
        self.position[0] += (random.random()+np.random.random()+self.sensor_memory)*1e-4
        if self.fail_step:
            raise RuntimeError("native step failed")
        return self.obs(), 0, False, False, {"is_success": False}


def capture(env):
    return SimpleNamespace(mujoco_state=np.r_[env.clock, env.position], timestep=env.clock,
        elapsed_time=env.clock/20, done=False, runtime_state={"sensor_memory": env.sensor_memory})


def restore(env, snapshot, tolerance):
    env.clock = snapshot.timestep
    env.position = snapshot.mujoco_state[1:].copy()
    env.sensor_memory = snapshot.runtime_state["sensor_memory"]
    return env.obs()


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setattr(simulator, "_capture", capture)
    monkeypatch.setattr(simulator, "_restore", restore)
    monkeypatch.setattr(simulator, "_spec", lambda env: observation().controller)
    return Environment(), Environment()


def test_private_predictions_require_preflight_and_preserve_full_state_and_host_rng(runtime):
    live, worker = runtime
    state, actions = observation(), np.zeros((3, 7))
    backend = LiberoRollouts(live, worker)
    with pytest.raises(RuntimeError, match="preflight"):
        backend(state, actions[None])
    before_live = simulator._fingerprint(capture(live))
    before_worker = simulator._fingerprint(capture(worker))
    python_rng, numpy_rng = random.getstate(), deepcopy(np.random.get_state())
    report = backend.preflight(state, actions)
    assert report["passed"] and report["simulator_steps"] == 12
    batch = backend(state, np.stack([actions, actions]))
    assert batch.backend == "mujoco" and batch.lengths.tolist() == [3, 3]
    assert not batch.exact_collision_checked.any()
    np.testing.assert_array_equal(batch.ee_xyz[0], batch.ee_xyz[1])
    assert simulator._fingerprint(capture(live)) == before_live
    assert simulator._fingerprint(capture(worker)) == before_worker
    assert random.getstate() == python_rng
    after_rng = np.random.get_state()
    np.testing.assert_array_equal(after_rng[1], numpy_rng[1])
    assert (after_rng[0], *after_rng[2:]) == (numpy_rng[0], *numpy_rng[2:])


def test_native_step_errors_still_restore_private_state_and_rng(runtime):
    live, worker = runtime
    backend = LiberoRollouts(live, worker)
    state, actions = observation(), np.zeros((3, 7))
    backend.preflight(state, actions)
    before = simulator._fingerprint(capture(worker))
    worker.fail_step = True
    with pytest.raises(RuntimeError, match="native step failed"):
        backend(state, actions[None])
    assert simulator._fingerprint(capture(worker)) == before
    assert live.clock == 0


def test_shared_simulator_and_incomplete_restore_are_rejected(runtime, monkeypatch):
    live, worker = runtime
    with pytest.raises(ValueError, match="separate"):
        LiberoRollouts(live, live)
    def incomplete(env, snapshot, tolerance):
        retained_memory = env.sensor_memory
        result = restore(env, snapshot, tolerance)
        env.sensor_memory = retained_memory
        return result

    monkeypatch.setattr(simulator, "_restore", incomplete)
    backend = LiberoRollouts(live, worker)
    with pytest.raises((AssertionError, RuntimeError)):
        backend.preflight(observation(), np.zeros((3, 7)))
    with pytest.raises(RuntimeError, match="preflight"):
        backend(observation(), np.zeros((1, 3, 7)))


def test_parallel_batches_keep_candidate_order_and_use_the_same_snapshot(runtime, monkeypatch):
    live, worker = runtime

    class FakePool:
        def __init__(self, max_workers, **options):
            self.workers = [Environment() for _ in range(max_workers)]
            self.closed = False

        def map(self, function, tasks):
            tasks = list(tasks)
            self.sizes = [len(task[1]) for task in tasks]
            for env, args in zip(self.workers, tasks):
                yield simulator._predict_on_worker(env, *args)

        def shutdown(self, *, cancel_futures):
            self.closed = cancel_futures

    monkeypatch.setattr(simulator, "ProcessPoolExecutor", FakePool)
    state, prefix = observation(), np.zeros((3, 7))
    serial = LiberoRollouts(live, worker)
    parallel = simulator.ParallelLiberoRollouts(live, state.case, workers=2)
    serial.preflight(state, prefix)
    parallel.preflight(state, prefix)
    candidates = np.broadcast_to(prefix, (5, 3, 7)).copy()
    candidates[:, :, 0] = np.arange(5)[:, None] * .03
    expected, actual = serial(state, candidates), parallel(state, candidates)
    for field in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos", "lengths", "failed"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert parallel.pool.sizes == [3, 2] and live.clock == 0
    parallel.close()
    assert parallel.pool.closed
