"""Paired evaluator and MPPI rollout isolation in a live LIBERO simulator.

Skipped without the robotics runtime or the Git LFS nominal trajectories.
"""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("robosuite")
pytest.importorskip("libero.libero")
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.environment.cases import reset_case, snapshot_hash  # noqa: E402
from phase_mppi.evaluation.ledger import (  # noqa: E402
    REPO, VariantManifest, compare_ledgers, load_evaluation_config,
)
from phase_mppi.evaluation.methods import FreshVLA, NominalReplay  # noqa: E402
from phase_mppi.evaluation.runner import evaluate, open_task_env  # noqa: E402

CONFIG = load_evaluation_config()
RUN = REPO / "data/nominal" / CONFIG.nominal_run_id
TRAJECTORY = RUN / "task00_init000_seed0/trajectory.npz"
if not TRAJECTORY.exists() or TRAJECTORY.read_bytes().startswith(b"version https://git-lfs"):
    pytest.skip("nominal trajectories are not downloaded (Git LFS)", allow_module_level=True)

CASES = [CaseKey(0, 0, 0), CaseKey(0, 0, 0, "coordinated_layout/y-0.05"),
         CaseKey(0, 0, 0, "object_only/x+0.05"), CaseKey(0, 1, 0, "coordinated_layout/y-0.05")]


class RecordedChunks:
    """Stands in for the frozen OFT policy: returns its recorded chunks in order."""

    def __init__(self, episode):
        self.chunks = np.load(episode / "policy_chunks.npz")["actions"]
        self.calls = 0

    def predict_action_chunk(self, agent, wrist, proprio, instruction):
        chunk = self.chunks[self.calls % len(self.chunks)]
        self.calls += 1
        return type("Chunk", (), dict(actions=chunk))()


@pytest.fixture(scope="module")
def env():
    environment = open_task_env(0, CONFIG.nominal_run_id)
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def manifest():
    return VariantManifest(CONFIG.variant_manifest)


def run(env, manifest, methods, cases=CASES):
    return evaluate(methods, cases, manifest, config=CONFIG, open_env=lambda task: Shared(env))


class Shared:
    """Lend the module's env to the runner without letting it close it."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        return getattr(self._env, name)

    def close(self):
        pass


def test_paired_run_is_reproducible_from_the_frozen_manifest(env, manifest):
    first = run(env, manifest, [NominalReplay(CONFIG.nominal_run_id)])
    status = {r["variant_id"] + str(r["case"]["init_state_idx"]): r["status"] for r in first}
    assert status["nominal0"] == "success"
    assert status["object_only/x+0.050"] == "invalid_case"
    completed = [r for r in first if r["status"] in ("success", "failure")]
    assert len(completed) == 3 and all(r["reset_match"] == "hash" for r in completed)
    assert all(r["reset_hash"] == manifest.row(CaseKey(**r["case"]))["reset_hash"]
               for r in completed)
    # A different case in between must not leak into the repeat.
    reset_case(env, CaseKey(0, 2, 0, "goal_only/x-0.05"))
    env.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))
    second = run(env, manifest, [NominalReplay(CONFIG.nominal_run_id)], CASES[::-1])
    assert compare_ledgers(first, second) == []


@pytest.mark.parametrize("case", [CASES[0], CASES[3]], ids=lambda c: c.variant_id)
def test_fresh_vla_path_matches_nominal_replay(env, manifest, case):
    # The recorded chunks reproduce the recorded actions while the episode lasts.
    policy = RecordedChunks(RUN / f"task00_init{case.init_state_idx:03d}_seed0")
    [vla] = run(env, manifest, [FreshVLA(policy, dict(source="recorded chunks"))], [case])
    [replay] = run(env, manifest, [NominalReplay(CONFIG.nominal_run_id)], [case])
    assert vla["status"] == replay["status"] == "success"
    assert (vla["steps"], vla["final_state_hash"]) == (replay["steps"], replay["final_state_hash"])
    assert policy.calls == -(-vla["steps"] // 8) and vla["timings_s"]["inference"] > 0


def test_candidate_rollouts_leave_the_live_episode_unchanged(env):
    """Strict isolation and order tests for the MPPI worker on a shifted scene."""
    from phase_mppi.controllers import LiberoRollouts

    worker = open_task_env(0, CONFIG.nominal_run_id)
    try:
        reset_case(worker, CaseKey(0, 1, 0))          # deliberately a different start
        case = CaseKey(0, 0, 0, "coordinated_layout/y-0.05")
        _, world, _ = reset_case(env, case)
        nominal = np.load(TRAJECTORY)["actions"]
        rollouts = LiberoRollouts(env, worker)
        assert rollouts.preflight(world, nominal[:3])["passed"]
        rng = np.random.default_rng(0)
        h, k = 6, 4
        sequences = np.repeat(nominal[None, :h], k, axis=0)
        low, high = np.array(world.controller.low), np.array(world.controller.high)
        sequences[1:, :, :3] += rng.normal(0, 0.2, (k - 1, h, 3))
        sequences = np.clip(sequences, low, high)
        before = snapshot_hash(env)[0]
        batch = rollouts(world, sequences)
        reverse = rollouts(world, sequences[::-1])
        assert snapshot_hash(env)[0] == before == world.reset_hash
        for name in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos"):
            np.testing.assert_allclose(getattr(batch, name), getattr(reverse, name)[::-1],
                                       atol=1e-7, rtol=0)
        assert len({tuple(np.round(x[-1], 6)) for x in batch.ee_xyz}) == k
        # The prediction equals what really happens when the live env executes it.
        executed = []
        for action in sequences[2]:
            obs, *_ = env.step(action.copy())
            executed.append(obs["robot_state"]["eef"]["pos"])
        np.testing.assert_allclose(batch.ee_xyz[2], executed, atol=1e-7, rtol=0)
    finally:
        worker.close()
