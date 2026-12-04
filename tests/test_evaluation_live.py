"""Paired evaluator and MPPI rollout isolation in a live LIBERO simulator.

Skipped without the robotics runtime or the Git LFS nominal trajectories.
"""

import os
import sys
from dataclasses import replace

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


def test_full_space_and_adaptive_share_a_shifted_reset_but_sample_different_axes(manifest):
    from phase_mppi.controllers.simulator import disable_candidate_cameras
    from phase_mppi.evaluation.mppi_method import FullSpaceMPPI, PhaseAdaptiveMPPI

    def open_state_only(task):
        environment = open_task_env(task, CONFIG.nominal_run_id)
        environment._require_single_env()._ensure_env()
        disable_candidate_cameras(environment)
        return environment

    case = CaseKey(0, 0, 0, "coordinated_layout/x+0.10")
    settings = dict(config_path=REPO / "configs/mppi/six-axis-k32-h5.json",
                    samples=4, horizon=2, camera_free_worker=True)
    methods = [cls(CONFIG.nominal_run_id, **settings) for cls in (PhaseAdaptiveMPPI, FullSpaceMPPI)]
    adaptive, full = evaluate(methods, [case], manifest,
                              config=replace(CONFIG, episode_cap=1),
                              open_env=open_state_only)
    assert adaptive["reset_hash"] == full["reset_hash"] and full["reset_hash"] is not None
    assert adaptive["method_case"] == full["method_case"]
    assert adaptive["steps"] == full["steps"] == 1
    assert all(row["counters"]["simulated_steps"] > 0 for row in (adaptive, full))
    assert adaptive["planning"]["sampled_coordinates"] == ["dx", "dy"]
    assert full["planning"]["sampled_coordinates"] == ["dx", "dy", "dz", "drot_x", "drot_y", "drot_z"]


def test_reference_probe_matches_native_anchor_and_preserves_live_state(env):
    from phase_mppi.controllers.simulator import LiberoRollouts, ProbeContacts

    worker = open_task_env(0, CONFIG.nominal_run_id)
    try:
        case = CaseKey(0, 0, 0)
        reset_case(worker, case)
        _, world, _ = reset_case(env, case)
        backend = LiberoRollouts(env, worker)
        actions = np.load(TRAJECTORY)["actions"][:3]
        backend.preflight(world, actions)
        before = snapshot_hash(env)[0], snapshot_hash(worker)[0]
        contacts = ProbeContacts(frozenset(), frozenset(), (frozenset(), frozenset()),
                                 frozenset(), frozenset(), False, 0.001)
        probe = backend.probe_reference(world, actions, contacts)
        anchor = backend(world, actions[None])
        for name in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos", "lengths", "failed"):
            np.testing.assert_array_equal(getattr(probe, name), getattr(anchor, name))
        assert not probe.probe_contact.any()
        assert (snapshot_hash(env)[0], snapshot_hash(worker)[0]) == before
    finally:
        worker.close()


def test_disabled_selective_mode_reproduces_existing_mppi(manifest, tmp_path):
    import json
    from dataclasses import replace

    from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI
    from phase_mppi.evaluation.selective_method import DEFAULT_GATE_CONFIG, SelectivePhaseAdaptiveMPPI

    data = json.loads(DEFAULT_GATE_CONFIG.read_text(encoding="utf-8"))
    data["enabled"] = False
    path = tmp_path / "disabled.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    options = dict(samples=2, horizon=3, camera_free_worker=True)
    baseline = PhaseAdaptiveMPPI(CONFIG.nominal_run_id, **options)
    disabled = SelectivePhaseAdaptiveMPPI(CONFIG.nominal_run_id, gate_config_path=path,
                                          profile_timing=True, **options)
    # Start each comparison with an independently opened wrapper as well as a
    # fixed case reset, so preceding trials cannot contribute sensor history.
    config = replace(CONFIG, episode_cap=4)
    [a] = evaluate([baseline], [CASES[0]], manifest, config=config)
    [b] = evaluate([disabled], [CASES[0]], manifest, config=config)
    assert a["end_reason"] == b["end_reason"] == "episode_cap"
    assert compare_ledgers([a], [dict(b, method=a["method"])]) == []
    assert a["counters"] == b["counters"] and a["planning"] == b["planning"]
    assert "selective" not in b
    profile = b["performance"]
    assert profile["snapshot_parent_s"] > 0 and profile["worker_restore_elapsed_sum_s"] > 0
    assert profile["candidate_cost_s"] > 0
    assert profile["live_observation_s"] + profile["fsm_alignment_s"] == pytest.approx(b["timings_s"]["fsm"])


def test_snapshot_decoding_matches_camera_free_stock_rollouts():
    from phase_mppi.controllers.simulator import LiberoRollouts, disable_candidate_cameras

    case = CaseKey(0, 0, 0, "coordinated_layout/x+0.10")
    live = open_task_env(0, CONFIG.nominal_run_id)
    worker = open_task_env(0, CONFIG.nominal_run_id)
    try:
        for environment in (live, worker):
            environment._require_single_env()._ensure_env()
            disable_candidate_cameras(environment)
        reset_case(worker, CaseKey(0, 1, 0))
        _, world, _ = reset_case(live, case)
        with np.load(TRAJECTORY, allow_pickle=False) as data:
            prefix = data["actions"][:6]
        sequences = np.stack((prefix, prefix.copy(), prefix.copy()))
        sequences[1:, :, 0] += np.array([.02, -.03])[:, None]
        sequences = np.clip(sequences, world.controller.low, world.controller.high)
        stock = LiberoRollouts(live, worker)
        cached = LiberoRollouts(live, worker, reuse_snapshot_decoding=True)
        assert stock.preflight(world, prefix) == cached.preflight(world, prefix)
        expected, before = stock._predict(world, sequences, check_snapshots=True)
        actual, after = cached._predict(world, sequences[::-1], check_snapshots=True)
        assert before == after[::-1]
        for field in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos", "lengths", "failed",
                      "exact_collision_checked"):
            assert getattr(expected, field).tobytes() == getattr(actual, field)[::-1].tobytes()
    finally:
        worker.close()
        live.close()


@pytest.mark.parametrize("task_id,variant,camera_free", [
    (0, "coordinated_layout/x+0.10", False),
    (7, "goal_only/x+0.05", True),
])
def test_forward_reuse_matches_stock_candidates(task_id, variant, camera_free):
    from cProfile import Profile

    from phase_mppi.controllers.forward_reuse import _validated_runtime, candidate_step
    from phase_mppi.controllers.simulator import LiberoRollouts, disable_candidate_cameras
    from phase_mppi.environment.cases import read_world_state

    if not _validated_runtime():
        pytest.skip("forward reuse requires the pinned LIBERO-Spatial simulator")
    case = CaseKey(task_id, 0, 0, variant)
    trace = REPO / "data/evaluation/libero-spatial-108/traces/phase_adaptive_mppi" / (
        f"task{task_id:02d}_init000_seed0_{variant.replace('/', '_')}.npz")
    with np.load(trace, allow_pickle=False) as data:
        actions, phases = data["actions"], data["action_phase"]
    live = open_task_env(task_id, CONFIG.nominal_run_id)
    worker = open_task_env(task_id, CONFIG.nominal_run_id)
    try:
        if camera_free:
            for environment in (live, worker):
                environment._require_single_env()._ensure_env()
                disable_candidate_cameras(environment)
        reset_case(worker, case)
        _, state, _ = reset_case(live, case)
        assert candidate_step(worker) != worker.step
        native = LiberoRollouts(live, worker, reuse_forward=False)
        fast = LiberoRollouts(live, worker)
        assert native.preflight(state, actions[:3]) == fast.preflight(state, actions[:3])

        place = int(np.flatnonzero(phases == "PLACE")[0])
        ticks = {0, place, len(actions) - 2}
        for index, action in enumerate(actions):
            if index in ticks:
                prefix = actions[index:index + 5]
                if len(prefix) < 5:
                    prefix = np.concatenate((prefix, np.repeat(prefix[-1:], 5 - len(prefix), 0)))
                sequences = np.stack((prefix, prefix.copy()))
                sequences[1, 0, 0] = np.clip(sequences[1, 0, 0] + .02,
                                             state.controller.low[0], state.controller.high[0])
                if index == 0:
                    with Profile() as stock_profile:
                        stock, snapshots = native._predict(state, sequences, check_snapshots=True)
                    with Profile() as reuse_profile:
                        reused, reverse = fast._predict(state, sequences[::-1], check_snapshots=True)
                    forwards = [sum(entry.callcount for entry in profile.getstats()
                                    if "mujoco._functions.mj_forward" in str(entry.code))
                                for profile in (stock_profile, reuse_profile)]
                    base = worker._get_robosuite_environment()
                    substeps = int(base.control_timestep / base.model_timestep)
                    assert forwards[0] - forwards[1] == substeps * stock.lengths.sum()
                else:
                    stock, snapshots = native._predict(state, sequences, check_snapshots=True)
                    reused, reverse = fast._predict(state, sequences[::-1], check_snapshots=True)
                assert snapshots == reverse[::-1]
                for field in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos", "lengths", "failed",
                              "exact_collision_checked"):
                    expected, actual = getattr(stock, field), getattr(reused, field)[::-1]
                    assert (expected.shape, expected.dtype) == (actual.shape, actual.dtype)
                    assert expected.tobytes() == actual.tobytes(), (index, field)
                if index == max(ticks):
                    assert stock.lengths[0] == 2
                    break
            obs, _, terminated, truncated, _ = live.step(action)
            assert not (terminated or truncated)
            if index + 1 in ticks:
                state = read_world_state(live, obs, case, state.reset_hash)
    finally:
        live.close()
        worker.close()


def test_elapsed_reference_method_indexes_recorded_actions_by_real_phase_steps(manifest):
    from phase_mppi.evaluation.mppi_method import (
        ElapsedReferencePhaseAdaptiveMPPI, PhaseAdaptiveMPPI,
    )

    options = dict(samples=2, horizon=3, camera_free_worker=True)
    baseline = PhaseAdaptiveMPPI(CONFIG.nominal_run_id, **options)
    method = ElapsedReferencePhaseAdaptiveMPPI(CONFIG.nominal_run_id, **options)
    assert method.identity() == dict(baseline.identity(), name=method.name,
                                     reference_index="elapsed_steps")
    assert "reference_index" not in baseline.identity()
    case = CaseKey(0, 0, 0, "coordinated_layout/x+0.10")
    [row] = evaluate([method], [case], manifest, config=replace(CONFIG, episode_cap=12))
    steps = row["reference_alignment_steps"]
    assert row["end_reason"] == "episode_cap" and len(steps) == row["steps"] == 12
    assert [s["step"] for s in steps] == list(range(12))
    for s in steps:
        if s["segment"] is None or s["entry_index"] is None:
            continue
        start, stop = s["segment"]
        assert s["reference_index"] == min(start + s["elapsed_phase_steps"], stop)
        assert start <= s["progress_reference_index"] <= stop
    assert any(s["warm_start_used"] for s in steps)
    summary = row["reference_alignment"]
    assert summary["steps"] == 12 and summary["occurrences"][0]["first_step"] == 0
    assert sum(o["steps"] for o in summary["occurrences"]) == 12
