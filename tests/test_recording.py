from types import SimpleNamespace

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla import recording
from phase_mppi.vla.trajectory import load_trajectory


class FakeEnvironment:
    def __init__(self, fail_at=None, success_at=3):
        self.config = SimpleNamespace(fps=20)
        self.task_description = "put bowl on plate"
        self.n, self.fail_at, self.success_at = 0, fail_at, success_at
        self.drift = 0.0

    def step(self, action):
        if self.n + 1 == self.fail_at:
            raise RuntimeError("simulator error")
        self.n += 1
        success = self.n == self.success_at
        return {}, 0, success, False, dict(is_success=success)

    def agent_frame(self, obs):
        return np.full((4, 4, 3), self.n, dtype=np.uint8)

    wrist_frame = agent_frame

    def proprioception(self, obs):
        return np.zeros(8)


class FakePolicy:
    def __init__(self):
        self.calls = 0

    def predict_action_chunk(self, *args):
        self.calls += 1
        actions = np.zeros((8, 7))
        actions[:, 0] = self.calls / 100
        return SimpleNamespace(actions=actions, raw_actions=actions.copy(), inference_seconds=0.1)


def fake_state(env, *args):
    return dict(ee_xyz=np.full(3, env.n / 100 + (env.drift if env.n else 0)),
                ee_quat_xyzw=np.array([0, 0, 0, 1]), joint_pos=np.zeros(7),
                joint_vel=np.zeros(7), gripper_qpos=np.zeros(2), gripper_qvel=np.zeros(2),
                proprio=np.zeros(8), object_poses_wxyz=np.array([[0, 0, 0, 1, 0, 0, 0]]),
                time_s=env.n / 20, success=env.n == env.success_at,
                sim_state=np.array([env.n], dtype=float), grasped=False, contact_count=0)


@pytest.fixture
def fake_backend(monkeypatch):
    def reset(env, *args):
        env.n = 0
        return {}, SimpleNamespace()

    import imageio.v2 as imageio

    class Writer:
        def append_data(self, frame):
            pass

        def close(self):
            pass

    class Archive:
        def __init__(self, env, output, serializer):
            self.output, self.count = output, 0

        def capture(self, env, state_index):
            assert state_index == self.count
            self.count += 1

        def close(self):
            (self.output / "test_scene.json").write_text("{}")
            return dict(state_count=self.count, files=["test_scene.json"])

    monkeypatch.setattr(imageio, "get_writer", lambda *a, **k: Writer())
    monkeypatch.setattr(recording, "reset_fixed", reset)
    monkeypatch.setattr(recording, "read_state", fake_state)
    monkeypatch.setattr(recording, "scene_roles", lambda env: dict(
        bodies={"bowl": "bowl_body"}, goal_state=[["on", "bowl", "plate"]]))
    monkeypatch.setattr(recording, "action_metadata", lambda env: dict(low=[-1]*7, high=[1]*7))
    monkeypatch.setattr(recording, "SceneArchive", Archive)
    monkeypatch.setattr(recording, "save_snapshot", lambda p, s: p.write_bytes(b"snapshot"))
    monkeypatch.setattr(recording, "restore_snapshot", lambda env, p: reset(env)[0])


def test_recording_alignment_and_new_episode_buffer(tmp_path, fake_backend):
    env, policy = FakeEnvironment(), FakePolicy()
    for index in range(2):
        output = tmp_path / str(index)
        summary = recording.run_vla(env, policy, CaseKey(0, index, 0), output,
                                    save_camera_arrays=True)
        trace = load_trajectory(output)
        assert summary["success"] and summary["steps"] == 3
        np.testing.assert_array_equal(trace.arrays["chunk_cursor"], [0, 1, 2])
        assert trace.arrays["agent_frames"].shape == (4, 4, 4, 3)
        assert trace.arrays["agent_frames"][0, 0, 0, 0] == 0
        assert trace.arrays["agent_frames"][-1, 0, 0, 0] == 3
        assert trace.arrays["actions"][0, 0] == (index + 1) / 100
        assert trace.metadata["scene_archive"]["state_count"] == 4
    assert policy.calls == 2  # No leftover chunk from the previous episode.


def test_runtime_error_preserves_partial_trace_and_propagates(tmp_path, fake_backend):
    output = tmp_path / "partial"
    with pytest.raises(RuntimeError, match="simulator error"):
        recording.run_vla(FakeEnvironment(fail_at=2), FakePolicy(), CaseKey(0, 0, 0), output)
    trace = load_trajectory(output)
    assert trace.metadata["status"] == "runtime_error"
    assert trace.arrays["actions"].shape == (1, 7)
    assert trace.arrays["ee_xyz"].shape == (2, 3)
    assert "simulator error" in (output / "error.txt").read_text()


def test_multichunk_and_step_cap_are_exact(tmp_path, fake_backend):
    output = tmp_path / "capped"
    policy = FakePolicy()
    summary = recording.run_vla(FakeEnvironment(success_at=99), policy,
                                CaseKey(0, 0, 0), output, max_steps=10)
    trace = load_trajectory(output)
    assert not summary["success"] and summary["steps"] == 10 and policy.calls == 2
    np.testing.assert_array_equal(trace.arrays["chunk_cursor"], [0,1,2,3,4,5,6,7,0,1])
    assert np.count_nonzero(trace.arrays["inference_seconds"]) == 2
    with np.load(output / "policy_chunks.npz", allow_pickle=False) as chunks:
        assert chunks["actions"].shape == (2, 8, 7)  # Includes unexecuted suffix.
        np.testing.assert_array_equal(chunks["state_index"], [0, 8])


@pytest.mark.parametrize("drift,passed", [(0.0, True), (0.0029, True), (0.0031, False)])
def test_replay_tolerance_is_per_coordinate(tmp_path, fake_backend, drift, passed):
    output = tmp_path / "episode"
    env = FakeEnvironment()
    recording.run_vla(env, FakePolicy(), CaseKey(0, 0, 0), output)
    env.drift = drift
    report = recording.verify_replay(env, output)
    assert report["passed"] is passed
    assert report["actions_equal"] and report["official_success"]
    assert report["max_euclidean_error_m"] == pytest.approx(drift * np.sqrt(3))


def test_early_replay_termination_does_not_pass(tmp_path, fake_backend):
    output = tmp_path / "episode"
    env = FakeEnvironment()
    recording.run_vla(env, FakePolicy(), CaseKey(0, 0, 0), output)
    env.success_at = 2
    report = recording.verify_replay(env, output)
    assert not report["passed"] and not report["actions_equal"]


def test_snapshot_restores_python_and_numpy_rng_without_pickle(tmp_path, monkeypatch):
    import random
    import task0_trial.state as legacy
    from robometer_mppi.libero.state import LiberoState

    random.seed(41)
    np.random.seed(42)
    snapshot = LiberoState(np.arange(5, dtype=float), runtime_state={"key": [1, 2]})
    path = tmp_path / "snapshot.npz"
    # Use the actual writer, not the recording-fixture stub.
    recording.save_snapshot(path, snapshot)
    expected = (random.random(), np.random.random())
    restored = []
    monkeypatch.setattr(legacy, "restore_state", lambda env, state, **kw:
                        restored.append(state) or {"ok": True})
    assert recording.restore_snapshot(None, path) == {"ok": True}
    assert (random.random(), np.random.random()) == expected
    np.testing.assert_array_equal(restored[0].mujoco_state, snapshot.mujoco_state)
    assert restored[0].runtime_state == snapshot.runtime_state


def test_missing_scene_sidecar_is_detected(tmp_path, fake_backend):
    output = tmp_path / "episode"
    recording.run_vla(FakeEnvironment(), FakePolicy(), CaseKey(0, 0, 0), output)
    (output / "test_scene.json").write_text('{"modified":true}')
    with pytest.raises(ValueError, match="artifact checksum"):
        load_trajectory(output)


def test_indexed_runtime_state_restore_uses_requested_state(tmp_path, fake_backend, monkeypatch):
    import gzip
    import json
    from phase_mppi.vla.trajectory import sha256_file

    env = FakeEnvironment()
    output = tmp_path / "episode"
    recording.run_vla(env, FakePolicy(), CaseKey(0, 0, 0), output)
    snapshots = output / "runtime_states.jsonl.gz"
    with gzip.open(snapshots, "wt", encoding="utf-8") as stream:
        for t in range(4):
            stream.write(json.dumps(dict(state_index=t, mujoco_state=[t],
                                         metadata=dict(timestep=t))) + "\n")
    metadata = json.loads((output / "metadata.json").read_text())
    metadata["artifact_sha256"][snapshots.name] = sha256_file(snapshots)
    (output / "metadata.json").write_text(json.dumps(metadata))
    monkeypatch.setattr(recording, "_restore_parts", lambda env, physics, metadata:
                        (physics.tolist(), metadata["timestep"]))
    assert recording.restore_recorded_state(env, output, 2) == ([2], 2)
    assert recording.restore_recorded_state(env, output, 3) == ([3], 3)  # Final state T.
    with pytest.raises(IndexError):
        recording.restore_recorded_state(env, output, 4)

