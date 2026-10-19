import json

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.trajectory import load_nominal, load_trajectory, save_trajectory


def fixture_trace(t=3):
    states = t + 1
    arrays = dict(actions=np.zeros((t, 7)), raw_actions=np.zeros((t, 7)),
                  chunk_id=np.zeros(t, dtype=int), chunk_cursor=np.arange(t),
                  inference_seconds=np.zeros(t), ee_xyz=np.zeros((states, 3)),
                  ee_quat_xyzw=np.tile([0, 0, 0, 1], (states, 1)),
                  joint_pos=np.zeros((states, 7)), joint_vel=np.zeros((states, 7)),
                  gripper_qpos=np.zeros((states, 2)), gripper_qvel=np.zeros((states, 2)),
                  proprio=np.zeros((states, 8)),
                  object_poses_wxyz=np.tile([[[0, 0, 0, 1, 0, 0, 0]]], (states, 1, 1)),
                  time_s=np.arange(states) / 20, success=np.array([False] * t + [True]),
                  sim_state=np.zeros((states, 16)), grasped=np.zeros(states, dtype=bool),
                  contact_count=np.zeros(states, dtype=int))
    metadata = dict(case=CaseKey(0, 0, 0).to_dict(), status="complete", success=True,
                    object_names=["bowl"], action_metadata=dict(low=[-1] * 7, high=[1] * 7))
    return arrays, metadata


def test_round_trip_and_nominal_requires_matching_replay(tmp_path):
    arrays, metadata = fixture_trace()
    save_trajectory(tmp_path, arrays, metadata)
    trace = load_trajectory(tmp_path)
    np.testing.assert_array_equal(trace.arrays["actions"], arrays["actions"])
    with pytest.raises(FileNotFoundError):
        load_nominal(tmp_path)
    report = dict(passed=True, trajectory_sha256=trace.metadata["trajectory_sha256"])
    (tmp_path / "replay.json").write_text(json.dumps(report))
    assert load_nominal(tmp_path).metadata["success"]
    report["trajectory_sha256"] = "stale"
    (tmp_path / "replay.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="exact trace"):
        load_nominal(tmp_path)


@pytest.mark.parametrize("problem", ["alignment", "nan", "bounds", "raw_shape", "camera",
                                     "success", "time", "schema", "quaternion", "chunk"])
def test_reject_corrupt_cache(tmp_path, problem):
    arrays, metadata = fixture_trace()
    if problem == "alignment":
        arrays["ee_xyz"] = arrays["ee_xyz"][:-1]
    elif problem == "nan":
        arrays["ee_xyz"][0, 0] = np.nan
    elif problem == "bounds":
        arrays["actions"][0, 0] = 4
    elif problem == "raw_shape":
        arrays["raw_actions"] = np.zeros((3, 6))
    elif problem == "camera":
        arrays["agent_frames"] = np.zeros((3, 2, 2, 3), dtype=np.uint8)
    elif problem == "success":
        metadata["success"] = False
    elif problem == "time":
        arrays["time_s"][2] = -1
    elif problem == "quaternion":
        arrays["ee_quat_xyzw"][0] = 0
    elif problem == "chunk":
        arrays["chunk_cursor"][0] = 8
    if problem == "schema":
        save_trajectory(tmp_path, arrays, metadata)
        meta = json.loads((tmp_path / "metadata.json").read_text())
        meta["schema_version"] = 100
        (tmp_path / "metadata.json").write_text(json.dumps(meta))
        with pytest.raises(ValueError, match="schema"):
            load_trajectory(tmp_path)
    else:
        with pytest.raises(ValueError):
            save_trajectory(tmp_path, arrays, metadata)


def test_file_tampering_is_detected(tmp_path):
    save_trajectory(tmp_path, *fixture_trace())
    with (tmp_path / "trajectory.npz").open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        load_trajectory(tmp_path)


def test_failed_episode_remains_readable_but_is_not_nominal(tmp_path):
    arrays, metadata = fixture_trace()
    arrays["success"][:] = False
    metadata["success"] = False
    save_trajectory(tmp_path, arrays, metadata)
    assert not load_trajectory(tmp_path).metadata["success"]
    with pytest.raises(ValueError, match="successful"):
        load_nominal(tmp_path)


@pytest.mark.parametrize("kwargs", [dict(task_id=10), dict(task_id=True),
                                    dict(init_state_idx=-1), dict(seed=-1)])
def test_case_identity_validation(kwargs):
    with pytest.raises(ValueError):
        CaseKey(**{**dict(task_id=0, init_state_idx=0, seed=0), **kwargs})

