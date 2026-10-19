import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.vla.dataset import (
    audit_episode, extract_run, file_hash, register_run, verify_run_files, write_json,
)
from phase_mppi.vla.trajectory import save_trajectory
from test_trajectory import fixture_trace


def make_episode(path, *, task_id=0, init=0, strict=True):
    path = Path(path)
    arrays, metadata = fixture_trace()
    metadata.update(instruction="put bowl on plate", object_bodies={"bowl": "bowl_body"},
                    camera_arrays_saved=False, full_scene_data_requested=False)
    metadata["case"].update(task_id=task_id, init_state_idx=init)
    save_trajectory(path, arrays, metadata)
    np.savez_compressed(path / "policy_chunks.npz", actions=np.zeros((1, 8, 7)),
                        raw_actions=np.zeros((1, 8, 7)), state_index=np.array([0]))
    (path / "steps.jsonl").write_text("".join(json.dumps(dict(
        step=i, action=[0.0]*7, raw_action=[0.0]*7, success=i == 2)) + "\n" for i in range(3)))
    metadata = json.loads((path / "metadata.json").read_text())
    replay = dict(passed=strict, trajectory_sha256=metadata["trajectory_sha256"],
                  initial_atol=1e-7, ee_coordinate_atol=0.003, actions_equal=True,
                  official_success=True, termination_matches=True, success_matches=True,
                  max_sim_state_error=0.0, max_coordinate_error_m=0.0,
                  initial_errors=dict(sim_state=0.0, ee_xyz=0.0, ee_quat_xyzw=0.0,
                                      proprio=0.0, object_poses_wxyz=0.0 if strict else 0.002))
    write_json(path / "replay.json", replay)
    return path


def test_extraction_rejects_unsafe_paths_without_writing(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("../escaped.txt", b"no")
    with pytest.raises(ValueError, match="unsafe"):
        extract_run(archive, tmp_path / "data")
    assert not (tmp_path / "escaped.txt").exists()
    assert not (tmp_path / "data").exists()


def test_existing_extraction_is_verified_and_never_overwritten(tmp_path):
    archive = tmp_path / "run.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("file.txt", b"original")
    output = tmp_path / "data"
    assert extract_run(archive, output)["zip_crc"] == "passed"
    assert extract_run(archive, output)["zip_crc"] == "passed"
    (output / "file.txt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="differs"):
        extract_run(archive, output)
    assert (output / "file.txt").read_bytes() == b"modified"


def test_episode_audit_detects_chunk_action_disagreement(tmp_path):
    episode = make_episode(tmp_path / "task00_init000_seed0")
    assert audit_episode(episode)["strict_replay_verified"]
    np.savez_compressed(episode / "policy_chunks.npz", actions=np.ones((1, 8, 7)),
                        raw_actions=np.zeros((1, 8, 7)), state_index=np.array([0]))
    with pytest.raises(ValueError, match="chunks/actions"):
        audit_episode(episode)


def test_register_run_preserves_raw_failures_and_indexes_exact_case(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = dict(task_ids=[0], init_state_indices=[0], seeds=[0], model={"revision": "pinned"})
    write_json(source / "run_config.json", config)
    episode = make_episode(source / "task00_init000_seed0", strict=False)
    metadata = json.loads((episode / "metadata.json").read_text())
    metadata["identity"] = dict(run_config_sha256=file_hash(source / "run_config.json"),
                                model=config["model"])
    write_json(episode / "metadata.json", metadata)
    (source / "attempts.jsonl").write_text(json.dumps(dict(case=metadata["case"], success=True,
                                                         replay_passed=False)) + "\n")
    archive = tmp_path / "demo.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        for path in source.rglob("*"):
            if path.is_file():
                stream.write(path, path.relative_to(source).as_posix())
    repo = tmp_path / "repository"
    summary, report, manifest = register_run(archive, repo, progress=lambda message: None)
    assert summary["validated_episodes"] == 1 and summary["strict_replay_verified"] == 0
    assert report[0]["official_success"] and not report[0]["strict_replay_verified"]
    raw = repo / "data/nominal/demo/task00_init000_seed0/replay.json"
    assert raw.read_bytes() == (episode / "replay.json").read_bytes()
    index = json.loads((manifest / "reference_index.json").read_text())
    assert index["references"][0]["validation_status"] == "unavailable"
    with pytest.raises(FileExistsError):
        register_run(archive, repo)


def test_download_verification_detects_pointers_missing_and_corrupt_files(tmp_path):
    run = tmp_path / "data/nominal/demo"
    manifest = tmp_path / "data/manifests/demo"
    run.mkdir(parents=True)
    manifest.mkdir(parents=True)
    contents = {"camera.npz": b"camera" * 100, "metadata.json": b"original", "scene.gz": b"scene"}
    inventory = []
    for name, content in contents.items():
        path = run / name
        path.write_bytes(content)
        inventory.append(dict(path=name, bytes=len(content), sha256=file_hash(path)))
    write_json(manifest / "file_inventory.json", inventory)
    assert verify_run_files(tmp_path, "demo")["passed"]
    (run / "camera.npz").write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    (run / "metadata.json").write_bytes(b"modified")  # Same length; hash must catch this.
    (run / "scene.gz").unlink()
    result = verify_run_files(tmp_path, "demo")
    assert not result["passed"] and result["verified_files"] == 0
    assert {p["reason"] for p in result["problems"]} == {
        "lfs_pointer", "sha256_mismatch", "missing",
    }


@pytest.mark.parametrize("name", ["../escape", "/absolute", "C:/absolute", "dir\\escape"])
def test_download_verification_rejects_unsafe_inventory_paths(tmp_path, name):
    manifest = tmp_path / "data/manifests/demo"
    manifest.mkdir(parents=True)
    write_json(manifest / "file_inventory.json", [dict(path=name, bytes=0, sha256="unused")])
    with pytest.raises(ValueError, match="unsafe"):
        verify_run_files(tmp_path, "demo")
