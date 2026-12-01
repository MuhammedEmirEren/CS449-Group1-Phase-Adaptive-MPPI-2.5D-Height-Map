"""Published cases remain paired and inspectable without a simulator runtime."""

import copy
import importlib.util
import json
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from phase_mppi.evaluation.ledger import REPO

sys.path.insert(0, str(REPO / "scripts"))
SPEC = importlib.util.spec_from_file_location("selective_campaign", REPO / "scripts/selective_evaluation_campaign.py")
CAMPAIGN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAMPAIGN)


@pytest.fixture
def campaign(tmp_path):
    return CAMPAIGN.SelectiveEvaluationCampaign(root=tmp_path / "data", control=tmp_path / "control")


def saved_trial(campaign, directory, name):
    campaign.prepare()
    directory.mkdir(parents=True)
    baseline = campaign.by_case[name][CAMPAIGN.BASELINE]
    row = copy.deepcopy(baseline)
    row["method"] = CAMPAIGN.SELECTIVE_METHOD
    ledger = directory / "ledger.jsonl"
    ledger.write_text(json.dumps(row) + "\n", encoding="utf-8")
    CAMPAIGN.save(directory / "summary.json", dict(finished_utc="2026-12-01T00:00:00Z",
                                                  ledger_sha256=CAMPAIGN.sha(ledger)))
    protocol = CAMPAIGN.read_json(campaign.root / "protocol.json")
    CAMPAIGN.save(directory / "run.json", dict(manifest=campaign.manifest.identity(),
        config=campaign.protocol.to_dict(), runtime=dict(source_sha256=protocol["source_sha256"]),
        artifacts=protocol["artifacts"], methods={CAMPAIGN.SELECTIVE_METHOD: dict(
            rollout_workers=campaign.settings[name]["workers"], camera_free_worker=True,
            reuse_forward=True, reuse_snapshot_decoding=False, cache_table_layer=False,
            samples=campaign.settings[name]["samples"], horizon=campaign.settings[name]["horizon"],
            allow_provisional=baseline["case"]["task_id"] == 5,
            controller_config_sha256=campaign.settings[name]["controller_config_sha256"],
            gate_config_sha256=CAMPAIGN.sha(campaign.root / "configs/selective-readiness.json"))}))
    path = directory / "traces" / CAMPAIGN.SELECTIVE_METHOD / f"{name}.npz"
    path.parent.mkdir(parents=True)
    shutil.copyfile(campaign.source / "traces" / CAMPAIGN.BASELINE / f"{name}.npz", path)
    return path


def test_exact_original_cases_configs_and_portable_baseline_inspection(campaign):
    assert len(campaign.case_list()) == 108
    assert sum(case["task_id"] == 5 for case in campaign.case_list()) == 10
    assert {CAMPAIGN.stem(case) for case in campaign.case_list()} == set(campaign.original["mppi_by_case"])
    for name in campaign.by_case:
        campaign.config_for(name)
    details = campaign.case_details("selective", CAMPAIGN.stem(campaign.cases[0]))
    assert len(details["methods"]) == 3
    assert all(row["has_trace"] and row["trace"] for row in details["methods"].values())
    assert campaign.status()["groups"][0]["local"] == 0
    with pytest.raises(FileNotFoundError):
        campaign.case_artifact("selective", "../../outside", CAMPAIGN.SELECTIVE_METHOD, "trace")


def test_completed_case_loads_after_restart_without_simulation(campaign, monkeypatch):
    name = CAMPAIGN.stem(campaign.cases[0])
    directory = campaign.case_directory(name)
    saved_trial(campaign, directory, name)
    campaign._validate_trial(directory, name)
    campaign.export()
    restarted = CAMPAIGN.SelectiveEvaluationCampaign(root=campaign.root, control=campaign.control)
    monkeypatch.setattr(CAMPAIGN.subprocess, "run", lambda *args, **kwargs: pytest.fail("Saved case was rerun"))
    assert restarted.run_case(name)["status"] == "success"
    assert restarted.status()["groups"][0]["local"] == 1
    row = restarted.case_details("selective", name)["methods"][CAMPAIGN.SELECTIVE_METHOD]
    assert row["has_trace"] and row["trace"]["phases"]
    report = CAMPAIGN.read_json(campaign.root / "comparison.json")
    assert report["completed_cases"] == 1
    assert report["selective_comparison"]["paired_completed"]["pairs"] == 1


def test_changed_start_is_rejected_and_missing_checkpoint_is_pending(campaign):
    name = CAMPAIGN.stem(campaign.cases[0])
    directory = campaign.case_directory(name)
    path = saved_trial(campaign, directory, name)
    with np.load(path, allow_pickle=False) as trace:
        arrays = {key: trace[key] for key in trace.files}
    arrays["bowl_pose_wxyz"][0, 0] += 0.001
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="initial bowl_pose_wxyz"):
        campaign._validate_trial(directory, name)
    assert campaign._checkpoint(name) is None
    assert campaign.status()["groups"][0]["local"] == 0


def test_saved_trace_corruption_is_reported_on_fresh_load(campaign):
    name = CAMPAIGN.stem(campaign.cases[0])
    directory = campaign.case_directory(name)
    trace = saved_trial(campaign, directory, name)
    campaign._validate_trial(directory, name)
    trace.write_bytes(b"damaged")
    restarted = CAMPAIGN.SelectiveEvaluationCampaign(root=campaign.root, control=campaign.control)
    state = restarted.status()
    assert not state["can_run"]
    assert "checksum mismatch" in state["groups"][0]["input_error"]


def test_recover_completed_attempt_without_rescoring(campaign, monkeypatch):
    name = CAMPAIGN.stem(campaign.cases[0])
    attempt = campaign.control / "attempts" / name / "interrupted" / "run"
    saved_trial(campaign, attempt, name)
    monkeypatch.setattr(CAMPAIGN.subprocess, "run", lambda *args, **kwargs: pytest.fail("Completed trial was rerun"))
    assert campaign.run_case(name)["status"] == "success"
    assert campaign._checkpoint(name) is not None
    assert not attempt.exists()


def test_resume_rejects_changed_controller_configuration(campaign, monkeypatch, tmp_path):
    campaign.prepare()
    changed = tmp_path / "changed-gate.json"
    changed.write_bytes(CAMPAIGN.GATE.read_bytes() + b"\n")
    monkeypatch.setattr(CAMPAIGN, "GATE", changed)
    with pytest.raises(ValueError, match="changed after this experiment started"):
        campaign.prepare()


def test_recovery_rejects_another_source_version(campaign):
    name = CAMPAIGN.stem(campaign.cases[0])
    directory = campaign.case_directory(name)
    saved_trial(campaign, directory, name)
    run = CAMPAIGN.read_json(directory / "run.json")
    run["runtime"]["source_sha256"]["scripts/evaluate_cases.py"] = "different"
    CAMPAIGN.save(directory / "run.json", run)
    with pytest.raises(ValueError, match="source code"):
        campaign._validate_trial(directory, name)


def test_video_failure_preserves_scored_trial_for_resume(campaign, monkeypatch):
    name = CAMPAIGN.stem(campaign.cases[0])
    directory = campaign.case_directory(name)
    saved_trial(campaign, directory, name)
    campaign._validate_trial(directory, name)
    campaign.control.mkdir(parents=True)
    calls = []

    def fail_render(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(CAMPAIGN.subprocess, "run", fail_render)
    with pytest.raises(RuntimeError, match="scored trial is saved"):
        campaign.render_video(name)
    assert campaign._checkpoint(name)["status"] == "success"
    assert len(calls) == 1 and "render_benchmark_videos.py" in calls[0][2]
    assert campaign.run_case(name)["status"] == "success"
    assert len(calls) == 1


def test_video_checksum_is_verified_before_export(campaign):
    name = CAMPAIGN.stem(campaign.cases[0])
    video = campaign.case_artifact("selective", name, CAMPAIGN.SELECTIVE_METHOD, "video")
    video.parent.mkdir(parents=True)
    video.write_bytes(b"original")
    CAMPAIGN.save(campaign.case_directory(name) / "video.json", dict(bytes=8, sha256=CAMPAIGN.sha(video)))
    video.write_bytes(b"modified")
    with pytest.raises(ValueError, match="video checksum"):
        campaign.video_ready(name, verify=True)


def test_resume_after_interrupted_final_export(campaign, monkeypatch):
    def saved_result(name, **kwargs):
        return dict(campaign.by_case[name][CAMPAIGN.BASELINE], method=CAMPAIGN.SELECTIVE_METHOD)

    monkeypatch.setattr(campaign, "_checkpoint", saved_result)
    monkeypatch.setattr(campaign, "video_ready", lambda name, **kwargs: True)
    monkeypatch.setattr(campaign, "save_runtime", lambda: None)

    CAMPAIGN.save(campaign.state_path, dict(state="running"))
    CAMPAIGN.save(campaign.root / "comparison.json", dict(completed_cases=108, saved_videos=108,
                                                       finished_utc="2026-12-01T00:00:00Z"))
    CAMPAIGN.save(campaign.root / "checksums.json", {"comparison.json": {"sha256": "stale"}})
    scratch = campaign.root / "runtime.json.tmp"
    scratch.write_text("interrupted export", encoding="utf-8")
    pending = campaign.root / "cases" / "clip.pending.mp4"
    pending.parent.mkdir()
    pending.write_bytes(b"incomplete video")

    with monkeypatch.context() as linux:
        linux.setattr(CAMPAIGN, "os", SimpleNamespace(name="posix"))
        state = campaign.status()
    assert state["state"] == "interrupted" and state["can_run"]

    campaign.run()
    state = campaign.status()
    assert state["state"] == "complete" and not state["can_run"]
    manifest = CAMPAIGN.read_json(campaign.root / "checksums.json")
    assert scratch.name not in manifest
    assert "cases/clip.pending.mp4" not in manifest
