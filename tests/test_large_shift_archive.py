"""The large-shift archive can be inspected without local benchmark or simulator data."""

import hashlib
import json
import shutil

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.evaluation.ledger import REPO, new_record


@pytest.fixture
def archived_campaign(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    from evaluation_campaign import LargeShiftCampaign, stem

    campaign = LargeShiftCampaign(tmp_path / "missing-local", archive=tmp_path / "archive")
    case = campaign.case_list("large-shifts")[0]
    name = stem(case)
    folder = campaign.archive / "cases" / name
    folder.mkdir(parents=True)
    row = new_record("phase_adaptive_mppi", CaseKey(**case), campaign.protocol.episode_cap,
                     status="success", official_success=True, end_reason="success", steps=1)
    ledger = (json.dumps(row) + "\n").encode()
    (folder / "ledger.jsonl").write_bytes(ledger)
    (folder / "summary.json").write_text(json.dumps(dict(
        finished_utc="2026-12-02T00:00:00Z", ledger_sha256=hashlib.sha256(ledger).hexdigest())))
    (folder / "run.json").write_text(json.dumps(dict(
        manifest=campaign.manifest.identity(), config=campaign.protocol.to_dict(),
        methods={"phase_adaptive_mppi": {}})))
    trace = folder / "traces/phase_adaptive_mppi" / f"{name}.npz"
    trace.parent.mkdir(parents=True)
    np.savez_compressed(trace, action_phase=np.array(["MOVE_ABOVE"]),
                        bowl_pose_wxyz=np.zeros((2, 7)), plate_pose_wxyz=np.zeros((2, 7)))
    video = folder / "videos/phase_adaptive_mppi" / f"{name}.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"saved-video")
    return campaign, name, folder


def test_archived_case_is_viewable_without_simulator_or_baseline_shards(archived_campaign, monkeypatch):
    campaign, name, folder = archived_campaign
    monkeypatch.setattr("subprocess.run", lambda *args, **kwargs: pytest.fail("Simulator launched"))
    state = campaign.status()
    assert state["archive_only"] and not state["can_run"]
    assert sum(group["total"] for group in state["groups"]) == 45
    assert sum(group["local"] for group in state["groups"]) == 1
    assert sum(group["videos"] for group in state["groups"]) == 1
    methods = campaign.case_details("large-shifts", name)["methods"]
    assert methods["nominal_replay"]["status"] == methods["fresh_vla"]["status"] == "unavailable"
    assert methods["phase_adaptive_mppi"]["has_trace"]
    assert methods["phase_adaptive_mppi"]["has_video"]
    assert methods["phase_adaptive_mppi"]["trace"]["phases"][0]["phase"] == "MOVE_ABOVE"
    assert campaign.case_artifact("large-shifts", name, "phase_adaptive_mppi", "video").is_file()
    assert not campaign.root.exists()
    with pytest.raises(FileNotFoundError):
        campaign.case_artifact("large-shifts", "../outside", "phase_adaptive_mppi", "trace")
    with pytest.raises(FileNotFoundError):
        campaign.case_artifact("large-shifts-task5", name, "phase_adaptive_mppi", "trace")


def test_corrupted_archived_ledger_is_not_reported_as_completed(archived_campaign):
    campaign, name, folder = archived_campaign
    with (folder / "ledger.jsonl").open("ab") as stream:
        stream.write(b"\n")
    group = campaign.status()["groups"][0]
    assert "checksum" in group["input_error"]
    assert group["local"] == 0
    with pytest.raises(ValueError, match="checksum"):
        campaign.case_details("large-shifts", name)


def test_existing_colab_campaign_keeps_priority_over_archive(archived_campaign):
    campaign, _, _ = archived_campaign
    marker = campaign.root / "fresh_vla/vla_failures.json"
    marker.parent.mkdir(parents=True)
    marker.write_text("[]")
    assert not campaign.archived_only()
    state = campaign.status()
    assert not state.get("archive_only")
    assert all("input_error" in group for group in state["groups"])


def test_selective_archive_is_separate_and_loads_matching_case_artifacts(archived_campaign):
    campaign, name, baseline_folder = archived_campaign
    baseline_bytes = (baseline_folder / "ledger.jsonl").read_bytes()
    method = "selective_phase_adaptive_mppi"
    folder = campaign.selective_archive / "cases" / name
    shutil.copytree(baseline_folder, folder)
    row = json.loads(baseline_bytes)
    row.update(method=method, status="failure", official_success=False, end_reason="episode_cap")
    ledger = (json.dumps(row) + "\n").encode()
    (folder / "ledger.jsonl").write_bytes(ledger)
    summary = json.loads((folder / "summary.json").read_bytes())
    summary["ledger_sha256"] = hashlib.sha256(ledger).hexdigest()
    (folder / "summary.json").write_text(json.dumps(summary))
    run = json.loads((folder / "run.json").read_bytes())
    run["methods"] = {method: run["methods"]["phase_adaptive_mppi"]}
    (folder / "run.json").write_text(json.dumps(run))
    for kind in ("traces", "videos"):
        (folder / kind / "phase_adaptive_mppi").rename(folder / kind / method)
    group = campaign.status()["groups"][0]
    assert group["local"] == group["selective_local"] == 1
    assert group["videos"] == group["selective_videos"] == 1
    assert group["scores"]["phase_adaptive_mppi"]["pooled"]["successes"] == 1
    assert group["scores"][method]["pooled"]["successes"] == 0
    methods = campaign.case_details("large-shifts", name)["methods"]
    assert methods["phase_adaptive_mppi"]["status"] == "success"
    assert methods[method]["status"] == "failure"
    assert methods[method]["has_trace"] and methods[method]["has_video"]
    assert campaign.case_artifact("large-shifts", name, method, "trace") == folder / "traces" / method / f"{name}.npz"
    assert (baseline_folder / "ledger.jsonl").read_bytes() == baseline_bytes
    with (folder / "ledger.jsonl").open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="checksum"):
        campaign.case_details("large-shifts", name)


def test_published_fresh_archive_is_visible_with_both_mppi_archives(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "scripts"))
    from evaluation_campaign import LargeShiftCampaign

    campaign = LargeShiftCampaign(tmp_path / "missing-local")
    state = campaign.status()
    assert state["archive_only"] and state["fresh_available"] and not state["can_run"]
    assert all(group["fresh_local"] == group["local"] == group["selective_local"] == group["total"]
               for group in state["groups"])
    assert sum(group["fresh_videos"] for group in state["groups"]) == 12
    for method, expected in (("fresh_vla", 5), ("phase_adaptive_mppi", 41),
                             ("selective_phase_adaptive_mppi", 39)):
        assert sum(group["scores"][method]["pooled"]["successes"] for group in state["groups"]) == expected
    group = state["groups"][0]
    entries = [entry for task in group["tasks"] for entry in task["cases"]]
    name = next(entry["id"] for entry in entries if entry["fresh"] == "failure"
                and campaign.case_artifact(group["id"], entry["id"], "fresh_vla", "video").is_file())
    methods = campaign.case_details(group["id"], name)["methods"]
    assert methods["fresh_vla"]["has_trace"] and methods["fresh_vla"]["has_video"]
    assert methods["phase_adaptive_mppi"]["has_trace"] and methods["selective_phase_adaptive_mppi"]["has_trace"]
    with pytest.raises(FileNotFoundError):
        campaign.case_artifact("large-shifts-task5", name, "fresh_vla", "trace")
