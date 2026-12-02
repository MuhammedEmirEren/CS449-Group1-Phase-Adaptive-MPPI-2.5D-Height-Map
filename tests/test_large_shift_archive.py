"""The large-shift archive can be inspected without local benchmark or simulator data."""

import hashlib
import json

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
