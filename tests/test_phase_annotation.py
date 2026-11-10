"""Offline annotation: T/T+1 indexing, honest event outcomes and failure retention."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.alignment import AlignmentPolicy, PhaseAligner, phase_runs
from phase_mppi.phases.annotation import (
    annotate_episode, annotate_source, labels_arrays, review_template, write_case_artifacts,
)
from phase_mppi.phases.configuration import load_configuration
from phase_mppi.phases.contracts import NominalReference, PhaseDecision, Pose
from phase_mppi.phases.masks import MaskPolicy

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests/fixtures/phases/sude"))
from scripted_episodes import scripted, scripted_profile  # noqa: E402

RUN = REPO / "data/nominal/20261019T210917210892Z"


@pytest.fixture(scope="module")
def policies():
    masks = load_configuration(REPO / "configs/phases").components["masks"]
    return [MaskPolicy.from_config(masks, mode) for mode in ("reduced", "full_space")]


def annotate(kind, policies=None, status="diagnostic"):
    return annotate_source(scripted(kind), profile=scripted_profile(), mask_policies=policies,
                           reference_status=status)


def test_state_and_action_labels_follow_t_plus_one_convention(policies):
    source = scripted("success_at_release")
    a = annotate_source(source, profile=scripted_profile(), mask_policies=policies)
    assert len(a.state_phase) == len(source) == a.action_count + 1
    np.testing.assert_array_equal(a.action_phase, a.state_phase[:-1])
    arrays = labels_arrays(a)
    assert arrays["state_phase"].shape == (len(source),)
    assert arrays["action_phase"].shape == (len(source) - 1,)
    assert arrays["state_mask_reduced"].shape == (len(source), 7)
    assert arrays["action_mask_full_space"].shape == (len(source) - 1, 7)
    assert all(arr.dtype != object for arr in arrays.values())
    # The terminal state T has a label but no action segment.
    assert a.segments[-1]["terminal_state"] == a.action_count
    assert a.segments[-1]["phase"] == "DONE"


def test_action_segments_are_half_open_and_cover_every_action_once():
    a = annotate("success_after_retreat")
    covered = []
    for segment in a.segments[:-1]:
        assert segment["a_start"] < segment["a_stop"] <= a.action_count
        covered.extend(range(segment["a_start"], segment["a_stop"]))
    assert covered == list(range(a.action_count))


def test_successful_episode_ending_at_release_marks_later_events_unobserved_not_failed():
    a = annotate("success_at_release")
    events = {k: v["status"] for k, v in a.key_events.items()}
    assert events["grasp_confirmed"] == events["placement"] == "observed"
    assert events["release"] == "unobserved_terminated_by_native_success"
    assert events["native_success"] == "observed"
    assert a.missing_phases == {"RETREAT": "unobserved_terminated_by_native_success"}
    assert a.records[-1]["status"] == "complete" and not a.illegal_transitions


def test_complete_episode_observes_release_and_retreat():
    a = annotate("success_after_retreat")
    assert {k for k, v in a.key_events.items() if v["status"] == "observed"} >= {
        "grasp_confirmed", "support_cleared", "transport_arrival", "placement", "release",
        "native_success"}
    assert a.missing_phases == {}


def test_no_grasp_failure_is_retained_and_never_produces_transport_or_reference():
    a = annotate("no_grasp", status="verified")
    assert a.key_events["grasp_confirmed"]["status"] == "missing"
    assert a.key_events["grasp_confirmed"]["reason"] == "no_grasp_confirmed"
    assert "TRANSPORT" not in a.state_phase and not any(r["held"] for r in a.records)
    # The core gave up after bounded retries, so later phases were never evaluated.
    assert a.missing_phases["TRANSPORT"] == "not_evaluated:fsm_fallback_required"
    assert a.key_events["support_cleared"]["status"] == "not_evaluated"
    assert a.reference_segments is None          # No fabricated successful segment.
    assert a.key_events["native_success"]["status"] == "missing"
    assert a.records[-1]["status"] == "fallback_required"
    # A repeated close on air is an explicit recovery, with every state still labelled.
    assert a.key_events["grasp_lost_or_recovery"]["status"] == "observed"


def test_drop_after_lift_clears_carried_state_and_marks_repeat_ambiguous():
    a = annotate("drop_after_lift")
    drop = a.key_events["grasp_lost_or_recovery"]
    assert drop["reasons"][0] == "possession_lost"
    index = drop["state_indices"][0]
    assert a.records[index - 1]["held"] and not a.records[index]["held"]
    assert a.key_events["grasp_confirmed"]["status"] == "ambiguous"
    assert a.key_events["transport_arrival"]["status"] in ("missing", "not_evaluated")
    assert a.key_events["native_success"]["status"] == "missing"
    assert not a.illegal_transitions


def test_native_success_without_fsm_grasp_is_a_disagreement_not_unobserved():
    a = annotate("success_during_grasp")
    grasp = a.key_events["grasp_confirmed"]
    assert grasp["status"] == "missing"
    assert grasp["reason"] == "native_success_without_fsm_confirmation"
    assert a.key_events["release"]["status"] == "unobserved_terminated_by_native_success"
    assert a.missing_phases["LIFT"] == "not_confirmed_before_native_success"
    assert a.missing_phases["RETREAT"] == "unobserved_terminated_by_native_success"


def test_unsupported_task_profile_is_not_evaluated_not_failed():
    from phase_mppi.phases.guards import load_profile
    drawer = load_profile(4)
    a = annotate_source(scripted("success_at_release", steps=5, case=CaseKey(4, 0, 0),
                                 profile=drawer), profile=drawer)
    assert a.records[0]["status"] == "fallback_required"
    assert a.records[0]["reason"] == "drawer_extraction_unvalidated"
    assert {v["status"] for k, v in a.key_events.items()
            if k not in ("grasp_lost_or_recovery", "native_success")} == {"not_evaluated"}
    assert all(v.startswith("not_evaluated") for v in a.missing_phases.values())


def test_events_record_frames_guards_and_identity():
    a = annotate("success_at_release")
    grasp = a.key_events["grasp_confirmed"]
    assert grasp["frame_range"] == [grasp["state_index"] - 1, grasp["state_index"]]
    assert grasp["criterion"] == "target_grasp_and_comotion"
    assert grasp["guards"]["grasp_evidence"] is True
    assert grasp["review_status"] == "computed_unreviewed"
    first = a.events[0]
    assert first["from_phase"] is None and first["video_frame"] == first["state_index"] == 0
    assert all(e["source"] == "computed:phases.fsm.advance" for e in a.events)


def test_annotation_is_deterministic_and_does_not_touch_the_source():
    source = scripted("success_at_release")
    before = [o for o in source.observations]
    first = annotate_source(source, profile=scripted_profile())
    second = annotate_source(source, profile=scripted_profile())
    np.testing.assert_array_equal(first.state_phase, second.state_phase)
    assert first.key_events == second.key_events
    assert list(source.observations) == before


def test_masks_follow_phase_and_status_and_preserve_protected_coordinates(policies):
    a = annotate("success_at_release", policies)
    reduced, full = a.masks["reduced"], a.masks["full_space"]
    assert not reduced[:, 3:].any() and not full[:, 3:].any()
    for record, mask in zip(a.records, reduced):
        if record["phase"] == "LIFT" and record["status"] == "running":
            assert tuple(mask) == (0, 0, 1, 0, 0, 0, 0)
        if record["status"] != "running":
            assert not mask.any()
    assert np.all(reduced <= full)


def test_artifacts_load_without_pickle_and_review_is_not_invented(tmp_path, policies):
    a = annotate("success_at_release", policies, status="verified")
    artifacts = write_case_artifacts(a, tmp_path / "case")
    assert set(artifacts) == {"labels.npz", "events.jsonl", "segments.json", "review.json",
                              "timeline.png"}
    with np.load(tmp_path / "case/labels.npz", allow_pickle=False) as labels:
        assert labels["state_phase"].dtype.kind == "U"
        provenance = json.loads(str(labels["provenance_json"]))
    assert provenance["case"] == CaseKey(0, 0, 0).to_dict()
    assert provenance["original_success"] is True
    segments = json.loads((tmp_path / "case/segments.json").read_text())
    assert segments["interval_convention"]["actions"].startswith("half-open")
    assert segments["reference_segments"]["segments"]["GRASP"] == [2, 5]
    review = json.loads((tmp_path / "case/review.json").read_text())
    assert review["reviewer"] is None and review["review_status"] == "not_reviewed"
    rows = (tmp_path / "case/events.jsonl").read_text().splitlines()
    assert len(rows) == len(a.events)
    with pytest.raises(FileExistsError):
        write_case_artifacts(a, tmp_path / "case")


def test_review_records_stay_separate_from_computed_labels():
    a = annotate("success_at_release")
    review = review_template(a, dict(reviewer="someone", review_status="reviewed"))
    assert review["reviewer"] == "someone"
    assert "state_phase" not in review and a.key_events["placement"]["review_status"] \
        == "computed_unreviewed"


def test_reference_segments_drive_online_alignment(policies):
    a = annotate("success_after_retreat", status="verified")
    config = load_configuration(REPO / "configs/phases").components["alignment"]
    aligner = PhaseAligner(AlignmentPolicy.from_config(config), [a.reference_segments])
    ref = NominalReference(case=a.case, trajectory_sha256=a.reference_segments.trajectory_sha256,
                           validation_status="verified",
                           actions=[(0, 0, 0, 0, 0, 0, 0)] * a.action_count,
                           controller=__import__("phase_fixtures").observation().controller)
    obs = __import__("phase_fixtures").observation(0)
    decision = PhaseDecision(phase="GRASP", status="running", reason="t",
                             target_pose=Pose((0.1, 0.2, 0.5), (0, 0, 0, 1)))
    result = aligner(obs, decision, ref, {})
    assert result.segment == a.reference_segments.segments["GRASP"]


@pytest.mark.skipif(not (RUN / "task00_init000_seed0/trajectory.npz").is_file()
                    or (RUN / "task00_init000_seed0/trajectory.npz").stat().st_size < 10_000,
                    reason="Git LFS nominal data not downloaded")
def test_recorded_task0_reference_has_ordered_phases_and_success(policies):
    a = annotate_episode(RUN / "task00_init000_seed0", reference_status="verified",
                         mask_policies=policies)
    visited = [p for p, _, _ in phase_runs(a.state_phase)]
    assert visited[0] == "MOVE_ABOVE" and visited[-1] == "DONE"
    assert a.key_events["grasp_confirmed"]["status"] == "observed"
    assert a.key_events["native_success"]["status"] == "observed"
    assert not a.illegal_transitions
    assert a.provenance["original_success"] is True
    assert a.reference_segments is not None and "GRASP" in a.reference_segments.segments
