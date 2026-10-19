import json

import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.dataset import file_hash, read_json, write_json
from phase_mppi.vla.references import (
    authorize_development_reference, load_mppi_reference, load_registered_reference,
)
from phase_mppi.vla.trajectory import load_nominal
from test_dataset import make_episode


def setup_reference(tmp_path):
    episode = make_episode(tmp_path / "data/nominal/demo/task05_init002_seed0",
                           task_id=5, init=2, strict=False)
    manifest = tmp_path / "data/manifests/demo"
    manifest.mkdir(parents=True)
    write_json(manifest / "archive.json", dict(archive_sha256="a" * 64))
    write_json(manifest / "reference_index.json", dict(schema_version=1, run_id="demo", references=[
        dict(case=CaseKey(5, 2, 0).to_dict(),
             episode_path=episode.relative_to(tmp_path).as_posix(),
             validation_status="unavailable", provisional_authorization=None)]))
    return episode, manifest


def test_provisional_reference_requires_explicit_opt_in_and_preserves_evidence(tmp_path):
    episode, manifest = setup_reference(tmp_path)
    original_replay = (episode / "replay.json").read_bytes()
    original_npz = file_hash(episode / "trajectory.npz")
    authorization = authorize_development_reference(tmp_path, "demo", CaseKey(5, 2, 0),
                                                     reason="User requested development use for now")
    with pytest.raises(ValueError, match="provisional"):
        load_registered_reference(tmp_path, "demo", CaseKey(5, 2, 0))
    with pytest.raises(ValueError, match="replay"):
        load_nominal(episode)
    reference = load_registered_reference(tmp_path, "demo", CaseKey(5, 2, 0), allow_provisional=True)
    assert reference.validation_status == "provisional" and not reference.benchmark_eligible
    assert reference.actions.shape == (3, 7) and not reference.actions.flags.writeable
    assert reference.diagnostics()["requires_live_rollout_preflight"]
    assert authorization.exists()
    assert (episode / "replay.json").read_bytes() == original_replay
    assert file_hash(episode / "trajectory.npz") == original_npz
    assert read_json(manifest / "reference_availability.json")["provisional_cases"] == 1


@pytest.mark.parametrize("field,value", [("official_success", False), ("actions_equal", False),
                                        ("termination_matches", False), ("max_sim_state_error", 0.1)])
def test_provisional_authorization_rejects_other_replay_failures(tmp_path, field, value):
    episode, _ = setup_reference(tmp_path)
    replay = read_json(episode / "replay.json")
    replay[field] = value
    write_json(episode / "replay.json", replay)
    with pytest.raises(ValueError, match=field):
        authorize_development_reference(tmp_path, "demo", CaseKey(5, 2, 0), reason="Development")


def test_modified_evidence_invalidates_provisional_authorization(tmp_path):
    episode, _ = setup_reference(tmp_path)
    authorization = authorize_development_reference(tmp_path, "demo", CaseKey(5, 2, 0),
                                                     reason="Development")
    with (episode / "replay.json").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="exact evidence"):
        load_mppi_reference(episode, provisional_authorization=authorization)


def test_no_fallback_to_different_initialization(tmp_path):
    setup_reference(tmp_path)
    with pytest.raises(ValueError, match="missing"):
        load_registered_reference(tmp_path, "demo", CaseKey(5, 0, 0), allow_provisional=True)


def test_provisional_scope_cannot_be_relabelled_as_benchmark_eligible(tmp_path):
    episode, _ = setup_reference(tmp_path)
    authorization = authorize_development_reference(tmp_path, "demo", CaseKey(5, 2, 0),
                                                     reason="Development")
    decision = json.loads(authorization.read_text())
    decision["benchmark_eligible"] = True
    write_json(authorization, decision)
    with pytest.raises(ValueError, match="scope"):
        load_mppi_reference(episode, provisional_authorization=authorization)
