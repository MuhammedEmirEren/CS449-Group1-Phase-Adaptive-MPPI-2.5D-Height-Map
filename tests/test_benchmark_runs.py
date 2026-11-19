"""Two separately saved runs pair by case, while incompatible exports fail closed."""

import hashlib
import importlib.util
import json

import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.evaluation.ledger import REPO, VariantManifest, case_key, load_evaluation_config, new_record

CONFIG = load_evaluation_config()
MANIFEST = VariantManifest(CONFIG.variant_manifest)
CASE = CaseKey(0, 0, 0)
SPEC = importlib.util.spec_from_file_location("run_comparison", REPO / "scripts/compare_benchmark_runs.py")
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


def run(directory, name, *, success=True, reset_match="hash", records=True, manifest=None,
        cases=(CASE,), identity=None):
    directory.mkdir()
    meta = dict(manifest=manifest or MANIFEST.identity(), config=CONFIG.to_dict(),
                selection=dict(tasks=sorted({case.task_id for case in cases}), inits=[0], seed=0,
                               variants=["nominal"], cases=len(cases)),
                methods={name: dict(name=name, **(identity or {}))}, runtime={"platform": name})
    rows = []
    for case in cases:
        reset = MANIFEST.row(case)["reset_hash"]
        rows.append(new_record(name, case, CONFIG.episode_cap, status="success" if success else "failure",
            official_success=success, reason=None if success else "episode_cap",
            end_reason="success" if success else "episode_cap", steps=70 if success else 320,
            reset_hash=reset if reset_match == "hash" else "other-platform-hash", reset_match=reset_match,
            manifest_reset_hash=reset, manifest_status="valid"))
    data = b"".join((json.dumps(row) + "\n").encode() for row in rows) if records else b""
    (directory / "run.json").write_text(json.dumps(meta), encoding="utf-8")
    (directory / "ledger.jsonl").write_bytes(data)
    (directory / "summary.json").write_text(json.dumps(dict(
        finished_utc="2026-11-17T00:00:00Z", ledger_sha256=hashlib.sha256(data).hexdigest())),
        encoding="utf-8")
    return directory


def test_compare_same_manifest_with_different_platform_reset_hash(tmp_path):
    colab = run(tmp_path / "colab", "fresh_vla", reset_match="poses")
    local = run(tmp_path / "local", "phase_adaptive_mppi", success=False)
    rows, report = COMPARE.combine([colab, local], CONFIG, MANIFEST)
    assert len(rows) == 2 and report["paired"][0]["paired_cases"] == 1
    assert report["paired"][0]["outcomes"]["only_fresh_vla"] == 1
    assert report["methods"]["phase_adaptive_mppi"]["pooled"]["success_rate"] == 0
    assert report["paired_by_task"]["task00"] == report["paired_by_shift"]["nominal"] == report["paired"]


def test_matched_subset_preserves_the_full_baseline_shard(tmp_path):
    extra = CaseKey(1, 0, 0)
    colab = run(tmp_path / "colab", "fresh_vla", cases=(CASE, extra))
    local = run(tmp_path / "local", "phase_adaptive_mppi")
    ledger = colab / "ledger.jsonl"
    before = ledger.read_bytes()
    rows, report = COMPARE.combine([colab, local], CONFIG, MANIFEST, matched_cases=[CASE])
    assert [row["case"] for row in rows] == [CASE.to_dict(), CASE.to_dict()]
    assert report["methods"]["fresh_vla"]["pooled"]["valid_completed"] == 1
    assert ledger.read_bytes() == before
    with pytest.raises(ValueError, match="cover the selected matched cases"):
        COMPARE.combine([colab, local], CONFIG, MANIFEST, matched_cases=[CASE, extra])


def test_comparison_reports_declared_mppi_configurations_separately(tmp_path):
    other = CaseKey(1, 0, 0)
    fresh = run(tmp_path / "fresh", "fresh_vla", cases=(CASE, other))
    original = run(tmp_path / "original", "phase_adaptive_mppi", identity={
        "samples": 48, "horizon": 8, "controller_config_sha256": "original"})
    faster = run(tmp_path / "faster", "phase_adaptive_mppi", cases=(other,), identity={
        "samples": 32, "horizon": 5, "controller_config_sha256": "faster"})
    paths = [fresh, original, faster]
    with pytest.raises(ValueError, match="changed between shards"):
        COMPARE.combine(paths, CONFIG, MANIFEST)
    settings = {case_key(CASE): "original", case_key(other): "faster"}
    _, report = COMPARE.combine(paths, CONFIG, MANIFEST, mppi_config_by_case=settings)
    assert {group["settings"]["samples"]: group["paired"][0]["paired_cases"]
            for group in report["mppi_configurations"]} == {48: 1, 32: 1}
    assert report["configuration_note"]
    settings[case_key(other)] = "original"
    with pytest.raises(ValueError, match="differ from the case plan"):
        COMPARE.combine(paths, CONFIG, MANIFEST, mppi_config_by_case=settings)


def test_mppi_rerun_updates_only_the_matched_mppi_outcome(tmp_path):
    fresh = run(tmp_path / "fresh", "fresh_vla")
    replay = run(tmp_path / "replay", "nominal_replay", success=False)
    original = run(tmp_path / "original", "phase_adaptive_mppi", success=False, identity={
        "samples": 48, "horizon": 8, "controller_config_sha256": "original"})
    rerun = run(tmp_path / "rerun", "phase_adaptive_mppi", identity={
        "samples": 32, "horizon": 5, "controller_config_sha256": "rerun"})
    paths = [fresh, replay, original]
    settings = {case_key(CASE): "original"}
    before, _ = COMPARE.combine(paths, CONFIG, MANIFEST, mppi_config_by_case=settings)
    after, report = COMPARE.combine(paths, CONFIG, MANIFEST, mppi_config_by_case=settings,
                                    mppi_reruns={rerun: "rerun"})
    assert after[:2] == before[:2]
    assert before[2]["status"] == "failure" and after[2]["status"] == "success"
    assert report["mppi_configurations"][0]["settings"]["samples"] == 32
    assert report["inputs"][-1]["replaces"] == "phase_adaptive_mppi"


@pytest.mark.parametrize("problem, message", [("partial", "missing"), ("duplicate", "duplicate"),
    ("wrong_manifest", "manifest"), ("corrupt", "checksum"), ("no_reset", "matched reset")])
def test_comparison_rejects_bad_run(tmp_path, problem, message):
    a = run(tmp_path / "a", "fresh_vla")
    b = run(tmp_path / "b", "fresh_vla" if problem == "duplicate" else "nominal_replay",
            records=problem != "partial", reset_match=None if problem == "no_reset" else "hash",
            manifest={"manifest_sha256": "different"} if problem == "wrong_manifest" else None)
    if problem == "corrupt":
        with (b / "ledger.jsonl").open("ab") as stream:
            stream.write(b"\n")
    with pytest.raises(ValueError, match=message):
        COMPARE.combine([a, b], CONFIG, MANIFEST)
