"""Two separately saved runs pair by case, while incompatible exports fail closed."""

import hashlib
import importlib.util
import json

import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.evaluation.ledger import REPO, VariantManifest, load_evaluation_config, new_record

CONFIG = load_evaluation_config()
MANIFEST = VariantManifest(CONFIG.variant_manifest)
CASE = CaseKey(0, 0, 0)
RESET = MANIFEST.row(CASE)["reset_hash"]
SPEC = importlib.util.spec_from_file_location("run_comparison", REPO / "scripts/compare_benchmark_runs.py")
COMPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPARE)


def run(directory, name, *, success=True, reset_match="hash", records=True, manifest=None):
    directory.mkdir()
    meta = dict(manifest=manifest or MANIFEST.identity(), config=CONFIG.to_dict(),
                selection=dict(tasks=[0], inits=[0], seed=0, variants=["nominal"], cases=1),
                methods={name: {"name": name}}, runtime={"platform": name})
    row = new_record(name, CASE, CONFIG.episode_cap, status="success" if success else "failure",
        official_success=success, reason=None if success else "episode_cap",
        end_reason="success" if success else "episode_cap", steps=70 if success else 320,
        reset_hash=RESET if reset_match == "hash" else "other-platform-hash", reset_match=reset_match,
        manifest_reset_hash=RESET, manifest_status="valid")
    data = (json.dumps(row) + "\n").encode() if records else b""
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
