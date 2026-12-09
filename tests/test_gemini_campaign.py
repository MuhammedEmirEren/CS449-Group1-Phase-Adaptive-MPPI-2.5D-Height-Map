import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gemini_development as dev  # noqa: E402
from gemini_evaluation_campaign import GROUPS, METHOD, SELECTIVE_METHOD, GeminiCampaign, case_key, comparison  # noqa: E402
from phase_mppi.evaluation.gemini_method import GeminiDecisionMPPI  # noqa: E402


def test_disjoint_development_cases_and_unusable_old_holdouts():
    cases = dev.read_json(dev.CASES)
    dev.validate_cases(cases)
    contaminated = dict(cases, small=dev.read_json(ROOT / "configs/evaluation/selective-readiness-holdout-small.json")["cases"])
    with pytest.raises(ValueError, match="outside both"):
        dev.validate_cases(contaminated)
    assert {p.threshold for p in dev.pilots().values()} >= {.3, .5, .7}


def test_completed_screen_accepts_only_repeat_verified_pilot_rows(tmp_path, monkeypatch):
    import hashlib
    import subprocess

    cases = dev.read_json(dev.CASES)["large"]
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    monkeypatch.setattr(dev, "REPO", tmp_path)
    protocol = tmp_path / "configs/evaluation/shift-15-20cm.json"
    protocol.parent.mkdir(parents=True)
    shutil.copy(ROOT / "configs/evaluation/shift-15-20cm.json", protocol)
    bad = dict(cases[1], variant_id="object_only/y+0.15")
    def build(cmd, **kwargs):
        screen = tmp_path / "large-screen"
        screen.mkdir()
        rows = [dict(case=c, status="valid", checks={"repeat_reset_hash_equal": True}) for c in cases]
        rows.append(dict(case=bad, status="error"))
        raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
        (screen / "manifest.jsonl").write_bytes(raw)
        dev.save(screen / "summary.json", dict(manifest_sha256=hashlib.sha256(raw).hexdigest(),
                 status_counts=dict(error=1), variant_config_sha256="test"))
        return subprocess.CompletedProcess(cmd, 1)
    monkeypatch.setattr(dev.subprocess, "run", build)
    dev.prepare_screen(cases)
    assert (tmp_path / "large-protocol.json").is_file()
    with pytest.raises(ValueError, match="did not verify"):
        dev.prepare_screen([bad])
    (tmp_path / "large-screen/manifest.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="does not match"):
        dev.prepare_screen(cases)


def test_failed_gemini_preflight_starts_no_simulator_or_pilot(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    def unavailable(*args):
        raise dev.SelectorFailure("http_400")
    monkeypatch.setattr(dev, "query", unavailable)
    monkeypatch.setattr(dev.subprocess, "run", lambda *a, **kw: pytest.fail("Simulator should not start"))
    with pytest.raises(ValueError, match="Gemini preflight failed .*http_400"):
        dev.score("compact", dev.read_json(dev.CASES), dev.pilots(), workers=1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("group,size,successes", [("gemini-small", 108, 100), ("gemini-large", 45, 39)])
def test_every_archive_identity_and_inspector_options(group, size, successes, tmp_path, monkeypatch):
    campaign = GeminiCampaign(group)
    campaign.root, campaign.control = tmp_path / "archive", tmp_path / "control"
    monkeypatch.setattr("gemini_evaluation_campaign.FROZEN", tmp_path / "absent.json")
    status = campaign.status()
    assert status["groups"][0]["total"] == size and sum(r["official_success"] for r in campaign.baselines) == successes
    assert not status["can_run"] and "freeze" in status["run_unavailable_reason"]
    for name, methods in campaign.by_case.items():
        archived = campaign.archived_identity(name)
        config = campaign.config_for(name)
        adapter = GeminiDecisionMPPI(campaign.protocol.nominal_run_id, config_path=config,
            rollout_workers=campaign.settings[name]["workers"], camera_free_worker=True,
            allow_provisional=methods[SELECTIVE_METHOD]["case"]["task_id"] == 5)
        ident = adapter.identity()
        assert all(ident[k] == v for k,v in archived.items() if k != "name")
        assert campaign.case_artifact(group, name, METHOD, "trace") != campaign.case_artifact(group, name, SELECTIVE_METHOD, "trace")
    with pytest.raises(FileNotFoundError):
        campaign.case_artifact(group, "../outside", METHOD, "trace")
    assert SELECTIVE_METHOD in campaign.case_details(group, name)["methods"]
    assert campaign.root != campaign.source


def test_timing_cohorts_keep_mismatches_and_failures_visible():
    rows = GeminiCampaign(next(iter(GROUPS))).baselines
    old = [next(r for r in rows if r["official_success"]), next(r for r in rows if not r["official_success"])]
    trial = [dict(r, method=METHOD, gemini=dict(queries=2, fallbacks=1, latency_s=3.0)) for r in old]
    report = comparison(old + trial)
    assert report["matched"][METHOD]["cases"] == 2 and report["both_success"][METHOD]["cases"] == 1
    assert report["matched"][METHOD]["api_fallback_rate"] == .5
    assert report["matched"][METHOD]["mean_api_latency_s"] == 1.5
    assert report["matched"][METHOD]["total_wall_s"] == sum(r["timings_s"]["total"] for r in old)
    trial[1]["reset_hash"] = "different"
    report = comparison(old + trial)
    assert len(report["reset_hash_mismatches"]) == 1 and report["matched_cases"] == 1
    assert report["unmatched_resets"] == 1 and report["tolerance_matched_cases"] == 0
    assert report["all_cases"][METHOD]["cases"] == 2
    assert json.dumps(report, allow_nan=False)
    report = comparison(old + trial, {case_key(trial[1]["case"])})
    assert report["matched_cases"] == 2 and report["unmatched_resets"] == 0
    assert report["reset_hash_mismatches"][0]["within_tolerance"] and report["tolerance_matched_cases"] == 1


def test_gemini_checkpoint_reload_reset_audit_and_config_pin(tmp_path, monkeypatch):
    import gemini_evaluation_campaign as module

    campaign = GeminiCampaign("gemini-large")
    campaign.root = tmp_path / "archive"
    campaign.control = tmp_path / "control"
    frozen = tmp_path / "frozen.json"
    monkeypatch.setattr(module, "FROZEN", frozen)
    settings = dev.read_json(dev.DEV_CONFIG)
    dev.save(frozen, settings)
    dev.save(campaign.root / "protocol.json", dict(selector_sha256=dev.sha(frozen), source_sha256={}))
    name = next(iter(campaign.by_case))
    directory = campaign.case_directory(name)
    row = dict(campaign.by_case[name][SELECTIVE_METHOD], method=METHOD, reset_hash="mismatch",
               gemini=dict(queries=1, fallbacks=0, latency_s=.01))
    identity = dict(campaign.archived_identity(name), name=METHOD, selector=settings, selector_sha256=dev.sha(frozen))
    dev.save(directory / "run.json", dict(manifest=campaign.manifest.identity(), config=campaign.protocol.to_dict(),
        runtime=dict(source_sha256={}), artifacts=dict(traces=True, videos=False, live_rgb=False, profile_mppi=True),
        methods={METHOD: identity}))
    ledger = directory / "ledger.jsonl"
    ledger.write_text(json.dumps(row) + "\n")
    dev.save(directory / "summary.json", dict(finished_utc="2026-01-01", ledger_sha256=dev.sha(ledger)))
    trace = campaign.case_artifact(campaign.group, name, METHOD, "trace")
    trace.parent.mkdir(parents=True)
    shutil.copyfile(campaign.case_artifact(campaign.group, name, SELECTIVE_METHOD, "trace"), trace)
    campaign._validate_trial(directory, name)
    assert not dev.read_json(directory / "checkpoint.json")["reset_hash_equal"]
    assert max(dev.read_json(directory / "reset_mismatch.json")["max_abs_reset_delta"].values()) == 0
    assert campaign.run_case(name) == row  # no simulator or API on resume
    campaign.export()
    exported = dev.read_json(campaign.root / "comparison.json")
    assert exported["matched_cases"] == 1 and exported["tolerance_matched_cases"] == 1
    dev.save(frozen, dict(settings, threshold=.99))
    with pytest.raises(ValueError, match="frozen configuration"):
        campaign._checkpoint(name, verify=True)