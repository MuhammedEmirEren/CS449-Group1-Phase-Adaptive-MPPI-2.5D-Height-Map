import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.evaluation import phases
from phase_mppi.phases import ControllerSpec, PhaseObservation, Pose
from phase_mppi.phases.configuration import POLICY
from phase_mppi.phases.contracts import content_hash
from phase_mppi.vla.dataset import file_hash, read_json, write_json
from phase_mppi.vla.references import authorize_development_reference
from phase_mppi.vla.trajectory import load_trajectory, save_trajectory
from phase_fixtures import component_config, components
from test_trajectory import fixture_trace

ROOT = Path(__file__).resolve().parents[1]


def build_components(config, *, allow_provisional=False):
    """A synthetic provider used only to test the integration runner."""
    def observe(episode_path, index):
        trace = load_trajectory(episode_path)
        m, a = trace.metadata, trace.arrays
        return PhaseObservation(case=CaseKey(**m["case"]), reset_hash=m["reset_hash"],
            state_index=index, time_s=float(a["time_s"][index]),
            controller=ControllerSpec.from_metadata(m["action_metadata"]),
            ee_pose=Pose(a["ee_xyz"][index], a["ee_quat_xyzw"][index]),
            object_poses_wxyz=dict(zip(m["object_names"], a["object_poses_wxyz"][index])),
            roles=m["scene_roles"], official_success=bool(a["success"][index]),
            grasped=bool(a["grasped"][index]), gripper_qpos=a["gripper_qpos"][index])
    return components(observe=observe)


def bad_adapter(config, *, allow_provisional=False):
    from dataclasses import replace
    base = build_components(config)
    return components(observe=lambda trace, i: replace(base.observe(trace, i), official_success=True))


def setup_run(tmp_path, monkeypatch, *, full=False, configs=False):
    monkeypatch.setattr(phases, "source_identity", lambda repo: dict(
        code_revision="synthetic", implementation_hash="e"*64, worktree_dirty=False))
    run = tmp_path / "data/nominal/demo"
    manifest = tmp_path / "data/manifests/demo"
    manifest.mkdir(parents=True)
    entries = []
    requested = [CaseKey(t, i, 0) for t in range(10) for i in range(3)] if full else [CaseKey(0, 0, 0)]
    for case in requested:
        arrays, metadata = fixture_trace()
        failure = case.task_id == 5 and case.init_state_idx in (0, 1)
        strict = not (case.task_id == 5 or (case.task_id == 0 and case.init_state_idx == 2))
        metadata.update(case=case.to_dict(), object_names=["bowl", "plate"],
                        scene_roles=dict(bowl="bowl", plate="plate"), steps=3, reset_hash="0"*64,
                        success=not failure)
        arrays["object_poses_wxyz"] = np.tile(arrays["object_poses_wxyz"], (1, 2, 1))
        arrays["object_poses_wxyz"][:, 1, 0] = 0.2
        if failure:
            arrays["success"][:] = False
        metadata["action_metadata"].update(
            order=["dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"],
            frame="world (inherited relative OSC_POSE; inspect controller scales)",
            units="normalized controller inputs; not world displacements",
            gripper="+1 closes / -1 opens; inherited OFT conversion applied once", control_freq=20,
            output_min=[-0.05]*3+[-0.5]*3, output_max=[0.05]*3+[0.5]*3)
        episode = run / case.slug
        trace = save_trajectory(episode, arrays, metadata)
        write_json(episode / "replay.json", dict(passed=strict,
            trajectory_sha256=trace.metadata["trajectory_sha256"], initial_atol=1e-7,
            ee_coordinate_atol=0.003, actions_equal=True, official_success=not failure,
            termination_matches=True, success_matches=True, max_sim_state_error=0.0,
            max_coordinate_error_m=0.0, initial_errors=dict(sim_state=0.0, ee_xyz=0.0,
                ee_quat_xyzw=0.0, proprio=0.0, object_poses_wxyz=0.0 if strict else 0.002)))
        if failure:
            (episode / "replay.json").unlink()  # Recorder replays original successes only.
        entries.append(dict(case=case.to_dict(), episode_path=episode.relative_to(tmp_path).as_posix(),
                            validation_status="verified" if strict else "unavailable",
                            provisional_authorization=None))
    write_json(manifest / "reference_index.json", dict(schema_version=1, run_id="demo", references=entries))
    write_json(manifest / "archive.json", dict(archive_sha256="a"*64))
    if full:
        authorize_development_reference(tmp_path, "demo", CaseKey(5, 2, 0), reason="Synthetic development fixture")
    inventory = [dict(path=p.relative_to(run).as_posix(), bytes=p.stat().st_size, sha256=file_hash(p))
                 for p in sorted(run.rglob("*")) if p.is_file()]
    write_json(manifest / "file_inventory.json", inventory)
    selected = []
    for entry in read_json(manifest / "reference_index.json")["references"]:
        status, case = entry["validation_status"], entry["case"]
        split = ("development" if status == "verified" and case["init_state_idx"] == 0 else
                 "consistency" if status == "verified" else "provisional_development"
                 if status == "provisional" else "diagnostic")
        selected.append(dict(case=case, split=split))
    cases = tmp_path / "cases.json"
    write_json(cases, dict(schema_version=1, run_id="demo", cases=selected,
                           reference_index_content_sha256=content_hash(read_json(manifest / "reference_index.json"))))
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    write_json(config_dir / "integration.json", POLICY)
    (config_dir / "schema.json").write_bytes((ROOT / "configs/phases/schema.json").read_bytes())
    if configs:
        for kind in ("fsm", "masks", "alignment"):
            write_json(config_dir / f"{kind}.json", component_config(kind))
    return cases, config_dir, run


def test_all_thirty_cases_and_failed_originals_remain_in_blocked_ledger(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch, full=True)
    summary = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "report")
    assert summary["requested_cases"] == 30 and summary["executed_cases"] == summary["error_cases"] == 0
    assert summary["reference_counts"] == dict(verified=26, provisional=1, unavailable=3)
    assert summary["original_native_successes"] == 28
    assert summary["split_counts"] == dict(development=9, consistency=17, provisional_development=1, diagnostic=3)
    assert not summary["acceptance_passed"] and summary["gates"]["offline_execution"] == "blocked"
    rows = [json.loads(line) for line in (tmp_path / "report/cases.jsonl").read_text().splitlines()]
    assert len(rows) == 30 and len([r for r in rows if r["original_native_success"] is False]) == 2
    failed = [r for r in rows if r["original_native_success"] is False]
    assert all(r["original_replay_passed"] is None and r["original_replay_status"] == "not_run_original_failure"
               and r["analysis_status"] == "blocked" for r in failed)
    assert not rows[17]["reference_available"]
    assert summary["data_integrity"]["passed"]


def test_recorded_adapter_contract_exports_aligned_states_and_never_upgrades_provisional(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch, full=True, configs=True)
    summary = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "strict",
                                      components_factory="test_phase_evaluation:build_components")
    assert summary["executed_cases"] == 30 and summary["error_cases"] == 0
    assert not summary["acceptance_passed"]  # Computation is not manual/online validation.
    with np.load(tmp_path / "strict/task00_init000_seed0/labels.npz", allow_pickle=False) as labels:
        assert labels["state_phase"].shape == (4,) and labels["action_phase"].shape == (3,)
        assert labels["action_mask"].shape == (3, 7)
    provisional_path = tmp_path / "strict/task05_init002_seed0/labels.npz"
    with np.load(provisional_path, allow_pickle=False) as labels:
        assert not labels["planning_allowed"].any()
    development = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "development",
        components_factory="test_phase_evaluation:build_components", allow_provisional=True)
    assert development["executed_cases"] == 30 and development["error_cases"] == 0
    rows = [json.loads(line) for line in (tmp_path / "development/cases.jsonl").read_text().splitlines()]
    assert rows[17]["reference_loaded"] and not rows[17]["benchmark_eligible"]


def test_data_corruption_factory_and_adapter_errors_are_visible(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch, configs=True)
    report = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "bad_factory",
                                     components_factory="test_phase_evaluation:missing_factory")
    assert report["error_cases"] == 1 and report["gates"]["offline_execution"] == "failed"
    report = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "bad_adapter",
                                     components_factory="test_phase_evaluation:bad_adapter")
    assert report["error_cases"] == 1
    row = json.loads((tmp_path / "bad_adapter/cases.jsonl").read_text())
    assert "native success" in row["runtime_error"]
    path = run / "task00_init000_seed0/trajectory.npz"
    path.write_bytes(path.read_bytes() + b"corrupt")
    report = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "corrupt")
    assert report["error_cases"] == 1 and not report["data_integrity"]["passed"]


def test_output_is_append_only_and_cannot_be_written_inside_data(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="outputs"):
        phases.evaluate_offline(tmp_path, "demo", config, cases, run / "new_analysis")
    phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "report")
    with pytest.raises(FileExistsError):
        phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "report")


def test_missing_successful_replay_is_an_error_even_if_inventory_omits_it(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch)
    (run / "task00_init000_seed0/replay.json").unlink()
    inventory_path = tmp_path / "data/manifests/demo/file_inventory.json"
    inventory = [p for p in read_json(inventory_path) if not p["path"].endswith("/replay.json")]
    write_json(inventory_path, inventory)
    report = phases.evaluate_offline(tmp_path, "demo", config, cases, tmp_path / "report")
    assert report["data_integrity"]["passed"] and report["error_cases"] == 1


@pytest.mark.parametrize("problem", ["duplicate", "missing", "split", "path"])
def test_frozen_manifest_rejects_case_loss_reclassification_or_unsafe_paths(tmp_path, monkeypatch, problem):
    cases, config, run = setup_run(tmp_path, monkeypatch)
    data = read_json(cases)
    if problem == "duplicate":
        data["cases"].append(data["cases"][0])
    elif problem == "missing":
        data["cases"] = []
    elif problem == "split":
        data["cases"][0]["split"] = "consistency"
    else:
        index_path = tmp_path / "data/manifests/demo/reference_index.json"
        index = read_json(index_path)
        index["references"][0]["episode_path"] = "../escape"
        write_json(index_path, index)
        data["reference_index_content_sha256"] = content_hash(index)
    write_json(cases, data)
    with pytest.raises(ValueError):
        phases.frozen_cases(tmp_path, "demo", cases)


def test_online_mode_is_explicit_preflight_not_a_simulated_result(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch)
    index = tmp_path / "data/manifests/demo/reference_index.json"
    manifest = tmp_path / "pilot.json"
    specs = [dict(case=CaseKey(0, 0, 0).to_dict(), family="nominal", requested_shift_m=[0, 0, 0]),
             dict(case=CaseKey(0, 0, 0, variant_id="shift").to_dict(), family="object_only",
                  requested_shift_m=[0.05, 0, 0])]
    write_json(manifest, dict(schema_version=1, run_id="demo", driver="nominal_replay_observer",
                             reference_index_content_sha256=content_hash(read_json(index)), cases=specs))
    report = phases.evaluate_online_preflight(tmp_path, config, manifest, tmp_path / "online")
    assert report["mode"] == "online_preflight" and report["executed_cases"] == 0
    assert not report["acceptance_passed"]
    rows = [json.loads(line) for line in (tmp_path / "online/cases.jsonl").read_text().splitlines()]
    assert all(r["realized_shift_m"] is None and r["original_native_success"] is None for r in rows)
    specs[1]["requested_shift_m"] = [-0.05, 0, 0]
    write_json(manifest, dict(schema_version=1, run_id="demo", driver="nominal_replay_observer",
                             reference_index_content_sha256=content_hash(read_json(index)), cases=specs))
    with pytest.raises(ValueError):
        phases.evaluate_online_preflight(tmp_path, config, manifest, tmp_path / "invalid")


def test_cli_exit_codes_distinguish_diagnostics_errors_and_strict_acceptance(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("evaluate_phases_cli", ROOT / "scripts/evaluate_phases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    report = dict(mode="offline", requested_cases=30, executed_cases=0, error_cases=0,
                  acceptance_passed=False, gates=dict(offline_execution="blocked"))
    monkeypatch.setattr(module, "evaluate_offline", lambda *args, **kwargs: report)
    assert module.main(["--output", str(tmp_path)]) == 0
    assert module.main(["--output", str(tmp_path), "--strict-acceptance"]) == 2
    report["error_cases"] = 1
    assert module.main(["--output", str(tmp_path)]) == 1


def test_frozen_index_identity_survives_windows_linux_line_endings(tmp_path, monkeypatch):
    cases, config, run = setup_run(tmp_path, monkeypatch)
    index = tmp_path / "data/manifests/demo/reference_index.json"
    payload = index.read_bytes().replace(b"\r\n", b"\n")
    index.write_bytes(payload)
    before = phases.frozen_cases(tmp_path, "demo", cases)
    index.write_bytes(payload.replace(b"\n", b"\r\n"))
    after = phases.frozen_cases(tmp_path, "demo", cases)
    assert before == after
