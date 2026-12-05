"""Cost ablations: no height map / clearance, and no nominal-deviation cost."""

import json
import hashlib
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from heightmap_fixtures import DOWN
from phase_mppi.controllers import CostWeights, MPPI, MPPIConfig, RolloutBatch, load_config
from phase_mppi.controllers.costs import trajectory_costs
from phase_mppi.evaluation.ledger import read_jsonl
from phase_mppi.evaluation.mppi_method import (
    COST_ABLATION_METHODS, NoHeightMapMPPI, NoNominalCostMPPI, PhaseAdaptiveMPPI,
)
from test_mppi import Predictor, inputs

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
RUN_ID = "20261019T210917210892Z"
NO_MAP_CONFIG = REPO / "configs/mppi/ablation-no-heightmap-k32-h5.json"
NO_NOMINAL_CONFIG = REPO / "configs/mppi/ablation-no-nominal-cost-k32-h5.json"
BASELINE_CONFIG = REPO / "configs/mppi/six-axis-k32-h5.json"


def approach_batch(ref):
    actions = np.broadcast_to(np.array(ref.actions[:3]), (2, 3, 7))
    xyz = np.array([[[.2, .2, 1.4]] * 3, [[.2, .2, .91]] * 3])
    return actions, RolloutBatch(xyz, "surrogate", ee_quat_xyzw=DOWN)


def test_without_a_map_clearance_is_zero_and_other_terms_are_unchanged():
    state, ref, phase, height_map = inputs(phase="APPROACH")
    actions, batch = approach_batch(ref)
    with_map = MPPIConfig(costs=CostWeights(clearance=1))
    no_map = MPPIConfig(costs=CostWeights(clearance=0))
    mapped, mapped_terms, _ = trajectory_costs(batch, actions, actions[0], actions[0, 0], phase, height_map, with_map)
    costs, terms, exact = trajectory_costs(batch, actions, actions[0], actions[0, 0], phase, None, no_map)
    assert mapped_terms["clearance"][1] > 0
    np.testing.assert_array_equal(terms["clearance"], [0, 0])
    for name in ("goal", "smoothness", "nominal"):
        np.testing.assert_array_equal(terms[name], mapped_terms[name])
    np.testing.assert_allclose(costs, mapped - mapped_terms["clearance"])
    assert not exact.any()


def test_without_a_map_no_candidate_is_rejected_by_map_policy():
    state, ref, phase, height_map = inputs(phase="APPROACH")
    actions, batch = approach_batch(ref)
    xyz = batch.ee_xyz.copy()
    xyz[:, :, 0] = 10
    far = replace(batch, ee_xyz=xyz)
    rejecting = replace(height_map, config=replace(height_map.config, out_of_bounds_policy="reject"))
    cfg = MPPIConfig(costs=CostWeights(clearance=0))
    assert np.isinf(trajectory_costs(far, actions, actions[0], actions[0, 0], phase, rejecting, cfg)[0]).all()
    assert np.isfinite(trajectory_costs(far, actions, actions[0], actions[0, 0], phase, None, cfg)[0]).all()


def test_missing_map_requires_an_explicit_zero_clearance_weight():
    state, ref, phase, height_map = inputs()
    actions, batch = approach_batch(ref)
    with pytest.raises(ValueError, match="zero clearance"):
        trajectory_costs(batch, actions, actions[0], actions[0, 0], phase, None, MPPIConfig())
    with pytest.raises(ValueError, match="zero clearance"):
        MPPI(Predictor(), MPPIConfig(), use_height_map=False)
    with pytest.raises(ValueError, match="HeightMap"):
        MPPI(Predictor(), MPPIConfig(costs=CostWeights(clearance=0))).act(state, ref, phase, None)


def test_controller_plans_without_a_map_and_refuses_one():
    state, ref, phase, height_map = inputs()
    config = MPPIConfig(samples=64, temperature=.1, costs=CostWeights(clearance=0))
    action, report = MPPI(Predictor(), config, use_height_map=False).act(state, ref, phase, None)
    assert report["status"] == "optimized" and action[0] > ref.actions[0][0]
    assert not any(report["cost_terms"]["clearance"])
    with pytest.raises(ValueError, match="must not receive"):
        MPPI(Predictor(), config, use_height_map=False).act(state, ref, phase, height_map)
    # Matching randomness: with and without the map, a zero clearance weight gives the same plan.
    mapped, _ = MPPI(Predictor(), config).act(state, ref, phase, height_map)
    np.testing.assert_array_equal(action, mapped)


def test_no_nominal_cost_keeps_the_reference_prior_and_importance_term():
    state, ref, phase, height_map = inputs()
    base = load_config(BASELINE_CONFIG)
    config = replace(load_config(NO_NOMINAL_CONFIG), noise_std=(.25, .25, .25), phase_overrides={})
    backend = Predictor()
    _, report = MPPI(backend, config).act(state, ref, phase, height_map)
    np.testing.assert_array_equal(backend.batches[0][0], np.array(ref.actions[:5]))
    assert "importance" in report["cost_terms"] and any(report["cost_terms"]["nominal"])
    costs, terms = np.array(report["costs"]), report["cost_terms"]
    expected = sum(getattr(config.costs, name) * np.array(terms[name])
                   for name in ("goal", "clearance", "smoothness"))
    np.testing.assert_allclose(costs, expected)
    assert base.costs.nominal > 0 and config.costs.nominal == 0


@pytest.mark.parametrize("path,weight", [(NO_MAP_CONFIG, "clearance"), (NO_NOMINAL_CONFIG, "nominal")])
def test_ablation_configs_change_only_one_weight_of_the_warm_start_config(path, weight):
    baseline, ablation = json.loads(BASELINE_CONFIG.read_text()), json.loads(path.read_text())
    assert baseline["costs"][weight] > 0 and ablation["costs"][weight] == 0
    ablation["costs"][weight] = baseline["costs"][weight]
    assert ablation == baseline


def test_ablation_methods_record_identity_and_refuse_wrong_configs():
    assert set(COST_ABLATION_METHODS) == {"phase_adaptive_no_heightmap", "phase_adaptive_no_nominal_cost"}
    no_map = NoHeightMapMPPI(RUN_ID, config_path=NO_MAP_CONFIG, rollout_workers=8, camera_free_worker=True)
    identity = no_map.identity()
    assert identity["name"] == "phase_adaptive_no_heightmap" and identity["height_map"] is False
    assert "heightmap_config_sha256" not in identity and identity["mask_mode"] == "reduced"
    assert identity["controller_config_sha256"] == load_config(NO_MAP_CONFIG).sha256
    no_nominal = NoNominalCostMPPI(RUN_ID, config_path=NO_NOMINAL_CONFIG)
    assert no_nominal.identity()["nominal_deviation_cost"] is False and no_nominal.use_height_map
    with pytest.raises(ValueError, match="zero clearance"):
        NoHeightMapMPPI(RUN_ID, config_path=BASELINE_CONFIG)
    with pytest.raises(ValueError, match="zero nominal"):
        NoNominalCostMPPI(RUN_ID, config_path=BASELINE_CONFIG)
    # The original method's identity is unchanged, so earlier shards still compare verbatim.
    original = PhaseAdaptiveMPPI(RUN_ID, config_path=BASELINE_CONFIG).identity()
    assert "height_map" not in original and "nominal_deviation_cost" not in original


def test_evaluator_refuses_to_share_an_ablation_config_with_other_mppi_methods(tmp_path):
    from evaluate_cases import main

    common = ["--tasks", "0", "--inits", "0", "--variants", "nominal", "--output", str(tmp_path / "run")]
    with pytest.raises(SystemExit):
        main([*common, "--methods", "phase_adaptive_mppi", "phase_adaptive_no_heightmap",
              "--mppi-config", str(NO_MAP_CONFIG)])
    with pytest.raises(SystemExit):
        main([*common, "--methods", "phase_adaptive_no_nominal_cost"])
    assert not (tmp_path / "run").exists()


def fabricate_ablation(campaign, case, source):
    """Relabel an archived warm-start case as an ablation result for offline plumbing tests."""
    from cost_ablation_campaign import stem

    name = stem(case)
    method = campaign.spec.method
    target = campaign.results_folder(campaign.experiment) / "local" / name
    shutil.copytree(source / "cases" / name, target)
    rows = read_jsonl(target / "ledger.jsonl")
    for row in rows:
        row["method"] = method
    (target / "ledger.jsonl").write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                                         encoding="utf-8")
    run = json.loads((target / "run.json").read_text())
    identity = run["methods"].pop("phase_adaptive_mppi")
    run["methods"][method] = dict(identity, name=method,
                                  controller_config_sha256=load_config(campaign.config_path).sha256)
    (target / "run.json").write_text(json.dumps(run), encoding="utf-8")
    summary = json.loads((target / "summary.json").read_text())
    summary["ledger_sha256"] = hashlib.sha256((target / "ledger.jsonl").read_bytes()).hexdigest()
    (target / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (target / "traces" / "phase_adaptive_mppi").rename(target / "traces" / method)


@pytest.fixture
def short_root():
    # Case folders nest deeply; pytest's own temporary paths exceed Windows' 260-character limit.
    with tempfile.TemporaryDirectory(prefix="ca") as root:
        yield Path(root)


@pytest.mark.parametrize("experiment", ["no-heightmap", "no-nominal-cost"])
def test_campaign_reports_pending_cases_then_pairs_with_the_warm_start(short_root, experiment):
    from cost_ablation_campaign import WARM_START, CostAblationCampaign, stem

    campaign = CostAblationCampaign(experiment, short_root / "r")
    campaign.archive = short_root / "a"
    status = campaign.status()
    group, = status["groups"]
    assert "input_error" not in group, group.get("input_error")
    assert group["total"] == 45 and group["local"] == 0 and status["can_run"]
    assert group["scores"]["phase_adaptive_mppi"]["pooled"]["successes"] == 40
    assert campaign.check_config()["changed_weight"] == campaign.spec.weight

    cases = campaign.case_list(experiment)
    for case in cases:
        fabricate_ablation(campaign, case, WARM_START)
    campaign.compare(cases)
    report = campaign.comparison()
    assert report["matched_cases"] == 45 and not report["different_resets"]
    outcomes = report["paired_with_warm_start"]["outcomes"]
    assert outcomes["both"] == 40 and outcomes["neither"] == 5
    assert report["timing"][campaign.spec.method]["cases"] == 45
    assert report["motion"]["phase_adaptive_mppi"]["median_ee_path_m"] > 0
    details = campaign.case_details(experiment, stem(cases[0]))
    assert {"fresh_vla", "nominal_replay", "phase_adaptive_mppi", campaign.spec.method} <= set(details["methods"])
    assert details["methods"][campaign.spec.method]["trace_metrics"]["ee_path_m"] > 0
    status = campaign.status()
    assert status["groups"][0]["local"] == 45 and not status["can_run"]
    assert campaign.archive_results() == campaign.archive
    assert len(list((campaign.archive / "cases").iterdir())) == 45
    assert json.loads((campaign.archive / "checksums.json").read_text())["comparison.json"]["sha256"]


def test_campaign_rollout_worker_count_is_configurable(short_root, monkeypatch):
    from cost_ablation_campaign import WORKERS_ENV, CostAblationCampaign

    assert CostAblationCampaign("no-heightmap", short_root).rollout_workers == 8
    campaign = CostAblationCampaign("no-heightmap", short_root, rollout_workers=2)
    assert campaign.worker_args[-2:] == ("--rollout-workers", "2") and "--profile-mppi" in campaign.worker_args
    assert campaign.status()["rollout_workers"] == 2
    monkeypatch.setenv(WORKERS_ENV, "1")
    assert CostAblationCampaign("no-nominal-cost", short_root).rollout_workers == 1
    with pytest.raises(ValueError, match="between 1 and 8"):
        CostAblationCampaign("no-heightmap", short_root, rollout_workers=9)
