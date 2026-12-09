"""Checks for the cold-start controller and the queued benchmark handoff."""

import sys
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.controllers import MPPI, load_config
from phase_mppi.evaluation.ledger import REPO
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI
from phase_fixtures import components
from test_mppi import Predictor, inputs

sys.path.insert(0, str(REPO / "scripts"))

import run_full_space_baseline_rerun as rerun  # noqa: E402
from evaluate_phase_ablation_case import ColdStartMPPI  # noqa: E402
from evaluation_campaign import read_json, save_json  # noqa: E402
from reference_free_mppi import LivePlanningFSM, ReferenceFreeMPPI  # noqa: E402


def test_cold_start_keeps_the_reference_prior_and_discards_only_previous_plan():
    config = load_config(REPO / "configs/mppi/six-axis-k32-h5.json")
    warm = PhaseAdaptiveMPPI.__new__(PhaseAdaptiveMPPI)
    cold = ColdStartMPPI.__new__(ColdStartMPPI)
    first = inputs()
    second = inputs(1, previous=first[2])
    for method in (warm, cold):
        method.prior_mask_policy = None
        method.controller = MPPI(Predictor(), config)
        method.last_action = None
        state, method.reference, method.phase, method.height_map = first
        method.last_action, _ = method._plan(state)
        state, method.reference, method.phase, method.height_map = second
    _, warm_report = warm._plan(state)
    _, cold_report = cold._plan(state)
    assert warm_report["warm_start_used"] and not cold_report["warm_start_used"]
    assert warm_report["nominal_action"] == cold_report["nominal_action"]
    assert warm.controller.rng.bit_generator.state == cold.controller.rng.bit_generator.state
    cold_batch = cold.controller.rollout.batches[-1]
    np.testing.assert_array_equal(cold_batch[0], cold_batch[1])


def test_reference_free_planning_uses_live_masks_without_an_aligner():
    config = load_config(REPO / "configs/mppi/six-axis-k32-h5.json")
    state, reference, phase, height_map = inputs()

    def no_alignment(*args):
        pytest.fail("Reference-free planning invoked trajectory alignment.")

    fsm = LivePlanningFSM(components(advance=lambda *_: phase.decision, align=no_alignment,
                                     mask=lambda *_: phase.action_mask), "a" * 64)
    actual = fsm.update(state)
    assert actual.planning_allowed and actual.reference_status == "unavailable"
    assert actual.next_context.reference_hash is None and actual.alignment.cursor is None
    with pytest.raises(ValueError, match="only live observations"):
        fsm.update(state, nominal_ref=reference)

    method = ReferenceFreeMPPI.__new__(ReferenceFreeMPPI)
    method.config, method.phase, method.height_map = config, actual, height_map
    method.last_action = method._warm = None
    method.rng, method.backend = np.random.default_rng(config.seed), Predictor()
    action, report = method._plan(state)
    assert action is not None and report["reference_mode"] == "live_prior"
    assert report["candidate_sequences"] == 32 and report["horizon"] == 5
    np.testing.assert_array_equal(method.backend.batches[0][0, :, :6], 0.)
    np.testing.assert_array_equal(method.backend.batches[0][:, :, -1], -1.)


@pytest.mark.parametrize("reference_free", [False, True])
def test_ablation_waits_for_its_prerequisite_and_compares_with_original(tmp_path, monkeypatch, reference_free):
    baseline = rerun.PhaseAdaptiveRerun(tmp_path / "warm")
    if reference_free:
        prerequisite = rerun.ColdStartRerun(tmp_path / "cold")
        ablation = rerun.ReferenceFreeRerun(tmp_path / "no-ref")
    else:
        prerequisite = baseline
        ablation = rerun.ColdStartRerun(tmp_path / "cold")
    case = ablation.case_list(rerun.FULL_SPACE_GROUP)[0]
    prerequisite.control.mkdir(parents=True)
    save_json(prerequisite.state_path, {"state": "running"})
    monkeypatch.setattr(ablation, "case_list", lambda group: [case])
    monkeypatch.setattr(ablation, "pin_local_sources", lambda **kwargs: None)
    checkpoints = []
    started = []
    calls = [True, False]

    def wait(seconds):
        assert read_json(ablation.state_path)["state"] == "queued"
        assert not started and not checkpoints
        if calls.pop():
            save_json(prerequisite.state_path, {"state": "complete"})

    def read_checkpoint(path: Path, cases, methods):
        assert not calls and path == baseline.checkpoint(rerun.stem(case))
        assert cases == [case] and methods == ("phase_adaptive_mppi",)
        checkpoints.append(path)
        return [{"case": case}]

    monkeypatch.setattr(rerun, "sleep", wait)
    monkeypatch.setattr(baseline, "read_shard", read_checkpoint)
    monkeypatch.setattr(ablation, "run_matched", lambda cases, rows: started.append((cases, rows)))
    ablation.run_after(prerequisite, reference=baseline)
    assert len(checkpoints) == 1 and started == [([case], [{"case": case}])]
