"""Phase gate, guarded replay, anchor reuse and diagnostic denominators."""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from phase_mppi.controllers import MPPI, MPPIConfig, RolloutBatch
from phase_mppi.controllers.simulator import ProbeContacts
from phase_mppi.evaluation.adaptation_gate import (
    MPPI_ACTIVE, REFERENCE_ONLY, PhaseAdaptationGate, guarded_prefix, load_gate_config,
)
from phase_mppi.evaluation.ledger import load_evaluation_config, new_record
from phase_mppi.evaluation.selective_analysis import summarize_selective
from phase_mppi.evaluation.selective_method import (
    DEFAULT_GATE_CONFIG, SELECTIVE_METHOD, SelectivePhaseAdaptiveMPPI,
)
from phase_mppi.evaluation.transition_readiness import handoff, readiness_due
from test_mppi import Predictor, inputs


@pytest.fixture
def config():
    return load_gate_config(DEFAULT_GATE_CONFIG)[0]


def test_configuration_and_guarded_reference(config, tmp_path):
    settings = json.loads(DEFAULT_GATE_CONFIG.read_text())
    settings["prediction_horizon"] = 0
    path = tmp_path / "gate.json"
    path.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="prediction_horizon"):
        load_gate_config(path)
    state, ref, output, _ = inputs(phase="APPROACH", dz_command=-0.4,
        tail_grip_command=-1.0, hold_phases=("APPROACH",), segment_stop=3,
        guard_metrics={"grasp_xy_error_m": .015, "grasp_xy_limit_m": .025})
    actions, blocked = guarded_prefix(output, ref, config.prediction_horizon)
    assert len(actions) == 3 and not blocked
    grip = state.controller.order.index("gripper")
    np.testing.assert_array_equal(actions[:, grip], [-1, -1, -1])
    np.testing.assert_array_equal(np.delete(actions, grip, axis=1),
                                  np.delete(ref.actions[:3], grip, axis=1))
    assert ref.actions[0][grip] == 1
    off_target = replace(output, decision=replace(output.decision, guard_metrics={
        "grasp_xy_error_m": .08, "grasp_xy_limit_m": .025}))
    actions, blocked = guarded_prefix(off_target, ref, 5)
    assert blocked and not len(actions)


def test_geometry_is_phase_relevant_and_nearby_plate_can_prompt_probe(config):
    cfg = replace(config, prediction_on_entry=False, prediction_interval_steps=0)
    state, ref, output, _ = inputs(guard_metrics={"move_above_xy_limit_m": .045})
    nominal = SimpleNamespace(
        ee=state.ee_pose, bowl=SimpleNamespace(xyz=(.1, 0, .925), quat_xyzw=(0, 0, 0, 1)),
        plate=SimpleNamespace(xyz=(.1, 0, 1.225), quat_xyzw=(0, 0, 0, 1)),
        support_name="table")
    arrays = {"ee_xyz": np.tile(state.ee_pose.xyz, (11, 1)),
              "object_poses_wxyz": np.tile([(0.1, 0, .925, 1, 0, 0, 0),
                                            (.1, 0, 1.225, 1, 0, 0, 0)], (11, 1, 1))}
    source = SimpleNamespace(at=lambda cursor: nominal, trace=SimpleNamespace(arrays=arrays),
                             metadata={"object_names": ["bowl", "plate"]})
    gate = PhaseAdaptationGate(cfg, source)
    actions, blocked = guarded_prefix(output, ref, 5)
    poses = dict(state.object_poses_wxyz, plate=(.055, 0, 1.225, 1, 0, 0, 0))
    live = replace(output, observation=replace(state, object_poses_wxyz=poses))
    reasons, measures, probe = gate.inspect(live, SimpleNamespace(contacts=()), actions, blocked)
    assert not reasons and probe
    assert measures["nearby_changed_object"] == "plate"
    gate.reset()
    poses["bowl"] = (.20, 0, .925, 1, 0, 0, 0)
    live = replace(output, observation=replace(state, object_poses_wxyz=poses))
    reasons, _, probe = gate.inspect(live, SimpleNamespace(contacts=()), actions, blocked)
    assert reasons == ["phase_target_geometry_changed"] and not probe


def test_latch_survives_steps_resets_on_transition_and_handles_exhaustion(config):
    method = SelectivePhaseAdaptiveMPPI(load_evaluation_config().nominal_run_id)
    method.gate = PhaseAdaptationGate(config, None)
    method.gate.inspect = Mock(side_effect=[([], {}, False), (["insufficient_live_progress"], {}, False),
                                            (["reference_exhausted"], {}, False)])
    method._occurrences, method._current, method.index = [], None, 0
    method._step_started, method._execution_mode = 0, "guarded"
    method.on_plan, method.height_map, method.preflight, method._map_index = None, None, None, None
    method.controller = Mock()
    method.world = SimpleNamespace(contacts=())

    def step(index, phase="MOVE_ABOVE", **options):
        state, method.reference, method.phase, _ = inputs(index, phase=phase, **options)
        method._begin_phase()
        return method._before_plan(state, {}, {})

    assert step(0).reason == "selective_reference_only"
    method.record_execution()
    assert method.gate.mode == REFERENCE_ONLY
    assert step(1) is None and method.gate.mode == MPPI_ACTIVE
    assert step(2) is None and method.gate.inspect.call_count == 2
    assert method._current["activation_step"] == 1
    assert method._current["reference_steps"] == 1
    assert step(3, "APPROACH", grip_command=-1.0, segment_stop=3, hold_phases=("APPROACH",)) is None
    assert method._current["activation_step"] == 3
    assert method._current["activation_reasons"] == ["reference_exhausted"]
    assert method._occurrences[0]["end_step"] == 3
    assert method.controller._clear_warm_start.call_count == 2


def test_reuse_only_an_exact_anchor_from_the_same_observation():
    state, ref, output, height_map = inputs()
    original = Predictor()
    config = MPPIConfig(samples=4, horizon=3)
    action, _ = MPPI(original, config).act(state, ref, output, height_map)
    prefix = original.batches[0][0].copy()
    anchor = Predictor()(state, prefix[None])
    backend = Predictor()
    replayed, report = MPPI(backend, config).act(
        state, ref, output, height_map, reference_prediction=(state, prefix, anchor))
    np.testing.assert_array_equal(action, replayed)
    assert report["candidate_sequences"] == 3 and report["surrogate_steps"] == 9
    assert report["reused_reference_anchor"]
    prefix[0, 0] += .01
    _, mismatch = MPPI(backend, config).act(
        state, ref, output, height_map, reference_prediction=(state, prefix, anchor))
    assert mismatch["candidate_sequences"] == 4


def test_probe_contacts_distinguishes_possession_expected_and_unexpected_contacts():
    probe = ProbeContacts(frozenset({1, 2, 3}), frozenset({4}),
                          (frozenset({1}), frozenset({2})), frozenset({9}),
                          frozenset({(1, 4), (2, 4)}), True, .001)
    pairs = [(1, 4, -.002), (2, 4, -.002), (9, 4, -.01)]
    contact = lambda a, b, d: SimpleNamespace(geom1=a, geom2=b, dist=d)  # noqa: E731
    assert probe.read(SimpleNamespace(ncon=3, contact=[contact(*pair) for pair in pairs])) == (False, True)
    pairs = [(1, 4, -.002), (3, 5, -.01)]
    assert probe.read(SimpleNamespace(ncon=2, contact=[contact(*pair) for pair in pairs])) == (True, False)


def test_probe_scores_a_short_prefix_and_needs_consecutive_possession_loss(config, monkeypatch):
    from phase_mppi.evaluation import adaptation_gate

    state, _, output, height_map = inputs(
        phase="TRANSPORT", grip_command=1.0, guard_metrics={"grasp_xy_limit_m": .025})
    positions = np.array(state.ee_pose.xyz) + np.arange(4)[:, None] * [.01, 0, 0]
    source = SimpleNamespace(trace=SimpleNamespace(arrays={"ee_xyz": positions}))
    gate = PhaseAdaptationGate(config, source)
    monkeypatch.setattr(adaptation_gate, "clearance_features", lambda *_: SimpleNamespace(
        max_violation=0.0, worst_object="", requires_exact_check=False, out_of_bounds_points=0))

    def prediction(held, **evidence):
        return RolloutBatch(positions[None, 1:], "mujoco", ee_quat_xyzw=state.ee_pose.quat_xyzw,
                            gripper_qpos=state.gripper_qpos, probe_possession=np.array([held]), **evidence)

    reasons, measures = gate.assess_prediction(output, prediction([False, True, False]), height_map)
    assert not reasons and measures["predicted_goal_error_m"] > .025
    reasons, _ = gate.assess_prediction(output, prediction([False, False, False]), height_map)
    assert reasons == ["predicted_possession_loss"]
    success_with_contact = prediction([True, True, True], probe_success=np.array([[False, False, True]]),
                                      probe_contact=np.array([[False, True, False]]))
    reasons, measures = gate.assess_prediction(output, success_with_contact, height_map)
    assert reasons == ["predicted_unexpected_contact"] and measures["predicted_native_success"]


def test_paired_runtime_keeps_early_failures_out_of_both_success_comparison():
    state, _, _, _ = inputs()
    other = replace(state.case, variant_id="goal_only/x+0.05")
    rows = []
    for case, method, status, seconds in (
        (state.case, "phase_adaptive_mppi", "success", 10),
        (state.case, SELECTIVE_METHOD, "success", 5),
        (other, "phase_adaptive_mppi", "success", 10),
        (other, SELECTIVE_METHOD, "failure", 1),
    ):
        row = new_record(method, case, 320, status=status, official_success=status == "success")
        row["timings_s"]["total"] = seconds
        rows.append(row)
    analysis = summarize_selective(rows)
    assert analysis["paired_completed"]["paired_runtime_reduction_percent"]["median"] == 70
    assert analysis["paired_both_success"]["paired_runtime_reduction_percent"]["median"] == 50
    assert analysis["baseline_only_success"] == [other.to_dict()]


def test_descending_short_move_above_can_make_progress_but_miss_the_handoff(config):
    state, _, output, _ = inputs(horizon=3, guard_metrics={"move_above_xy_limit_m": .045})
    start = np.asarray(state.ee_pose.xyz)
    assert readiness_due(output, 5)
    reasons, metrics = handoff(output, config, start + [[.003, 0, -.001], [.009, 0, -.003]])
    assert reasons == ["move_above_descent_before_ready"]
    assert metrics["handoff_xy_limit_m"] == pytest.approx(.0675)
    assert metrics["terminal_grasp_xy_m"] < np.linalg.norm(
        np.subtract(start, output.target_pose.xyz)[:2])
    # A distant preview that stays level or arrives well centered stays eligible for replay.
    assert not handoff(output, config, start + [[.009, 0, 0]])[0]
    assert not handoff(output, config, start + [[.16, 0, -.003]])[0]


def test_approach_checks_first_crossing_and_reports_uncorrectable_rotation(config):
    state, _, output, _ = inputs(phase="APPROACH",
        guard_metrics={"grasp_xy_limit_m": .025, "grasp_z_limit_m": .02})
    target = np.asarray(output.target_pose.xyz)
    forecast = target + [[-.030, 0., .040], [-.022, 0., .015], [-.009, 0., 0.]]
    reasons, quality = handoff(output, config, forecast, rotations=np.tile((0, 0, 0, 1), (3, 1)),
                               qpos=np.tile((.03, -.03), (3, 1)), recorded_qpos=(.04, -.04))
    assert reasons == ["approach_grasp_translation_margin"]
    assert quality["terminal_grasp_xy_m"] == pytest.approx(.022)
    assert quality["rotation_outside_readiness"] and quality["fingers_outside_readiness"]
    reasons, quality = handoff(output, config, forecast[[0, 2]],
                               rotations=np.tile((0, 0, 0, 1), (2, 1)))
    assert not reasons and quality["rotation_outside_readiness"]


def test_zero_mask_fast_path_preserves_guarded_reference_without_map(config):
    state, ref, output, _ = inputs(phase="GRASP", mask=(0,) * 7)
    method = SelectivePhaseAdaptiveMPPI(load_evaluation_config().nominal_run_id)
    method.gate_config = replace(config, skip_zero_mask_map=True)
    method.gate = PhaseAdaptationGate(method.gate_config, None)
    method.gate.inspect = Mock()
    method._occurrences, method._current, method.index = [], None, 0
    method._step_started, method._execution_mode = 0, "guarded"
    method.on_plan, method.height_map, method.preflight, method._map_index = None, None, None, None
    method.controller = Mock()
    method.reference, method.phase = ref, output
    method._begin_phase()
    decision = method._before_plan(state, {}, {"horizon": 5})
    np.testing.assert_array_equal(decision.action, ref.actions[output.alignment.cursor])
    assert decision.reason == "no_active_perturbations"
    assert not decision.counters and not decision.timings_s
    assert not method._current["eligible"]
    method.controller._clear_warm_start.assert_called_once()
    method.gate.inspect.assert_not_called()
