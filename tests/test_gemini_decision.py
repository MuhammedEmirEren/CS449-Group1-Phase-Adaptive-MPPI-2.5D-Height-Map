import io
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from phase_mppi.evaluation.adaptation_gate import MPPI_ACTIVE, PhaseAdaptationGate, load_gate_config
from phase_mppi.evaluation.gemini_decision import (
    READINESS, REASONS, SelectorFailure, decode_response, describe, load_selector, query, questions, render,
)
from phase_mppi.evaluation.gemini_method import GeminiDecisionMPPI, GeminiGate
from phase_mppi.evaluation.ledger import load_evaluation_config
from test_mppi import inputs


def reply(score=.5, reason="replay_misses_target", probability=.9, answer_type="noul"):
    answers = dict(correction_needed=dict(type=answer_type, noul=score, confidence=max(score, 1 - score)
                                          if isinstance(score, float) else 0),
                   reason=dict(type="choice", choice=reason, probabilities={reason: probability}, confidence=probability))
    return json.dumps(dict(answers=answers, usage=dict(total_input_tokens=321, total_output_tokens=0))).encode()


@pytest.mark.parametrize("raw", [b"oops", b"null", b"{}", reply(True), reply(-.1), reply(1.1),
                                 reply(float("nan")), reply(reason="move_left"), reply(probability=2.0),
                                 reply(answer_type="score"), json.dumps(dict(error=dict(code="safety"))).encode()])
def test_strict_structured_response(raw):
    with pytest.raises(SelectorFailure, match="invalid_response"):
        decode_response(raw, "gemini-decision-1")


def test_decision_reply_becomes_score_and_fixed_explanation():
    decoded = decode_response(reply(.87, "progress_stalled", .7), "gemini-decision-1")
    assert decoded == dict(adaptation_score=.87, reason_key="progress_stalled", reason_probability=.7,
                           reason="progress_stalled: " + REASONS["progress_stalled"],
                           model_version="gemini-decision-1", input_tokens=321)


@pytest.mark.parametrize("representation", ["json", "text"])
def test_request_asks_only_fixed_questions_about_rendered_measurements(representation):
    cfg = replace(load_selector()[0], representation=representation)
    packet = dict(phase="MOVE_ABOVE", phase_step=3, near_handoff=False, xy_error_m=.1, z_above_target_m=.05,
                  goal_error_m=.1, goal_band_m=.045, replay_end_error_m=.06, replay_end_margin_m=-.015,
                  progress_window_gain_m=.002, remaining_reference_steps=9)
    text = render(cfg, packet)
    assert text.startswith(cfg.context.strip())
    if representation == "text":
        assert "outside the goal band by 1.5 cm" in text and "error decreased by 0.2 cm" in text
    else:
        assert '"replay_end_margin_m": -0.015' in text
    asked = questions(cfg)
    assert asked["correction_needed"] == dict(type="noul", instructions=cfg.instructions)
    assert asked["reason"]["type"] == "choice" and asked["reason"]["criteria"] == REASONS


def test_rest_client_bounded_request_and_sanitized_failures(monkeypatch):
    from phase_mppi.evaluation import gemini_decision

    cfg, _ = load_selector()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(SelectorFailure, match="missing_api_key"):
        query(cfg, {})
    client = Mock()
    open_connection = Mock(return_value=client)
    monkeypatch.setattr(gemini_decision.http.client, "HTTPSConnection", open_connection)
    waits = []
    monkeypatch.setattr(gemini_decision.time, "sleep", waits.append)
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-only")
    response = io.BytesIO(reply())
    response.status = 200
    client.getresponse.return_value = response
    assert query(cfg, {"phase": "PLACE"})["attempts"] == 1
    open_connection.assert_called_once_with("generativelanguage.googleapis.com", timeout=cfg.timeout_s)
    args, kwargs = client.request.call_args
    assert "offline-test-only" not in repr(args) and kwargs["headers"]["x-goog-api-key"] == "offline-test-only"
    assert args[:2] == ("POST", "/v1beta/decisions")
    sent = json.loads(args[2])
    assert set(sent) == {"model", "input", "questions"} and sent["model"] == "gemini-decision-1"
    response.status = 429
    with pytest.raises(SelectorFailure, match="http_429") as failure:
        query(cfg, {})
    assert failure.value.attempts == cfg.max_attempts == 3 and waits == [.5, 1.0]
    response.status = 400
    with pytest.raises(SelectorFailure, match="http_400") as failure:
        query(cfg, {})
    assert failure.value.attempts == 1  # a malformed request is not retried
    client.request.side_effect = TimeoutError
    with pytest.raises(SelectorFailure, match="timeout"):
        query(cfg, {})
    assert client.close.call_count == 1 + 3 + 1 + 3


def test_transient_failure_recovers_within_one_decision(monkeypatch):
    from phase_mppi.evaluation import gemini_decision

    cfg, _ = load_selector()
    monkeypatch.setenv("GEMINI_API_KEY", "offline-test-only")
    monkeypatch.setattr(gemini_decision, "_request", Mock(side_effect=[
        SelectorFailure("http_503"), decode_response(reply(.8), 'gemini-decision-1')]))
    assert query(cfg, {}, sleep=lambda s: None)["attempts"] == 2


def test_alternative_gate_latches_until_live_transition_and_preserves_replay(monkeypatch):
    method = GeminiDecisionMPPI(load_evaluation_config().nominal_run_id)
    scores = Mock(side_effect=[decode_response(reply(s), 'gemini-decision-1') for s in (.1, .5, .2)])
    gate = GeminiGate(method.gate_config, None, replace(method.selector, interval_steps=2), scores)
    method.gate = gate
    method.world, method.controller = SimpleNamespace(contacts=()), Mock()
    method._occurrences, method._current, method.index = [], None, 0
    method._step_started, method._execution_mode = 0, "guarded"
    method.on_plan = method.height_map = method.preflight = method._map_index = None
    rule = Mock(return_value=([], {"reference_deviation_m": .002}, False))
    monkeypatch.setattr(PhaseAdaptationGate, "inspect", rule)

    def step(i, phase="MOVE_ABOVE"):
        state, method.reference, method.phase, _ = inputs(i, phase=phase)
        method._begin_phase()
        return method._before_plan(state, {}, {})

    result = step(0)
    assert result.reason == "selective_reference_only"
    np.testing.assert_array_equal(result.action[:6], method.reference.actions[0][:6])
    assert step(1).reason == "selective_reference_only" and scores.call_count == 1
    assert step(2) is None and gate.mode == MPPI_ACTIVE
    assert step(3) is None and rule.call_count == 3
    assert method._current["activation_step"] == 2
    assert step(4, "APPROACH").reason == "selective_reference_only"
    assert [len(r["gemini_queries"]) for r in method._occurrences] == [2, 1]
    method.controller._clear_warm_start.assert_called_once()


def test_heuristic_disagreement_physical_veto_and_full_rule_fallback(monkeypatch):
    cfg, _ = load_gate_config(READINESS)
    sel, _ = load_selector()
    gate = GeminiGate(cfg, None, sel, Mock(return_value=decode_response(reply(.2), 'gemini-decision-1')))
    _, _, output, _ = inputs()
    rule = Mock(return_value=(["phase_target_geometry_changed"], {}, False))
    monkeypatch.setattr(PhaseAdaptationGate, "inspect", rule)
    # A rule demanding activation does not override a healthy low Gemini score.
    assert gate.inspect(output, None, [0], False) == ([], {}, True)
    predicted = Mock(return_value=(["insufficient_predicted_progress", "predicted_clearance_violation"], {}))
    monkeypatch.setattr(PhaseAdaptationGate, "assess_prediction", predicted)
    assert gate.assess_prediction(output, None, None)[0] == ["predicted_clearance_violation"]
    for reason in ("descent_outside_live_alignment", "reference_exhausted", "repeated_unexpected_live_contact"):
        rule.return_value = ([reason], {}, False)
        assert gate.inspect(output, None, [], True)[0] == [reason]
    assert gate.request.call_count == 1
    gate.reset()
    rule.return_value = ([], {}, True)
    gate.request.side_effect = SelectorFailure("timeout")
    assert gate.inspect(output, None, [0], False) == ([], {}, True)
    assert gate.assess_prediction(output, None, None) == predicted.return_value
    assert gate.events[0]["fallback"] and gate.events[0]["rule_reasons"] == predicted.return_value[0]
    assert gate.events[0]["reason"] == "timeout" and gate.events[0]["latency_s"] >= 0

def test_failed_query_keeps_rule_detector_until_a_reply_succeeds(monkeypatch):
    cfg, _ = load_gate_config(READINESS)
    sel = replace(load_selector()[0], interval_steps=0, query_at_handoff=False, fallback_retry_steps=3)
    request = Mock(side_effect=[SelectorFailure("http_503", 3), decode_response(reply(.1), 'gemini-decision-1')])
    gate = GeminiGate(cfg, None, sel, request)
    rule = Mock(return_value=([], {}, False))
    monkeypatch.setattr(PhaseAdaptationGate, "inspect", rule)
    predicted = Mock(return_value=(["insufficient_predicted_progress"], {}))
    monkeypatch.setattr(PhaseAdaptationGate, "assess_prediction", predicted)

    def at(i, rules=(), probe=False):
        _, _, output, _ = inputs(i)
        rule.return_value = (list(rules), {}, probe)
        return gate.inspect(output, None, [0], False), output

    (result, _) = at(0)
    assert result == ([], {}, False) and gate.degraded and gate.events[0]["attempts"] == 3
    # Between retries the rule detector decides, including its discretionary reasons and probe checks.
    (result, output) = at(1, ["insufficient_live_progress"])
    assert result[0] == ["insufficient_live_progress"] and gate.fallback
    (result, output) = at(2, probe=True)
    assert gate.assess_prediction(output, None, None)[0] == ["insufficient_predicted_progress"]
    assert gate.events[0].get("rule_reasons") == []  # later checks do not rewrite the failed event
    (result, _) = at(3, ["insufficient_live_progress"])
    assert request.call_count == 2 and gate.events[-1]["trigger"] == "retry"
    assert result == ([], {}, True) and not gate.degraded and not gate.fallback
    gate.last_probe = 3  # set by the (mocked) detector preview
    (result, output) = at(4, ["insufficient_live_progress"])
    assert result == ([], {}, False)  # replay preview already ran within the rule detector's minimum interval
    assert gate.assess_prediction(output, None, None)[0] == []


def test_replay_projection_measures_the_recorded_remainder():
    cfg, _ = load_gate_config(READINESS)
    _, reference, output, _ = inputs(0, phase="LIFT")
    ee = np.zeros((40, 3))
    ee[:, 2] = np.linspace(0, .039, 40)
    gate = GeminiGate(cfg, SimpleNamespace(trace=SimpleNamespace(arrays=dict(ee_xyz=ee))),
                      load_selector()[0], Mock())
    projection = gate.replay_projection(output)
    a = output.alignment
    lift = output.observation.ee_pose.xyz[2] + ee[a.cursor + a.usable_horizon, 2] - ee[a.cursor, 2]
    expected = max(0.0, output.target_pose.xyz[2] - lift)  # LIFT only counts missing height
    # LIFT has no goal band, so a shortfall is reported as such, never as "outside a zero band".
    assert projection == pytest.approx(dict(replay_end_lift_shortfall_m=expected))
    packet = gate.packet(output, dict(goal_error_m=.02, goal_band_m=0.0), False)
    assert packet["replay_end_lift_shortfall_m"] == pytest.approx(expected)
    assert "goal_band_m" not in packet and "replay_end_margin_m" not in packet
    assert "mandatory safeguard" in packet["lift_rule"]
    text = "\n".join(describe(packet))
    assert "Height still needed to clear the support: 2.0 cm" in text and "goal band)" not in text
    assert "below the clearance height" in text and "mandatory safeguard" in text


def test_other_phases_keep_the_goal_band_projection():
    cfg, _ = load_gate_config(READINESS)
    _, reference, output, _ = inputs(0, phase="PLACE")
    ee = np.zeros((40, 3))
    gate = GeminiGate(cfg, SimpleNamespace(trace=SimpleNamespace(arrays=dict(ee_xyz=ee))),
                      load_selector()[0], Mock())
    projection = gate.replay_projection(output)
    assert set(projection) == {"replay_end_error_m", "replay_end_margin_m"}
    packet = gate.packet(output, dict(goal_error_m=.02, goal_band_m=.01), False)
    assert packet["goal_band_m"] == .01 and "lift_rule" not in packet
