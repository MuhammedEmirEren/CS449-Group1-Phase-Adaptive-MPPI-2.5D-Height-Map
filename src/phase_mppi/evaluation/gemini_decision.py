"""Gemini Decision 1 selector: Google's gemini-decision-1 model through the Gemini Decisions API.

The Decisions API answers fixed questions about an input with calibrated probabilities. It has no
text-generation or action interface. One request asks two questions about the current phase:
whether MPPI correction is needed (a yes/no probability, the adaptation score) and which physical
reason best explains the situation (a fixed choice, the short explanation).
"""

import hashlib
import http.client
import json
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from phase_mppi.evaluation.ledger import REPO

METHOD = "gemini_decision_1"
DEV_CONFIG = REPO / "configs/mppi/gemini-decision-1-dev.json"
READINESS = REPO / "configs/mppi/selective-readiness.json"
ENDPOINT = "/v1beta/decisions"
SCORE_KEY, REASON_KEY = "correction_needed", "reason"
# The explanation is a calibrated choice among fixed physical reasons, never free text or actions.
REASONS = {
    "replay_on_track": "Replaying the recorded motion is predicted to finish this phase inside its goal band.",
    "replay_misses_target": "Replaying the recorded motion is predicted to end outside this phase's goal band.",
    "progress_stalled": "The error to the live target is not decreasing during replay.",
    "scene_changed": "The target, support or held object moved relative to the recording.",
    "unsafe_contact_or_clearance": "There is unexpected contact, possession risk or low clearance.",
    "handoff_misaligned": "The approaching handoff to the next phase looks misaligned.",
}


@dataclass(frozen=True)
class SelectorConfig:
    model: str
    context: str
    instructions: str
    measurements: str
    representation: str
    interval_steps: int
    query_at_handoff: bool
    threshold: float
    timeout_s: float
    max_attempts: int
    fallback_retry_steps: int

    def __post_init__(self):
        if not isinstance(self.model, str) or not re.fullmatch(r"gemini-decision-[a-z0-9.-]+", self.model):
            raise ValueError("Gemini Decision 1 needs a Decisions API model such as gemini-decision-1")
        if any(not isinstance(text, str) or not text.strip() for text in (self.context, self.instructions)):
            raise ValueError("Set a nonempty context and question instructions")
        if self.measurements not in ("compact", "phase_specific") or self.representation not in ("json", "text"):
            raise ValueError("Unsupported measurement set or representation")
        if type(self.interval_steps) is not int or self.interval_steps < 0 or type(self.query_at_handoff) is not bool:
            raise ValueError("Invalid query policy; zero interval disables periodic queries")
        if type(self.threshold) not in (float, int) or not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be in [0, 1]")
        if type(self.timeout_s) not in (float, int) or not 0 < self.timeout_s <= 120:
            raise ValueError("Timeout must be in (0, 120] seconds")
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 5:
            raise ValueError("max_attempts must be an integer in [1, 5]")
        if type(self.fallback_retry_steps) is not int or self.fallback_retry_steps < 1:
            raise ValueError("fallback_retry_steps must be a positive integer")


def load_selector(path=DEV_CONFIG):
    raw = Path(path).read_bytes()
    try:
        return SelectorConfig(**json.loads(raw)), hashlib.sha256(raw).hexdigest()
    except TypeError as error:
        raise ValueError("Unexpected or missing Gemini configuration field") from error


class SelectorFailure(Exception):
    """Only sanitized error codes reach the ledger, never headers or raw responses."""

    def __init__(self, code, attempts=1):
        super().__init__(code)
        self.attempts = attempts


# Transient service conditions worth another attempt within the same decision.
RETRYABLE = {"http_429", "http_500", "http_502", "http_503", "http_504", "timeout", "service_failure"}


def questions(config):
    return {SCORE_KEY: dict(type="noul", instructions=config.instructions),
            REASON_KEY: dict(type="choice", instructions="Which physical reason best explains the current situation?",
                             criteria=REASONS)}


def render(config, measurements):
    """The shared Decisions API input: fixed context, then the measurements."""
    if config.representation == "json":
        body = "Measurements (JSON, metres and radians):\n" + json.dumps(measurements, sort_keys=True, allow_nan=False)
    else:
        body = "Measurements:\n" + "\n".join(f"- {line}" for line in describe(measurements))
    return config.context.strip() + "\n\n" + body + "\n"


def _cm(value):
    return f"{100 * value:.1f} cm"


def describe(m):
    """Plain statements with comparisons computed in code, as the Decisions API guidance recommends."""
    lines = [f"Phase: {m.get('phase', 'unknown')}" + (f" (objective: {m['objective']})" if "objective" in m else ""),
             f"Steps since phase entry: {m.get('phase_step', 'unknown')}; remaining recorded actions in this phase: "
             f"{m.get('remaining_reference_steps', 'unknown')}"]
    if m.get("phase") == "LIFT" and "goal_error_m" in m:
        lines.append(f"Height still needed to clear the support: {_cm(m['goal_error_m'])}")
    if "replay_end_lift_shortfall_m" in m:
        lines.append("Replaying the remaining recorded lift is predicted to leave the bowl "
                     f"{_cm(m['replay_end_lift_shortfall_m'])} below the clearance height")
    if m.get("lift_rule"):
        lines.append(m["lift_rule"])
    if "goal_error_m" in m and "goal_band_m" in m:
        inside = m["goal_error_m"] <= m["goal_band_m"]
        lines.append(f"Current error to the live target: {_cm(m['goal_error_m'])} "
                     f"({'inside' if inside else 'outside'} the {_cm(m['goal_band_m'])} goal band)")
    if "replay_end_error_m" in m:
        margin = m["replay_end_margin_m"]
        verdict = (f"inside the goal band with {_cm(margin)} margin" if margin >= 0
                   else f"outside the goal band by {_cm(-margin)}")
        lines.append(f"Replaying the remaining recorded motion is predicted to end {_cm(m['replay_end_error_m'])} "
                     f"from the live target: {verdict}")
    if "progress_window_gain_m" in m:
        gain = m["progress_window_gain_m"]
        trend = ("too few samples yet" if m.get("progress_samples", 2) < 2 else
                 f"error decreased by {_cm(gain)}" if gain > 0 else f"error did not decrease (change {_cm(-gain)})")
        lines.append(f"Recent progress: {trend}")
    if "xy_error_m" in m and "z_above_target_m" in m:
        lines.append(f"Lateral error {_cm(m['xy_error_m'])}; height above target {_cm(m['z_above_target_m'])}")
    if "reference_deviation_m" in m:
        lines.append(f"End-effector deviation from the recorded trajectory: {_cm(m['reference_deviation_m'])}")
    if "target_shift_m" in m:
        lines.append(f"Phase target moved {_cm(m['target_shift_m'])} and rotated "
                     f"{math.degrees(m.get('target_rotation_rad') or 0):.0f} degrees relative to the recording")
    if "support_height_shift_m" in m:
        lines.append(f"Support height differs from the recording by {_cm(m['support_height_shift_m'])}")
    if "held_offset_m" in m:
        lines.append(f"Held bowl offset in the gripper differs from the recording by {_cm(m['held_offset_m'])}")
    if m.get("nearby_changed_object"):
        lines.append(f"A moved object is near the recorded path: {m['nearby_changed_object']}")
    if "unexpected_contact_streak" in m:
        lines.append(f"Consecutive steps with unexpected contact: {m['unexpected_contact_streak']}")
    guards = m.get("physical_guards", {})
    if "finger_contacts" in guards or "native_grasped" in guards:
        lines.append(f"Finger contacts: {guards.get('finger_contacts')}; simulator reports grasped: "
                     f"{guards.get('native_grasped')}")
    if guards.get("support_clearance_m") is not None:
        lines.append(f"Clearance above the support: {_cm(guards['support_clearance_m'])}")
    handoff = m.get("archived_handoff")
    lines.append("The phase handoff is " + ("near" if m.get("near_handoff") else "not near yet") +
                 (f"; archived handoff projection: {json.dumps(handoff, sort_keys=True)}" if handoff else ""))
    return lines


def decode_response(raw, model):
    try:
        data = json.loads(raw)
        answers = data["answers"]
        score, reason = answers[SCORE_KEY], answers[REASON_KEY]
        probability, choice = score["noul"], reason["choice"]
        chosen = reason["probabilities"][choice]
        if (score["type"] != "noul" or reason["type"] != "choice" or choice not in REASONS
                or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
                       for v in (probability, chosen))):
            raise ValueError
        tokens = data.get("usage", {}).get("total_input_tokens")
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError) as error:
        raise SelectorFailure("invalid_response") from error
    # The Decisions API returns no model version; the pinned model ID is the version of record.
    return dict(adaptation_score=float(probability), reason=f"{choice}: {REASONS[choice]}", reason_key=choice,
                reason_probability=float(chosen), model_version=model,
                input_tokens=tokens if type(tokens) is int else None)


def query(config, measurements, *, sleep=None):
    """One decision; transient failures are retried with a short backoff inside the same decision."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SelectorFailure("missing_api_key")
    body = json.dumps(dict(model=config.model, input=render(config, measurements), questions=questions(config)))
    for attempt in range(1, config.max_attempts + 1):
        try:
            return dict(_request(config, key, body), attempts=attempt)
        except SelectorFailure as error:
            code = str(error)
            if code not in RETRYABLE or attempt == config.max_attempts:
                raise SelectorFailure(code, attempt) from error
            (sleep or time.sleep)(0.5 * 2 ** (attempt - 1))


def _request(config, key, body):
    connection = http.client.HTTPSConnection("generativelanguage.googleapis.com", timeout=config.timeout_s)
    try:
        connection.request("POST", ENDPOINT, body, headers={"Content-Type": "application/json", "x-goog-api-key": key})
        response = connection.getresponse()
        if response.status != 200:
            raise SelectorFailure(f"http_{response.status}")
        raw = response.read(65537)
        if len(raw) > 65536:
            raise SelectorFailure("oversize_response")
        return decode_response(raw, config.model)
    except TimeoutError as error:
        raise SelectorFailure("timeout") from error
    except (OSError, http.client.HTTPException) as error:
        raise SelectorFailure("service_failure") from error
    finally:
        connection.close()
