"""Event/progress alignment of a live episode to its exact nominal reference.

Offline, the reference trace is annotated by the live FSM core (future states are
allowed there) and split into half-open action segments ``[a_start, a_stop)`` per
phase. Online, :class:`PhaseAligner` uses only the current observation, the frozen
live decision (phase + live target) and its own previous memory:

* the reference segment is chosen by the live phase, never by elapsed time;
* progress inside that segment comes from observed geometry (EE distance to the
  live target on the phase's axes) or, for stationary phases, from real steps
  spent in the phase;
* the cursor is monotonic within one phase entry, limited by a look-ahead per
  update, and never leaves the segment, so a nearest-pose match cannot jump
  across GRASP or RELEASE;
* the usable horizon stops at the segment boundary (``truncate``); an exhausted
  segment reports zero horizon rather than padding with a repeated action. Its
  final action is offered once per phase entry, then consumed on the next real
  observation even if geometry has not yet caused an FSM transition.

Targets are *not* chosen here: they remain the live FSM's bowl/plate-relative
targets. Nominal absolute XYZ never replaces a shifted live target.

The ``elapsed_steps`` reference-index policy is an ablation of the progress
mapping only. The live FSM still selects the phase and segment, but the cursor is
``segment_start + real control steps executed since the phase occurrence began``,
clamped to the segment, with the same truncate/exhaustion rule. The progress-based
cursor still runs as a shadow so traces can compare both selections.
"""

from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass, replace
from math import floor
from types import MappingProxyType

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.contracts import (
    AlignmentResult, NominalReference, Phase, PhaseStatus, content_hash, nominal_case,
    sha256_identity,
)

FEATURES = {
    "ee_target_xy_ratio": (0, 1),
    "ee_target_z_ratio": (2,),
    "ee_target_xyz_ratio": (0, 1, 2),
    "elapsed_steps": None,
}
PHYSICAL_PROGRESS = "physical_progress"
ELAPSED_STEPS = "elapsed_steps"
REFERENCE_INDEX_POLICIES = (PHYSICAL_PROGRESS, ELAPSED_STEPS)


def phase_runs(labels):
    """Contiguous runs ``(phase, start, stop)`` of a label sequence, half-open."""
    runs, start = [], 0
    labels = list(labels)
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            runs.append((str(labels[start]), start, index))
            start = index
    return runs


@dataclass(frozen=True)
class ReferenceSegments:
    """Phase -> half-open action segment of one exact nominal trajectory."""
    case: CaseKey
    trajectory_sha256: str
    action_count: int
    segments: Mapping
    ambiguities: tuple = ()
    source: str = "annotation"
    progress: Mapping | None = None
    progress_policy: str | None = None

    def __post_init__(self):
        if not isinstance(self.case, CaseKey) or self.case.variant_id != "nominal":
            raise ValueError("reference segments belong to an exact nominal case")
        sha256_identity(self.trajectory_sha256, "trajectory_sha256")
        if isinstance(self.action_count, bool) or not isinstance(self.action_count, int) \
                or self.action_count < 1:
            raise ValueError("action_count must be a positive integer")
        clean = {}
        for phase, segment in self.segments.items():
            Phase(phase)
            start, stop = (int(x) for x in segment)
            if not 0 <= start < stop <= self.action_count:
                raise ValueError(f"segment {phase} {segment} outside [0,{self.action_count}]")
            clean[str(phase)] = (start, stop)
        ordered = sorted(clean.values())
        if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
            raise ValueError("reference phase segments overlap")
        object.__setattr__(self, "segments", MappingProxyType(clean))
        object.__setattr__(self, "ambiguities", tuple(str(a) for a in self.ambiguities))
        if self.progress is not None:
            if not isinstance(self.progress_policy, str) or not self.progress_policy:
                raise ValueError("reference progress profiles require their policy identity")
            profiles = {}
            for phase, values in self.progress.items():
                if phase not in clean:
                    raise ValueError(f"progress profile for absent segment {phase}")
                values = tuple(float(v) for v in values)
                start, stop = clean[phase]
                if (len(values) != stop - start or not all(np.isfinite(values))
                        or min(values) < 0 or max(values) > 1
                        or any(b < a for a, b in zip(values, values[1:]))):
                    raise ValueError(f"progress profile {phase} must be finite, monotone, in [0,1]")
                profiles[phase] = values
            object.__setattr__(self, "progress", MappingProxyType(profiles))

    def with_progress(self, profiles, policy_version):
        """Attach the reference's own per-action progress (offline, future states allowed)."""
        return replace(self, progress=dict(profiles), progress_policy=policy_version)

    @classmethod
    def from_state_phases(cls, state_phase, *, case, trajectory_sha256, source="annotation"):
        """Use action labels ``state_phase[:-1]``; the first run of each phase is the segment.

        Repeated runs (a recovery inside the reference) are recorded as ambiguities.
        """
        state_phase = [str(p) for p in state_phase]
        if len(state_phase) < 2:
            raise ValueError("reference needs T+1 >= 2 state labels")
        segments, ambiguities = {}, []
        for phase, start, stop in phase_runs(state_phase[:-1]):
            if phase in segments:
                ambiguities.append(f"{phase}:repeated_run:[{start},{stop})")
                continue
            segments[phase] = (start, stop)
        return cls(case, trajectory_sha256, len(state_phase) - 1, segments, tuple(ambiguities),
                   source)

    def to_dict(self):
        return dict(case=self.case.to_dict(), trajectory_sha256=self.trajectory_sha256,
                    action_count=self.action_count, interval="half_open_action_indices",
                    segments={k: list(v) for k, v in self.segments.items()},
                    ambiguities=list(self.ambiguities), source=self.source,
                    progress=None if self.progress is None else
                    {k: list(v) for k, v in self.progress.items()},
                    progress_policy=self.progress_policy)

    @classmethod
    def from_dict(cls, data):
        return cls(CaseKey(**data["case"]), data["trajectory_sha256"], data["action_count"],
                   {k: tuple(v) for k, v in data["segments"].items()},
                   tuple(data.get("ambiguities", ())), data.get("source", "annotation"),
                   data.get("progress"), data.get("progress_policy"))


def _value(parameters, name, kind):
    entry = parameters.get(name)
    if not isinstance(entry, Mapping) or "value" not in entry:
        raise ValueError(f"alignment config missing parameter: {name}")
    value = entry["value"]
    if kind == "steps" and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f"{name} must be a positive integer step count")
    if kind == "m" and (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not np.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be positive finite metres")
    if entry.get("unit") != kind and kind in ("steps", "m"):
        raise ValueError(f"{name} must use unit {kind}")
    return value


@dataclass(frozen=True)
class AlignmentPolicy:
    progress_features: Mapping
    max_cursor_advance_steps: int
    min_entry_distance_m: float
    version: str
    reference_index: str = PHYSICAL_PROGRESS

    def __post_init__(self):
        if self.reference_index not in REFERENCE_INDEX_POLICIES:
            raise ValueError(f"unknown reference index policy {self.reference_index!r}")
        features = {}
        for phase, feature in self.progress_features.items():
            Phase(phase)
            if feature not in FEATURES:
                raise ValueError(f"unknown progress feature {feature!r} for {phase}")
            features[phase] = feature
        object.__setattr__(self, "progress_features", MappingProxyType(features))

    @classmethod
    def from_config(cls, config):
        if config.get("kind") != "alignment":
            raise ValueError("alignment policy requires the alignment component configuration")
        parameters = config["parameters"]
        if (parameters["cursor_policy"]["value"] != "phase_monotonic"
                or parameters["horizon_end_policy"]["value"] != "truncate"):
            raise ValueError("version 1 alignment is phase_monotonic with truncate")
        return cls(parameters["progress_features"]["value"],
                   _value(parameters, "max_cursor_advance_steps", "steps"),
                   float(_value(parameters, "min_entry_distance_m", "m")),
                   content_hash(config))


def distance_progress(ee_xyz, target_xyz, entry_distance, feature, min_entry_distance_m):
    """``1 - d / d_entry`` on the feature's axes, clamped to [0, 1]."""
    axes = list(FEATURES[feature])
    distance = float(np.linalg.norm((np.asarray(ee_xyz) - np.asarray(target_xyz))[axes]))
    if entry_distance is None or entry_distance <= min_entry_distance_m:
        return distance, 1.0
    return distance, float(np.clip(1.0 - distance / entry_distance, 0.0, 1.0))


def progress_profile(ee_xyz, target_xyz, feature, min_entry_distance_m):
    """Monotone (cumulative-max) progress of a reference segment, one value per action."""
    if FEATURES[feature] is None:
        return None
    values, entry = [], None
    for ee, target in zip(ee_xyz, target_xyz):
        if target is None:
            return None
        distance, raw = distance_progress(ee, target, entry, feature, min_entry_distance_m)
        entry = distance if entry is None else entry
        values.append(raw if values else 0.0)
    return tuple(np.maximum.accumulate(values).tolist())


def _unavailable(reason):
    return AlignmentResult(segment=None, cursor=None, progress=0.0, usable_horizon=0,
                           reason=reason, next_memory={})


class PhaseAligner:
    """``PhaseComponents.align`` callable over registered reference segments.

    ``segments`` maps trajectory SHA-256 -> :class:`ReferenceSegments`. A missing
    entry, phase or wrong case is an explicit unavailable result, never a borrowed
    segment from another initialization.
    """

    def __init__(self, policy, segments):
        if not isinstance(policy, AlignmentPolicy):
            raise ValueError("PhaseAligner requires an AlignmentPolicy")
        table = {}
        for item in (segments.values() if isinstance(segments, Mapping) else segments):
            if not isinstance(item, ReferenceSegments):
                raise ValueError("segments must be ReferenceSegments")
            if item.trajectory_sha256 in table:
                raise ValueError("duplicate reference segments for one trajectory")
            table[item.trajectory_sha256] = item
        self.policy = policy
        self.segments = MappingProxyType(table)

    def _distance(self, feature, observation, decision):
        axes = FEATURES[feature]
        if decision.target_pose is None:
            return None
        delta = np.asarray(observation.ee_pose.xyz) - np.asarray(decision.target_pose.xyz)
        return float(np.linalg.norm(delta[list(axes)]))

    def __call__(self, observation, decision, nominal_ref, memory):
        if not isinstance(nominal_ref, NominalReference):
            raise ValueError("alignment requires the portable NominalReference")
        if nominal_case(observation.case) != nominal_ref.case:
            raise ValueError("reference does not belong to this exact task/init/seed")
        memory = dict(memory or {})
        if PhaseStatus(decision.status) != PhaseStatus.RUNNING:
            return _unavailable(f"decision_not_running:{PhaseStatus(decision.status).value}")
        segments = self.segments.get(nominal_ref.trajectory_sha256)
        if segments is None:
            return _unavailable("reference_segments_unavailable")
        if segments.case != nominal_ref.case or segments.action_count != len(nominal_ref.actions):
            raise ValueError("reference segments describe a different trajectory")
        phase = Phase(decision.phase).value
        segment = segments.segments.get(phase)
        if segment is None:
            return _unavailable(f"reference_phase_missing:{phase}")
        if self.policy.reference_index == ELAPSED_STEPS:
            return self._elapsed(observation, decision, nominal_ref, memory, segments, phase, segment)
        return self._progress(observation, decision, nominal_ref, memory, segments, phase, segment)

    def _progress(self, observation, decision, nominal_ref, memory, segments, phase, segment):
        """Physical-progress cursor: the original version 1 policy."""
        feature = self.policy.progress_features.get(phase)
        if feature is None:
            return _unavailable(f"progress_feature_undefined:{phase}")
        start, stop = segment
        index = observation.state_index
        if memory and memory.get("state_index", -1) > index:
            raise ValueError("alignment memory is ahead of the observation")
        continuing = (memory.get("phase") == phase and tuple(memory.get("segment", ())) == segment
                      and memory.get("reference") == nominal_ref.trajectory_sha256)
        distance = (None if FEATURES[feature] is None
                    else self._distance(feature, observation, decision))
        if FEATURES[feature] is not None and distance is None:
            return _unavailable(f"live_target_missing:{phase}")
        if continuing:
            entry_index, entry_distance = memory["entry_index"], memory["entry_distance"]
            previous_cursor, previous_progress = memory["cursor"], memory["progress"]
            if index == memory["state_index"]:   # Repeated state: no advance.
                return AlignmentResult(segment=segment, cursor=previous_cursor,
                                       progress=previous_progress,
                                       usable_horizon=stop - previous_cursor,
                                       reason=memory["reason"], next_memory=memory)
        else:
            entry_index, entry_distance = index, distance
            previous_cursor, previous_progress = start, 0.0
        if FEATURES[feature] is None:
            # Stationary phase: one real observation in the phase = one reference action.
            raw = (index - entry_index) / (stop - start)
            target_cursor = start + (index - entry_index)
        else:
            if entry_distance is None or entry_distance <= self.policy.min_entry_distance_m:
                raw = 1.0                       # Entered already at the live target.
            else:
                raw = 1.0 - distance / entry_distance
            raw = float(np.clip(raw, 0.0, 1.0))
            profile = (segments.progress.get(phase) if segments.progress is not None
                       and segments.progress_policy == self.policy.version else None)
            if profile is not None:
                # First reference action whose own progress has not passed the live value.
                offset = bisect_right(profile, raw + 1e-9) - 1
            else:
                offset = floor(raw * (stop - start - 1) + 1e-9)
            target_cursor = start + int(np.clip(offset, 0, stop - start - 1))
        if continuing and previous_cursor == stop - 1:
            # A distinct observation follows the final action's one opportunity.
            # Exhaust the reference without claiming the live phase is complete.
            target_cursor = stop
        progress = max(previous_progress, float(np.clip(raw, 0.0, 1.0)))
        cursor = max(previous_cursor, target_cursor)
        cursor = min(cursor, previous_cursor + self.policy.max_cursor_advance_steps, stop)
        horizon = stop - cursor
        reason = ("phase_entered" if not continuing else
                  "segment_exhausted" if horizon == 0 else "aligned")
        next_memory = dict(phase=phase, segment=list(segment), reference=nominal_ref.trajectory_sha256,
                           entry_index=entry_index, entry_distance=entry_distance,
                           cursor=cursor, progress=progress, raw_progress=float(np.clip(raw, 0, 1)),
                           state_index=index, feature=feature, reason=reason,
                           mapping="linear" if FEATURES[feature] is None or segments.progress is None
                           or segments.progress_policy != self.policy.version
                           or phase not in segments.progress else "reference_profile")
        return AlignmentResult(segment=segment, cursor=cursor, progress=progress,
                               usable_horizon=horizon, reason=reason, next_memory=next_memory)

    def _elapsed(self, observation, decision, nominal_ref, memory, segments, phase, segment):
        """Elapsed-step cursor: ``start + real steps since this phase occurrence began``.

        Only the index selection changes. The segment still comes from the live FSM
        phase, the cursor never leaves it, and the final action is offered once
        before the segment is exhausted. Exhaustion never advances the phase.
        """
        start, stop = segment
        index = observation.state_index
        if memory and memory.get("state_index", -1) > index:
            raise ValueError("alignment memory is ahead of the observation")
        occurrence, entry_index, entry_source = phase_entry(observation, decision)
        continuing = (memory.get("policy") == ELAPSED_STEPS and memory.get("phase") == phase
                      and tuple(memory.get("segment", ())) == segment
                      and memory.get("reference") == nominal_ref.trajectory_sha256
                      and memory.get("occurrence") == occurrence)
        if continuing and index == memory["state_index"]:   # Repeated state: no advance.
            return AlignmentResult(segment=segment, cursor=memory["cursor"],
                                   progress=memory["progress"],
                                   usable_horizon=stop - memory["cursor"],
                                   reason=memory["reason"], next_memory=memory)
        if continuing:
            entry_index, entry_source = memory["entry_index"], memory["entry_source"]
            previous_cursor, previous_progress = memory["cursor"], memory["progress"]
        else:
            previous_cursor, previous_progress = start, 0.0
        elapsed = index - entry_index
        target_cursor = start + elapsed
        if continuing and previous_cursor == stop - 1:
            # Same truncate rule as the progress policy: one opportunity, then exhausted.
            target_cursor = stop
        cursor = min(max(previous_cursor, target_cursor), stop)
        # Shadow progress cursor for diagnostics only; it never selects actions here.
        shadow = self._progress(observation, decision, nominal_ref,
                                memory.get("shadow") or {} if continuing else {},
                                segments, phase, segment)
        progress = previous_progress if shadow.segment is None else max(previous_progress,
                                                                          shadow.progress)
        horizon = stop - cursor
        reason = ("segment_exhausted" if horizon == 0 else
                  "aligned" if continuing else "phase_entered")
        next_memory = dict(policy=ELAPSED_STEPS, phase=phase, segment=list(segment),
                           reference=nominal_ref.trajectory_sha256, occurrence=occurrence,
                           entry_index=entry_index, entry_source=entry_source,
                           elapsed_steps=elapsed, cursor=cursor, progress=progress,
                           state_index=index, reason=reason,
                           segment_overrun_steps=max(0, start + elapsed - (stop - 1)),
                           progress_cursor=shadow.cursor, progress_reason=shadow.reason,
                           shadow=dict(shadow.next_memory or {}))
        return AlignmentResult(segment=segment, cursor=cursor, progress=progress,
                               usable_horizon=horizon, reason=reason, next_memory=next_memory)


def phase_entry(observation, decision):
    """``(occurrence, entry_state_index, source)`` of the live FSM's current phase.

    The live core records the phase history and the observation time at which the
    current phase was entered. Planning may start a few real steps after entry, for
    example after an observation hold, so the entry index is recovered from that
    time instead of from the first alignment call. Decisions without core memory
    (synthetic providers) fall back to the first alignment call.
    """
    index = observation.state_index
    core = decision.next_memory.get("core") if isinstance(decision.next_memory, Mapping) else None
    if not isinstance(core, Mapping) or core.get("phase") != Phase(decision.phase).value:
        return None, index, "first_alignment"
    history = core.get("history")
    occurrence = len(history) if isinstance(history, (list, tuple)) else None
    entered = core.get("entered_at")
    if isinstance(entered, bool) or not isinstance(entered, (int, float)):
        return occurrence, index, "first_alignment"
    # One real control step advances simulated time by one control period.
    steps = (observation.time_s - float(entered)) * observation.controller.control_hz
    whole = round(steps)
    if not 0 <= whole <= index or abs(steps - whole) > 0.25:
        return occurrence, index, "first_alignment"
    return occurrence, index - whole, "fsm_entry_time"


def reference_window(nominal_ref, alignment, horizon):
    """Read-only actions ``[cursor, cursor + min(H, usable))``; never padded."""
    if alignment.segment is None or alignment.usable_horizon == 0:
        return np.empty((0, 7))
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    length = min(horizon, alignment.usable_horizon)
    window = np.array(nominal_ref.actions[alignment.cursor:alignment.cursor + length], dtype=float)
    window.setflags(write=False)
    return window


def guard_recorded_gripper(actions, order, command):
    """Keep a mutable recorded prefix in the live motion phase's gripper mode."""
    if command is not None:
        commands = actions[:, order.index("gripper")]
        commands[commands * command < 0] = command
