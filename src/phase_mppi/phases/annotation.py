"""Offline episode-to-phase annotation with Ata's live transition core.

One episode at a time: the saved trace is projected by
``observations.RecordedObservations`` and every state is passed to the same
``fsm.advance`` used online. No thresholds are duplicated here; this module only
records what the core decided, derives events/segments from those decisions and
exports portable artifacts.

Indexing: T actions and T+1 states/video frames. State ``t`` precedes action ``t``.
``state_phase[t]`` is the phase selected after observing state ``t`` and before
choosing action ``t``; ``action_phase = state_phase[:-1]``. Terminal state ``T``
has a label but no action. Action segments are half-open ``[a_start, a_stop)`` in
``[0, T]``; state events use explicit state indices in ``[0, T]``.

Computed labels are evidence from the FSM, not ground truth. Manual review records
are kept separately (``review.json``) and never overwrite computed labels or the
original success/replay flags.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases.alignment import ReferenceSegments, phase_runs, progress_profile
from phase_mppi.phases.contracts import Phase, content_hash
from phase_mppi.phases.fsm import LEGAL_EDGES, NORMAL_PATH, advance
from phase_mppi.phases.guards import load_profile
from phase_mppi.phases.masks import controller_from
from phase_mppi.phases.observations import RecordedObservations
from phase_mppi.vla.dataset import file_hash

ANNOTATION_SCHEMA = 1
# Key events in normal-path order; each is one legal FSM edge.
KEY_EVENTS = (
    ("grasp_confirmed", "GRASP", "LIFT"),
    ("support_cleared", "LIFT", "TRANSPORT"),
    ("transport_arrival", "TRANSPORT", "PLACE"),
    ("placement", "PLACE", "RELEASE"),
    ("release", "RELEASE", "RETREAT"),
)
EVENT_GUARDS = {
    "grasp_confirmed": ("grasp_evidence", "grasp_xy_error_m", "grasp_z_error_m"),
    "support_cleared": ("support_clearance_m", "bowl_bottom_m"),
    "transport_arrival": ("placement_xy_error_m", "plate_gap_m"),
    "placement": ("placement_xy_error_m", "plate_gap_m"),
    "release": ("grasp_evidence", "plate_gap_m"),
}
PHASE_WIDTH = 16
# Only these may legitimately be cut off by LIBERO's success termination.
TERMINAL_OPTIONAL = frozenset(("RELEASE", "RETREAT"))
STOPPED_STATUSES = frozenset(("fallback_required", "unsupported", "invalid_input"))


def _plain(value):
    if isinstance(value, dict) or hasattr(value, "items"):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


@dataclass
class EpisodeAnnotation:
    case: CaseKey
    provenance: dict
    records: list
    state_phase: np.ndarray
    events: list = field(default_factory=list)
    key_events: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)
    missing_phases: dict = field(default_factory=dict)
    illegal_transitions: list = field(default_factory=list)
    reference_segments: ReferenceSegments | None = None
    masks: dict = field(default_factory=dict)
    timings_seconds: dict = field(default_factory=dict)

    @property
    def action_phase(self):
        return self.state_phase[:-1]

    @property
    def action_count(self):
        return len(self.state_phase) - 1

    def summary(self):
        statuses = [r["status"] for r in self.records]
        return dict(
            case=self.case.to_dict(), state_count=len(self.state_phase),
            action_count=self.action_count,
            phases_visited=[p for p, _, _ in phase_runs(self.state_phase)],
            key_events={k: v["status"] for k, v in self.key_events.items()},
            observed_events=sorted(k for k, v in self.key_events.items()
                                   if v["status"] == "observed"),
            missing_events=sorted(k for k, v in self.key_events.items() if v["status"] == "missing"),
            ambiguous_events=sorted(k for k, v in self.key_events.items()
                                    if v["status"] == "ambiguous"),
            unobserved_after_success=sorted(
                k for k, v in self.key_events.items()
                if v["status"] == "unobserved_terminated_by_native_success"),
            missing_phases=self.missing_phases, illegal_transitions=len(self.illegal_transitions),
            invalid_input_states=statuses.count("invalid_input"),
            final_phase=str(self.state_phase[-1]), final_status=statuses[-1],
            failure_reasons=sorted({r["reason"] for r in self.records
                                    if r["status"] not in ("running", "complete")}),
            reference_segments=(None if self.reference_segments is None
                                else {k: list(v) for k, v in self.reference_segments.segments.items()}),
            reference_ambiguities=([] if self.reference_segments is None
                                   else list(self.reference_segments.ambiguities)),
            active_dimensions={mode: sorted({int(sum(m)) for m in masks})
                               for mode, masks in self.masks.items()},
            timings_seconds=self.timings_seconds)


def _classify(key, records, success_index, history):
    """Observed / ambiguous / missing / unobserved-after-success for one key event."""
    name, before, after = key
    hits = [r for r, prev in zip(records[1:], records[:-1])
            if prev["phase"] == before and r["phase"] == after]
    if len(hits) == 1:
        hit = hits[0]
        return dict(status="observed", state_index=hit["state_index"],
                    frame_range=[hit["state_index"] - 1, hit["state_index"]],
                    time_s=hit["time_s"], criterion=hit["reason"],
                    guards={g: hit["guard_metrics"].get(g) for g in EVENT_GUARDS[name]},
                    review_status="computed_unreviewed")
    if hits:
        return dict(status="ambiguous", state_indices=[h["state_index"] for h in hits],
                    reason="event_repeated_after_recovery", review_status="computed_unreviewed")
    order = list(NORMAL_PATH)
    reached = max((order.index(p) for p in history if p in order[:-1]), default=0)
    stopped = next((r for r in records if r["status"] in STOPPED_STATUSES), None)
    if stopped is not None and before not in history:
        # The core stopped (unsupported task, missing opt-in, invalid input) before it
        # could evaluate this event: no evidence either way.
        return dict(status="not_evaluated", state_index=stopped["state_index"],
                    reason=f"fsm_{stopped['status']}:{stopped['reason']}",
                    review_status="computed_unreviewed")
    if success_index is not None and after in TERMINAL_OPTIONAL:
        # Success ended the recording before this optional event could be seen.
        return dict(status="unobserved_terminated_by_native_success",
                    state_index=success_index, last_phase_before_success=order[reached],
                    reason="native success terminates recording before this optional event",
                    review_status="computed_unreviewed")
    if success_index is not None:
        # Bowl-on-plate success physically implies this event; the FSM did not confirm
        # it. This is a guard/scene disagreement for review, not a hidden success.
        return dict(status="missing", state_index=success_index,
                    last_phase_before_success=order[reached],
                    reason="native_success_without_fsm_confirmation",
                    review_status="computed_unreviewed")
    reason = ("no_grasp_confirmed" if name == "grasp_confirmed"
              else f"never_reached_{before}" if before not in history
              else f"{before}_did_not_complete")
    return dict(status="missing", reason=reason, review_status="computed_unreviewed")


def _missing_phases(history, success, stopped):
    reached = [p for p in NORMAL_PATH[1:-1] if p in history]
    last = max((NORMAL_PATH.index(p) for p in reached), default=0)
    result = {}
    for phase in NORMAL_PATH[1:-1]:
        if phase in history:
            continue
        if stopped is not None and NORMAL_PATH.index(phase) > last:
            result[phase] = f"not_evaluated:fsm_{stopped['status']}"
        elif success and phase in TERMINAL_OPTIONAL:
            result[phase] = "unobserved_terminated_by_native_success"
        elif success and NORMAL_PATH.index(phase) > last:
            result[phase] = "not_confirmed_before_native_success"
        elif NORMAL_PATH.index(phase) > last:
            result[phase] = "not_reached"
        else:
            result[phase] = "skipped"   # Would indicate an illegal path; reported, not hidden.
    return result


def annotate_episode(path, *, reference_status="diagnostic", allow_provisional=False,
                     profile=None, mask_policies=None, provenance=None, alignment_policy=None):
    """Run the live FSM core over one saved episode; return an EpisodeAnnotation."""
    source = RecordedObservations(path, reference_status, allow_provisional=allow_provisional)
    return annotate_source(source, reference_status=reference_status,
                           allow_provisional=allow_provisional, profile=profile,
                           mask_policies=mask_policies, provenance=provenance,
                           alignment_policy=alignment_policy)


def annotate_source(source, *, reference_status="diagnostic", allow_provisional=False,
                    profile=None, mask_policies=None, provenance=None, alignment_policy=None):
    """Annotate any provider with ``case``, ``metadata``, ``geometry_source``, ``len`` and
    ``at(index)`` returning the live core's PhaseObservation (RecordedObservations or a
    test fixture). Observations are consumed strictly in index order."""
    started = perf_counter()
    case = source.case
    profile = profile or load_profile(case.task_id, allow_provisional=allow_provisional)
    controller = controller_from(source.metadata["action_metadata"])
    adapter_seconds = decision_seconds = 0.0
    records, memory = [], None
    for index in range(len(source)):
        tick = perf_counter()
        observation = source.at(index)
        adapter_seconds += perf_counter() - tick
        tick = perf_counter()
        decision = advance(observation, memory, profile)
        decision_seconds += perf_counter() - tick
        memory = decision.next_memory
        records.append(dict(
            state_index=index, time_s=float(observation.time_s), phase=str(decision.phase),
            status=str(decision.status), reason=str(decision.reason),
            planning_allowed=bool(decision.planning_allowed),
            held=decision.held_object is not None,
            ee_xyz=[float(x) for x in observation.ee.xyz],
            target_xyz=None if decision.target is None else [float(x) for x in decision.target.xyz],
            native_success=bool(observation.success),
            guard_metrics=_plain(dict(decision.guard_metrics))))
    state_phase = np.asarray([r["phase"] for r in records], dtype=f"U{PHASE_WIDTH}")
    history = [p for p, _, _ in phase_runs(state_phase)]
    success_index = next((r["state_index"] for r in records if r["native_success"]), None)
    events = []
    for previous, record in zip([None] + records[:-1], records):
        if (previous is None or record["phase"] != previous["phase"]
                or record["status"] != previous["status"]):
            events.append(dict(
                state_index=record["state_index"], video_frame=record["state_index"],
                time_s=record["time_s"],
                from_phase=None if previous is None else previous["phase"],
                to_phase=record["phase"],
                from_status=None if previous is None else previous["status"],
                to_status=record["status"], reason=record["reason"],
                guard_metrics=record["guard_metrics"], profile_config_hash=profile.config_hash,
                reference_status=reference_status, source="computed:phases.fsm.advance"))
    illegal = [dict(state_index=b["state_index"], from_phase=a["phase"], to_phase=b["phase"])
               for a, b in zip(records[:-1], records[1:])
               if a["phase"] != b["phase"] and b["phase"] not in LEGAL_EDGES[a["phase"]]]
    key_events = {key[0]: _classify(key, records, success_index, history) for key in KEY_EVENTS}
    loss = [r for r, p in zip(records[1:], records[:-1])
            if r["phase"] == "RECOVER" and p["phase"] != "RECOVER"]
    key_events["grasp_lost_or_recovery"] = (
        dict(status="observed", state_indices=[r["state_index"] for r in loss],
             reasons=[r["reason"] for r in loss], review_status="computed_unreviewed")
        if loss else dict(status="not_observed", reason="no RECOVER entry",
                          review_status="computed_unreviewed"))
    key_events["native_success"] = (
        dict(status="observed", state_index=success_index, frame_range=[success_index - 1,
             success_index], criterion="official LIBERO success flag",
             review_status="computed_unreviewed")
        if success_index is not None else
        dict(status="missing", reason="original episode did not succeed",
             review_status="computed_unreviewed"))
    segments = [dict(phase=p, a_start=s, a_stop=e, state_entry=s,
                     duration_actions=e - s)
                for p, s, e in phase_runs(state_phase[:-1])]
    segments.append(dict(phase=str(state_phase[-1]), terminal_state=len(state_phase) - 1,
                         note="terminal state T labels no action"))
    reference_segments = None
    if reference_status in ("verified", "provisional") and success_index is not None:
        reference_segments = ReferenceSegments.from_state_phases(
            state_phase, case=case, trajectory_sha256=source.metadata["trajectory_sha256"])
        if alignment_policy is not None:
            profiles = {}
            for phase, (start, stop) in reference_segments.segments.items():
                feature = alignment_policy.progress_features.get(phase)
                values = None if feature is None else progress_profile(
                    [records[i]["ee_xyz"] for i in range(start, stop)],
                    [records[i]["target_xyz"] for i in range(start, stop)],
                    feature, alignment_policy.min_entry_distance_m)
                if values is not None:
                    profiles[phase] = values
            reference_segments = reference_segments.with_progress(profiles,
                                                                  alignment_policy.version)
    masks = {}
    for policy in (mask_policies or ()):
        masks[policy.mode] = np.asarray(
            [policy.mask(r["phase"], controller) if r["status"] == "running" else (0,)*7
             for r in records], dtype=np.int8)
    metadata = source.metadata
    base = dict(schema_version=ANNOTATION_SCHEMA, case=case.to_dict(),
                trajectory_sha256=metadata["trajectory_sha256"],
                artifact_sha256=dict(metadata.get("artifact_sha256", {})),
                reset_hash=metadata["reset_hash"],
                original_success=bool(metadata["success"]), original_status=metadata.get("status"),
                reference_status=reference_status, allow_provisional=allow_provisional,
                fsm_profile_config_hash=profile.config_hash,
                fsm_profile_calibration=_plain(dict(profile.calibration)),
                mask_policy_versions={p.mode: p.version for p in (mask_policies or ())},
                geometry_source=source.geometry_source)
    base.update(provenance or {})
    return EpisodeAnnotation(
        case=case, provenance=base, records=records, state_phase=state_phase, events=events,
        key_events=key_events, segments=segments,
        missing_phases=_missing_phases(history, success_index is not None, next(
            (r for r in records if r["status"] in STOPPED_STATUSES), None)),
        illegal_transitions=illegal, reference_segments=reference_segments, masks=masks,
        timings_seconds=dict(adapter=adapter_seconds, decision=decision_seconds,
                             total=perf_counter() - started))


def labels_arrays(annotation):
    """Numeric/fixed-width arrays only; loads with ``allow_pickle=False``."""
    records = annotation.records
    t = annotation.action_count
    cursor = np.full(t, -1, dtype=np.int64)
    progress = np.zeros(t, dtype=float)
    if annotation.reference_segments is not None:
        cursor = np.arange(t, dtype=np.int64)   # The reference is its own aligned nominal.
    for _, start, stop in phase_runs(annotation.action_phase):
        progress[start:stop] = (np.arange(start, stop) - start) / (stop - start)
    arrays = dict(
        state_index=np.arange(t + 1, dtype=np.int64),
        time_s=np.asarray([r["time_s"] for r in records]),
        state_phase=annotation.state_phase, action_phase=annotation.action_phase,
        state_status=np.asarray([r["status"] for r in records], dtype="U20"),
        state_valid=np.asarray([r["status"] != "invalid_input" for r in records]),
        state_planning_allowed=np.asarray([r["planning_allowed"] for r in records]),
        state_held=np.asarray([r["held"] for r in records]),
        native_success=np.asarray([r["native_success"] for r in records]),
        action_reference_cursor=cursor, action_phase_progress=progress,
        reference_available=np.asarray(annotation.reference_segments is not None),
        provenance_json=np.asarray(json.dumps(annotation.provenance, sort_keys=True)))
    for mode, masks in annotation.masks.items():
        arrays[f"state_mask_{mode}"] = masks
        arrays[f"action_mask_{mode}"] = masks[:-1]
    return arrays


def review_template(annotation, review=None):
    """Manual review stays separate from computed labels; no reviewer is invented."""
    template = dict(schema_version=ANNOTATION_SCHEMA, case=annotation.case.to_dict(),
                    trajectory_sha256=annotation.provenance["trajectory_sha256"],
                    reviewer=None, review_status="not_reviewed", checked_frames=[],
                    agreements=[], disagreements=[], uncertain_boundaries=[], disposition=None,
                    notes="No manual review recorded for this case.")
    if review:
        template.update(review)
    return template


def write_case_artifacts(annotation, directory, *, review=None, timeline=True):
    """Write labels.npz, events.jsonl, segments.json, review.json and timeline.png."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory / "labels.npz", **labels_arrays(annotation))
    with (directory / "events.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for event in annotation.events:
            row = dict(case=annotation.case.to_dict(), **event,
                       trajectory_sha256=annotation.provenance["trajectory_sha256"])
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    segments = dict(
        provenance=annotation.provenance, interval_convention=dict(
            actions="half-open [a_start, a_stop) within [0, T]",
            states="explicit state index in [0, T]; state t precedes action t"),
        action_count=annotation.action_count, segments=annotation.segments,
        key_events=annotation.key_events, missing_phases=annotation.missing_phases,
        illegal_transitions=annotation.illegal_transitions,
        reference_segments=(None if annotation.reference_segments is None
                            else annotation.reference_segments.to_dict()))
    (directory / "segments.json").write_text(json.dumps(_plain(segments), indent=2, allow_nan=False)
                                             + "\n", encoding="utf-8", newline="\n")
    (directory / "review.json").write_text(
        json.dumps(review_template(annotation, review), indent=2) + "\n", encoding="utf-8",
        newline="\n")
    names = ["labels.npz", "events.jsonl", "segments.json", "review.json"]
    if timeline:
        plot_timeline(annotation, directory / "timeline.png")
        names.append("timeline.png")
    return {name: dict(path=name, sha256=file_hash(directory / name)) for name in names}


PHASE_COLOURS = {
    "START": "#9e9e9e", "MOVE_ABOVE": "#4e79a7", "APPROACH": "#76b7b2", "GRASP": "#f28e2b",
    "LIFT": "#e15759", "TRANSPORT": "#59a14f", "PLACE": "#edc948", "RELEASE": "#b07aa1",
    "RETREAT": "#ff9da7", "PRE_EXTRACT": "#9c755f", "RECOVER": "#d62728", "DONE": "#333333",
}


def plot_timeline(annotation, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(11, 2.6))
    for phase, start, stop in phase_runs(annotation.state_phase):
        axis.barh(0, stop - start, left=start, height=0.6, color=PHASE_COLOURS[phase],
                  edgecolor="white")
        if stop - start >= 4:
            axis.text((start + stop) / 2, 0, phase.replace("_", "\n"), ha="center",
                      va="center", fontsize=7, color="white")
    for name, event in annotation.key_events.items():
        index = event.get("state_index")
        if event["status"] == "observed" and isinstance(index, int):
            axis.axvline(index, color="black", lw=0.8, ls="--")
            axis.text(index, 0.42, name.replace("_", " "), rotation=90, fontsize=7,
                      va="bottom", ha="right")
    for index, record in enumerate(annotation.records):
        if record["status"] not in ("running", "complete"):
            axis.plot(index, -0.4, marker="x", color="#d62728", ms=4)
    axis.set_ylim(-0.6, 1.4)
    axis.set_yticks([])
    axis.set_xlim(0, len(annotation.state_phase))
    axis.set_xlabel("state index = video frame (state t precedes action t)")
    case = annotation.case
    axis.set_title(f"task {case.task_id} init {case.init_state_idx} seed {case.seed} | "
                   f"original success={annotation.provenance['original_success']} | "
                   f"reference={annotation.provenance['reference_status']} | computed, unreviewed"
                   , fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def event_frame_indices(annotation, limit=6):
    """State indices worth inspecting: observed key events and the final state."""
    indices = []
    for event in annotation.key_events.values():
        if event["status"] == "observed":
            for value in ([event["state_index"]] if "state_index" in event
                          else event.get("state_indices", [])):
                if value is not None:
                    indices.extend((max(0, value - 1), value))
    indices.append(annotation.action_count)
    return sorted(set(indices))[:limit * 2]


def write_frame_sheet(episode_path, annotation, path, indices=None):
    """Agent (top) and wrist (bottom) video frames at event indices for manual review."""
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    indices = indices or event_frame_indices(annotation)
    episode_path = Path(episode_path)
    rows = {}
    for camera in ("agent", "wrist"):
        reader = imageio.get_reader(str(episode_path / f"{camera}.mp4"))
        try:
            rows[camera] = [reader.get_data(i) for i in indices]
        finally:
            reader.close()
    figure, axes = plt.subplots(2, len(indices), figsize=(2.1 * len(indices), 4.6),
                                squeeze=False)
    for column, index in enumerate(indices):
        for row, camera in enumerate(("agent", "wrist")):
            axes[row, column].imshow(rows[camera][column])
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        axes[0, column].set_title(f"s{index} {annotation.state_phase[index]}", fontsize=7)
    axes[0, 0].set_ylabel("agent", fontsize=8)
    axes[1, 0].set_ylabel("wrist", fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=90)
    plt.close(figure)
    return indices


def reference_segment_identity(annotations):
    """Content hash binding the reference segment table to its source trajectories."""
    return content_hash([a.reference_segments.to_dict() for a in annotations
                         if a.reference_segments is not None])


__all__ = ["EpisodeAnnotation", "annotate_episode", "labels_arrays", "write_case_artifacts",
           "review_template", "plot_timeline", "write_frame_sheet", "event_frame_indices",
           "KEY_EVENTS", "Phase", "reference_segment_identity"]
