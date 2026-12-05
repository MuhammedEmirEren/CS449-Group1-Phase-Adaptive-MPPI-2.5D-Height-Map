"""Event/progress alignment: phase-selected segments, monotonic bounded cursor, truncation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases import FSM, Phase, PhaseDecision, PhaseStatus, Pose
from phase_mppi.phases.alignment import (
    AlignmentPolicy, PhaseAligner, ReferenceSegments, phase_runs, reference_window,
)
from phase_mppi.phases.configuration import load_configuration
from phase_mppi.phases.contracts import NominalReference
from phase_fixtures import components, observation

REPO = Path(__file__).resolve().parents[1]
SHA = "a" * 64
# T = 20 actions, 21 states. Action labels: START [0,1), MOVE_ABOVE [1,9),
# APPROACH [9,14), GRASP [14,17), LIFT [17,20). The final state is DONE.
LABELS = (["START"] + ["MOVE_ABOVE"]*8 + ["APPROACH"]*5 + ["GRASP"]*3 + ["LIFT"]*3 + ["DONE"])
TARGET_X = 0.30


def nominal(case=None, n=20, status="verified"):
    return NominalReference(case=case or CaseKey(0, 0, 0), trajectory_sha256=SHA,
                            validation_status=status,
                            actions=[(0.01*i, 0, 0, 0, 0, 0, -1 if i < 15 else 1) for i in range(n)],
                            controller=observation().controller)


def segments(labels=LABELS, case=None):
    return ReferenceSegments.from_state_phases(labels, case=case or CaseKey(0, 0, 0),
                                               trajectory_sha256=SHA)


@pytest.fixture(scope="module")
def policy():
    return AlignmentPolicy.from_config(load_configuration(REPO / "configs/phases")
                                       .components["alignment"])


@pytest.fixture
def aligner(policy):
    return PhaseAligner(policy, [segments()])


def obs(index, x=0.10, z=0.5, case=None):
    return observation(index, ee_pose=Pose((x, 0.2, z), (0, 0, 0, 1)), case=case)


def decide(phase="MOVE_ABOVE", target_x=TARGET_X, z=0.5, status="running"):
    return PhaseDecision(phase=phase, status=status, reason="synthetic",
                         target_pose=Pose((target_x, 0.2, z), (0, 0, 0, 1)))


def run(aligner, xs, phase="MOVE_ABOVE", start=0, target_x=TARGET_X, memory=None, ref=None):
    ref, memory, results = ref or nominal(), memory or {}, []
    for offset, x in enumerate(xs):
        result = aligner(obs(start + offset, x), decide(phase, target_x), ref, memory)
        memory = result.next_memory
        results.append(result)
    return results


def test_runs_and_segments_use_half_open_action_intervals():
    assert phase_runs(["A", "A", "B", "A"]) == [("A", 0, 2), ("B", 2, 3), ("A", 3, 4)]
    seg = segments()
    assert seg.action_count == 20
    assert dict(seg.segments) == {"START": (0, 1), "MOVE_ABOVE": (1, 9), "APPROACH": (9, 14),
                                  "GRASP": (14, 17), "LIFT": (17, 20)}
    assert "DONE" not in seg.segments   # terminal state T labels no action
    again = ReferenceSegments.from_dict(seg.to_dict())
    assert again == seg


def test_repeated_reference_run_is_ambiguous_not_merged():
    labels = ["START", "MOVE_ABOVE", "MOVE_ABOVE", "RECOVER", "MOVE_ABOVE", "APPROACH", "DONE"]
    seg = segments(labels)
    assert seg.segments["MOVE_ABOVE"] == (1, 3)
    assert seg.ambiguities == ("MOVE_ABOVE:repeated_run:[4,5)",)


@pytest.mark.parametrize("bad", [{"LIFT": (5, 3)}, {"LIFT": (0, 21)}, {"LIFT": (2, 2)},
                                 {"LIFT": (0, 5), "GRASP": (4, 8)}, {"FLY": (0, 1)}])
def test_invalid_segments_are_rejected(bad):
    with pytest.raises(ValueError):
        ReferenceSegments(CaseKey(0, 0, 0), SHA, 20, bad)
    with pytest.raises(ValueError):
        ReferenceSegments(CaseKey(0, 0, 0, variant_id="shift"), SHA, 20, {})


def test_geometric_progress_moves_cursor_inside_live_phase_segment(aligner):
    # EE starts 0.2 m from the live target and closes in 0.025 m steps.
    results = run(aligner, [0.10 + 0.025*k for k in range(9)] + [TARGET_X])
    cursors = [r.cursor for r in results]
    assert cursors[0] == 1 and results[0].reason == "phase_entered"
    assert cursors == sorted(cursors) and all(1 <= c <= 9 for c in cursors)
    assert cursors[-2:] == [8, 9] and results[-1].progress == pytest.approx(1.0)
    assert results[-2].usable_horizon == 1
    assert results[-1].usable_horizon == 0 and results[-1].reason == "segment_exhausted"


def test_slower_and_faster_episodes_stay_in_phase_and_reach_the_same_end(aligner):
    slow = run(aligner, [*np.linspace(0.10, TARGET_X, 40), TARGET_X])
    fast = run(aligner, [*np.linspace(0.10, TARGET_X, 5), TARGET_X])
    for results in (slow, fast):
        assert {r.segment for r in results} == {(1, 9)}
        assert results[-1].cursor == 9 and results[-1].usable_horizon == 0
    # The slow episode holds/advances the cursor gradually; never by elapsed time.
    assert max(np.diff([r.cursor for r in slow])) <= 1
    # The fast episode is limited by the look-ahead per update.
    assert max(np.diff([r.cursor for r in fast])) <= 3


def test_cursor_and_progress_are_monotonic_under_noisy_or_receding_motion(aligner):
    rng = np.random.default_rng(3)
    xs = 0.10 + np.clip(np.linspace(0, 0.15, 30) + rng.normal(0, 0.02, 30), 0, None)
    xs[15:20] = 0.05                                    # EE moves away from the target
    results = run(aligner, xs)
    assert np.all(np.diff([r.cursor for r in results]) >= 0)
    assert np.all(np.diff([r.progress for r in results]) >= 0)
    assert all(r.segment == (1, 9) for r in results)


def test_repeated_state_does_not_advance(aligner):
    first = run(aligner, [0.10, 0.20])[-1]
    again = aligner(obs(1, 0.29), decide(), nominal(), first.next_memory)
    assert (again.cursor, again.progress) == (first.cursor, first.progress)
    with pytest.raises(ValueError, match="ahead"):
        aligner(obs(0, 0.2), decide(), nominal(), first.next_memory)


def test_shifted_live_target_drives_progress_not_nominal_xyz(aligner):
    # Same EE path; the bowl moved +0.05 m so the live target is further away.
    nominal_scene = run(aligner, [0.10, 0.20], target_x=0.30)[-1]
    shifted_scene = run(aligner, [0.10, 0.20], target_x=0.35)[-1]
    assert nominal_scene.progress == pytest.approx(0.5)
    assert shifted_scene.progress == pytest.approx(0.4)
    assert shifted_scene.cursor <= nominal_scene.cursor


def test_phase_event_switches_segment_and_cannot_jump_over_grasp(aligner):
    moved = run(aligner, [0.10, 0.30])
    approach = aligner(obs(2, 0.30), decide("APPROACH", 0.30, z=0.45), nominal(),
                       moved[-1].next_memory)
    assert approach.segment == (9, 14) and approach.cursor == 9
    assert approach.reason == "phase_entered"
    # Even at the approach target, the cursor stays inside APPROACH, before GRASP [14,17).
    done = run(aligner, [0.30]*10, phase="APPROACH", start=3, memory=approach.next_memory)
    assert max(r.cursor for r in done) == 14
    assert all(r.usable_horizon == 0 for r in done if r.cursor == 14)


def test_stationary_phase_advances_one_action_per_real_step_then_truncates(aligner):
    results = run(aligner, [0.3]*5, phase="GRASP")
    assert [r.cursor for r in results] == [14, 15, 16, 17, 17]
    assert [r.usable_horizon for r in results] == [3, 2, 1, 0, 0]
    assert results[-1].reason == "segment_exhausted"


def test_length_one_and_degenerate_entry_segments(policy):
    labels = ["START", "MOVE_ABOVE", "APPROACH", "APPROACH", "DONE"]
    aligner = PhaseAligner(policy, [segments(labels)])
    ref = nominal(n=4)
    one = aligner(obs(0, 0.1), decide("MOVE_ABOVE"), ref, {})
    assert (one.segment, one.cursor, one.usable_horizon) == ((1, 2), 1, 1)
    duplicate = aligner(obs(0, 0.1), decide("MOVE_ABOVE"), ref, one.next_memory)
    assert duplicate == one
    ended = aligner(obs(1, 0.1), decide("MOVE_ABOVE"), ref, duplicate.next_memory)
    assert ended.cursor == 2 and ended.usable_horizon == 0
    # Entering within min_entry_distance_m of the target: progress complete, bounded cursor.
    near = aligner(obs(0, TARGET_X - 0.001), decide("APPROACH"), ref, {})
    assert near.progress == 1.0 and near.cursor == 3 and near.usable_horizon == 1
    ended = aligner(obs(1, TARGET_X), decide("APPROACH"), ref, near.next_memory)
    assert ended.cursor == 4 and ended.usable_horizon == 0


def test_final_progress_plateau_exhausts_without_claiming_geometric_completion(policy):
    profile = (0.0, 0.2, 0.4, 0.6, 0.8, 0.8, 0.8, 0.8)
    table = segments().with_progress({"MOVE_ABOVE": profile}, policy.version)
    aligner = PhaseAligner(policy, [table])
    results = run(aligner, [0.10, 0.26, 0.26, 0.26, 0.26, 0.10, 0.30])
    assert [r.cursor for r in results] == [1, 4, 7, 8, 9, 9, 9]
    assert results[4].progress == pytest.approx(0.8)
    assert all(r.usable_horizon == 0 and r.reason == "segment_exhausted" for r in results[4:])
    assert reference_window(nominal(), results[4], 12).shape == (0, 7)
    repeated = aligner(obs(4, 0.26), decide(), nominal(), results[4].next_memory)
    assert repeated == results[4]


def test_missing_phase_wrong_case_and_unknown_reference(aligner):
    absent = aligner(obs(0), decide("RETREAT", z=0.6), nominal(), {})
    assert absent.segment is None and absent.reason == "reference_phase_missing:RETREAT"
    with pytest.raises(ValueError, match="exact"):
        aligner(obs(0, case=CaseKey(0, 1, 0)), decide(), nominal(), {})
    other = NominalReference(case=CaseKey(0, 0, 0), trajectory_sha256="c"*64,
                             validation_status="verified", actions=nominal().actions,
                             controller=nominal().controller)
    assert aligner(obs(0), decide(), other, {}).reason == "reference_segments_unavailable"
    short = NominalReference(case=CaseKey(0, 0, 0), trajectory_sha256=SHA,
                             validation_status="verified", actions=nominal().actions[:10],
                             controller=nominal().controller)
    with pytest.raises(ValueError, match="different trajectory"):
        aligner(obs(0), decide(), short, {})
    stopped = aligner(obs(0), decide(status="fallback_required"), nominal(), {})
    assert stopped.segment is None and stopped.reason.startswith("decision_not_running")


def test_through_facade_recovery_resets_cursor_and_episode_reset_clears_memory(aligner):
    phases = ["MOVE_ABOVE", "MOVE_ABOVE", "MOVE_ABOVE", "RECOVER", "MOVE_ABOVE"]

    def advance(o, memory):
        if phases[o.state_index] == "RECOVER":
            return PhaseDecision(phase="RECOVER", status="running", reason="drop")
        return decide(phases[o.state_index])

    fsm = FSM(components(advance=advance, align=aligner,
                         mask=lambda o, d: (1, 1, 0, 0, 0, 0, 0)), "f"*64)
    ref, previous, outputs = nominal(), None, []
    for index, x in enumerate([0.10, 0.20, 0.28, 0.28, 0.12]):
        previous = fsm.update(obs(index, x), previous, ref)
        outputs.append(previous)
    assert outputs[2].alignment.cursor > 1
    assert not outputs[3].planning_allowed and outputs[3].alignment.segment is None
    assert outputs[4].alignment.cursor == 1 and outputs[4].alignment.reason == "phase_entered"
    fresh = fsm.update(obs(0, 0.2), fsm.reset(), ref)
    assert fresh.alignment.reason == "phase_entered" and fresh.alignment.cursor == 1


def test_through_facade_end_of_trace_and_missing_phase_disable_planning(aligner):
    def advance(o, memory):
        return PhaseDecision(phase="GRASP", status="running", reason="s",
                             target_pose=Pose((0.3, 0.2, 0.5), (0, 0, 0, 1)))

    fsm, ref, previous = FSM(components(advance=advance, align=aligner,
                                        mask=lambda o, d: (0,)*7), "f"*64), nominal(), None
    reasons = []
    for index in range(5):
        previous = fsm.update(obs(index), previous, ref)
        reasons.append(previous.planning_reason)
    assert reasons == ["ready", "ready", "ready", "reference_horizon_exhausted",
                       "reference_horizon_exhausted"]

    def retreat(o, memory):
        return decide("RETREAT", z=0.6)
    out = FSM(components(advance=retreat, align=aligner), "f"*64).update(obs(0), None, ref)
    assert not out.planning_allowed and out.planning_reason == "reference_segment_unavailable"


def test_geometric_exhaustion_survives_pause_and_resets_only_on_phase_events(policy):
    table = ReferenceSegments(CaseKey(0, 0, 0), SHA, 4,
                              {"MOVE_ABOVE": (0, 1), "APPROACH": (1, 3), "GRASP": (3, 4)})
    aligner = PhaseAligner(policy, [table])
    phases = ["MOVE_ABOVE"] * 4 + ["RECOVER", "MOVE_ABOVE", "APPROACH", "APPROACH"]

    def advance(observation, memory):
        return replace(decide(phases[observation.state_index]),
                       planning_allowed=observation.state_index != 1)

    fsm = FSM(components(advance=advance, align=aligner,
                         mask=lambda o, d: (1, 1, 0, 0, 0, 0, 0)), "f"*64)
    ref, previous, outputs = nominal(n=4), None, []
    for index in range(len(phases)):
        previous = fsm.update(obs(index, TARGET_X), previous, ref)
        outputs.append(previous)
    assert outputs[0].planning_allowed and outputs[0].alignment.cursor == 0
    assert not outputs[1].planning_allowed and outputs[1].alignment.cursor == 0
    for result in outputs[2:4]:
        assert result.phase == Phase.MOVE_ABOVE and result.alignment.cursor == 1
        assert not result.planning_allowed and result.action_mask == (0,)*7
        assert result.planning_reason == "reference_horizon_exhausted"
    assert not outputs[4].planning_allowed and outputs[4].alignment.segment is None
    assert outputs[5].planning_allowed and outputs[5].alignment.cursor == 0
    assert outputs[6].phase == Phase.APPROACH and outputs[6].planning_allowed
    assert outputs[7].alignment.cursor == 3 and not outputs[7].planning_allowed
    assert fsm.update(obs(7, TARGET_X), previous, ref) is previous
    assert fsm.update(obs(0, TARGET_X), fsm.reset(), ref).planning_allowed


def test_recorded_transport_end_stops_repeating_until_place_event():
    from phase_mppi.phases.providers import build_components
    from phase_mppi.vla.references import load_registered_reference

    episode = REPO / "data/nominal/20261019T210917210892Z/task08_init000_seed0"
    path = episode / "trajectory.npz"
    if not path.is_file() or path.stat().st_size < 10_000:
        pytest.skip("Git LFS nominal data not downloaded")
    config = load_configuration(REPO / "configs/phases")
    production = build_components(config)
    ref = NominalReference.from_registered(load_registered_reference(
        REPO, "20261019T210917210892Z", CaseKey(8, 0, 0)))
    fsm, previous, outputs = FSM(production, config.sha256), None, {}
    for index in range(83):
        previous = fsm.update(production.observe(episode, index), previous, ref)
        if index >= 79:
            outputs[index] = previous
    assert outputs[79].alignment.cursor == 81 and outputs[79].planning_allowed
    for index in (80, 81):
        result = outputs[index]
        assert result.phase == Phase.TRANSPORT and result.alignment.cursor == 82
        assert result.alignment.usable_horizon == 0 and result.action_mask == (0,)*7
        assert not result.planning_allowed and result.planning_reason == "reference_horizon_exhausted"
    assert outputs[82].phase == Phase.PLACE and outputs[82].planning_allowed


def test_unavailable_and_provisional_references_follow_policy(aligner):
    out = FSM(components(advance=lambda o, m: decide(), align=aligner), "f"*64).update(obs(0))
    assert not out.planning_allowed and out.planning_reason == "no_permitted_reference"
    provisional = nominal(status="provisional")
    with pytest.raises(ValueError, match="opt-in"):
        FSM(components(advance=lambda o, m: decide(), align=aligner), "f"*64).update(
            obs(0), None, provisional)
    out = FSM(components(advance=lambda o, m: decide(), align=aligner), "f"*64,
              allow_provisional=True).update(obs(0), None, provisional)
    assert out.planning_allowed and not out.benchmark_eligible


def test_reference_window_never_pads(aligner):
    result = run(aligner, [0.3]*3, phase="GRASP")[-1]       # cursor 16, horizon 1
    window = reference_window(nominal(), result, 5)
    assert window.shape == (1, 7) and window[0, 6] == 1
    exhausted = run(aligner, [0.3]*4, phase="GRASP")[-1]
    assert reference_window(nominal(), exhausted, 5).shape == (0, 7)


def test_policy_rejects_unknown_features_and_bad_parameters(policy):
    with pytest.raises(ValueError, match="unknown progress feature"):
        AlignmentPolicy({"LIFT": "nearest_pose"}, 3, 0.005, "v")
    with pytest.raises(ValueError):
        AlignmentPolicy({"FLY": "elapsed_steps"}, 3, 0.005, "v")
    assert policy.max_cursor_advance_steps == 3 and policy.min_entry_distance_m == 0.005
    assert Phase.DONE.value not in policy.progress_features
    assert PhaseStatus.RUNNING.value == "running"


def test_reference_progress_profile_maps_live_progress_to_matching_action(policy):
    # The reference moved quickly at first: half the distance in the first two actions.
    profile = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
    seg = segments().with_progress({"MOVE_ABOVE": profile}, policy.version)
    aligner = PhaseAligner(policy, [seg])
    results = run(aligner, [0.10, 0.20, 0.20, 0.25, 0.27])   # entry distance 0.2 m
    # progress 0 -> action 1; 0.5 -> offset 2 (action 3); 0.75 -> offset 4, capped by look-ahead.
    assert [r.cursor for r in results] == [1, 3, 3, 5, 6]
    assert results[1].next_memory["mapping"] == "reference_profile"
    # A profile computed under another alignment policy is ignored (linear mapping).
    stale = PhaseAligner(policy, [segments().with_progress({"MOVE_ABOVE": profile}, "other")])
    assert run(stale, [0.10, 0.20])[-1].next_memory["mapping"] == "linear"


@pytest.mark.parametrize("profile", [(0.0,)*7, (0.0, 0.5, 0.4, 0.6, 0.7, 0.8, 0.9, 1.0),
                                     (0.0,)*7 + (1.5,), (0.0,)*7 + (float("nan"),)])
def test_invalid_progress_profiles_are_rejected(profile):
    with pytest.raises(ValueError):
        segments().with_progress({"MOVE_ABOVE": profile}, "v")
    with pytest.raises(ValueError, match="absent"):
        segments().with_progress({"RETREAT": (0.0,)}, "v")


def test_progress_profile_is_monotone_and_starts_at_zero():
    from phase_mppi.phases.alignment import progress_profile
    ee = [(0.0, 0, 0), (0.1, 0, 0), (0.05, 0, 0), (0.2, 0, 0)]
    target = [(0.2, 0, 0)] * 4
    values = progress_profile(ee, target, "ee_target_xy_ratio", 0.005)
    assert values == pytest.approx((0.0, 0.5, 0.5, 1.0))
    assert progress_profile(ee, target, "elapsed_steps", 0.005) is None
    assert progress_profile(ee, [None]*4, "ee_target_xy_ratio", 0.005) is None


# Experiment 2: elapsed-step reference index inside the live phase segment.

@pytest.fixture
def elapsed(policy):
    return PhaseAligner(replace(policy, reference_index="elapsed_steps"), [segments()])


def entered(phase="MOVE_ABOVE", at_s=0.0, history=("START", "MOVE_ABOVE"), **kwargs):
    """A decision carrying the live core's phase history and entry time."""
    return replace(decide(phase, **kwargs),
                   next_memory=dict(core=dict(phase=phase, history=list(history), entered_at=at_s)))


def test_reference_index_policy_defaults_to_physical_progress_and_rejects_unknown(policy):
    assert policy.reference_index == "physical_progress"
    with pytest.raises(ValueError, match="reference index policy"):
        replace(policy, reference_index="wall_clock")


def test_elapsed_cursor_follows_real_steps_not_geometry(elapsed, aligner):
    # The EE never moves toward the live target, so physical progress stays at zero.
    results = run(elapsed, [0.10] * 7)
    assert [r.cursor for r in results] == [1, 2, 3, 4, 5, 6, 7]
    assert [r.usable_horizon for r in results] == [8, 7, 6, 5, 4, 3, 2]
    assert results[0].reason == "phase_entered" and results[-1].reason == "aligned"
    memory = results[-1].next_memory
    assert memory["elapsed_steps"] == 6 and memory["entry_source"] == "first_alignment"
    # The progress policy still runs as a shadow and would have stayed at the start.
    assert memory["progress_cursor"] == 1 == run(aligner, [0.10] * 7)[-1].cursor
    assert all(r.progress == 0.0 for r in results)


def test_elapsed_cursor_offers_final_action_once_then_exhausts_inside_segment(elapsed):
    # MOVE_ABOVE is [1, 9): eight actions, then an exhausted, still-live phase.
    results = run(elapsed, [0.30] * 12)
    assert [r.cursor for r in results] == [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9]
    assert [r.segment for r in results] == [(1, 9)] * 12
    assert results[7].usable_horizon == 1 and results[7].reason == "aligned"
    assert all(r.usable_horizon == 0 and r.reason == "segment_exhausted" for r in results[8:])
    assert [r.next_memory["segment_overrun_steps"] for r in results[6:]] == [0, 0, 1, 2, 3, 4]


def test_elapsed_repeated_observation_does_not_advance(elapsed):
    first = elapsed(obs(0), decide(), nominal(), {})
    second = elapsed(obs(1), decide(), nominal(), first.next_memory)
    again = elapsed(obs(1), decide(), nominal(), second.next_memory)
    assert again == second and again.cursor == 2
    with pytest.raises(ValueError, match="ahead"):
        elapsed(obs(0), decide(), nominal(), second.next_memory)


def test_elapsed_counter_resets_on_each_new_phase_occurrence(elapsed):
    moved = run(elapsed, [0.10] * 3)
    approach = run(elapsed, [0.30] * 2, phase="APPROACH", start=3, memory=moved[-1].next_memory)
    assert [r.cursor for r in approach] == [9, 10] and approach[0].reason == "phase_entered"
    # Same phase label, new FSM occurrence (a longer history): the counter restarts.
    first = elapsed(obs(10), entered(at_s=0.5), nominal(), {})
    later = elapsed(obs(11), entered(at_s=0.5), nominal(), first.next_memory)
    again = elapsed(obs(12), entered(at_s=0.6, history=("START", "MOVE_ABOVE", "RECOVER",
                                                          "MOVE_ABOVE")), nominal(), later.next_memory)
    assert (first.cursor, later.cursor, again.cursor) == (1, 2, 1)
    assert again.reason == "phase_entered" and again.next_memory["occurrence"] == 4


def test_elapsed_counts_real_steps_since_fsm_entry_even_before_planning(elapsed):
    # The FSM entered MOVE_ABOVE at t=0.10 s (state 2); planning first aligns at state 5.
    late = elapsed(obs(5), entered(at_s=0.10), nominal(), {})
    assert late.cursor == 4 and late.next_memory["entry_index"] == 2
    assert late.next_memory["entry_source"] == "fsm_entry_time"
    assert late.reason == "phase_entered"
    # Entered long before: the segment is already used up, but the phase stays live.
    stale = elapsed(obs(15), entered(at_s=0.0), nominal(), {})
    assert stale.segment == (1, 9) and stale.cursor == 9 and stale.usable_horizon == 0
    assert stale.reason == "segment_exhausted"


def test_elapsed_exhaustion_never_moves_the_live_phase(elapsed):
    def advance(o, memory):
        return decide("APPROACH")

    fsm, ref, previous = FSM(components(advance=advance, align=elapsed,
                                        mask=lambda o, d: (1, 1, 0, 0, 0, 0, 0)), "f"*64), nominal(), None
    outputs = []
    for index in range(8):
        previous = fsm.update(obs(index, 0.10), previous, ref)
        outputs.append(previous)
    assert all(o.phase == Phase.APPROACH and o.alignment.segment == (9, 14) for o in outputs)
    assert [o.alignment.cursor for o in outputs] == [9, 10, 11, 12, 13, 14, 14, 14]
    assert [o.planning_reason for o in outputs][4:] == ["ready"] + ["reference_horizon_exhausted"] * 3
    assert fsm.update(obs(7, 0.10), previous, ref) is previous


def test_elapsed_reference_window_reads_recorded_vla_actions(elapsed):
    result = run(elapsed, [0.10] * 3)[-1]
    window = reference_window(nominal(), result, 5)
    np.testing.assert_array_equal(window, np.array(nominal().actions[3:8], dtype=float))
