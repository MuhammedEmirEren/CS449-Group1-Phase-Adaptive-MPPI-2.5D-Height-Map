"""Core controller checks with the real phase facade and real height-map costs.

The test predictor is intentionally a kinematic surrogate, not a LIBERO rollout.
"""

import json
from dataclasses import replace

import numpy as np
import pytest

from heightmap_fixtures import DOWN, TASK, config as map_config, scene
from phase_fixtures import components, held_object, observation, reference
from phase_mppi.controllers import CostWeights, MPPI, MPPIConfig, RolloutBatch, load_config
from phase_mppi.controllers.config import with_run_settings
from phase_mppi.controllers.mppi import softmin_weights
from phase_mppi.controllers.costs import trajectory_costs
from phase_mppi.heightmaps import build_map
from phase_mppi.phases import AlignmentResult, FSM, PhaseDecision, Pose


def inputs(index=0, *, phase="MOVE_ABOVE", mask=(1, 1, 0, 0, 0, 0, 0),
           previous=None, status="verified", horizon=5, order=None, ee_z=1.25, task_id=0,
           hold_phases=(), segment_stop=10, grip_command=1.0, dz_command=0.0, guard_metrics=None,
           missing_segment=False, live_gripper=None, ee_xy=(0, 0), tail_grip_command=None,
           controller_bounds=None):
    from phase_mppi.common.contracts import CaseKey

    obs = observation(index, order=order, case=CaseKey(task_id, 0, 0),
        ee_pose=Pose((*ee_xy, ee_z), tuple(DOWN)), gripper_qpos=(0.04, -0.04),
        gripper_command=live_gripper,
        object_poses_wxyz={"bowl": (0.1, 0, 0.925, 1, 0, 0, 0),
                           "plate": (-0.2, 0.1, 0.905, 1, 0, 0, 0)})
    if controller_bounds is not None:
        low, high = controller_bounds
        obs = replace(obs, controller=replace(obs.controller, low=low, high=high))
    action = {"dx": 0.1, "dz": dz_command, "gripper": grip_command}
    actions = [[action.get(name, 0.0) for name in obs.controller.order] for _ in range(10)]
    # The action just beyond the segment deliberately switches the gripper.
    if segment_stop < len(actions):
        for action in actions[segment_stop:]:
            action[obs.controller.order.index("gripper")] = -grip_command
    if tail_grip_command is not None:
        actions[segment_stop - 1][obs.controller.order.index("gripper")] = tail_grip_command
    ref = replace(reference(status=status, case=obs.case), controller=obs.controller, actions=actions)

    def advance(state, memory):
        return PhaseDecision(phase=phase, status="running", reason="synthetic test",
            target_pose=Pose((0.2, 0, 1.3), tuple(DOWN)),
            held_object=held_object() if phase in ("LIFT", "TRANSPORT", "PLACE", "RELEASE") else None,
            guard_metrics=guard_metrics)

    def align(state, decision, nominal, memory):
        if missing_segment:
            return AlignmentResult(segment=None, cursor=None, progress=0, usable_horizon=0,
                                   reason="phase_missing")
        cursor = min(index, segment_stop)
        return AlignmentResult(segment=(0, segment_stop), cursor=cursor, progress=cursor/segment_stop,
            usable_horizon=min(horizon, segment_stop-cursor),
            reason="segment_exhausted" if cursor == segment_stop else "synthetic alignment")

    facade = FSM(components(advance=advance, align=align, mask=lambda o, d: mask), "f"*64,
                 allow_provisional=True, reference_hold_phases=hold_phases)
    output = facade.update(obs, previous, ref)
    height_map = build_map(scene(), replace(TASK, task_id=task_id), map_config(task_id))
    return obs, ref, output, height_map


class Predictor:
    """World XYZ deltas from the recorded OSC input/output scaling; no contact model."""
    def __init__(self):
        self.batches = []
        self.initial_states = []

    def __call__(self, state, sequences):
        self.batches.append(sequences.copy())
        self.initial_states.append(state)
        order = state.controller.order
        ids = [order.index(name) for name in ("dx", "dy", "dz")]
        lo, hi = np.array(state.controller.low)[ids], np.array(state.controller.high)[ids]
        out_lo = np.array(state.controller.output_low)[:3]
        out_hi = np.array(state.controller.output_high)[:3]
        delta = out_lo + (sequences[:, :, ids] - lo) / (hi-lo) * (out_hi-out_lo)
        xyz = np.array(state.ee_pose.xyz) + np.cumsum(delta, axis=1)
        return RolloutBatch(xyz, "surrogate", ee_quat_xyzw=state.ee_pose.quat_xyzw,
                            gripper_qpos=state.gripper_qpos)


def test_per_run_tuning_preserves_unset_phase_parameters():
    original = load_config()
    one_phase = with_run_settings(original, samples=32, tuning=dict(
        phase="PLACE", temperature=.7, noise={"dy": .5}, seed=42, costs={"goal": 2.0}))
    assert one_phase.for_phase("MOVE_ABOVE").temperature == original.for_phase("MOVE_ABOVE").temperature
    assert one_phase.for_phase("PLACE").noise_std == (.35, .5, .20)
    assert one_phase.for_phase("PLACE").temperature == .7
    assert one_phase.for_phase("PLACE").samples == 32
    assert one_phase.seed == 42 and one_phase.costs.goal == 2

    all_phases = with_run_settings(original, tuning=dict(temperature=.8, noise={"dz": 0.0}))
    assert all_phases.for_phase("PLACE").temperature == .8
    assert all_phases.for_phase("PLACE").noise_std == (.35, .35, 0.0)
    assert all_phases.for_phase("APPROACH").noise_std == (.25, .25, 0.0)
    assert all_phases.for_phase("MOVE_ABOVE").goal_axes == ("x", "y")
    assert with_run_settings(original) == original


def test_saved_motion_settings_apply_multiple_phases_and_inherit_each_axis():
    original = load_config()
    settings = with_run_settings(original, tuning={"temperature": .9, "noise": {"dy": .6}, "phases": {
        "APPROACH": {"temperature": .4, "noise": {"dx": .1}},
        "LIFT": {"noise": {"dz": .3}},
    }})
    assert settings.for_phase("APPROACH").temperature == .4
    assert settings.for_phase("APPROACH").noise_std == (.1, .6, .25)
    assert settings.for_phase("LIFT").temperature == .9
    assert settings.for_phase("LIFT").noise_std == (.25, .6, .3)
    assert settings.for_phase("PLACE").noise_std == (.35, .6, .20)


def test_approach_cost_prefers_lateral_alignment_during_the_whole_descent():
    _, _, phase, height_map = inputs(phase="APPROACH", mask=(1, 1, 1, 0, 0, 0, 0))
    xyz = np.broadcast_to(phase.target_pose.xyz, (2, 3, 3)).copy()
    xyz[1, 1, 0] += .025
    actions = np.zeros((2, 3, 7))
    costs, terms, _ = trajectory_costs(
        RolloutBatch(xyz, "surrogate"), actions, actions[0], actions[0, 0], phase, height_map,
        MPPIConfig(costs=CostWeights(clearance=0)))
    np.testing.assert_allclose(terms["goal"], [0, 1/3])
    assert costs[0] < costs[1]


@pytest.mark.parametrize("offset, preferred", [(0.03, 0), (0.02, 1)])
def test_place_cost_targets_current_height_while_centering(offset, preferred):
    state, _, phase, height_map = inputs(
        phase="PLACE", mask=(1, 1, 1, 0, 0, 0, 0), ee_xy=(0.2 - offset, 0), ee_z=1.45,
        guard_metrics=dict(placement_xy_error_m=offset, release_xy_limit_m=0.025))
    xyz = np.broadcast_to(phase.target_pose.xyz, (2, 3, 3)).copy()
    xyz[0, :, 2] = state.ee_pose.xyz[2]
    xyz[1, :2, 0] += 0.03
    actions = np.zeros((2, 3, 7))
    costs, _, _ = trajectory_costs(
        RolloutBatch(xyz, "surrogate", ee_quat_xyzw=state.ee_pose.quat_xyzw),
        actions, actions[0], actions[0, 0], phase, height_map,
        MPPIConfig(costs=CostWeights(clearance=0)))
    assert np.isfinite(costs).all()
    assert costs[preferred] < costs[1 - preferred]


def test_approach_aligns_with_the_live_grasp_before_sampling_descent():
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(samples=8, horizon=3))
    options = dict(phase="APPROACH", mask=(1, 1, 1, 0, 0, 0, 0), dz_command=-0.6,
                   grip_command=-1.0)
    misaligned = inputs(**options, guard_metrics=dict(grasp_xy_error_m=.20, grasp_xy_limit_m=.025))
    action, _ = controller.act(*misaligned, previous_action=misaligned[1].actions[0])
    alignment_samples = backend.batches[-1]
    assert np.all(alignment_samples[0, :, 0] > 0.0)
    assert np.all(alignment_samples[:, :, 2] >= 0.0)
    assert action[2] >= 0.0
    np.testing.assert_array_equal(alignment_samples[:, :, 6], -1.0)

    aligned = inputs(1, previous=misaligned[2], ee_xy=(.18, 0), **options,
                     guard_metrics=dict(grasp_xy_error_m=.02, grasp_xy_limit_m=.025))
    _, report = controller.act(*aligned)
    np.testing.assert_array_equal(backend.batches[-1][0, :, :2], 0.0)
    np.testing.assert_array_equal(backend.batches[-1][0, :, 2], -0.6)
    assert not report["warm_start_used"]


def test_transport_prior_points_back_to_live_target_after_overshoot():
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(samples=4, horizon=4, transport_live_xy_prior=True))
    state, reference, phase, height_map = inputs(
        phase="TRANSPORT", ee_xy=(0.35, -0.1), dz_command=0.2)
    action, _ = controller.act(state, reference, phase, height_map)
    prior = backend.batches[-1][0]
    assert np.all(prior[:, 0] < 0)  # The recording continues in positive X.
    assert np.all(prior[:, 1] > 0)
    np.testing.assert_allclose(prior[:, 2:], np.asarray(reference.actions)[:4, 2:])
    assert action[0] < 0


def test_weights_handle_flat_single_extreme_partial_invalid_and_all_invalid():
    np.testing.assert_allclose(softmin_weights([3, 3], 1), [.5, .5])
    np.testing.assert_array_equal(softmin_weights([2], 1), [1])
    np.testing.assert_array_equal(softmin_weights([-1e308, 1e308, np.nan, np.inf], 1), [1, 0, 0, 0])
    np.testing.assert_array_equal(softmin_weights([np.nan, np.inf, -np.inf], 1), [0, 0, 0])
    with pytest.raises(ValueError):
        softmin_weights([1], 0)


def test_controller_improves_surrogate_xy_and_preserves_nominal_coordinates():
    values = inputs()
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(samples=128, temperature=.1))
    action, report = controller.act(*values)
    candidates = backend.batches[0]
    nominal = np.array(values[1].actions[:5])
    np.testing.assert_array_equal(candidates[0], nominal)
    np.testing.assert_array_equal(candidates[:, :, 2:], np.broadcast_to(nominal[:, 2:],
                                                                   candidates[:, :, 2:].shape))
    np.testing.assert_array_equal(action[2:], nominal[0, 2:])
    assert action[0] > nominal[0, 0]
    assert report["status"] == "optimized" and report["effective_sample_size"] >= 1
    assert report["samples"] == 128 and report["surrogate_steps"] == 128*5
    assert report["simulator_steps"] == 0 and report["active_coordinates"] == ["dx", "dy"]
    assert report["cost_terms"]["goal"][np.argmin(report["costs"])] < report["cost_terms"]["goal"][0]
    json.dumps(report, allow_nan=False)


def test_bounds_and_permuted_controller_names_are_respected():
    order = ("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y")
    mask = tuple(int(name in ("dx", "dy")) for name in order)
    backend = Predictor()
    action, report = MPPI(backend, MPPIConfig(noise_std=(100, 100, 100))).act(
        *inputs(order=order, mask=mask))
    assert np.all(np.abs(backend.batches[0]) <= 1) and np.all(np.abs(action) <= 1)
    assert report["clipping_fraction"] > .9
    assert action[0] == 1 and np.all(backend.batches[0][:, :, 0] == 1)
    assert report["active_coordinates"] == ["dy", "dx"]


@pytest.mark.parametrize(("phase_name", "gripper"), [("GRASP", 1), ("RELEASE", -1)])
def test_full_space_samples_six_named_arm_axes_and_preserves_gripper(phase_name, gripper):
    order = ("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y")
    low = (-1, -.3, -.8, -.5, -.2, -.6, -.4)
    high = (1, .2, .5, .9, .4, .2, .3)
    state, ref, phase, height_map = inputs(phase=phase_name, order=order, mask=(0,)*7,
        grip_command=gripper, controller_bounds=(low, high))
    phase = replace(phase, action_mask=(0, 1, 1, 1, 1, 1, 1))
    backend = Predictor()
    config = MPPIConfig(samples=16, noise_std=(1, 2, 3, 4, 5, 6))
    action, report = MPPI(backend, config, full_space=True).act(state, ref, phase, height_map)
    candidates = backend.batches[0]
    assert np.all(candidates >= low) and np.all(candidates <= high)
    assert np.all(action >= low) and np.all(action <= high)
    assert np.all(np.ptp(candidates[:, :, 1:], axis=0) > 0)
    np.testing.assert_array_equal(candidates[:, :, 0], gripper)
    assert action[0] == gripper
    assert report["active_coordinates"] == list(order[1:])
    assert report["noise_variances"] == [36, 4, 1, 16, 9, 25]
    assert report["status"] == "optimized"


def test_full_space_and_adaptive_share_phase_prior_and_descent_limit():
    state, ref, phase, height_map = inputs(phase="APPROACH", mask=(1, 0, 1, 0, 0, 0, 0),
        ee_xy=(0, .1), dz_command=-.6, grip_command=-1,
        guard_metrics=dict(grasp_xy_error_m=.20, grasp_xy_limit_m=.025))
    full_phase = replace(phase, action_mask=(1, 1, 1, 1, 1, 1, 0))
    adaptive, full = Predictor(), Predictor()
    config = MPPIConfig(samples=8, horizon=3, noise_std=(.2,)*6)
    adaptive_action, adaptive_report = MPPI(adaptive, config).act(state, ref, phase, height_map)
    full_action, full_report = MPPI(full, config, full_space=True).act(
        state, ref, full_phase, height_map, prior_mask=phase.action_mask)
    np.testing.assert_array_equal(adaptive.batches[0][0], full.batches[0][0])
    assert adaptive_report["config_sha256"] == full_report["config_sha256"]
    assert np.all(full.batches[0][:, :, 2] >= 0) and full_action[2] >= 0 and adaptive_action[2] >= 0
    assert len(adaptive_report["active_coordinates"]) == 2
    assert len(full_report["active_coordinates"]) == 6
    with pytest.raises(ValueError, match="all six arm coordinates"):
        MPPI(full, config, full_space=True).act(state, ref, phase, height_map)
    with pytest.raises(ValueError, match="preserves nominal rotation"):
        MPPI(adaptive, config).act(state, ref, full_phase, height_map)


def test_one_candidate_and_zero_mask_keep_nominal_without_inventing_noise():
    backend = Predictor()
    values = inputs()
    action, report = MPPI(backend, MPPIConfig(samples=1)).act(*values)
    np.testing.assert_array_equal(action, values[1].actions[0])
    assert report["effective_sample_size"] == 1
    backend = Predictor()
    values = inputs(phase="GRASP", mask=(0,)*7)
    action, report = MPPI(backend).act(*values)
    assert not backend.batches and report["status"] == "nominal" and action[-1] == 1


def test_warm_start_shifts_once_and_duplicate_calls_are_idempotent():
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(temperature=.1))
    first = inputs()
    action, report = controller.act(*first)
    again, repeated = controller.act(*first)
    np.testing.assert_array_equal(again, action)
    assert repeated == report and len(backend.batches) == 1
    residual = controller._residual.copy()
    second = inputs(1, previous=first[2])
    _, report = controller.act(*second)
    assert report["warm_start_used"]
    np.testing.assert_allclose(backend.batches[1][1], np.array(second[1].actions[1:6]) + residual)
    assert np.all(residual[-1] == 0)
    third = inputs(2, phase="APPROACH", mask=(1, 1, 1, 0, 0, 0, 0), previous=second[2])
    _, report = controller.act(*third)
    assert not report["warm_start_used"]
    np.testing.assert_array_equal(backend.batches[2][1], np.array(third[1].actions[2:7]))


def test_cursor_jump_discards_warm_start_and_reference_end_never_pads_actions():
    controller = MPPI(Predictor())
    controller.act(*inputs())
    _, report = controller.act(*inputs(3))
    assert not report["warm_start_used"]
    _, report = controller.act(*inputs(9))
    assert report["horizon"] == 1
    action, report = controller.act(*inputs(10))
    assert action is None and report["reason"] == "reference_horizon_exhausted"


@pytest.mark.parametrize("phase,mask,grip_command", [
    ("MOVE_ABOVE", (1, 1, 0, 0, 0, 0, 0), -1.0),
    ("APPROACH", (1, 1, 1, 0, 0, 0, 0), -1.0),
    ("LIFT", (0, 0, 1, 0, 0, 0, 0), 1.0),
    ("TRANSPORT", (1, 1, 0, 0, 0, 0, 0), 1.0),
    ("PLACE", (1, 1, 1, 0, 0, 0, 0), 1.0),
])
def test_phase_tail_keeps_full_horizon_past_the_old_step_limit(phase, mask, grip_command):
    backend = Predictor()
    mppi = MPPI(backend, MPPIConfig(samples=4, horizon=4, reference_hold_phases=(phase,)))
    kwargs = dict(phase=phase, hold_phases=(phase,), mask=mask, segment_stop=6, grip_command=grip_command)
    first = inputs(5, **kwargs)
    _, padded = mppi.act(*first)
    anchor = backend.batches[0][0]
    np.testing.assert_array_equal(anchor[0], first[1].actions[5])
    np.testing.assert_array_equal(anchor[1:, :6], 0)
    np.testing.assert_array_equal(anchor[:, 6], grip_command)
    assert padded["reference_padding_steps"] == 3

    exhausted = inputs(6, previous=first[2], **kwargs)
    assert exhausted[2].alignment.usable_horizon == 0  # no recorded actions left
    assert exhausted[2].action_mask == mask
    action, report = mppi.act(*exhausted)
    assert report["reference_mode"] == "neutral_hold" and report["horizon"] == 4
    assert report["status"] == "optimized"
    np.testing.assert_array_equal(action[~np.asarray(mask, dtype=bool)], anchor[-1, np.asarray(mask) == 0])
    np.testing.assert_array_equal(backend.batches[-1][0, :, :6], 0)
    before = len(backend.batches)
    np.testing.assert_array_equal(mppi.act(*exhausted)[0], action)
    assert len(backend.batches) == before  # duplicate calls consume no hold steps
    _, next_report = mppi.act(*inputs(7, previous=exhausted[2], **kwargs))
    assert next_report["horizon"] == 4 and next_report["warm_start_used"]
    action, report = mppi.act(*inputs(60, **kwargs))
    assert action is not None and report["horizon"] == 4


def test_hold_permission_is_phase_specific_and_preserves_the_fsm_veto():
    backend = Predictor()
    config = MPPIConfig(reference_hold_phases=("MOVE_ABOVE", "PLACE"))
    opts = dict(hold_phases=("MOVE_ABOVE", "PLACE"), segment_stop=6)
    assert MPPI(backend, config).act(*inputs(6, phase="APPROACH", **opts))[0] is None
    assert MPPI(backend, config).act(*inputs(6, phase="GRASP", mask=(0,)*7, **opts))[0] is None
    assert MPPI(backend, config).act(*inputs(6, phase="RELEASE", mask=(0,)*7, **opts))[0] is None
    state, ref, phase, heightmap = inputs(6, grip_command=-1.0, **opts)
    phase = replace(phase, planning_allowed=False, planning_reason="phase_stalled")
    action, report = MPPI(backend, config).act(state, ref, phase, heightmap)
    assert action is None and report["reason"] == "phase_stalled" and not backend.batches


@pytest.mark.parametrize("phase, grip", [("APPROACH", -1.0), ("PLACE", 1.0)])
def test_motion_tail_keeps_its_grip_until_the_live_phase_advances(phase, grip):
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(samples=4, horizon=4, reference_hold_phases=(phase,)))
    options = dict(phase=phase, mask=(1, 1, 1, 0, 0, 0, 0), hold_phases=(phase,),
                   segment_stop=6, grip_command=grip, tail_grip_command=-grip)
    last = inputs(5, **options)
    assert last[1].actions[5][-1] == -grip
    action, report = controller.act(*last)
    assert action[-1] == grip and report["reference_padding_steps"] == 3
    np.testing.assert_array_equal(backend.batches[-1][:, :, -1], grip)

    exhausted = inputs(6, previous=last[2], **options)
    assert exhausted[2].planning_reason == "reference_hold"
    action, report = controller.act(*exhausted)
    assert action[-1] == grip and report["reference_mode"] == "neutral_hold"
    np.testing.assert_array_equal(backend.batches[-1][:, :, -1], grip)


def test_place_tail_cannot_extend_an_open_gripper_command():
    backend = Predictor()
    mppi = MPPI(backend, MPPIConfig(reference_hold_phases=("PLACE",)))
    opts = dict(phase="PLACE", hold_phases=("PLACE",), mask=(1, 1, 1, 0, 0, 0, 0),
                segment_stop=6, grip_command=-1.0)
    first = inputs(5, **opts)
    assert mppi.act(*first)[1]["horizon"] == 1
    action, report = mppi.act(*inputs(6, previous=first[2], **opts))
    assert action is None and report["reason"] == "reference_horizon_exhausted"
    assert len(backend.batches) == 1


@pytest.mark.parametrize("height_ready, offset, expected_z", [
    (False, 0.045, 0.0), (True, 0.020, -0.6), (True, 0.045, 0.0),
])
def test_place_centers_before_sampling_descent_at_any_height(height_ready, offset, expected_z):
    backend = Predictor()
    metrics = dict(placement_height_ready=height_ready, placement_xy_error_m=offset,
                   release_xy_limit_m=0.035)
    action, report = MPPI(backend, MPPIConfig(samples=4)).act(*inputs(
        phase="PLACE", mask=(1, 1, 1, 0, 0, 0, 0), dz_command=-0.6, guard_metrics=metrics,
        ee_xy=(.2 - offset, 0)))
    np.testing.assert_array_equal(backend.batches[0][0, :, 2], expected_z)
    assert np.all(backend.batches[0][0, :, 0] > 0)
    if expected_z == 0.0:
        assert np.all(backend.batches[0][:, :, 2] >= 0)
        assert action[2] >= 0
    assert bool(report.get("place_descent_prior_neutralized")) == (expected_z == 0.0)
    np.testing.assert_array_equal(backend.batches[0][:, :, 6], 1.0)


@pytest.mark.parametrize("phase", ["GRASP", "RELEASE", "RETREAT"])
def test_reference_hold_config_is_limited_to_core_phases(phase):
    with pytest.raises(ValueError, match="reference hold is supported only"):
        MPPIConfig(reference_hold_phases=(phase,))


@pytest.mark.parametrize("live_gripper", [1.0, -1.0, None])
def test_missing_motion_segment_continues_only_with_matching_gripper(live_gripper):
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(samples=4, horizon=4, reference_hold_phases=("TRANSPORT",)))
    options = dict(phase="TRANSPORT", hold_phases=("TRANSPORT",), missing_segment=True,
                   live_gripper=live_gripper)
    first = inputs(**options)
    action, report = controller.act(*first)
    if live_gripper == 1.0:
        assert action[6] == 1 and report["reference_mode"] == "neutral_hold"
        assert first[2].alignment.segment is None and report["horizon"] == 4
        _, next_report = controller.act(*inputs(1, previous=first[2], **options))
        assert next_report["warm_start_used"]
    else:
        assert action is None and report["reason"] == "reference_segment_unavailable"


def test_invalid_candidates_are_ignored_and_all_invalid_falls_back_explicitly():
    def partial(state, sequences):
        batch = Predictor()(state, sequences)
        xyz = batch.ee_xyz.copy()
        xyz[0] = np.nan
        return replace(batch, ee_xyz=xyz)

    _, report = MPPI(partial, MPPIConfig(samples=5)).act(*inputs())
    assert report["weights"][0] == 0 and report["valid_candidates"] == 4
    assert report["costs"][0] is None
    def invalid(state, sequences):
        return RolloutBatch(np.full(sequences.shape[:2]+(3,), np.nan), "surrogate")

    values = inputs()
    action, report = MPPI(invalid).act(*values)
    np.testing.assert_array_equal(action, values[1].actions[0])
    assert report["status"] == "fallback" and report["reason"] == "all_candidates_invalid"
    assert report["effective_sample_size"] == 0
    json.dumps(report, allow_nan=False)


def test_drawer_requires_exact_evidence_even_with_zero_clearance_weight():
    values = inputs(task_id=4)
    config = MPPIConfig(samples=3, costs=CostWeights(clearance=0))
    _, report = MPPI(Predictor(), config).act(*values)
    assert report["status"] == "fallback" and all(report["exact_check_required"])
    def checked(state, sequences):
        batch = Predictor()(state, sequences)
        return replace(batch, exact_collision_checked=np.ones(len(sequences), dtype=bool))

    _, report = MPPI(checked, config).act(*values)
    assert report["status"] == "optimized"  # Synthetic plumbing only, no drawer success.


def test_terminal_lengths_count_only_executed_steps_and_failed_terminal_is_invalid():
    def terminal(state, sequences):
        batch = Predictor()(state, sequences)
        xyz = batch.ee_xyz.copy()
        xyz[:, 1:] = xyz[:, :1]
        return replace(batch, ee_xyz=xyz, lengths=np.ones(len(sequences), dtype=int),
                       failed=np.array([True, False, False]))

    _, report = MPPI(terminal, MPPIConfig(samples=3)).act(*inputs())
    assert report["surrogate_steps"] == 3 and report["weights"][0] == 0


def test_provisional_requires_controller_opt_in_and_wrong_episode_requires_reset():
    values = inputs(status="provisional")
    with pytest.raises(ValueError, match="opt-in"):
        MPPI(Predictor()).act(*values)
    controller = MPPI(Predictor(), allow_provisional=True)
    _, report = controller.act(*values)
    assert not report["benchmark_eligible"]
    next_values = inputs(1, status="provisional")
    changed = replace(next_values[0], reset_hash="1"*64)
    changed_context = replace(next_values[2].next_context, reset_hash="1"*64)
    output = replace(next_values[2], observation=changed, next_context=changed_context)
    with pytest.raises(ValueError, match="reset"):
        controller.act(changed, next_values[1], output, next_values[3])
    controller.reset()
    controller.act(changed, next_values[1], output, next_values[3])


def test_stale_reference_map_phase_and_backend_errors_are_visible():
    state, ref, phase, height_map = inputs()
    with pytest.raises(ValueError, match="identity"):
        MPPI(Predictor()).act(state, replace(ref, trajectory_sha256="c"*64), phase, height_map)
    with pytest.raises(ValueError, match="different case"):
        MPPI(Predictor()).act(state, ref, phase, replace(height_map, task_id=1))
    with pytest.raises(ValueError, match="preserves"):
        MPPI(Predictor()).act(state, ref, replace(phase, action_mask=(1, 1, 0, 0, 0, 0, 1)), height_map)
    def broken(state, sequences):
        raise RuntimeError("failed simulator restore")

    with pytest.raises(RuntimeError, match="restore"):
        MPPI(broken).act(state, ref, phase, height_map)
    controller = MPPI(Predictor())
    controller.act(state, ref, phase, height_map)
    with pytest.raises(ValueError, match="same state"):
        controller.act(state, ref, replace(phase, action_mask=(1, 0, 0, 0, 0, 0, 0)), height_map)


def test_nonplanning_and_native_success_never_execute_an_action():
    state, ref, phase, height_map = inputs()
    backend = Predictor()
    action, report = MPPI(backend).act(state, ref, replace(phase, planning_allowed=False,
        planning_reason="missed_grasp_recovery"), height_map)
    assert action is None and not backend.batches and report["reason"] == "missed_grasp_recovery"
    state = replace(state, official_success=True)
    action, report = MPPI(backend).act(state, ref, replace(phase, observation=state), height_map)
    assert action is None and report["reason"] == "native_task_complete"


def test_config_has_validated_phase_budgets_and_rejects_bad_covariance():
    config = load_config()
    assert config.for_phase("MOVE_ABOVE").goal_axes == ("x", "y")
    assert config.for_phase("LIFT").goal_axes == ("z",)
    changed = MPPIConfig(phase_overrides={"LIFT": {"samples": 8, "horizon": 3}})
    assert changed.for_phase("LIFT").samples == 8 and changed.for_phase("LIFT").horizon == 3
    assert changed.sha256 != config.sha256
    for kwargs in (dict(temperature=0), dict(noise_std=(1, -1, 1)), dict(samples=True),
                   dict(phase_overrides={"GRASP": {"horizon": 0}}),
                   dict(reference_hold_phases=("RETREAT",)), dict(reference_hold_phases="PLACE")):
        with pytest.raises(ValueError):
            MPPIConfig(**kwargs)


def test_six_axis_phase_noise_inherits_rotations_and_requires_positive_full_space_variance():
    base = load_config()
    config = replace(base, noise_std=(*base.noise_std, .1, .2, .3))
    assert config.for_phase("PLACE").noise_std == (.35, .35, .2, .1, .2, .3)
    config.validate_full_space()
    tuned = with_run_settings(config, tuning=dict(noise={"dy": .55},
        phases={"MOVE_ABOVE": {"noise": {"dx": .45}}}))
    assert tuned.for_phase("MOVE_ABOVE").noise_std == (.45, .55, .25, .1, .2, .3)
    assert tuned.for_phase("APPROACH").noise_std == (.25, .55, .25, .1, .2, .3)
    with pytest.raises(ValueError, match="six positive"):
        MPPI(Predictor(), base, full_space=True)
    with pytest.raises(ValueError, match="six positive.*MOVE_ABOVE"):
        with_run_settings(config, tuning=dict(phase="MOVE_ABOVE", noise={"dx": 0})).validate_full_space()


def test_six_axis_costs_include_rotation_scaled_by_its_bounds_and_require_orientation():
    low, high = np.full(7, -1.), np.full(7, 1.)
    low[4], high[4] = -.5, .5
    state, ref, phase, height_map = inputs(controller_bounds=(low, high))
    nominal = np.array(ref.actions[:2])
    actions = np.broadcast_to(nominal, (2, 2, 7)).copy()
    actions[1, :, 4] = .5
    actions[1, :, 6] = -1
    xyz = np.broadcast_to(state.ee_pose.xyz, (2, 2, 3))
    batch = RolloutBatch(xyz, "surrogate", ee_quat_xyzw=state.ee_pose.quat_xyzw)
    legacy = MPPIConfig(costs=CostWeights(goal=0, clearance=0, smoothness=1, nominal=1))
    paired = replace(legacy, noise_std=(.25,)*6)
    legacy_cost, _, _ = trajectory_costs(batch, actions, nominal, nominal[0], phase, height_map, legacy)
    paired_cost, terms, _ = trajectory_costs(batch, actions, nominal, nominal[0], phase, height_map, paired)
    np.testing.assert_array_equal(legacy_cost, [0, 0])
    np.testing.assert_array_equal(terms["nominal"], [0, 1])
    np.testing.assert_array_equal(terms["smoothness"], [0, .5])
    np.testing.assert_array_equal(paired_cost, [0, 1.5])
    with pytest.raises(ValueError, match="require rollout EE orientation"):
        trajectory_costs(replace(batch, ee_quat_xyzw=None), actions, nominal, nominal[0],
                         phase, height_map, paired)


def test_clearance_cost_uses_real_obstacles_and_reject_policy_is_independent_of_weight():
    state, ref, phase, height_map = inputs(phase="APPROACH")
    actions = np.broadcast_to(np.array(ref.actions[:3]), (2, 3, 7))
    xyz = np.array([[[.2, .2, 1.4]]*3, [[.2, .2, .91]]*3])
    batch = RolloutBatch(xyz, "surrogate", ee_quat_xyzw=DOWN)
    cfg = MPPIConfig(costs=CostWeights(goal=0, smoothness=0, nominal=0))
    costs, terms, _ = trajectory_costs(batch, actions, actions[0], actions[0, 0],
                                      phase, height_map, cfg)
    assert costs[0] == 0 and costs[1] > costs[0]
    assert terms["clearance"][1] > 0
    xyz[:, :, 0] = 10
    rejecting = replace(height_map, config=replace(height_map.config, out_of_bounds_policy="reject"))
    costs, _, _ = trajectory_costs(replace(batch, ee_xyz=xyz), actions, actions[0], actions[0, 0],
        phase, rejecting, replace(cfg, costs=CostWeights(clearance=0)))
    assert np.all(np.isinf(costs))


def test_terminal_goal_and_running_costs_ignore_padding_and_use_selected_axes():
    state, ref, phase, height_map = inputs()
    actions = np.broadcast_to(np.array(ref.actions[:3]), (1, 3, 7))
    # Only the first predicted state was executed; padded endpoint is deliberately different.
    xyz = np.array([[[.2, 0, 1.4], [.4, .2, 1.4], [.4, .2, 1.4]]])
    batch = RolloutBatch(xyz, "surrogate", ee_quat_xyzw=DOWN, lengths=np.array([1]))
    cfg = MPPIConfig(goal_axes=("x", "y"), costs=CostWeights(clearance=0, smoothness=0, nominal=0))
    costs, terms, _ = trajectory_costs(batch, actions, actions[0], actions[0, 0],
                                      phase, height_map, cfg)
    assert costs[0] == 0 and terms["goal"][0] == 0


def test_nominal_rotation_and_gripper_schedule_survive_sampling_and_update():
    from phase_mppi.phases.contracts import content_hash

    state, ref, phase, height_map = inputs()
    actions = np.array(ref.actions)
    actions[:, 3:6] = (.1, -.2, .3)
    actions[2:, 6] = -1
    ref = replace(ref, actions=actions)
    phase = replace(phase, next_context=replace(phase.next_context, reference_hash=content_hash(ref)))
    backend = Predictor()
    action, _ = MPPI(backend).act(state, ref, phase, height_map)
    np.testing.assert_array_equal(backend.batches[0][:, :, 3:],
        np.broadcast_to(actions[:5, 3:], backend.batches[0][:, :, 3:].shape))
    np.testing.assert_array_equal(action[3:], actions[0, 3:])


@pytest.mark.parametrize("task_id", range(10))
def test_all_task_ids_use_the_same_controller_interface(task_id):
    _, report = MPPI(Predictor(), MPPIConfig(samples=3)).act(*inputs(task_id=task_id))
    assert report["status"] == ("fallback" if task_id == 4 else "optimized")


def test_backend_shape_errors_and_seed_reset_are_reproducible():
    def wrong(state, sequences):
        return RolloutBatch(np.zeros((1, 1, 3)), "surrogate")

    with pytest.raises(ValueError, match="count/horizon"):
        MPPI(wrong).act(*inputs())
    backend = Predictor()
    controller = MPPI(backend)
    first, _ = controller.act(*inputs())
    controller.reset()
    second, _ = controller.act(*inputs())
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(backend.batches[0], backend.batches[1])


def test_warm_proposal_likelihood_term_is_zero_at_center_and_favors_the_nominal_prior():
    backend = Predictor()
    controller = MPPI(backend, MPPIConfig(temperature=.1))
    first = inputs()
    controller.act(*first)
    assert np.any(controller._residual != 0)
    _, report = controller.act(*inputs(1, previous=first[2]))
    importance = report["cost_terms"]["importance"]
    assert importance[1] == 0 and importance[0] < 0
    assert np.isclose(sum(report["weights"]), 1)


SAMPLING_BUDGETS = (4, 8, 16, 32)


def budget_config(samples):
    from pathlib import Path
    return load_config(Path(__file__).resolve().parents[1] / f"configs/mppi/six-axis-k{samples}-h5.json")


@pytest.mark.parametrize("samples", SAMPLING_BUDGETS)
def test_sampling_budget_configs_change_only_the_sample_count(samples):
    config, base = budget_config(samples), budget_config(32)
    assert config.samples == samples and config.horizon == 5
    assert replace(config, samples=32) == base
    config.validate_full_space()


@pytest.mark.parametrize("full_space", [False, True])
@pytest.mark.parametrize("samples", SAMPLING_BUDGETS)
def test_small_budgets_keep_both_deterministic_anchors_and_sample_the_rest(samples, full_space):
    config = budget_config(samples)
    mask = (1, 1, 0, 0, 0, 0, 0)
    backend = Predictor()
    controller = MPPI(backend, config, full_space=full_space)

    def step(index, previous=None):
        state, ref, phase, height_map = inputs(index, mask=mask, previous=previous)
        if full_space:
            phase = replace(phase, action_mask=(1, 1, 1, 1, 1, 1, 0))
            return (state, ref, phase, height_map), controller.act(
                state, ref, phase, height_map, prior_mask=mask)
        return (state, ref, phase, height_map), controller.act(state, ref, phase, height_map)

    first, (_, cold) = step(0)
    residual = controller._residual.copy()
    second, (_, warm) = step(1, previous=first[2])
    active = np.flatnonzero(first[2].action_mask if not full_space else (1, 1, 1, 1, 1, 1, 0))
    for values, batch, report in ((first, backend.batches[0], cold),
                                  (second, backend.batches[1], warm)):
        state, ref, phase, _ = values
        cursor = phase.alignment.cursor
        nominal = np.array(ref.actions[cursor:cursor+5])
        low, high = np.array(state.controller.low), np.array(state.controller.high)
        assert batch.shape == (samples, 5, 7)
        assert report["samples"] == report["candidate_sequences"] == samples
        assert 1 <= report["effective_sample_size"] <= samples
        np.testing.assert_array_equal(batch[0], nominal)  # Phase prior.
        assert report["cost_terms"]["importance"][1] == 0  # Warm proposal at the center.
        random = batch[2:, :, active]
        assert len(random) == samples - 2
        assert np.all(np.any(random != batch[1][:, active], axis=(1, 2)))
        np.testing.assert_array_equal(batch[:, :, 6], np.broadcast_to(nominal[:, 6], (samples, 5)))
    np.testing.assert_array_equal(backend.batches[0][1], backend.batches[0][0])
    assert not cold["warm_start_used"] and warm["warm_start_used"]
    state = second[0]
    center = np.clip(np.array(second[1].actions[1:6]) + residual * np.array(mask if not full_space
                     else (1, 1, 1, 1, 1, 1, 0)), state.controller.low, state.controller.high)
    np.testing.assert_allclose(backend.batches[1][1], center)
