"""Mask invariants: candidate = reference + mask * noise, never mask * reference."""

from pathlib import Path

import numpy as np
import pytest

from phase_mppi.phases import FSM, Phase, PhaseDecision, PhaseStatus
from phase_mppi.phases.configuration import load_configuration
from phase_mppi.phases.contracts import ControllerSpec
from phase_mppi.phases.masks import (
    MaskPolicy, apply_perturbation, broadcast_mask, controller_from, resolve_indices,
    validate_mask,
)
from phase_fixtures import components, held_object, observation, reference

REPO = Path(__file__).resolve().parents[1]
ORDER = ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper")
LOW, HIGH = [-1.0] * 7, [1.0] * 7
# One recorded-looking seven-action command: small descent, slight yaw, gripper closing.
NOMINAL = (0.20, -0.10, -0.30, 0.05, -0.02, 0.10, 1.0)


@pytest.fixture(scope="module")
def config():
    return load_configuration(REPO / "configs/phases")


@pytest.fixture(scope="module")
def reduced(config):
    return MaskPolicy.from_config(config.components["masks"], "reduced")


@pytest.fixture(scope="module")
def full(config):
    return MaskPolicy.from_config(config.components["masks"], "full_space")


def spec(order=ORDER):
    return ControllerSpec(order, LOW, HIGH, [-0.05]*3 + [-0.5]*3, [0.05]*3 + [0.5]*3, 20)


def test_repository_masks_config_passes_shared_schema(config):
    assert "masks.json" not in config.missing
    assert config.file_hashes["masks.json"] is not None


@pytest.mark.parametrize("phase,expected", [
    ("MOVE_ABOVE", (1, 1, 0, 0, 0, 0, 0)), ("APPROACH", (1, 1, 1, 0, 0, 0, 0)),
    ("GRASP", (0,)*7), ("LIFT", (0, 0, 1, 0, 0, 0, 0)), ("TRANSPORT", (1, 1, 0, 0, 0, 0, 0)),
    ("PLACE", (1, 1, 1, 0, 0, 0, 0)), ("RELEASE", (0,)*7), ("RETREAT", (0,)*7),
    ("START", (0,)*7), ("PRE_EXTRACT", (0,)*7), ("RECOVER", (0,)*7), ("DONE", (0,)*7),
])
def test_reduced_profile_matches_documented_table(reduced, phase, expected):
    assert reduced.mask(phase, spec()) == expected


def test_full_space_differs_only_by_extra_translations(reduced, full):
    for phase in Phase:
        r, f = np.array(reduced.mask(phase, spec())), np.array(full.mask(phase, spec()))
        assert np.all(r <= f)                     # reduced is a subset
        assert not f[3:].any() and not r[3:].any()  # both keep rotation/gripper
    assert full.mask("LIFT", spec()) == (1, 1, 1, 0, 0, 0, 0)
    assert full.mask("GRASP", spec()) == (1, 1, 1, 0, 0, 0, 0)
    assert full.mask("RECOVER", spec()) == (0,)*7


def test_full_arm_uses_six_axes_in_controller_order(config, full):
    policy = MaskPolicy.from_config(config.components["masks"], "full_arm")
    order = ("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y")
    for phase in Phase:
        expected = ((0,)*7 if phase in (Phase.START, Phase.PRE_EXTRACT, Phase.RECOVER, Phase.DONE)
                    else (0, 1, 1, 1, 1, 1, 1))
        assert policy.mask(phase, spec(order)) == expected
    assert policy.version != full.version


def test_permuted_controller_order_masks_named_axes_not_indices(reduced):
    order = ("gripper", "drot_z", "dy", "dx", "drot_x", "dz", "drot_y")
    # LIFT perturbs dz, which sits at index 5 here.
    assert reduced.mask("LIFT", spec(order)) == (0, 0, 0, 0, 0, 1, 0)
    # TRANSPORT perturbs dx (3) and dy (2).
    assert reduced.mask("TRANSPORT", spec(order)) == (0, 0, 1, 1, 0, 0, 0)


@pytest.mark.parametrize("order", [
    ORDER[:-1], ORDER + ("dx",), ("dx", "dx", "dz", "drot_x", "drot_y", "drot_z", "gripper"),
    ("dx", "dy", "dz", "drot_x", "drot_y", "yaw", "gripper"),
])
def test_missing_duplicate_or_unknown_semantics_are_rejected(order):
    with pytest.raises(ValueError, match="seven OSC_POSE"):
        resolve_indices(order)


def test_raw_metadata_requires_documented_semantics():
    metadata = dict(order=list(ORDER), frame="world (inherited relative OSC_POSE)",
                    units="normalized controller inputs; not world displacements",
                    gripper="+1 closes / -1 opens; inherited OFT conversion applied once",
                    low=LOW, high=HIGH, output_min=[-0.05]*3 + [-0.5]*3,
                    output_max=[0.05]*3 + [0.5]*3, control_freq=20.0)
    assert controller_from(metadata).order == ORDER
    for key, bad in (("frame", "base (OSC_POSE)"), ("gripper", "+1 opens / -1 closes"),
                     ("units", "metres"), ("frame", "world joint velocity")):
        with pytest.raises(ValueError):
            controller_from({**metadata, key: bad})
    with pytest.raises(ValueError, match="missing"):
        controller_from({k: v for k, v in metadata.items() if k != "high"})
    with pytest.raises(ValueError):
        controller_from({**metadata, "low": [1.0]*7})


def test_config_rejects_rotation_gripper_or_nonplanning_perturbation():
    table = {p.value: [] for p in Phase}
    for phase, names in (("LIFT", ["drot_z"]), ("GRASP", ["gripper"]), ("RECOVER", ["dz"]),
                         ("LIFT", ["dz", "dz"])):
        with pytest.raises(ValueError):
            MaskPolicy("reduced", {**table, phase: names}, "v")
    with pytest.raises(ValueError, match="every phase"):
        MaskPolicy("reduced", {k: v for k, v in table.items() if k != "DONE"}, "v")


def test_worked_seven_action_example_preserves_z_rotation_and_gripper(reduced):
    noise = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
    mask = reduced.mask("MOVE_ABOVE", spec())
    candidate, info = apply_perturbation(NOMINAL, mask, noise, LOW, HIGH, order=ORDER)
    # Independently computed: only dx, dy receive +0.05.
    np.testing.assert_array_equal(candidate, [0.25, -0.05, -0.30, 0.05, -0.02, 0.10, 1.0])
    assert info["active_coordinates"] == ["dx", "dy"] and info["active_dimension"] == 2
    # The forbidden constructions would erase nominal Z, rotation and the close command.
    wrong_a = np.array(mask) * (np.array(NOMINAL) + noise)
    wrong_b = np.array(mask) * np.array(NOMINAL)
    assert wrong_a[2] == 0 and wrong_a[6] == 0 and wrong_b[5] == 0
    assert candidate[2] == NOMINAL[2] and candidate[6] == NOMINAL[6]


def test_lift_changes_only_dz_and_gripper_never_changes(reduced):
    noise = np.full(7, -0.4)
    candidate, _ = apply_perturbation(NOMINAL, reduced.mask("LIFT", spec()), noise, LOW, HIGH)
    np.testing.assert_array_equal(candidate, [0.20, -0.10, -0.70, 0.05, -0.02, 0.10, 1.0])


def test_zero_noise_and_all_zero_mask_return_reference_exactly(reduced):
    ref = np.array([NOMINAL] * 4)
    same, _ = apply_perturbation(ref, reduced.mask("APPROACH", spec()), np.zeros_like(ref), LOW, HIGH)
    np.testing.assert_array_equal(same, ref)
    big = np.random.default_rng(0).normal(size=(8, 4, 7)) * 10
    held, info = apply_perturbation(ref, (0,)*7, big, LOW, HIGH)
    np.testing.assert_array_equal(held, np.broadcast_to(ref, (8, 4, 7)))
    assert info["active_dimension"] == 0 and info["saturation_fraction"] == 0.0


def test_saturation_clips_active_only_and_reports_it():
    ref = np.array([[0.95, 0.0, 0.0, 0.99, 0.0, 0.0, 1.0]])
    noise = np.array([[0.2, 0.1, 0.0, 5.0, 0.0, 0.0, 5.0]])
    candidate, info = apply_perturbation(ref, (1, 1, 0, 0, 0, 0, 0), noise, LOW, HIGH, order=ORDER)
    np.testing.assert_allclose(candidate, [[1.0, 0.1, 0.0, 0.99, 0.0, 0.0, 1.0]])
    assert info["saturation_by_coordinate"] == {"dx": 1.0, "dy": 0.0}
    assert info["saturation_fraction"] == 0.5


def test_inputs_are_not_mutated_and_outputs_are_read_only():
    ref = np.array([NOMINAL] * 3)
    ref.setflags(write=False)
    noise = np.ones((2, 3, 7)) * 0.1
    before = (ref.copy(), noise.copy())
    candidate, _ = apply_perturbation(ref, (1, 0, 0, 0, 0, 0, 0), noise, LOW, HIGH)
    np.testing.assert_array_equal(ref, before[0])
    np.testing.assert_array_equal(noise, before[1])
    with pytest.raises(ValueError):
        candidate[0, 0, 0] = 9.0


@pytest.mark.parametrize("kwargs,match", [
    (dict(noise=np.full(7, np.nan)), "finite"),
    (dict(noise=np.zeros((3, 6))), "shape"),
    (dict(reference=np.zeros(6)), "shape"),
    (dict(reference=np.array([1.5] + [0]*6)), "bounds"),
    (dict(reference=np.array([np.inf] + [0]*6)), "finite"),
    (dict(mask=(0.5, 0, 0, 0, 0, 0, 0)), "binary"),
    (dict(mask=(1, 0, 0)), "shape"),
    (dict(low=[1.0]*7), "increasing"),
])
def test_invalid_shapes_bounds_and_values_are_rejected(kwargs, match):
    args = dict(reference=np.zeros(7), mask=(1, 0, 0, 0, 0, 0, 0), noise=np.zeros(7),
                low=LOW, high=HIGH)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        apply_perturbation(**args)


def test_rotation_or_gripper_mask_is_rejected_when_order_is_known():
    with pytest.raises(ValueError, match="rotation and gripper"):
        apply_perturbation(NOMINAL, (0, 0, 0, 0, 0, 0, 1), np.zeros(7), LOW, HIGH, order=ORDER)
    with pytest.raises(ValueError, match="rotation and gripper"):
        validate_mask((0, 0, 0, 1, 0, 0, 0), spec())


def test_broadcast_freezes_one_mask_over_horizon_and_samples():
    frozen = broadcast_mask((0, 0, 1, 0, 0, 0, 0), 5, samples=3)
    assert frozen.shape == (3, 5, 7) and frozen[..., 2].all() and not frozen[..., :2].any()
    with pytest.raises(ValueError):
        frozen[0, 0, 0] = True
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            broadcast_mask((0,)*7, bad)


def test_policy_is_a_valid_phase_component_and_reaches_consumers(reduced):
    def advance(obs, memory):
        return PhaseDecision(phase=Phase.LIFT, status=PhaseStatus.RUNNING, reason="synthetic",
                             target_pose=obs.ee_pose, held_object=held_object())

    output = FSM(components(advance=advance, mask=reduced), "f"*64).update(
        observation(), None, reference())
    assert output.planning_allowed and output.action_mask == (0, 0, 1, 0, 0, 0, 0)
    # Non-running decisions produce no perturbation even for a planning phase name.
    stopped = PhaseDecision(phase=Phase.LIFT, status=PhaseStatus.FALLBACK_REQUIRED, reason="x")
    assert reduced(observation(), stopped) == (0,)*7


def test_diagnostics_name_active_and_preserved_coordinates(reduced):
    info = reduced.diagnostics("TRANSPORT", spec())
    assert info["active_coordinates"] == ["dx", "dy"]
    assert info["preserved_coordinates"] == ["dz", "drot_x", "drot_y", "drot_z", "gripper"]
    assert info["version"] == reduced.version and len(reduced.version) == 64
