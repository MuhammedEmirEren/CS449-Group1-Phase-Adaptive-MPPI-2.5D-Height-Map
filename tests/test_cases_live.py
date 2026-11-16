"""Case reset and variants in a live LIBERO simulator (skipped without the robotics runtime)."""

import os
import sys

import numpy as np
import pytest

pytest.importorskip("robosuite")
pytest.importorskip("libero.libero")
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.environment.cases import (  # noqa: E402
    apply_variant, nominal_baseline, reset_case, snapshot_hash, validate_variant,
)


@pytest.fixture(scope="module")
def env():
    from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig

    environment = LiberoEnvironment(LiberoTaskConfig(suite="libero_spatial", task_id=0,
                                                     image_height=256, image_width=256)).open()
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def baseline(env):
    return nominal_baseline(env, CaseKey(0, 0, 0))


def test_nominal_reset_case_is_valid_and_read_only(env, baseline):
    obs, state, report = reset_case(env, CaseKey(0, 0, 0))
    assert report.status == "nominal" and report.moved == ()
    assert state.reset_hash == report.reset_hash == snapshot_hash(env)[0]
    with pytest.raises(TypeError):
        state.object_poses_wxyz["plate_1"] = (0,) * 7
    assert ("akita_black_bowl_1", "table") in {(a, b) for a, b, _ in state.contacts}
    validation = validate_variant(env, report, baseline=baseline)
    assert validation["valid"], validation
    assert snapshot_hash(env)[0] == report.reset_hash          # validation restored the start


def test_coordinated_shift_moves_the_layout_by_the_request(env, baseline):
    case = CaseKey(0, 0, 0, "coordinated_layout/y-0.05")
    obs, state, report = reset_case(env, case)
    assert report.status == "applied" and "plate_1" in report.moved
    assert report.max_realization_error_m < 1e-6
    for name in report.moved:
        np.testing.assert_allclose(report.realized_shift_m[name], (0, -0.05, 0), atol=1e-6)
    validation = validate_variant(env, report, baseline=baseline)
    assert validation["valid"], validation
    again = apply_variant(env, case)[1]
    assert again.reset_hash == report.reset_hash               # repeatable from a fresh reset


def test_colliding_and_relation_breaking_shifts_are_invalid(env, baseline):
    collide = apply_variant(env, CaseKey(0, 0, 0, "object_only/x+0.05"))[1]   # into the plate
    result = validate_variant(env, collide, baseline=baseline)
    assert not result["valid"] and "new_contact" in result["reasons"]
    away = apply_variant(env, CaseKey(0, 0, 0, "object_only/y+0.10"))[1]      # not between
    result = validate_variant(env, away, baseline=baseline)
    assert result["reasons"] == ["relation_between_lost"]
