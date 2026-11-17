"""Case reset and variants in a live LIBERO simulator (skipped without the robotics runtime)."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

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


REPO = Path(__file__).resolve().parents[1]
HASH_SCRIPT = """
import json, sys
from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig
from phase_mppi.common.contracts import CaseKey
from phase_mppi.environment.cases import apply_variant
env = LiberoEnvironment(LiberoTaskConfig(suite="libero_spatial", task_id=0,
                                         image_height=256, image_width=256)).open()
print(json.dumps(apply_variant(env, CaseKey(0, 0, 0, sys.argv[1]))[1].reset_hash))
"""


def open_env(task_id):
    from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig

    return LiberoEnvironment(LiberoTaskConfig(suite="libero_spatial", task_id=task_id,
                                              image_height=256, image_width=256)).open()


@pytest.fixture(scope="module")
def env():
    environment = open_env(0)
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


def test_reset_hash_repeats_in_another_process(env):
    random.random()                                  # host RNG state must not matter
    for _ in range(10):                              # nor an earlier closed gripper
        env.step([0.2, 0, 0, 0, 0, 0, 1])
    local = apply_variant(env, CaseKey(0, 0, 0, "goal_only/x+0.05"))[1].reset_hash
    paths = os.pathsep.join([str(REPO / "src"), str(REPO / "third_party/legacy_adapters")])
    result = subprocess.run([sys.executable, "-c", HASH_SCRIPT, "goal_only/x+0.05"],
                            cwd=REPO, capture_output=True, text=True, check=True,
                            env={**os.environ, "PYTHONPATH": paths}, timeout=300)
    assert json.loads(result.stdout.strip().splitlines()[-1]) == local


def test_a_pushed_bystander_invalidates_the_variant():
    environment = open_env(8)
    try:
        case = CaseKey(8, 2, 0, "goal_only/y+0.10")      # the plate shoves the target bowl
        report = apply_variant(environment, case)[1]
        result = validate_variant(environment, report)
        assert "bystander_displaced" in result["reasons"]
        assert result["checks"]["bystander_max_displacement_m"] > 0.02
        other = nominal_baseline(environment, CaseKey(8, 0, 0))
        report = apply_variant(environment, case)[1]
        with pytest.raises(ValueError, match="different task"):
            validate_variant(environment, report, baseline=other)
    finally:
        environment.close()
