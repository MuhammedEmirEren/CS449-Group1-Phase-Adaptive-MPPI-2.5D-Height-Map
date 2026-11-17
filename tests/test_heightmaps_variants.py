"""Variant height-map checks: footprint/refresh logic on synthetic scenes, then live.

The live part needs LIBERO/robosuite and is skipped without them.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from heightmap_fixtures import config, scene
from phase_mppi.heightmaps import build_map, refresh_map
from phase_mppi.heightmaps.scene import TaskSpec

REPO = Path(__file__).resolve().parents[1]
TASK = TaskSpec(0, "bowl", "plate", "table")


def checker():
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "check_heightmaps_variants", REPO / "scripts/check_heightmaps_variants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def check():
    pytest.importorskip("matplotlib")
    try:
        return checker()
    except ImportError as error:   # the script's optional plotting/video dependencies
        pytest.skip(f"check script dependencies missing: {error}")


def shifted(base, name, offset):
    return base.translate_object(name, (*offset, 0.0))


def test_footprints_follow_the_realized_shift_and_flag_a_wrong_one(check):
    base = scene()
    nominal = build_map(base, TASK, config())
    moved_scene = shifted(base, "plate", (0.05, -0.05))
    variant = build_map(moved_scene, TASK, config())
    row = dict(moved=["plate"], realized_shift_m={"plate": [0.05, -0.05, 0.0]})
    moved, still = check.footprints(nominal, variant, row)
    assert [m["layer"] for m in moved] == ["plate"]
    assert moved[0]["status"] == "measured" and moved[0]["error_m"] < 1e-9
    assert all(s["drift_m"] == 0.0 for s in still)
    # A map that did not follow the object is caught.
    wrong = dict(row, realized_shift_m={"plate": [0.10, -0.05, 0.0]})
    moved, _ = check.footprints(nominal, variant, wrong)
    assert moved[0]["error_m"] == pytest.approx(0.05)


def test_failure_rules(check):
    base = scene()
    nominal = build_map(base, TASK, config())
    variant_scene = shifted(base, "bowl", (0.0, 0.05))
    variant = build_map(variant_scene, TASK, config())
    refreshed, report = refresh_map(nominal, variant_scene, TASK)
    row = dict(moved_footprints=check.footprints(
                   nominal, variant, dict(moved=["bowl"], realized_shift_m={"bowl": [0, .05, 0]}))[0],
               unmoved_footprints=[dict(layer="plate", status="measured", drift_m=0.0)],
               refresh=dict(rebuilt=report["rebuilt"],
                            detects_moved="bowl" in nominal.changed_layers(variant_scene),
                            map_error_vs_fresh_m=check.map_error(refreshed, variant)),
               overlay=dict(difference=40.0))
    assert check.failures(row) == []
    assert check.failures(dict(row, overlay=dict(difference=-3.0))) == [
        "projected map does not land on bowl/plate"]
    drifted = dict(row, unmoved_footprints=[dict(layer="plate", status="measured", drift_m=0.01)])
    assert "drifted" in check.failures(drifted)[0]
    stale = dict(row, replay=dict(max_stale_cells=2))
    assert check.failures(stale) == ["stale cells after refresh during replay"]
    missed = dict(row, refresh=dict(row["refresh"], detects_moved=False))
    assert check.failures(missed) == ["refresh missed a moved layer"]


# ----- live -----------------------------------------------------------------------------------

def live_runtime():
    try:
        import libero.libero  # noqa: F401
        import robosuite  # noqa: F401
    except Exception:
        return False
    return True


@pytest.mark.skipif(not live_runtime(), reason="needs the LIBERO/robosuite runtime")
def test_live_shifted_scene_map(check):
    if sys.platform == "darwin":
        os.environ.setdefault("MUJOCO_GL", "cgl")
    from phase_mppi.common.contracts import CaseKey
    from phase_mppi.environment.cases import reset_case
    from phase_mppi.evaluation.ledger import VariantManifest, load_evaluation_config
    from phase_mppi.evaluation.runner import open_task_env
    from phase_mppi.heightmaps import task_from_sim
    from phase_mppi.heightmaps.diagnostics import overlay_contrast

    manifest = VariantManifest(load_evaluation_config().variant_manifest)
    case = CaseKey(0, 0, 0, "goal_only/y-0.05")
    row = manifest.row(case)
    env = open_task_env(0, "20261019T210917210892Z")
    try:
        _, world, _ = reset_case(env, CaseKey(0, 0, 0))
        task = task_from_sim(env, 0, env.task_description)
        nominal = build_map(world.scene, task)
        obs, world, report = reset_case(env, case)
        assert report.reset_hash == row["reset_hash"]
        variant = build_map(world.scene, task)
        moved, still = check.footprints(nominal, variant, row)
        assert [m["layer"] for m in moved] == ["plate_1"] and moved[0]["error_m"] <= 0.005
        assert max(s["drift_m"] for s in still) <= 0.005
        assert "plate_1" in nominal.changed_layers(world.scene)
        refreshed, _ = refresh_map(nominal, world.scene, task)
        assert check.map_error(refreshed, variant) == 0.0
        camera = world.scene.cameras["agentview"]
        assert overlay_contrast(variant, env.agent_frame(obs), camera)["difference"] > 0
        assert np.isfinite(variant.height[variant.valid]).all()
    finally:
        env.close()
