"""Height maps against the recorded LIBERO-Spatial scenes (skipped without Git LFS data)."""

from pathlib import Path

import numpy as np
import pytest

from phase_mppi.heightmaps import ArchiveScenes, build_map, clearance_features, refresh_map
from phase_mppi.heightmaps.diagnostics import contact_agreement, overlay_contrast

RUN = Path(__file__).resolve().parents[1] / "data/nominal/20261019T210917210892Z"


def episode(task, init=0):
    path = RUN / f"task{task:02d}_init{init:03d}_seed0"
    states = path / "scene_states.npz"
    if not states.exists() or states.stat().st_size < 1024:   # absent or an LFS pointer
        pytest.skip("recorded scene archives need `git lfs pull`")
    return ArchiveScenes(path)


@pytest.mark.parametrize("task", range(10))
def test_every_task_builds_a_consistent_map(task):
    scenes = episode(task)
    height_map = build_map(scenes.at(0), scenes.task)
    summary = height_map.summary()
    assert height_map.table_z == pytest.approx(0.9, abs=1e-6)
    assert height_map.valid.all() and summary["provenance"]["geometry"] == {"exact box": 174}
    assert 0.2 < summary["max_height_above_table_m"] < 0.3
    for role in ("bowl", "plate", "support"):
        assert height_map.roles[role] in height_map.layer_names
    assert height_map.fidelity == ("cavity_fallback_required" if task == 4 else "tabletop")
    # The target bowl sits on its declared support: its lowest map surface is near it.
    bowl = height_map.layers[height_map.layer_index(scenes.task.bowl)]
    support = height_map.composite(exclude=(scenes.task.bowl,))[0]
    footprint = np.isfinite(bowl)
    assert footprint.sum() > 200
    if task != 4:   # the drawer bowl sits under the cabinet top (2.5D limitation)
        assert np.min(bowl[footprint] - support[footprint]) > -0.06


def test_drawer_task_has_more_undercut_than_tabletop_tasks():
    drawer = build_map(episode(4).at(0), episode(4).task)
    tabletop = build_map(episode(0).at(0), episode(0).task)
    cabinet = "wooden_cabinet_1"
    assert (drawer.overhang[drawer.layer_index(cabinet)].sum()
            > 1.5 * tabletop.overhang[tabletop.layer_index(cabinet)].sum())


@pytest.mark.parametrize("task", range(10))
def test_map_projects_onto_recorded_camera_frame(task):
    scenes = episode(task)
    scene = scenes.at(0)
    with np.load(scenes.path / "trajectory.npz", allow_pickle=False) as arrays:
        frame = arrays["agent_frames"][0]
    contrast = overlay_contrast(build_map(scene, scenes.task), frame, scene.cameras["agentview"])
    # Bright plate versus black bowl; mirrored/flipped conventions fail on some tasks.
    assert contrast["difference"] > 30


def test_recorded_bowl_support_contacts_agree_with_map():
    report = contact_agreement(episode(0))
    table = report["counts"]["table"]
    assert table["fn"] == 0 and table["tp"] >= 45 and table["fp"] <= 3
    assert report["min_clearance_when_touching_m"]["table"] > -0.005


def test_refresh_follows_carried_bowl_without_phantom():
    scenes = episode(0)
    first = build_map(scenes.at(0), scenes.task)
    later, report = refresh_map(first, scenes.at(70), scenes.task)
    assert report["rebuilt"] and scenes.task.bowl in report["moved"]
    start = first.footprint_centroid(scenes.task.bowl)
    i, j, _ = first.cells(np.array(start))
    bowl = later.layer_index(scenes.task.bowl)
    assert not np.isfinite(later.layers[bowl, i, j])        # old location is now empty
    i, j, _ = later.cells(np.array(later.footprint_centroid(scenes.task.bowl)))
    assert np.isfinite(later.layers[later.layer_index(scenes.task.plate), i, j])   # over plate


@pytest.mark.parametrize("task, init, states", [(4, 0, range(40, 61)), (5, 0, range(236, 260))])
def test_refreshed_map_equals_fresh_build_along_recorded_runs(task, init, states):
    """A refreshed map depends on the current state only, not on how it was reached.

    The windows held cells stale under the former 0.1 mm refresh tolerance.
    """
    scenes = episode(task, init)
    height_map = build_map(scenes.at(states[0]), scenes.task)
    for index in states[1:]:
        height_map, report = refresh_map(height_map, scenes.at(index), scenes.task)
        if not report["rebuilt"]:
            fresh = build_map(scenes.at(index), scenes.task)
            np.testing.assert_array_equal(height_map.layers, fresh.layers, err_msg=str(index))


def test_batched_candidates_rank_safe_above_colliding():
    scenes = episode(0)
    with np.load(scenes.path / "trajectory.npz", allow_pickle=False) as arrays:
        ee, quat, qpos = (arrays[k][30] for k in ("ee_xyz", "ee_quat_xyzw", "gripper_qpos"))
    height_map = build_map(scenes.at(30), scenes.task)
    bowl_xy = height_map.footprint_centroid(scenes.task.bowl)
    heights = np.linspace(1.10, 0.92, 7)
    xyz = np.stack([np.full(7, bowl_xy[0]), np.full(7, bowl_xy[1]), heights], -1)[:, None]
    features = clearance_features(dict(ee_xyz=np.repeat(xyz, 4, axis=1), ee_quat_xyzw=quat,
                                       gripper_qpos=qpos), "MOVE_ABOVE", height_map)
    assert features.cost[0] == 0 and np.all(np.diff(features.cost) >= 0)
    assert features.cost[-1] > 0 and features.worst_object[-1] == scenes.task.bowl
