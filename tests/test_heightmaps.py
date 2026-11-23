import json
import math
from dataclasses import replace

import numpy as np
import pytest

from heightmap_fixtures import DOWN, TABLE_Z, TASK, Decision, Held, config, rot_x, rot_z, scene
from phase_mppi.heightmaps import (
    TableLayerCache, TaskSpec, build_map, clearance_features, load_config, refresh_map,
)
from phase_mppi.heightmaps.clearance import gripper_points_ee, quat_xyzw_to_matrix
from phase_mppi.heightmaps.heightmap import box_column
from phase_mppi.heightmaps.diagnostics import shift_check


@pytest.fixture(scope="module")
def height_map():
    return build_map(scene(), TASK)


def at(height_map, x, y, **kwargs):
    return float(height_map.query_height(np.array([x, y]), **kwargs)[0])


def test_grid_metadata_and_empty_table(height_map):
    assert height_map.frame == "world"
    assert height_map.table_z == pytest.approx(TABLE_Z)
    assert height_map.shape == (200, 240) and height_map.resolution_m == 0.005
    assert height_map.origin_xy == pytest.approx((-0.5, -0.6))
    assert height_map.valid.all()
    assert at(height_map, 0.4, -0.4) == pytest.approx(TABLE_Z)
    assert height_map.layer_names[0] == "table"
    assert dict(height_map.roles) == {"bowl": "bowl", "plate": "plate", "support": "table"}


def test_table_cache_matches_full_builds_and_invalidates_on_table_or_grid_change():
    cache = TableLayerCache()
    original = build_map(scene(), TASK, table_cache=cache)
    entry = cache._entry
    moved_bowl = scene().translate_object("bowl", (.1, .02, 0))
    refreshed, report = refresh_map(original, moved_bowl, TASK, table_cache=cache)
    assert report["rebuilt"] and cache._entry is entry

    moved_table = moved_bowl.translate_object("table", (.01, 0, 0))
    rotated_table = scene(table_collision={"rot": rot_z(.03), "size": (.52, .6, .025)})
    for current, settings, cached in (
        (moved_bowl, original.config, refreshed),
        (moved_table, original.config, None),
        (rotated_table, original.config, None),
        (rotated_table, replace(original.config, resolution_m=.01), None),
    ):
        if cached is None:
            previous = cache._entry
            cached = build_map(current, TASK, settings, table_cache=cache)
            assert cache._entry is not previous
        fresh = build_map(current, TASK, settings)
        assert fresh.summary() == cached.summary()
        for name in ("layers", "valid", "overhang", "height", "label"):
            assert getattr(fresh, name).tobytes() == getattr(cached, name).tobytes()


def test_box_tops_and_labels(height_map):
    assert at(height_map, 0.1, 0.0) == pytest.approx(TABLE_Z + 0.05)
    assert at(height_map, 0.2, 0.2) == pytest.approx(TABLE_Z + 0.08)
    z, label, *_ = height_map.query_height(np.array([0.2, 0.2]))
    assert height_map.layer_names[int(label)] == "cookies"
    # Excluding a layer reveals what is underneath.
    assert at(height_map, 0.2, 0.2, exclude=("cookies",)) == pytest.approx(TABLE_Z)


def test_robot_and_floor_are_not_obstacles_but_unknown_bodies_are(height_map):
    assert "robot0_base" not in height_map.layer_names
    assert at(height_map, -0.3, -0.3) == pytest.approx(TABLE_Z + 0.12)  # cabinet, not robot
    extra = scene(extra=[("loose", 6, "loose_body", (.02, .02, .02), (.3, -.3, .92), np.eye(3))])
    built = build_map(extra, TASK)
    assert "unassigned:loose_body" in built.layer_names
    assert built.provenance["excluded_geoms"] == {"robot": 1, "plane": 1}


def test_rotated_box_uses_projected_extent_not_axis_aligned_bounds():
    rotated = build_map(scene(cookies_g0=dict(rot=rot_z(math.pi / 4), size=(.06, .01, .04))),
                        TASK)
    along = 0.06 * np.array([1, 1]) / np.sqrt(2) * 0.9
    assert at(rotated, 0.2 + along[0], 0.2 + along[1]) == pytest.approx(TABLE_Z + 0.08)
    # Inside the axis-aligned bounding box but outside the rotated bar.
    assert at(rotated, 0.2 + along[0], 0.2 - along[1]) == pytest.approx(TABLE_Z)


def test_tilted_box_column_matches_analytic_top():
    rotation = rot_x(0.3)
    half = np.array([0.05, 0.05, 0.01])
    low, high, hit = box_column(np.zeros(3), rotation, half, np.array([0.0, 0.0]),
                                np.array([0.0, 0.02]))
    assert hit.all()
    normal = rotation[:, 2]
    # Top face plane: normal . p = half_z; vertical line through (x, y).
    expected = (half[2] - normal[1] * np.array([0.0, 0.02])) / normal[2]
    np.testing.assert_allclose(high, expected, atol=1e-12)
    assert np.all(low < high)


def test_frame_and_magnitude_guards():
    with pytest.raises(ValueError, match="Z sign"):
        build_map(scene(table_collision=dict(rot=rot_x(math.pi))), TASK)
    with pytest.raises(ValueError, match="max_object_height_m"):
        build_map(scene(cookies_g0=dict(pos=(.2, .2, 5.0))), TASK)
    with pytest.raises(ValueError, match="nonfinite"):
        scene(cookies_g0=dict(pos=(.2, np.nan, 1.0)))
    with pytest.raises(ValueError, match="no collision geometry"):
        build_map(scene(), TaskSpec(0, "bowl", "missing_plate", "table"))


def test_out_of_bounds_policy(height_map):
    z, label, _, _, inside = height_map.query_height(np.array([[0.9, 0.0], [0.0, 0.0]]))
    assert not inside[0] and np.isnan(z[0]) and label[0] == -1 and inside[1]
    path = np.array([[[0.9, 0.0, 1.5]]])
    features = clearance_features(path, "MOVE_ABOVE", height_map)
    assert features.out_of_bounds_points[0] > 0
    assert features.cost[0] == pytest.approx(height_map.config.out_of_bounds_violation_m ** 2)
    with pytest.raises(ValueError):
        clearance_features(np.array([[[0.0, np.nan, 1.0]]]), "MOVE_ABOVE", height_map)


def test_reject_policy_returns_infinite_cost(tmp_path):
    raw = json.loads(load_config(0).__class__ and open(
        __import__("phase_mppi.heightmaps.config", fromlist=["x"]).DEFAULT_PATH).read())
    raw["parameters"]["out_of_bounds_policy"]["value"] = "reject"
    path = tmp_path / "heightmap.json"
    path.write_text(json.dumps(raw))
    strict = build_map(scene(), TASK, load_config(0, path))
    assert np.isinf(clearance_features(np.array([[[0.9, 0, 1.5]]]), "MOVE_ABOVE", strict).cost[0])


def test_free_space_costs_zero_and_penetration_increases_monotonically(height_map):
    heights = TABLE_Z + 0.08 + np.array([0.2, 0.1, 0.05, 0.02, 0.0, -0.02, -0.05])
    xyz = np.stack([np.full(7, 0.2), np.full(7, 0.2), heights], axis=1)[:, None, :]
    features = clearance_features(dict(ee_xyz=xyz, ee_quat_xyzw=DOWN), "TRANSPORT", height_map)
    assert features.cost[0] == 0 and features.cost[1] == 0
    assert np.all(np.diff(features.cost) >= 0) and features.cost[-1] > features.cost[3] > 0
    assert set(features.worst_object[3:]) == {"cookies"}
    assert features.min_clearance[-1] < 0 < features.min_clearance[0]


def test_violation_formula_for_rotation_free_disk(height_map):
    cfg = height_map.config
    margin = cfg.profile("TRANSPORT").margin_m
    ee_z = TABLE_Z + 0.08 + cfg.gripper_lowest_below_ee_m - 0.01   # footprint 1 cm low
    features = clearance_features(np.array([[[0.2, 0.2, ee_z]]]), "TRANSPORT", height_map)
    assert features.max_violation[0] == pytest.approx(0.01 + margin)
    assert features.cost[0] == pytest.approx((0.01 + margin) ** 2)
    assert features.terms["forbidden"][0] == pytest.approx(features.cost[0])


def test_target_bowl_is_intended_contact_only_in_grasp_phases(height_map):
    ee = np.array([[[0.1, 0.0, TABLE_Z + 0.04]]])        # fingers below the bowl top
    rollout = dict(ee_xyz=ee, ee_quat_xyzw=DOWN, gripper_qpos=(0.03, -0.03))
    move = clearance_features(rollout, "MOVE_ABOVE", height_map)
    grasp = clearance_features(rollout, "GRASP", height_map)
    assert move.cost[0] > 0 and move.worst_object[0] == "bowl"
    assert grasp.terms["forbidden"][0] == 0 and grasp.terms["intended_penetration"][0] == 0
    assert "bowl" in grasp.context.gripper_contacts
    # Plunging far through the bowl still costs, attributed to the bowl.
    deep = clearance_features(dict(rollout, ee_xyz=ee - [0, 0, 0.1]), "GRASP", height_map)
    assert deep.terms["intended_penetration"][0] > 0 and deep.terms["forbidden"][0] > 0


def test_fsm_intended_pairs_extend_configured_contacts(height_map):
    decision = Decision("MOVE_ABOVE", intended_contacts=(("bowl", "gripper0_leftfinger"),))
    ee = np.array([[[0.1, 0.0, TABLE_Z + 0.04]]])
    features = clearance_features(dict(ee_xyz=ee, ee_quat_xyzw=DOWN), decision, height_map)
    assert dict(features.context.gripper_contacts) == {"bowl": 0.0}
    assert features.terms["forbidden"][0] == 0 and features.terms["intended_penetration"][0] > 0


def test_carried_bowl_footprint_not_ee_point(height_map):
    held = Decision("TRANSPORT", held_object=Held())
    # EE 2 cm above the cookie box top, but the carried bowl hangs 5.5 cm below the EE.
    ee = np.array([[[0.2, 0.2, TABLE_Z + 0.10]]])
    empty = clearance_features(dict(ee_xyz=ee, ee_quat_xyzw=DOWN), "TRANSPORT", height_map)
    carried = clearance_features(dict(ee_xyz=ee, ee_quat_xyzw=DOWN), held, height_map)
    assert carried.cost[0] > empty.cost[0]
    assert carried.worst_object[0] == "cookies"
    assert carried.context.held_name == "bowl" and len(carried.context.held_points_ee) > 8
    # Carrying the bowl above its own recorded location is not a self-collision.
    over_self = clearance_features(dict(ee_xyz=np.array([[[0.1, 0.0, TABLE_Z + 0.15]]]),
                                        ee_quat_xyzw=DOWN), held, height_map)
    assert over_self.cost[0] == 0
    with pytest.raises(ValueError, match="orientation"):
        clearance_features(ee, held, height_map)


def test_narrow_obstacle_under_carried_base_is_detected():
    # A 1 cm post narrower than the carried bowl's corner spacing (8 cm).
    post = build_map(scene(cookies_g0=dict(size=(.005, .005, .04))), TASK)
    ee = np.array([[[0.2, 0.2, TABLE_Z + 0.08 + 0.055 - 0.01]]])
    features = clearance_features(dict(ee_xyz=ee, ee_quat_xyzw=DOWN),
                                  Decision("TRANSPORT", held_object=Held()), post)
    assert features.worst_object[0] == "cookies" and features.min_clearance[0] < 0


def test_place_allows_bounded_plate_contact_only(height_map):
    place = Decision("PLACE", held_object=Held())
    plate_top = TABLE_Z + 0.01
    bottom_below_ee = 0.03 + 0.025

    def cost_at(bottom):
        ee = np.array([[[-0.2, 0.1, bottom + bottom_below_ee]]])
        return clearance_features(dict(ee_xyz=ee, ee_quat_xyzw=DOWN), place, height_map)

    touching = cost_at(plate_top - 0.002)
    assert touching.terms["forbidden"][0] == 0 and touching.terms["intended_penetration"][0] == 0
    crushing = cost_at(plate_top - 0.02)
    assert crushing.terms["intended_penetration"][0] == pytest.approx((0.02 - 0.005) ** 2)
    transport = clearance_features(
        dict(ee_xyz=np.array([[[-0.2, 0.1, plate_top - 0.002 + bottom_below_ee]]]),
             ee_quat_xyzw=DOWN), Decision("TRANSPORT", held_object=Held()), height_map)
    assert transport.terms["forbidden"][0] > 0 and transport.worst_object[0] == "plate"


def test_measured_gripper_opening_narrows_finger_footprint(height_map):
    cfg = height_map.config
    open_points = gripper_points_ee(cfg)
    closed = gripper_points_ee(cfg, np.array([0.003, -0.003]))
    batched = gripper_points_ee(cfg, np.zeros((4, 5, 2)))
    assert batched.shape == (4, 5) + open_points.shape
    fingers = (open_points[:, 2] == cfg.gripper_finger_bottom_z) & (open_points[:, 1] > 0)
    assert np.abs(open_points[fingers, 1]).min() == pytest.approx(cfg.gripper_open_qpos)
    assert np.abs(closed[fingers, 1]).min() == pytest.approx(0.003)
    # Samples never skip a map cell.
    for axis in (0, 1):
        steps = np.diff(np.unique(np.round(open_points[fingers, axis], 9)))
        assert steps.max() <= cfg.footprint_spacing_m + 1e-9
    np.testing.assert_allclose(quat_xyzw_to_matrix(DOWN), rot_x(math.pi), atol=1e-12)


def test_batch_shapes_and_per_candidate_diagnostics(height_map):
    rng = np.random.default_rng(0)
    xyz = np.array([0.0, 0.0, 1.0]) + rng.normal(0, 0.05, (3, 4, 6, 3))
    features = clearance_features(dict(ee_xyz=xyz, ee_quat_xyzw=DOWN), "MOVE_ABOVE", height_map)
    assert features.cost.shape == (3, 4) and features.step_cost.shape == (3, 4, 6)
    assert features.worst_xyz.shape == (3, 4, 3) and features.worst_cell.shape == (3, 4, 2)
    np.testing.assert_allclose(features.cost, features.step_cost.sum(-1))
    record = features.candidate((1, 2))
    json.dumps(record)
    assert record["sign"] == "lower is better" and record["phase"] == "MOVE_ABOVE"


def test_refresh_ignores_robot_motion_and_removes_phantom_obstacles(height_map):
    moved_robot = scene(robot_link=dict(pos=(-.2, -.2, 1.1)))
    same, report = refresh_map(height_map, moved_robot)
    assert same is height_map and not report["rebuilt"]
    moved_bowl = scene(bowl_g0=dict(pos=(.3, -.2, TABLE_Z + .025)))
    fresh, report = refresh_map(height_map, moved_bowl)
    assert report["rebuilt"] and set(report["moved"]) == {"bowl"}
    assert at(fresh, 0.1, 0.0) == pytest.approx(TABLE_Z)          # no phantom bowl
    assert at(fresh, 0.3, -0.2) == pytest.approx(TABLE_Z + 0.05)


def test_refresh_rebuilds_on_any_obstacle_pose_change(height_map):
    nudged = scene(bowl_g0=dict(pos=(.1 + 1e-7, 0, TABLE_Z + .025)))
    fresh, report = refresh_map(height_map, nudged)
    assert report["rebuilt"] and report["moved"]["bowl"] == pytest.approx(1e-7)
    turned = scene(cookies_g0=dict(rot=rot_z(.3)))         # rotation in place, centre fixed
    fresh, report = refresh_map(height_map, turned)
    assert report["rebuilt"] and report["moved"] == {"cookies": 0.0}
    np.testing.assert_array_equal(fresh.layers, build_map(turned, TASK).layers)
    assert not np.array_equal(fresh.layers, height_map.layers)


def test_shifted_obstacles_translate_by_measured_amount(height_map):
    rows = shift_check(scene(), TASK, height_map, shifts_m=(0.05, 0.10, 0.033))
    assert all(r["status"] == "measured" for r in rows)
    assert max(r["error_m"] for r in rows) <= height_map.resolution_m


def test_undercut_flags_and_task4_fallback():
    built = build_map(scene(), TASK)
    cabinet = built.layer_index("cabinet")
    i, j, _ = built.cells(np.array([[-0.35, -0.35], [-0.3, -0.3], [0.1, 0.0]]))
    assert built.overhang[cabinet, i[0], j[0]] and not built.overhang[cabinet, i[1], j[1]]
    assert not built.overhang[:, i[2], j[2]].any()      # bowl resting on the table
    # A gripper under the cabinet top reads as penetration and is flagged for exact checks.
    under = clearance_features(np.array([[[-0.36, -0.36, TABLE_Z + 0.06]]]), "MOVE_ABOVE", built)
    assert under.requires_exact_check[0] and under.undercut_points[0] > 0
    free = clearance_features(np.array([[[0.3, -0.4, 1.3]]]), "MOVE_ABOVE", built)
    assert not free.requires_exact_check[0]
    drawer = build_map(scene(), TaskSpec(4, "bowl", "plate", "table"), config(4))
    assert drawer.fidelity == "cavity_fallback_required"
    assert clearance_features(np.array([[[0.3, -0.4, 1.3]]]), "MOVE_ABOVE",
                              drawer).requires_exact_check[0]


def test_object_resting_on_another_is_not_an_undercut():
    stacked = build_map(scene(bowl_g0=dict(pos=(.2, .2, TABLE_Z + .08 + .025))), TASK)
    i, j, _ = stacked.cells(np.array([0.2, 0.2]))
    assert not stacked.overhang[:, i, j].any()
    assert at(stacked, 0.2, 0.2) == pytest.approx(TABLE_Z + 0.13)


def test_inflation_dilates_forbidden_obstacles(tmp_path):
    from phase_mppi.heightmaps.config import DEFAULT_PATH

    raw = json.loads(DEFAULT_PATH.read_text())
    raw["parameters"]["xy_inflation_m"]["value"] = 0.02
    path = tmp_path / "heightmap.json"
    path.write_text(json.dumps(raw))
    inflated = build_map(scene(), TASK, load_config(0, path))
    beside = np.array([0.2 + 0.03 + 0.015, 0.2])
    assert inflated.query_height(beside, inflate=True)[0] == pytest.approx(TABLE_Z + 0.08)
    assert inflated.query_height(beside)[0] == pytest.approx(TABLE_Z)


def test_configuration_validation(tmp_path):
    from phase_mppi.heightmaps.config import DEFAULT_PATH

    cfg = load_config(0)
    assert cfg.fidelity == "tabletop" and load_config(4).fidelity == "cavity_fallback_required"
    assert cfg.profile("GRASP").gripper_contacts["bowl"] > cfg.profile("PLACE").margin_m
    for mutate, message in (
            (lambda r: r["parameters"]["phase_profiles"]["value"].pop("LIFT"), "every phase"),
            (lambda r: r["parameters"]["resolution_m"].update(unit="cm"), "unit"),
            (lambda r: r["parameters"]["resolution_m"].update(value=True), "finite"),
            (lambda r: r["parameters"]["phase_profiles"]["value"]["GRASP"][
                "gripper_contacts"].update(cabinet=0.01), "roles"),
            (lambda r: r["parameters"].update(extra=dict(value=1, unit="m", rationale="x",
                                                         evidence=["x"])), "unknown")):
        raw = json.loads(DEFAULT_PATH.read_text())
        mutate(raw)
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(raw))
        with pytest.raises(ValueError, match=message):
            load_config(0, path)
    with pytest.raises(ValueError):
        build_map(scene(), TASK, load_config(1))


def test_save_writes_arrays_and_effective_configuration(tmp_path, height_map):
    record = height_map.save(tmp_path / "map")
    saved = json.loads((tmp_path / "map.json").read_text())
    assert saved["config"]["resolution_m"] == 0.005 == record["resolution_m"]
    with np.load(tmp_path / "map.npz") as arrays:
        assert arrays["layers"].shape == (len(height_map.layer_names), 200, 240)
