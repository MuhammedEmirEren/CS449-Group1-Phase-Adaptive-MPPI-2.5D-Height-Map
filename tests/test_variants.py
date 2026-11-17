"""Portable variant logic: IDs, configuration, movable groups and language relations."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from phase_mppi.environment.variants import (
    NOMINAL, SceneLayout, VariantSpec, enumerate_specs, load_variant_config, relation_check,
)

RUN = Path(__file__).resolve().parents[1] / "data/nominal/20261019T210917210892Z"
BOWL, OTHER, PLATE = "akita_black_bowl_1", "akita_black_bowl_2", "plate_1"
RAMEKIN, BOX, CABINET, STOVE = ("glazed_rim_porcelain_ramekin_1", "cookies_1",
                                "wooden_cabinet_1", "flat_stove_1")
OBJECTS = [BOWL, OTHER, BOX, RAMEKIN, PLATE, CABINET, STOVE]
FIXTURES = {CABINET, STOVE}
FIXED = [["on", PLATE, "main_table_plate_region"], ["on", BOX, "main_table_box_region"],
         ["on", RAMEKIN, "main_table_ramekin_region"],
         ["on", CABINET, "main_table_cabinet_region"], ["on", STOVE, "main_table_stove_region"]]
CENTER = {"main_table_table_center": (-0.075, 0.0)}


def layout(bowl_region, other_region="main_table_next_to_ramekin_region"):
    initial = [["on", BOWL, bowl_region], ["on", OTHER, other_region]] + FIXED
    return SceneLayout.from_predicates(BOWL, PLATE, OBJECTS, FIXTURES, initial, CENTER)


# Task-0 init-0 world XY (recorded reset).
TASK0 = {BOWL: (-0.063, 0.202), OTHER: (-0.189, 0.320), BOX: (0.058, 0.026),
         RAMEKIN: (-0.197, 0.189), PLATE: (0.053, 0.205), CABINET: (0.036, -0.278),
         STOVE: (-0.417, -0.131)}


@pytest.fixture(scope="module")
def config():
    return load_variant_config()


def test_configuration_enumerates_canonical_unique_variants(config):
    specs = enumerate_specs(config)
    ids = [s.variant_id for s in specs]
    assert len(ids) == len(set(ids)) == 3 * 2 * 4
    assert ids[0] == "object_only/x+0.05" and "coordinated_layout/y-0.10" in ids
    assert all(VariantSpec.parse(i) == s for i, s in zip(ids, specs))
    assert VariantSpec.parse(NOMINAL) is None
    assert VariantSpec.parse("goal_only/y-0.10").offset_xyz == (0.0, -0.1, 0.0)
    assert len(config.config_sha256) == 64


@pytest.mark.parametrize("variant_id", ["goal_only/z+0.05", "goal_only/x+0.1", "teleport/x+0.05",
                                        "goal_only/x+0.00", "goal_only/x0.05", "goal_only/x+0.025",
                                        ""])
def test_malformed_or_noncanonical_variant_ids_are_rejected(variant_id):
    with pytest.raises(ValueError):
        VariantSpec.parse(variant_id)


def test_groups_follow_support_predicates_not_task_ids():
    table = layout("main_table_between_plate_ramekin_region")
    assert table.movable_group("object_only") == ((BOWL,), None)
    assert table.movable_group("goal_only") == ((PLATE,), None)
    assert table.movable_group("coordinated_layout") == (
        tuple(sorted([BOWL, OTHER, BOX, RAMEKIN, PLATE])), None)
    on_box = layout(BOX, other_region=f"{CABINET}_top_side")            # task 3
    assert on_box.movable_group("object_only") == (tuple(sorted([BOWL, BOX])), None)
    assert OTHER not in on_box.movable_group("coordinated_layout")[0]   # rests on a fixture
    stacked = layout(RAMEKIN, other_region=BOX)                         # task 5
    assert stacked.movable_group("object_only") == (tuple(sorted([BOWL, RAMEKIN])), None)
    assert set(stacked.movable_group("coordinated_layout")[0]) == {BOWL, OTHER, BOX, RAMEKIN,
                                                                     PLATE}
    for region in (f"{CABINET}_top_region", f"{STOVE}_cook_region", f"{CABINET}_top_side"):
        fixture = layout(region)                                        # tasks 4/7/9
        assert fixture.movable_group("object_only") == ((), "target_support_is_fixture")
        assert fixture.movable_group("coordinated_layout") == ((), "target_support_is_fixture")
        assert fixture.movable_group("goal_only") == ((PLATE,), None)


def test_layout_rejects_unresolvable_or_cyclic_supports():
    with pytest.raises(ValueError, match="cannot resolve"):
        layout("shelf_region")
    with pytest.raises(ValueError, match="without a support"):
        SceneLayout.from_predicates(BOWL, PLATE, OBJECTS, FIXTURES, FIXED, CENTER)
    cyclic = [["on", BOWL, OTHER], ["on", OTHER, BOWL]] + FIXED
    with pytest.raises(ValueError, match="cycle"):
        SceneLayout.from_predicates(BOWL, PLATE, OBJECTS, FIXTURES, cyclic, CENTER)


def test_between_relation_is_kept_lost_or_ambiguous(config):
    between = layout("main_table_between_plate_ramekin_region")
    nominal = relation_check(between, TASK0, config)
    assert nominal["ok"] and nominal["kind"] == "between" and nominal["score_m"] < 0.01
    assert math.isinf(nominal["peer_scores_m"][OTHER])
    lifted = dict(TASK0, **{BOWL: (-0.063, 0.302)})                    # bowl +10 cm in y
    result = relation_check(between, lifted, config)
    assert not result["ok"] and result["reason"] == "relation_between_lost"
    swapped = dict(TASK0, **{OTHER: (-0.070, 0.200)})                  # both bowls between
    result = relation_check(between, swapped, config)
    assert not result["ok"] and result["reason"] == "relation_between_ambiguous"
    moved_anchor = dict(TASK0, **{PLATE: (0.053, 0.305)})              # plate moved: still near
    assert relation_check(between, moved_anchor, config)["score_m"] > nominal["score_m"]


def test_next_to_and_center_relations(config):
    next_to = layout("main_table_next_to_plate_region")
    near = {**TASK0, BOWL: (0.007, 0.298), OTHER: (-0.179, 0.310)}
    assert relation_check(next_to, near, config)["ok"]
    far = {**near, BOWL: (0.007, 0.498)}
    assert relation_check(next_to, far, config)["reason"] == "relation_next_to_lost"
    center = layout("main_table_table_center")
    positions = {**TASK0, BOWL: (-0.075, 0.015)}
    assert relation_check(center, positions, config)["ok"]
    positions[BOWL] = (-0.075, 0.115)
    assert relation_check(center, positions, config)["reason"] == "relation_center_lost"
    support = relation_check(layout(BOX), TASK0, config)
    assert support["kind"] == "support" and support["ok"] and not support["checked"]


def test_configuration_guards(tmp_path, config):
    data = json.loads(Path("configs/environment/variants.json").read_text(encoding="utf-8"))
    data["parameters"]["shifts_m"]["value"] = [0.05, 0.0]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="nonzero"):
        load_variant_config(path)
    narrow = replace(config, between_max_offset_m=0.001)
    between = layout("main_table_between_plate_ramekin_region")
    assert relation_check(between, TASK0, narrow)["reason"] == "relation_between_lost"


def test_frozen_manifest_is_complete_and_consistent(config):
    root = Path(__file__).resolve().parents[1] / "data/manifests/variants/20261116T224228Z"
    raw = (root / "manifest.jsonl").read_bytes()
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(raw).hexdigest() == summary["manifest_sha256"]
    assert summary["variant_config_sha256"] == config.config_sha256
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    expected = {(t, i, v) for t in range(10) for i in range(3)
                for v in [NOMINAL] + [s.variant_id for s in enumerate_specs(config)]}
    assert {(r["case"]["task_id"], r["case"]["init_state_idx"], r["variant_id"])
            for r in rows} == expected and len(rows) == len(expected)
    for row in rows:
        assert row["case"]["variant_id"] == row["variant_id"]
        assert row["status"] in ("valid", "invalid", "unsupported")
        assert (row["status"] == "valid") == (not row["reasons"])
        if row["status"] == "valid":
            assert row["checks"]["repeat_reset_hash_equal"] is True
    assert all(r["status"] == "valid" for r in rows if r["variant_id"] == NOMINAL)


@pytest.mark.parametrize("task", range(10))
def test_recorded_scenes_resolve_groups_and_nominal_relations(task, config):
    path = RUN / f"task{task:02d}_init000_seed0"
    metadata_path, trajectory = path / "metadata.json", path / "trajectory.npz"
    if not trajectory.exists() or trajectory.stat().st_size < 1024:
        pytest.skip("recorded episodes need `git lfs pull`")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    names = metadata["object_names"]
    scene = SceneLayout.from_predicates(BOWL, PLATE, names, FIXTURES, metadata["scene_initial"],
                                        CENTER)
    with np.load(trajectory, allow_pickle=False) as arrays:
        poses = arrays["object_poses_wxyz"][0]
    result = relation_check(scene, {n: poses[i][:2] for i, n in enumerate(names)}, config)
    assert result["ok"], result
    assert result["kind"] == {0: "between", 1: "next_to", 2: "center", 6: "next_to",
                              8: "next_to"}.get(task, "support")
    unsupported = scene.movable_group("object_only")[1]
    assert (unsupported == "target_support_is_fixture") == (task in (4, 7, 9))
    assert scene.movable_group("goal_only") == ((PLATE,), None)


def test_shifts_finer_than_the_variant_id_are_rejected():
    with pytest.raises(ValueError, match="centimetres"):
        VariantSpec("goal_only", "x", 0.025)


def test_variant_report_serializes():
    from types import MappingProxyType

    from phase_mppi.common.contracts import CaseKey
    from phase_mppi.environment.cases import VariantReport

    report = VariantReport(CaseKey(0, 0, 0, "goal_only/x+0.05"), "applied", (PLATE,),
                           (0.05, 0.0, 0.0), MappingProxyType({PLATE: (0.05, 0.0, 0.0)}), 0.0,
                           MappingProxyType({PLATE: (0.1,) * 7}), "0" * 64)
    record = json.loads(json.dumps(report.to_dict()))
    assert record["case"]["variant_id"] == "goal_only/x+0.05" and record["moved"] == [PLATE]


def test_manifest_summary_counts_error_rows(config):
    import importlib.util
    from argparse import Namespace

    path = Path(__file__).resolve().parents[1] / "scripts/build_variant_manifest.py"
    spec = importlib.util.spec_from_file_location("build_variant_manifest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from phase_mppi.common.contracts import CaseKey

    error = dict(module.identity_row(CaseKey(0, 0, 0, "goal_only/x+0.05")), status="error",
                 reasons=["exception"])
    valid = dict(module.identity_row(CaseKey(0, 0, 0)), status="valid", reasons=[])
    summary = module.summarize([error, valid], config,
                               Namespace(tasks=[0], inits=[0], seed=0), identity={})
    assert summary["status_counts"] == {"error": 1, "valid": 1}
    assert summary["valid_by_task_family"]["task00"]["goal_only"] == {"error": 1}
