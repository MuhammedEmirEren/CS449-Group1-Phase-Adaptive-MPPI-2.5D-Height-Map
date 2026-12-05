"""Paired evaluator: config, frozen case list, ledger schema, summaries and the trial loop.

The trial loop runs against small fakes here; tests/test_evaluation_live.py runs it in
the real simulator.
"""

import importlib.util
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from phase_mppi.common.contracts import CaseKey
from phase_mppi.environment import cases as live_cases
from phase_mppi.evaluation import runner
from phase_mppi.evaluation.ledger import (
    REPO, VariantManifest, check_record, compare_ledgers, load_evaluation_config, new_record,
    paired, read_jsonl, summarize, write_csv, write_jsonl,
)
from phase_mppi.evaluation.methods import Decision, FreshVLA, MethodSkip, NominalReplay

CONFIG = load_evaluation_config()
MANIFEST_DIR = REPO / CONFIG.variant_manifest
NOMINAL_RUN = REPO / "data/nominal" / CONFIG.nominal_run_id
SIX_AXIS_CONFIG = REPO / "configs/mppi/six-axis-k32-h5.json"


def lfs_ready(path):
    return path.exists() and not path.read_bytes().startswith(b"version https://git-lfs")


def record(method="a", task=0, init=0, variant="nominal", status="success", **values):
    completed = status in ("success", "failure")
    defaults = dict(status=status, official_success=(status == "success") if completed else None,
                    end_reason=("success" if status == "success" else "episode_cap")
                    if completed else None,
                    reason=None if status == "success" else status, steps=10 if completed else 0)
    defaults.update(values)
    return check_record(new_record(method, CaseKey(task, init, 0, variant), 320, **defaults))


# ----- configuration and frozen manifest ---------------------------------------------------

def test_config_values_and_guards(tmp_path):
    assert CONFIG.episode_cap == 320 and CONFIG.reset_match_tolerance == 1e-7
    assert CONFIG.allow_provisional_references is False
    data = json.loads((REPO / "configs/evaluation/evaluation.json").read_text())
    for name, bad in (("episode_cap", 0), ("episode_cap", 1001), ("reset_match_tolerance", 1e-6),
                      ("allow_provisional_references", 1), ("nominal_run_id", "../x")):
        broken = json.loads(json.dumps(data))
        broken["parameters"][name]["value"] = bad
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            load_evaluation_config(path)


def test_frozen_manifest_cases_and_selection():
    manifest = VariantManifest(CONFIG.variant_manifest)
    assert len(manifest.rows) == 750
    task0 = manifest.cases(tasks={0})
    assert len(task0) == 75 and task0[0] == CaseKey(0, 0, 0)
    assert len(manifest.cases(tasks={0}, variants="nominal")) == 3
    valid = manifest.cases(tasks={0}, variants="valid")
    assert len(valid) == sum(1 for c in task0 if manifest.row(c)["status"] == "valid") == 47
    picked = manifest.cases(tasks={0}, inits={1}, variants=["goal_only/x+0.05"])
    assert picked == [CaseKey(0, 1, 0, "goal_only/x+0.05")]
    assert manifest.row(CaseKey(0, 0, 0, "object_only/x+0.20")) is None


def test_edited_manifest_is_rejected(tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(MANIFEST_DIR, copy)
    lines = (copy / "manifest.jsonl").read_text().splitlines()
    row = json.loads(lines[1])
    row["status"] = "valid"
    lines[1] = json.dumps(row, sort_keys=True)
    (copy / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="does not match its summary"):
        VariantManifest(copy)


# ----- ledger schema -----------------------------------------------------------------------

def test_record_schema_guards():
    assert record()["status"] == "success"
    with pytest.raises(ValueError, match="unknown ledger fields"):
        new_record("a", CaseKey(0, 0, 0), 320, outcome="x")
    with pytest.raises(ValueError, match="official success"):
        record(status="success", official_success=False)
    with pytest.raises(ValueError, match="end reason"):
        record(status="failure", end_reason=None)
    with pytest.raises(ValueError, match="only a successful"):
        record(status="failure", end_reason="success")
    with pytest.raises(ValueError, match="no success value"):
        record(status="skipped", official_success=False)
    with pytest.raises(ValueError, match="needs a reason"):
        record(status="invalid_case", reason=None)
    with pytest.raises(ValueError, match="within the episode cap"):
        record(status="failure", steps=321)
    with pytest.raises(ValueError, match="unknown status"):
        record(status="crashed")


def test_jsonl_and_csv_round_trip(tmp_path):
    rows = [record(), record(variant="goal_only/y-0.10", status="failure"),
            record(variant="object_only/x+0.05", status="invalid_case", reason="penetration")]
    write_jsonl(tmp_path / "l.jsonl", rows)
    assert read_jsonl(tmp_path / "l.jsonl") == rows
    write_csv(tmp_path / "l.csv", rows)
    lines = (tmp_path / "l.csv").read_text().splitlines()
    assert len(lines) == 4 and lines[2].split(",")[4:9] == [
        "goal_only/y-0.10", "goal_only", "y", "-0.1", "failure"]


def test_summary_keeps_invalid_skipped_and_errors_out_of_denominators():
    rows = [record(task=0), record(task=0, init=1, status="failure"),
            record(task=0, init=2, status="success"),
            record(task=1, status="failure"),
            record(task=1, init=1, status="invalid_case", reason="penetration"),
            record(task=1, init=2, status="skipped", reason="nominal_reference_unavailable"),
            record(task=2, status="runtime_error", reason="exception"),
            record(task=2, init=1, status="unsupported_case", reason="target_support_is_fixture")]
    s = summarize(rows)["a"]
    assert s["pooled"]["valid_completed"] == 4 and s["pooled"]["successes"] == 2
    assert s["pooled"]["success_rate"] == 0.5
    # Task 0: 2/3, task 1: 0/1, task 2: no completed case -> excluded from the task mean.
    assert s["pooled"]["task_weighted_success_rate"] == pytest.approx((2 / 3 + 0) / 2)
    assert s["pooled"]["tasks_with_completed_cases"] == 2
    assert s["by_task"]["task02"]["success_rate"] is None
    assert s["by_task"]["task02"]["status_counts"] == {"unsupported_case": 1, "runtime_error": 1}
    assert s["reasons"] == {"penetration": 1, "nominal_reference_unavailable": 1,
                            "exception": 1, "target_support_is_fixture": 1}
    assert set(s["by_shift"]) == {"nominal"}


def test_paired_uses_only_cases_both_methods_completed():
    rows = [record("a", init=0), record("b", init=0),
            record("a", init=1), record("b", init=1, status="failure"),
            record("a", init=2, status="failure"), record("b", init=2, status="failure"),
            record("a", task=1), record("b", task=1, status="skipped", reason="x"),
            record("a", task=2)]
    result = paired(rows, "a", "b")
    assert result["paired_cases"] == 3
    assert result["outcomes"] == {"both": 1, "only_a": 1, "only_b": 0, "neither": 1}
    assert result["success_rate"] == {"a": 2 / 3, "b": 1 / 3}
    assert result["excluded"] == {"success|skipped": 1, "missing_record": 1}
    with pytest.raises(ValueError, match="two records"):
        paired(rows + [record("a", init=0)], "a", "b")


def test_compare_ledgers_reports_every_outcome_difference():
    first = [record(), record(init=1, status="failure", final_state_hash="h1")]
    assert compare_ledgers(first, [dict(r) for r in first]) == []
    changed = [record(), record(init=1, status="failure", final_state_hash="h2"), record(init=2)]
    differences = compare_ledgers(first, changed)
    assert {d["field"] for d in differences} == {"final_state_hash", "presence"}


# ----- methods -------------------------------------------------------------------------------

def test_nominal_replay_uses_only_verified_references_by_default():
    method = NominalReplay(CONFIG.nominal_run_id)
    with pytest.raises(MethodSkip) as skip:
        method.prepare(CaseKey(0, 2, 0, "goal_only/x+0.05"))   # replay check failed
    assert skip.value.reason == "nominal_reference_unavailable"
    with pytest.raises(MethodSkip) as skip:
        method.prepare(CaseKey(5, 2, 0))
    assert skip.value.reason == "nominal_reference_provisional"
    if not lfs_ready(NOMINAL_RUN / "task00_init000_seed0/trajectory.npz"):
        pytest.skip("nominal trajectories are not downloaded (Git LFS)")
    info = method.prepare(CaseKey(0, 0, 0, "coordinated_layout/y-0.05"))
    assert info["validation_status"] == "verified" and info["action_count"] == 78
    method.start(None, None, None, None)
    actions = [method.act(None, None) for _ in range(79)]
    assert all(d.action is not None for d in actions[:78])
    assert actions[78] == Decision(None, "reference_exhausted")
    assert NominalReplay(CONFIG.nominal_run_id, allow_provisional=True).prepare(
        CaseKey(5, 2, 0))["validation_status"] == "provisional"


def test_fresh_vla_queries_the_policy_once_per_chunk():
    calls = []

    class Policy:
        def predict_action_chunk(self, agent, wrist, proprio, instruction):
            calls.append(instruction)
            return SimpleNamespace(actions=np.full((8, 7), len(calls) / 10))

    env = SimpleNamespace(agent_frame=lambda o: o, wrist_frame=lambda o: o,
                          proprioception=lambda o: o, task_description="put it there")
    method = FreshVLA(Policy(), dict(repo_id="m", revision="r"))
    method.start(env, None, None, None)
    decisions = [method.act(env, 0) for _ in range(17)]
    assert len(calls) == 3 and decisions[8].action[0] == pytest.approx(0.2)
    assert "inference" in decisions[0].timings_s and decisions[1].timings_s == {}
    method.start(env, None, None, None)
    method.act(env, 0)
    assert len(calls) == 4      # a new episode never reuses the previous chunk
    with pytest.raises(ValueError, match="identity"):
        FreshVLA(Policy(), {})


# ----- trial loop with fakes -----------------------------------------------------------------

class FakeEnv:
    def __init__(self, succeed_at=None, disagree=False):
        self.succeed_at, self.disagree, self.t = succeed_at, disagree, 0
        self.config = SimpleNamespace(fps=20)

    def step(self, action):
        self.t += 1
        done = self.succeed_at is not None and self.t >= self.succeed_at
        return {}, 0, False, False, {"is_success": done != self.disagree}

    def success(self):
        return self.succeed_at is not None and self.t >= self.succeed_at

    def agent_frame(self, obs):
        return np.zeros((4, 4, 3), np.uint8)


class Scripted:
    name = "scripted"

    def __init__(self, stop_after=None, raise_at=None, skip=False):
        self.stop_after, self.raise_at, self.skip = stop_after, raise_at, skip
        self.finished = self.prepared = 0

    def prepare(self, case):
        self.prepared += 1
        if self.skip:
            raise MethodSkip("no_reference")
        return dict(source="test")

    def start(self, env, case, world, obs):
        self.n = 0

    def act(self, env, obs):
        self.n += 1
        if self.raise_at == self.n:
            raise RuntimeError("planner crashed")
        if self.stop_after is not None and self.n > self.stop_after:
            return Decision(None, "reference_exhausted", phase="TRANSPORT")
        return Decision(np.zeros(7), timings_s=dict(planning=0.01), counters=dict(candidates=4),
                        phase="REACH", planning=dict(K=4, H=8))

    def finish(self):
        self.finished += 1


ROW = dict(status="valid", reasons=[], reset_hash="h0", object_poses_wxyz={"bowl": [0.0] * 7})


@pytest.fixture
def fake_runtime(monkeypatch):
    state = SimpleNamespace(hash="h0", poses={"bowl": (0.0,) * 7}, starts_successful=False)

    def reset_case(env, case, config=None):
        env.t = 0
        report = SimpleNamespace(reset_hash=state.hash, object_poses_wxyz=state.poses)
        return {}, SimpleNamespace(official_success=state.starts_successful), report

    monkeypatch.setattr(live_cases, "reset_case", reset_case)
    monkeypatch.setattr(live_cases, "snapshot_hash", lambda env: (f"final{env.t}",))
    monkeypatch.setattr(live_cases, "_base",
                        lambda env: SimpleNamespace(_check_success=env.success))
    return state


def trial(env, method, row=ROW, cap=320, case=CaseKey(0, 0, 0), **options):
    config = SimpleNamespace(episode_cap=cap, reset_match_tolerance=1e-7)
    return runner.run_trial(env, method, case, row, config, **options)


def test_trial_success_failure_and_stop(fake_runtime):
    r = trial(FakeEnv(succeed_at=5), Scripted())
    assert (r["status"], r["steps"], r["end_reason"], r["reset_match"]) == (
        "success", 5, "success", "hash")
    assert r["failure_phase"] is None and r["final_state_hash"] == "final5"
    assert r["counters"]["candidates"] == 20 and r["planning"] == dict(K=4, H=8)
    assert r["timings_s"]["planning"] == pytest.approx(0.05)
    r = trial(FakeEnv(), Scripted(), cap=7)
    assert (r["status"], r["reason"], r["steps"]) == ("failure", "episode_cap", 7)
    r = trial(FakeEnv(), Scripted(stop_after=3))
    assert (r["status"], r["reason"], r["end_reason"], r["failure_phase"]) == (
        "failure", "reference_exhausted", "method_stopped", "TRANSPORT")


def test_non_completed_cases_never_become_failures(fake_runtime):
    method = Scripted()
    r = trial(FakeEnv(), method, row=dict(ROW, status="invalid", reasons=["penetration"]))
    assert (r["status"], r["reason"], method.prepared) == ("invalid_case", "penetration", 0)
    r = trial(FakeEnv(), method, row=dict(ROW, status="unsupported",
                                          reasons=["target_support_is_fixture"]))
    assert r["status"] == "unsupported_case"
    assert trial(FakeEnv(), method, row=None)["reason"] == "case_not_in_manifest"
    r = trial(FakeEnv(), Scripted(skip=True))
    assert (r["status"], r["reason"]) == ("skipped", "no_reference")
    crashing = Scripted(raise_at=3)
    r = trial(FakeEnv(), crashing)
    assert (r["status"], r["official_success"], crashing.finished) == ("runtime_error", None, 1)
    assert "planner crashed" in r["error"] and r["steps"] == 2
    r = trial(FakeEnv(succeed_at=2, disagree=True), Scripted())
    assert r["status"] == "runtime_error" and "disagreement" in r["error"]


def test_user_stop_after_planning_does_not_execute_the_pending_action(fake_runtime):
    env, method = FakeEnv(), Scripted()
    result = trial(env, method, should_stop=lambda: method.n == 3)
    assert (result["status"], result["reason"], result["official_success"]) == (
        "skipped", "stopped_by_user", None)
    assert result["steps"] == env.t == 2
    assert method.finished == 1


@pytest.mark.parametrize("reason, status, gripper, success, expected", [
    ("possession_loss_pending", "running", 1.0, False, True),
    ("release_confirmation_pending", "running", -1.0, False, True),
    ("grasp_evidence_unknown", "running", 0.5, False, True),
    ("possession_lost", "running", 1.0, False, False),
    ("held_motion_unconfirmed", "fallback_required", 1.0, False, False),
    ("possession_unknown", "running", None, False, False),
    ("possession_unknown", "running", 1.0, True, False),
])
def test_only_pending_observations_can_hold_the_current_gripper(reason, status, gripper, success, expected):
    from phase_mppi.evaluation.mppi_method import observation_hold

    controller = SimpleNamespace(order=("gripper", "dx", "dy", "dz", "drot_x", "drot_y", "drot_z"),
                                 low=(-1,) * 7, high=(1,) * 7)
    state = SimpleNamespace(controller=controller, official_success=success, gripper_command=gripper)
    output = SimpleNamespace(observation=state, decision=SimpleNamespace(status=status, reason=reason))
    action = observation_hold(output)
    if expected:
        np.testing.assert_array_equal(action, [gripper, 0, 0, 0, 0, 0, 0])
    else:
        assert action is None


@pytest.mark.parametrize("xy, height_ready, nonpenetrating, expected", [
    (0.02, True, True, True), (0.04, True, True, False),
    (0.02, False, True, False), (0.02, True, False, False),
])
def test_exhausted_release_opens_only_with_valid_live_placement(xy, height_ready, nonpenetrating, expected):
    from phase_mppi.evaluation.mppi_method import open_at_release_end

    controller = SimpleNamespace(order=("gripper", "dx", "dy", "dz", "drot_x", "drot_y", "drot_z"),
                                 low=(-1,) * 7, high=(1,) * 7)
    state = SimpleNamespace(controller=controller, official_success=False)
    metrics = dict(placement_height_ready=height_ready, placement_nonpenetrating=nonpenetrating,
                   placement_xy_error_m=xy, release_xy_limit_m=0.025)
    decision = SimpleNamespace(status="running", phase="RELEASE", guard_metrics=metrics)
    output = SimpleNamespace(observation=state, decision=decision, planning_reason="reference_horizon_exhausted")
    action = open_at_release_end(output)
    if expected:
        np.testing.assert_array_equal(action, [-1, 0, 0, 0, 0, 0, 0])
    else:
        assert action is None


@pytest.mark.parametrize("contact, xy_error, expected_dz", [
    (False, .01, 0.0), (True, .01, 0.1), (True, .03, 0.1), (False, .03, None),
])
def test_reference_tail_grasp_only_lifts_after_bilateral_contact(contact, xy_error, expected_dz):
    from phase_mppi.evaluation.mppi_method import finish_reference_phase

    controller = SimpleNamespace(order=("gripper", "dx", "dy", "dz", "drot_x", "drot_y", "drot_z"),
                                 low=(-1,) * 7, high=(1,) * 7,
                                 output_low=(-.05,) * 6, output_high=(.05,) * 6)
    pose = SimpleNamespace(xyz=(0, 0, 0))
    state = SimpleNamespace(controller=controller, official_success=False, ee_pose=pose)
    metrics = dict(grasp_xy_error_m=xy_error, grasp_xy_limit_m=.025, grasp_z_error_m=.01,
                   grasp_z_limit_m=.02, grasp_evidence=contact, verification_lift_m=.005)
    target = SimpleNamespace(xyz=(0, 0, .035))
    decision = SimpleNamespace(status="running", phase="GRASP", guard_metrics=metrics, target_pose=target)
    phase = SimpleNamespace(observation=state, decision=decision, planning_reason="reference_segment_unavailable")
    action, mode = finish_reference_phase(phase)
    if expected_dz is None:
        assert (action, mode) == (None, None)
        return
    np.testing.assert_allclose(action, [1, 0, 0, expected_dz, 0, 0, 0])
    assert mode == "grasp_close_after_reference"


@pytest.mark.parametrize("task, variant, phase, status, authorized, grip, use_pickup", [
    (5, "goal_only/x+0.05", "APPROACH", "running", True, -1, True),
    (5, "goal_only/x+0.05", "LIFT", "running", True, 1, True),
    (5, "goal_only/x+0.05", "LIFT", "running", True, -1, False),
    (5, "goal_only/x+0.05", "TRANSPORT", "running", True, 1, False),
    (5, "goal_only/x+0.05", "GRASP", "fallback_required", True, 1, False),
    (5, "goal_only/x+0.05", "GRASP", "running", False, 1, False),
    (5, "object_only/x+0.10", "GRASP", "running", True, 1, False),
    (0, "goal_only/x+0.05", "GRASP", "running", True, 1, False),
])
def test_task5_pickup_reuses_recorded_motion_until_live_handoff(task, variant, phase, status,
                                                               authorized, grip, use_pickup):
    from phase_mppi.evaluation.mppi_method import recorded_pickup_action

    controller = SimpleNamespace(order=("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"))
    state = SimpleNamespace(case=CaseKey(task, 2, 0, variant), controller=controller,
                            state_index=1, official_success=False)
    decision = SimpleNamespace(phase=phase, status=status, planning_allowed=authorized)
    reference = SimpleNamespace(controller=controller, actions=((0,) * 7, (.1, 0, 0, 0, 0, 0, grip)))
    result = recorded_pickup_action(SimpleNamespace(observation=state, decision=decision), reference)
    if use_pickup:
        np.testing.assert_array_equal(result, reference.actions[1])
    else:
        assert result is None


def test_reset_must_reproduce_the_manifest(fake_runtime):
    fake_runtime.hash = "other machine"
    fake_runtime.poses = {"bowl": (5e-8,) * 7}
    r = trial(FakeEnv(succeed_at=1), Scripted())
    assert (r["status"], r["reset_match"]) == ("success", "poses")
    fake_runtime.poses = {"bowl": (1e-6,) * 7}
    r = trial(FakeEnv(succeed_at=1), Scripted())
    assert (r["status"], r["reason"]) == ("setup_error", "reset_mismatch")
    fake_runtime.hash, fake_runtime.starts_successful = "h0", True
    assert trial(FakeEnv(), Scripted())["reason"] == "starts_successful"


def test_evaluate_runs_every_method_on_every_case_and_checks_the_variant_config(fake_runtime):
    manifest = SimpleNamespace(variant_config_sha256="x", row=lambda case: ROW)
    config = SimpleNamespace(episode_cap=4, reset_match_tolerance=1e-7, nominal_run_id="r")
    opened = []
    with pytest.raises(ValueError, match="froze the manifest"):
        runner.evaluate([Scripted()], [CaseKey(0, 0, 0)], manifest, config=config)
    env_class = type("Env", (FakeEnv,), dict(close=lambda self: None))
    a, b = Scripted(), Scripted()
    b.name = "other"
    variant_config = SimpleNamespace(config_sha256="x")
    cases = [CaseKey(0, 0, 0), CaseKey(1, 0, 0), CaseKey(0, 1, 0)]
    records = runner.evaluate([a, b], cases, manifest, config=config,
                              variant_config=variant_config,
                              open_env=lambda task: opened.append(task) or env_class(succeed_at=2))
    assert opened == [0, 1]
    assert [(r["method"], r["case"]["task_id"], r["case"]["init_state_idx"]) for r in records] == [
        ("scripted", 0, 0), ("other", 0, 0), ("scripted", 0, 1), ("other", 0, 1),
        ("scripted", 1, 0), ("other", 1, 0)]
    assert all(r["status"] == "success" for r in records)
    with pytest.raises(ValueError, match="unique"):
        runner.evaluate([a, a], cases, manifest, config=config, variant_config=variant_config,
                        open_env=lambda task: env_class())


def test_cli_registers_full_space_with_explicit_shared_settings(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("evaluate_cases", REPO / "scripts/evaluate_cases.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    output = tmp_path / "paired"
    args = ["--tasks", "0", "--inits", "0", "--variants", "coordinated_layout/x+0.10",
            "--methods", "phase_adaptive_mppi", "full_space_mppi", "--no-rgb",
            "--camera-free-worker", "--rollout-workers", "2", "--output", str(output)]

    def evaluate(methods, cases, manifest, **options):
        assert len(cases) == 1
        assert [method.full_space for method in methods] == [False, True]
        for method in methods:
            yield record(method=method.name, variant=cases[0].variant_id)

    monkeypatch.setattr(cli, "iter_evaluate", evaluate)
    for config_args in ([], ["--mppi-config", str(REPO / "configs/mppi/core.json")]):
        with pytest.raises(SystemExit) as error:
            cli.main([*args, *config_args])
        assert error.value.code == 2
        assert "six" in capsys.readouterr().err
        assert not output.exists()

    assert cli.main([*args, "--mppi-config", str(SIX_AXIS_CONFIG)]) == 0
    identity = json.loads((output / "run.json").read_text())
    methods = identity["methods"]
    adaptive, full = methods["phase_adaptive_mppi"], methods["full_space_mppi"]
    assert (adaptive["mask_mode"], full["mask_mode"]) == ("reduced", "full_arm")
    assert len(full["noise_std"]) == 6
    assert {k: v for k, v in adaptive.items() if k not in {"name", "mask_mode"}} == {
        k: v for k, v in full.items() if k not in {"name", "mask_mode"}
    }
    assert "src/phase_mppi/controllers/mppi.py" in identity["runtime"]["source_sha256"]
    assert [item["method"] for item in read_jsonl(output / "ledger.jsonl")] == list(methods)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["paired"][0]["paired_cases"] == 1


def test_elapsed_alignment_summary_groups_phase_occurrences():
    from phase_mppi.evaluation.mppi_method import summarize_alignment

    def row(step, phase, occurrence, entry, index, horizon, offset, warm=True):
        return dict(step=step, phase=phase, occurrence=occurrence, entry_index=entry,
                    entry_source="fsm_entry_time", segment=[1, 3], reference_index=index,
                    usable_horizon=horizon, planning_allowed=horizon > 0, warm_start_used=warm,
                    index_minus_progress_index=offset)

    steps = [row(0, "MOVE_ABOVE", 2, 0, 1, 2, 0, warm=False), row(1, "MOVE_ABOVE", 2, 0, 2, 1, 1),
             row(2, "MOVE_ABOVE", 2, 0, 3, 0, 2), row(3, "MOVE_ABOVE", 4, 3, 1, 2, -1, warm=False)]
    summary = summarize_alignment(steps)
    first, second = summary["occurrences"]
    assert (summary["steps"], summary["exhausted_steps"], summary["warm_start_steps"]) == (4, 1, 2)
    assert (first["steps"], first["first_reference_index"], first["last_reference_index"]) == (3, 1, 3)
    assert first["mean_index_minus_progress_index"] == 1.0
    assert first["max_abs_index_minus_progress_index"] == 2
    assert (second["occurrence"], second["first_step"], second["steps"]) == (4, 3, 1)
    assert summary["entry_sources"] == {"fsm_entry_time": 2}
