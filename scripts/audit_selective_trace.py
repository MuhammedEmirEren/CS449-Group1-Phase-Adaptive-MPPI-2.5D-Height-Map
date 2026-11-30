"""Recover physical phase boundaries and guard evidence from a saved MPPI trace."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.controllers.simulator import disable_candidate_cameras  # noqa: E402
from phase_mppi.environment.cases import read_world_state, reset_case  # noqa: E402
from phase_mppi.evaluation.ledger import load_evaluation_config, read_jsonl  # noqa: E402
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI  # noqa: E402
from phase_mppi.evaluation.runner import open_task_env  # noqa: E402
from phase_mppi.phases.contracts import plain  # noqa: E402
from phase_mppi.phases.guards import rotation_distance  # noqa: E402
from phase_mppi.phases.observations import rotation_matrix  # noqa: E402


def replay(row, trace, config_path):
    case = CaseKey(**row["case"])
    config = load_evaluation_config()
    method = PhaseAdaptiveMPPI(config.nominal_run_id, config_path=config_path,
                               allow_provisional=True, camera_free_worker=True)
    method.prepare(case)
    env = open_task_env(case.task_id, config.nominal_run_id)
    steps = []
    try:
        env._require_single_env()._ensure_env()
        disable_candidate_cameras(env)
        obs, world, _ = reset_case(env, case)
        # Build the same live observer and FSM. No planner or candidate rollout is used.
        method.start(env, case, world, obs)
        previous = action = time = None
        for index in range(len(trace["actions"]) + 1):
            if index:
                world = read_world_state(env, obs, case, world.reset_hash)
            state = method.observer.observe(env, world, index, action, time)
            decision = method.fsm.update(state, previous, method.reference)
            arm = np.asarray(state.ee_pose.xyz)
            bowl = np.asarray(state.object_poses_wxyz[state.roles["bowl"]])
            for key, value in (("ee_xyz", arm), ("ee_quat_xyzw", state.ee_pose.quat_xyzw),
                               ("bowl_pose_wxyz", env.object_pose(state.roles["bowl"])),
                               ("plate_pose_wxyz", env.object_pose(state.roles["plate"])),
                               ("gripper_qpos", state.gripper_qpos)):
                np.testing.assert_allclose(value, trace[key][index], atol=1e-8, rtol=0,
                                           err_msg=f"{key} at state {index}")
            recorded_phase = trace["action_phase"][index] if index < len(trace["actions"]) else None
            if recorded_phase is not None and decision.phase.value != recorded_phase:
                raise ValueError(f"phase replay mismatch at {index}: {decision.phase} vs {recorded_phase}")
            target = decision.target_pose
            bowl_rot = rotation_matrix(bowl[[4, 5, 6, 3]])
            ee_rot = rotation_matrix(state.ee_pose.quat_xyzw)
            cursor = decision.alignment.cursor
            next_action = None if recorded_phase is None else trace["actions"][index]
            steps.append(dict(
                step=index, phase=decision.phase.value, reason=decision.decision.reason,
                ee_xyz=arm.tolist(), ee_quat_xyzw=state.ee_pose.quat_xyzw,
                bowl_xyz=bowl[:3].tolist(), bowl_quat_wxyz=bowl[3:].tolist(),
                ee_in_bowl_m=((arm - bowl[:3]) @ bowl_rot).tolist(),
                ee_in_bowl_rotation=(bowl_rot.T @ ee_rot).tolist(),
                target_rotation_error_rad=None if target is None else rotation_distance(
                    ee_rot, rotation_matrix(target.quat_xyzw)),
                gripper_qpos=state.gripper_qpos, previous_gripper_command=state.gripper_command,
                metrics=plain(decision.decision.guard_metrics), cursor=cursor,
                action=None if next_action is None else next_action.tolist(),
                reference_action=method.reference.actions[cursor] if decision.alignment.usable_horizon else None,
                segment=decision.alignment.segment))
            if next_action is not None:
                obs, _, _, _, _ = env.step(next_action.copy())
                action, time, previous = next_action, state.time_s, decision
    finally:
        method.finish()
        env.close()
    return dict(case=row["case"], method=row["method"], status=row["status"], steps=steps,
                gating=row.get("selective", {}).get("phases", []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--mppi-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output file already exists")
    names = {"phase_adaptive_mppi", "selective_phase_adaptive_mppi"}
    rows = [row for row in read_jsonl(args.run / "ledger.jsonl")
            if row["case"]["task_id"] == args.task and row["variant_id"] == args.variant
            and row["method"] in names and row["status"] in ("success", "failure")]
    if len(rows) != 2 or {r["method"] for r in rows} != names or rows[0]["case"] != rows[1]["case"]:
        parser.error("expected one completed matched pair with this task and variant")
    reports = []
    for row in rows:
        case = row["case"]
        files = list((args.run / "traces" / row["method"]).glob(
            f"task{case['task_id']:02d}_init{case['init_state_idx']:03d}_seed{case['seed']}_*.npz"))
        stem = row["variant_id"].replace("/", "_")
        [path] = [path for path in files if path.stem.endswith(f"_{stem}")]
        with np.load(path, allow_pickle=False) as trace:
            reports.append(replay(row, trace, args.mppi_config))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(reports, stream, indent=2)


if __name__ == "__main__":
    main()
