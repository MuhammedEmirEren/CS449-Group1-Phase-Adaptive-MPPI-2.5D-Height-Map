"""Check MPPI against real cached actions/maps using an explicitly kinematic predictor.

This checks interfaces and arithmetic. The diagnostic phase/target are fixtures;
no live scene is shifted, no grasp is simulated and no task outcome is measured.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.controllers import MPPI, RolloutBatch, load_config  # noqa: E402
from phase_mppi.heightmaps import ArchiveScenes, build_map  # noqa: E402
from phase_mppi.phases import (  # noqa: E402
    AlignmentResult, FSM, NominalReference, PhaseComponents, PhaseDecision, PhaseObservation, Pose,
)
from phase_mppi.phases.contracts import content_hash  # noqa: E402
from phase_mppi.vla.references import load_registered_reference  # noqa: E402


class KinematicDiagnostic:
    """Integrate scaled OSC pose deltas; finger opening stays fixed, no contact dynamics."""

    def __call__(self, state, actions):
        order = state.controller.order
        ids = [order.index(name) for name in ("dx", "dy", "dz", "drot_x", "drot_y", "drot_z")]
        low, high = np.array(state.controller.low)[ids], np.array(state.controller.high)[ids]
        out_low, out_high = np.array(state.controller.output_low), np.array(state.controller.output_high)
        delta = out_low + (actions[:, :, ids] - low) / (high-low) * (out_high-out_low)
        positions = np.array(state.ee_pose.xyz) + np.cumsum(delta[:, :, :3], axis=1)
        q = np.broadcast_to(state.ee_pose.quat_xyzw, (len(actions), 4)).copy()
        rotations = np.empty(actions.shape[:2] + (4,))
        for step in range(actions.shape[1]):
            r = delta[:, step, 3:]
            angle = np.linalg.norm(r, axis=1, keepdims=True)
            v, w = r * (.5*np.sinc(angle/(2*np.pi))), np.cos(angle/2)
            q = np.c_[w*q[:, :3]+q[:, 3:]*v+np.cross(v, q[:, :3]),
                      w*q[:, 3:]-np.sum(v*q[:, :3], axis=1, keepdims=True)]
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            rotations[:, step] = q
        return RolloutBatch(positions, "surrogate", rotations, state.gripper_qpos)


def check(task_id=0, init=0, *, allow_provisional=False):
    registered = load_registered_reference(REPO, "20261019T210917210892Z",
        CaseKey(task_id, init, 0), allow_provisional=allow_provisional)
    reference = NominalReference.from_registered(registered)
    arrays, metadata = registered.trajectory.arrays, registered.trajectory.metadata
    scenes = ArchiveScenes(registered.source_path)
    state = PhaseObservation(case=reference.case,
        reset_hash=content_hash((reference.case, reference.trajectory_sha256, "diagnostic_state0")),
        state_index=0, time_s=float(arrays["time_s"][0]), controller=reference.controller,
        ee_pose=Pose(arrays["ee_xyz"][0], arrays["ee_quat_xyzw"][0]),
        object_poses_wxyz=dict(zip(metadata["object_names"], arrays["object_poses_wxyz"][0])),
        roles=metadata["scene_roles"], official_success=False,
        gripper_qpos=arrays["gripper_qpos"][0], grasped=bool(arrays["grasped"][0]))
    target = Pose(np.array(state.ee_pose.xyz)+(.05, 0, 0), state.ee_pose.quat_xyzw)
    # Explicit test fixture for the future alignment/mask provider, confined to this diagnostic.
    def advance(obs, memory):
        return PhaseDecision(phase="MOVE_ABOVE", status="running", reason="diagnostic fixture",
                             target_pose=target)

    def align(obs, decision, ref, memory):
        return AlignmentResult(segment=(0, len(ref.actions)), cursor=0, progress=0,
                               usable_horizon=len(ref.actions), reason="diagnostic fixture")

    parts = PhaseComponents(advance, align,
        lambda obs, decision: tuple(int(name in ("dx", "dy")) for name in obs.controller.order),
        "mppi-contract-diagnostic", "1")
    phase = FSM(parts, content_hash("diagnostic_phase_v1"),
                allow_provisional=allow_provisional).update(state, None, reference)
    height_map = build_map(scenes.at(0), scenes.task)
    controller = MPPI(KinematicDiagnostic(), load_config(), allow_provisional=allow_provisional)
    action, report = controller.act(state, reference, phase, height_map)
    protected = [i for i, name in enumerate(state.controller.order) if name not in ("dx", "dy")]
    preserved = bool(np.array_equal(action[protected], np.array(reference.actions[0])[protected]))
    if not preserved:
        raise AssertionError("diagnostic changed a protected nominal coordinate")
    return dict(purpose="recorded_reference_map_contract_check", backend="surrogate",
        phase_source="diagnostic fixture; no detected phase labels",
        target_source="EE + 0.05 m world X; no scene variation", official_success=None,
        original_recording_success=metadata["success"], protected_coordinates_preserved=preserved,
        action=action.tolist(), diagnostics=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, default=0, choices=range(10))
    parser.add_argument("--init", type=int, default=0)
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        output = args.output.resolve()
        if (not output.is_relative_to(REPO / "outputs") or output.exists()):
            parser.error("--output must be a new directory under this repository's outputs/")
        output.mkdir(parents=True)
    report = check(args.task, args.init, allow_provisional=args.allow_provisional)
    if args.output is not None:
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")
    diagnostics = report["diagnostics"]
    print(json.dumps(dict(task=args.task, init=args.init, status=diagnostics["status"],
        backend=report["backend"], samples=diagnostics["samples"], horizon=diagnostics["horizon"],
        simulator_steps=diagnostics["simulator_steps"], surrogate_steps=diagnostics["surrogate_steps"],
        protected_coordinates_preserved=report["protected_coordinates_preserved"],
        official_success=None, summary=None if args.output is None else str(output / "summary.json")),
        indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
