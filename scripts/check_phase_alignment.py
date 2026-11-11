"""Self-alignment check: replay each strict reference against its own segments.

For every state the live FSM labels as a planning phase, the aligner receives only
that state's EE pose, the FSM's live target and its own memory (as online). The
cursor is compared with the actual action index t. Lag = cursor - t; a lead may
not exceed the configured look-ahead and the cursor stays inside the phase. This checks the
alignment arithmetic on real traces; it is not a shifted-scene or MPPI result.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.phases.alignment import AlignmentPolicy, PhaseAligner  # noqa: E402
from phase_mppi.phases.annotation import annotate_episode  # noqa: E402
from phase_mppi.phases.configuration import load_configuration  # noqa: E402
from phase_mppi.phases.contracts import (  # noqa: E402
    NominalReference, PhaseDecision, PhaseObservation, Pose,
)
from phase_mppi.vla.references import load_registered_reference  # noqa: E402

PLANNING = ("MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT", "PLACE", "RELEASE", "RETREAT")


def self_alignment(case, run_id, policy, use_profile=True):
    registered = load_registered_reference(REPO, run_id, case)
    reference = NominalReference.from_registered(registered)
    arrays = registered.trajectory.arrays
    annotation = annotate_episode(registered.source_path, reference_status="verified",
                                  alignment_policy=policy if use_profile else None)
    if annotation.reference_segments is None:
        return None
    aligner = PhaseAligner(policy, [annotation.reference_segments])
    memory, lags = {}, {}
    for record in annotation.records[:-1]:
        phase, t = record["phase"], record["state_index"]
        if (record["status"] != "running" or phase not in PLANNING or record["target_xyz"] is None
                or phase not in annotation.reference_segments.segments):
            memory = {}
            continue
        observation = PhaseObservation(
            case=case, reset_hash=annotation.provenance["reset_hash"], state_index=t,
            time_s=record["time_s"], controller=reference.controller,
            ee_pose=Pose(arrays["ee_xyz"][t], arrays["ee_quat_xyzw"][t]),
            object_poses_wxyz={"bowl": (0, 0, 0, 1, 0, 0, 0), "plate": (0, 0, 0, 1, 0, 0, 0)},
            roles={"bowl": "bowl", "plate": "plate"}, official_success=False)
        decision = PhaseDecision(phase=phase, status="running", reason="replayed FSM label",
                                 target_pose=Pose(record["target_xyz"], (0, 0, 0, 1)))
        result = aligner(observation, decision, reference, memory)
        memory = result.next_memory
        lags.setdefault(phase, []).append(int(result.cursor - t))
    return lags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    policy = AlignmentPolicy.from_config(load_configuration(REPO / "configs/phases")
                                         .components["alignment"])
    index = json.loads((REPO / "data/manifests" / args.run_id / "reference_index.json")
                       .read_text(encoding="utf-8"))
    report = dict(policy_version=policy.version, run_id=args.run_id, cases={})
    for mode in ("reference_profile", "linear"):
        pooled = {}
        for entry in index["references"]:
            case = CaseKey(**entry["case"])
            if entry["validation_status"] != "verified":
                continue
            lags = self_alignment(case, args.run_id, policy, mode == "reference_profile")
            if lags is None:
                continue
            for phase, values in lags.items():
                pooled.setdefault(phase, []).extend(values)
        report[mode] = {phase: dict(states=len(v), median_lag=float(np.median(v)),
                                    min_lag=int(min(v)), max_lag=int(max(v)),
                                    exact_fraction=float(np.mean(np.asarray(v) == 0)))
                        for phase, v in pooled.items()}
    del report["cases"]
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
    # A lead within the phase is bounded look-ahead; more than the configured
    # per-update advance would indicate a jump and fails the check.
    leads = [p for m in ("reference_profile", "linear") for p, s in report[m].items()
             if s["max_lag"] > policy.max_cursor_advance_steps]
    return 1 if leads else 0


if __name__ == "__main__":
    raise SystemExit(main())
