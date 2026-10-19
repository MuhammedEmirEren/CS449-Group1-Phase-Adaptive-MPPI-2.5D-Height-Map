"""Explicit verified/provisional nominal references for MPPI development."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.dataset import file_hash, read_json, write_json
from phase_mppi.vla.trajectory import load_nominal, load_trajectory


@dataclass(frozen=True)
class MPPIReference:
    trajectory: object
    source_path: Path
    validation_status: str
    authorization: dict | None = None

    @property
    def actions(self):
        actions = self.trajectory.arrays["actions"].view()
        actions.setflags(write=False)
        return actions

    @property
    def benchmark_eligible(self):
        return self.validation_status == "verified"

    def diagnostics(self):
        return dict(case=self.trajectory.metadata["case"], source_path=str(self.source_path),
                    action_count=len(self.actions), validation_status=self.validation_status,
                    benchmark_eligible=self.benchmark_eligible,
                    requires_live_rollout_preflight=True,
                    original_replay_passed=self.validation_status == "verified",
                    reason=self.authorization.get("reason") if self.authorization else None)


def provisional_evidence(trace, replay):
    """Allow only original successes whose recorded non-object replay checks passed."""
    if (trace.metadata["status"] != "complete" or not trace.metadata["success"]
            or trace.metadata["case"]["variant_id"] != "nominal"):
        raise ValueError("provisional MPPI use still requires a complete original nominal success")
    if replay.get("passed") is not False:
        raise ValueError("provisional authorization applies to an explicitly failed strict replay")
    if replay.get("trajectory_sha256") != trace.metadata["trajectory_sha256"]:
        raise ValueError("replay belongs to a different trajectory")
    for field in ("actions_equal", "official_success", "termination_matches", "success_matches"):
        if replay.get(field) is not True:
            raise ValueError(f"cannot authorize provisional reference: {field} failed")
    initial_atol = replay.get("initial_atol", float("nan"))
    ee_atol = replay.get("ee_coordinate_atol", float("nan"))
    if not (0 < initial_atol <= 1e-7 and 0 < ee_atol <= 0.003):
        raise ValueError("unexpected replay tolerances")
    initial = replay.get("initial_errors", {})
    expected = {"sim_state", "ee_xyz", "ee_quat_xyzw", "proprio", "object_poses_wxyz"}
    if set(initial) != expected or any(not np.isfinite(v) or v < 0 for v in initial.values()):
        raise ValueError("incomplete/nonfinite initial replay errors")
    if any(value > initial_atol for name, value in initial.items() if name != "object_poses_wxyz"):
        raise ValueError("a non-object initial replay check failed")
    if initial["object_poses_wxyz"] <= initial_atol:
        raise ValueError("no documented initial object-pose failure to authorize")
    for name, tolerance in (("max_sim_state_error", initial_atol),
                            ("max_coordinate_error_m", ee_atol)):
        value = replay.get(name, float("nan"))
        if not np.isfinite(value) or not 0 <= value <= tolerance:
            raise ValueError(f"cannot authorize provisional reference: {name}")
    return dict(original_success=True, replay_official_success=True,
                identical_actions=True, matching_termination=True,
                initial_errors=initial, max_sim_state_error=replay["max_sim_state_error"],
                max_coordinate_error_m=replay["max_coordinate_error_m"],
                independent_initial_camera_result="not separately recorded by original replay checker")


def load_mppi_reference(episode, *, provisional_authorization=None):
    """Default to strict verified references; an explicit bound opt-in enables development use."""
    episode = Path(episode).resolve()
    if provisional_authorization is None:
        return MPPIReference(load_nominal(episode), episode, "verified")
    authorization = read_json(provisional_authorization)
    trace = load_trajectory(episode)
    replay_path = episode / "replay.json"
    if (authorization.get("schema_version") != 1
            or authorization.get("allowed_usage") != "mppi_development"
            or authorization.get("benchmark_eligible") is not False
            or authorization.get("requires_live_rollout_preflight") is not True):
        raise ValueError("invalid provisional authorization scope")
    if (authorization.get("case") != trace.metadata["case"]
            or authorization.get("trajectory_sha256") != trace.metadata["trajectory_sha256"]
            or authorization.get("replay_sha256") != file_hash(replay_path)):
        raise ValueError("provisional authorization does not match this case and exact evidence")
    provisional_evidence(trace, read_json(replay_path))
    return MPPIReference(trace, episode, "provisional", authorization)


def load_registered_reference(repo_root, run_id, case: CaseKey, *, allow_provisional=False):
    """Resolve the exact task/init/seed from a versioned reference index, without cross-init fallback."""
    repo_root = Path(repo_root).resolve()
    if not run_id or Path(run_id).name != run_id or "/" in run_id or "\\" in run_id:
        raise ValueError("run_id must be a single directory name")
    index = read_json(repo_root / "data/manifests" / run_id / "reference_index.json")
    rows = [r for r in index["references"] if r["case"] == case.to_dict()]
    if len(rows) != 1:
        raise ValueError("case is missing or duplicated in the reference index")
    row = rows[0]

    def resolve(relative):
        path = (repo_root / relative).resolve()
        if not path.is_relative_to(repo_root):
            raise ValueError("reference path escapes the repository")
        return path

    episode = resolve(row["episode_path"])
    if row["validation_status"] == "verified":
        return load_mppi_reference(episode)
    if row["validation_status"] == "provisional" and allow_provisional:
        return load_mppi_reference(episode, provisional_authorization=resolve(
            row["provisional_authorization"]))
    raise ValueError(f"case is {row['validation_status']}; provisional use requires explicit opt-in")


def authorize_development_reference(repo_root, run_id, case: CaseKey, *, reason):
    """Write a new development-only decision; leave raw replay reports and success labels intact."""
    if not reason.strip():
        raise ValueError("a documented reason is required")
    if not run_id or Path(run_id).name != run_id or "/" in run_id or "\\" in run_id:
        raise ValueError("run_id must be a single directory name")
    repo_root = Path(repo_root).resolve()
    manifest = repo_root / "data/manifests" / run_id
    index = read_json(manifest / "reference_index.json")
    rows = [r for r in index["references"] if r["case"] == case.to_dict()]
    if len(rows) != 1 or rows[0]["validation_status"] != "unavailable":
        raise ValueError("case must be a unique unavailable reference before authorization")
    row = rows[0]
    episode = (repo_root / row["episode_path"]).resolve()
    if not episode.is_relative_to(repo_root):
        raise ValueError("episode path escapes the repository")
    trace = load_trajectory(episode)
    replay_path = episode / "replay.json"
    evidence = provisional_evidence(trace, read_json(replay_path))
    authorization = dict(schema_version=1, case=case.to_dict(), allowed_usage="mppi_development",
                         benchmark_eligible=False, strict_replay_verified=False,
                         requires_live_rollout_preflight=True, reason=reason, evidence=evidence,
                         trajectory_sha256=trace.metadata["trajectory_sha256"],
                         replay_sha256=file_hash(replay_path),
                         source_archive_sha256=read_json(manifest / "archive.json")["archive_sha256"],
                         limitations=["Initial object-pose consistency did not pass the strict gate.",
                                      "Read live current object/goal poses for FSM and map targets.",
                                      "Actual candidate rollout isolation must be verified separately.",
                                      "Do not count this reference as strictly replay-verified."])
    authorization_path = manifest / f"{case.slug}_provisional.json"
    if authorization_path.exists():
        raise FileExistsError(authorization_path)
    write_json(authorization_path, authorization)
    row["validation_status"] = "provisional"
    row["provisional_authorization"] = authorization_path.relative_to(repo_root).as_posix()
    write_json(manifest / "reference_index.json", index)
    availability = dict(
        verified_cases=sum(r["validation_status"] == "verified" for r in index["references"]),
        provisional_cases=sum(r["validation_status"] == "provisional" for r in index["references"]),
        unavailable_cases=sum(r["validation_status"] == "unavailable" for r in index["references"]),
        development_tasks_covered=sorted({r["case"]["task_id"] for r in index["references"]
                                          if r["validation_status"] in ("verified", "provisional")}),
        note="Development availability includes explicit provisional opt-ins; original coverage is unchanged.")
    write_json(manifest / "reference_availability.json", availability)
    return authorization_path
