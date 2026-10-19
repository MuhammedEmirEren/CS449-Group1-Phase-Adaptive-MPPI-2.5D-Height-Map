"""Model-free, pickle-free nominal trajectory persistence and validation."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phase_mppi.common.contracts import CaseKey

SCHEMA_VERSION = 1
STATE_FIELDS = (
    "ee_xyz", "ee_quat_xyzw", "joint_pos", "joint_vel", "gripper_qpos", "gripper_qvel",
    "proprio", "object_poses_wxyz", "time_s", "success", "sim_state", "grasped",
    "contact_count",
)
ACTION_FIELDS = ("actions", "raw_actions", "chunk_id", "chunk_cursor", "inference_seconds")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Trajectory:
    arrays: dict
    metadata: dict

    def validate(self):
        if self.metadata.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported trajectory schema")
        CaseKey(**self.metadata["case"])
        missing = set(STATE_FIELDS + ACTION_FIELDS) - self.arrays.keys()
        if missing:
            raise ValueError(f"missing arrays: {sorted(missing)}")
        actions = self.arrays["actions"]
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError("actions must have shape (T,7)")
        t = len(actions)
        for name, value in self.arrays.items():
            if value.dtype.kind not in "biuf" or not np.all(np.isfinite(value)):
                raise ValueError(f"non-numeric/nonfinite array: {name}")
        for name in STATE_FIELDS:
            if self.arrays[name].ndim < 1 or len(self.arrays[name]) != t + 1:
                raise ValueError(f"state/action alignment error: {name}")
        for name in ACTION_FIELDS:
            if self.arrays[name].ndim < 1 or len(self.arrays[name]) != t:
                raise ValueError(f"action alignment error: {name}")
        shapes = {"raw_actions": (t, 7), "ee_xyz": (t + 1, 3),
                  "ee_quat_xyzw": (t + 1, 4), "proprio": (t + 1, 8),
                  "joint_pos": (t + 1, 7), "joint_vel": (t + 1, 7),
                  "gripper_qpos": (t + 1, 2), "gripper_qvel": (t + 1, 2),
                  "object_poses_wxyz": (t + 1, len(self.metadata["object_names"]), 7)}
        for name, shape in shapes.items():
            if self.arrays[name].shape != shape:
                raise ValueError(f"invalid {name} shape: {self.arrays[name].shape}")
        for name, quats in (("ee", self.arrays["ee_quat_xyzw"]),
                            ("objects", self.arrays["object_poses_wxyz"][..., 3:])):
            if not np.allclose(np.linalg.norm(quats, axis=-1), 1, rtol=0, atol=1e-3):
                raise ValueError(f"invalid {name} quaternion norms")
        if self.arrays["sim_state"].ndim != 2 or self.arrays["sim_state"].shape[1] < 1:
            raise ValueError("sim_state must be a nonempty vector per state")
        for name in ("time_s", "success", "grasped", "contact_count"):
            if self.arrays[name].shape != (t + 1,):
                raise ValueError(f"{name} must be one-dimensional")
        for name in ("chunk_id", "chunk_cursor", "inference_seconds"):
            if self.arrays[name].shape != (t,):
                raise ValueError(f"{name} must be one-dimensional")
        for name in ("agent_frames", "wrist_frames"):
            if name in self.arrays and (len(self.arrays[name]) != t + 1
                                        or self.arrays[name].shape[-1] != 3):
                raise ValueError(f"camera alignment error: {name}")
        if np.any(np.diff(self.arrays["time_s"]) < 0):
            raise ValueError("simulation time must be monotonic")
        if np.any(self.arrays["inference_seconds"] < 0):
            raise ValueError("inference latency must be nonnegative")
        for name in ("chunk_id", "chunk_cursor"):
            values = self.arrays[name]
            if np.any(values != np.floor(values)) or np.any(values < 0):
                raise ValueError(f"invalid chunk indices: {name}")
        if np.any(self.arrays["chunk_cursor"] >= 8):
            raise ValueError("chunk_cursor must be 0-7")
        low = np.asarray(self.metadata["action_metadata"]["low"], dtype=float)
        high = np.asarray(self.metadata["action_metadata"]["high"], dtype=float)
        if (low.shape != (7,) or high.shape != (7,) or not np.all(np.isfinite(low))
                or not np.all(np.isfinite(high)) or np.any(low > high)):
            raise ValueError("invalid action bounds")
        if np.any(actions < low - 1e-6) or np.any(actions > high + 1e-6):
            raise ValueError("executable action outside saved bounds")
        if bool(np.any(self.arrays["success"])) != bool(self.metadata["success"]):
            raise ValueError("success metadata disagrees with official trace flags")
        return self


def save_trajectory(path, arrays, metadata):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    metadata = {**metadata, "schema_version": SCHEMA_VERSION}
    trace = Trajectory({key: np.asarray(value) for key, value in arrays.items()}, metadata)
    trace.validate()
    np.savez_compressed(path / "trajectory.npz", **trace.arrays)
    metadata["trajectory_sha256"] = sha256_file(path / "trajectory.npz")
    (path / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return trace


def load_trajectory(path):
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("trajectory_sha256") != sha256_file(path / "trajectory.npz"):
        raise ValueError("trajectory checksum mismatch")
    for name, expected in metadata.get("artifact_sha256", {}).items():
        file_path = (path / name).resolve()
        if not file_path.is_relative_to(path.resolve()) or sha256_file(file_path) != expected:
            raise ValueError(f"artifact checksum mismatch: {name}")
    with np.load(path / "trajectory.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    trace = Trajectory(arrays, metadata).validate()
    archive = metadata.get("scene_archive")
    if metadata.get("status") == "complete" and metadata.get("full_scene_data_requested"):
        if archive is None or archive["state_count"] != len(arrays["actions"]) + 1:
            raise ValueError("full scene archive is incomplete")
    return trace


def load_nominal(path):
    trace = load_trajectory(path)
    if (trace.metadata.get("status") != "complete" or not trace.metadata["success"]
            or trace.metadata["case"]["variant_id"] != "nominal"):
        raise ValueError("a complete successful nominal episode is required")
    report = json.loads((Path(path) / "replay.json").read_text(encoding="utf-8"))
    if (not report.get("passed")
            or report.get("trajectory_sha256") != trace.metadata["trajectory_sha256"]):
        raise ValueError("nominal replay has not passed for this exact trace")
    return trace

