"""The prediction backend boundary; importing the controller needs only NumPy.

A backend is a callable ``rollout(observation, actions[K,H,7]) -> RolloutBatch``.
Positions/orientations describe the H states AFTER the H actions. Short terminal
trajectories repeat their last observation in the array, with the actual length
recorded separately. An unsuccessful terminal/collision is marked failed.

The simulator driver owns private state, full snapshot restoration, RNG isolation
and candidate-order validation. Merely setting backend='mujoco' proves none of
these. The controller deliberately never steps an environment itself.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RolloutBatch:
    ee_xyz: np.ndarray
    backend: str  # 'mujoco' or 'surrogate'; counts are reported separately
    ee_quat_xyzw: np.ndarray | None = None
    gripper_qpos: np.ndarray | None = None
    lengths: np.ndarray | None = None
    failed: np.ndarray | None = None
    exact_collision_checked: np.ndarray | None = None
    probe_contact: np.ndarray | None = None
    probe_possession: np.ndarray | None = None
    probe_success: np.ndarray | None = None
    worker_elapsed_s: tuple = ()

    def __post_init__(self):
        xyz = np.asarray(self.ee_xyz, dtype=float)
        if xyz.ndim != 3 or xyz.shape[-1] != 3 or min(xyz.shape[:2]) < 1:
            raise ValueError("rollouts require ee_xyz with shape (K,H,3)")
        if self.backend not in ("mujoco", "surrogate"):
            raise ValueError("backend must identify mujoco or surrogate predictions")
        k, h = xyz.shape[:2]
        arrays = dict(ee_xyz=xyz)
        for name, width in (("ee_quat_xyzw", 4), ("gripper_qpos", 2)):
            value = getattr(self, name)
            if value is not None:
                arrays[name] = np.broadcast_to(np.asarray(value, dtype=float), (k, h, width))
        lengths = np.full(k, h) if self.lengths is None else np.asarray(self.lengths)
        if (lengths.shape != (k,) or lengths.dtype.kind not in "iu"
                or np.any(lengths < 0) or np.any(lengths > h)):
            raise ValueError("lengths must be integer executed-step counts in [0,H]")
        arrays["lengths"] = lengths
        for name in ("failed", "exact_collision_checked"):
            value = getattr(self, name)
            value = np.zeros(k, dtype=bool) if value is None else np.asarray(value)
            if value.shape != (k,) or value.dtype.kind != "b":
                raise ValueError(f"{name} must be a K-element boolean array")
            arrays[name] = value
        for name in ("probe_contact", "probe_possession", "probe_success"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value)
                if value.shape != (k, h) or value.dtype.kind != "b":
                    raise ValueError(f"{name} must be a (K,H) boolean array")
                arrays[name] = value
        for name, value in arrays.items():
            value = np.array(value, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @classmethod
    def join(cls, batches):
        """Combine ordered predictions, keeping evidence present in every chunk."""
        names = ("ee_xyz", "ee_quat_xyzw", "gripper_qpos", "lengths", "failed",
                 "exact_collision_checked", "probe_contact", "probe_possession", "probe_success")
        arrays = {}
        for name in names:
            chunks = [getattr(batch, name) for batch in batches]
            if all(chunk is not None for chunk in chunks):
                arrays[name] = np.concatenate(chunks)
        elapsed = tuple(item for batch in batches for item in batch.worker_elapsed_s)
        return cls(backend=batches[0].backend, worker_elapsed_s=elapsed, **arrays)

    def finite_candidates(self):
        valid = (self.lengths > 0) & ~self.failed
        for value in (self.ee_xyz, self.ee_quat_xyzw, self.gripper_qpos):
            if value is not None:
                valid &= np.all(np.isfinite(value), axis=(1, 2))
        if self.ee_quat_xyzw is not None:
            valid &= np.all(np.abs(np.linalg.norm(self.ee_quat_xyzw, axis=-1) - 1) < 1e-3,
                            axis=1)
        return valid
