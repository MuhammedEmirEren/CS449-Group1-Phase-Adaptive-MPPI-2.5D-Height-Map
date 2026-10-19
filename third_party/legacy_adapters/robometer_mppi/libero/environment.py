from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


class LiberoDependencyError(RuntimeError):
    """Raised when the optional LIBERO/LeRobot runtime is unavailable."""


@dataclass(frozen=True)
class LiberoTaskConfig:
    """Configuration for one reproducible LIBERO task environment."""

    suite: str = "libero_object"
    task_id: int = 0
    seed: int = 0
    image_height: int = 128
    image_width: int = 128
    fps: int = 20
    hard_reset: bool = False
    agent_camera_key: str = "image"
    wrist_camera_key: str = "image2"
    rotate_images_180: bool = True

    def __post_init__(self) -> None:
        suite = self.suite.strip()
        if not suite:
            raise ValueError("suite must be a non-empty string")
        if self.task_id < 0:
            raise ValueError("task_id must be non-negative")
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError("image dimensions must be positive")
        if self.fps <= 0:
            raise ValueError("fps must be positive")
        if not self.agent_camera_key.strip() or not self.wrist_camera_key.strip():
            raise ValueError("camera keys must be non-empty strings")
        object.__setattr__(self, "suite", suite)


class LiberoEnvironment:
    """Single-environment adapter over LeRobot's original-LIBERO wrapper.

    LeRobot is imported only when :meth:`open` is called. This keeps the core
    package and its local unit tests independent of MuJoCo and LIBERO.
    """

    def __init__(self, config: LiberoTaskConfig) -> None:
        self.config = config
        self._vector_env: Any | None = None
        self._single_env: Any | None = None

    @property
    def is_open(self) -> bool:
        return self._single_env is not None

    def open(self) -> LiberoEnvironment:
        if self.is_open:
            return self

        try:
            from lerobot.envs.configs import LiberoEnv as LeRobotLiberoConfig
        except (ImportError, ModuleNotFoundError) as error:
            raise LiberoDependencyError(
                "Could not import LeRobot's LIBERO environment. Install the pinned "
                "dependency with `pip install 'lerobot[libero]==0.6.1'`. If LeRobot "
                "is already installed, one of its transitive dependencies is inconsistent. "
                f"Original error: {type(error).__name__}: {error}"
            ) from error

        env_config = LeRobotLiberoConfig(
            task=self.config.suite,
            task_ids=[self.config.task_id],
            fps=self.config.fps,
            obs_type="pixels_agent_pos",
            observation_height=self.config.image_height,
            observation_width=self.config.image_width,
            init_states=True,
            hard_reset=self.config.hard_reset,
        )
        envs = env_config.create_envs(n_envs=1, use_async_envs=False)

        try:
            vector_env = envs[self.config.suite][self.config.task_id]
            single_envs = vector_env.envs
            if len(single_envs) != 1:
                raise RuntimeError(
                    f"expected exactly one LIBERO environment, found {len(single_envs)}"
                )
            single_env = single_envs[0]
        except Exception:
            for suite_envs in envs.values():
                for created_env in suite_envs.values():
                    created_env.close()
            raise

        self._vector_env = vector_env
        self._single_env = single_env
        return self

    def reset(self, seed: int | None = None) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        environment = self._require_single_env()
        observation, info = environment.reset(
            seed=self.config.seed if seed is None else seed
        )
        return self._require_mapping(observation, "observation"), self._require_mapping(
            info, "info"
        )

    def step(
        self, action: NDArray[np.floating[Any]] | list[float] | tuple[float, ...]
    ) -> tuple[Mapping[str, Any], float, bool, bool, Mapping[str, Any]]:
        environment = self._require_single_env()
        action_array = np.asarray(action, dtype=np.float32)
        expected_shape = tuple(environment.action_space.shape)
        if action_array.shape != expected_shape:
            raise ValueError(f"action must have shape {expected_shape}, got {action_array.shape}")
        if not np.all(np.isfinite(action_array)):
            raise ValueError("action must contain only finite values")

        low = np.asarray(environment.action_space.low, dtype=np.float32)
        high = np.asarray(environment.action_space.high, dtype=np.float32)
        if np.any(action_array < low) or np.any(action_array > high):
            raise ValueError("action is outside the LIBERO action-space bounds")

        observation, reward, terminated, truncated, info = environment.step(action_array)
        return (
            self._require_mapping(observation, "observation"),
            float(reward),
            bool(terminated),
            bool(truncated),
            self._require_mapping(info, "info"),
        )

    @property
    def task_description(self) -> str:
        description = getattr(self._require_single_env(), "task_description", None)
        if not isinstance(description, str) or not description.strip():
            raise RuntimeError("LIBERO did not provide a task description")
        return description

    @property
    def action_low(self) -> NDArray[np.float64]:
        action_space = self._require_single_env().action_space
        return np.asarray(action_space.low, dtype=np.float64).copy()

    @property
    def action_high(self) -> NDArray[np.float64]:
        action_space = self._require_single_env().action_space
        return np.asarray(action_space.high, dtype=np.float64).copy()

    def agent_frame(self, observation: Mapping[str, Any]) -> NDArray[np.uint8]:
        return self.camera_frame(observation, self.config.agent_camera_key)

    def restrict_rollout_camera(self, camera_key: str) -> list[str]:
        """Disable unused camera sensors in a private candidate worker only.

        Keep the LeRobot formatter consistent with the remaining observations.
        Do not call on the live environment: OpenVLA needs both cameras there.
        """
        wrapper = self._require_single_env()
        names = list(wrapper.camera_name)
        mapping = wrapper.camera_name_mapping
        kept = [name for name in names if mapping.get(name) == camera_key]
        if len(kept) != 1:
            raise RuntimeError(f"Cannot resolve rollout camera {camera_key!r}")
        backend = self._get_robosuite_environment()
        disabled = [name for name in names if name not in kept]
        for name in disabled:
            if name not in backend._observables:
                raise RuntimeError(f"Missing camera observable {name!r}")
        for name in disabled:
            backend.modify_observable(name, "enabled", False)
            backend.modify_observable(name, "active", False)
        wrapper.camera_name = kept
        return disabled

    def wrist_frame(self, observation: Mapping[str, Any]) -> NDArray[np.uint8]:
        return self.camera_frame(observation, self.config.wrist_camera_key)

    def proprioception(self, observation: Mapping[str, Any]) -> NDArray[np.float64]:
        """Build the 8-D LIBERO proprioceptive vector expected by OpenVLA-OFT."""

        robot_state = observation.get("robot_state")
        if not isinstance(robot_state, Mapping):
            raise ValueError("observation must contain a `robot_state` mapping")
        eef = robot_state.get("eef")
        gripper = robot_state.get("gripper")
        if not isinstance(eef, Mapping) or not isinstance(gripper, Mapping):
            raise ValueError("robot_state must contain `eef` and `gripper` mappings")

        position = np.asarray(eef.get("pos"), dtype=np.float64)
        quaternion = np.asarray(eef.get("quat"), dtype=np.float64)
        gripper_position = np.asarray(gripper.get("qpos"), dtype=np.float64)
        if position.shape != (3,):
            raise ValueError(f"end-effector position must have shape (3,), got {position.shape}")
        if quaternion.shape != (4,):
            raise ValueError(
                f"end-effector quaternion must have shape (4,), got {quaternion.shape}"
            )
        if gripper_position.shape != (2,):
            raise ValueError(
                f"gripper position must have shape (2,), got {gripper_position.shape}"
            )
        if not all(
            np.all(np.isfinite(value))
            for value in (position, quaternion, gripper_position)
        ):
            raise ValueError("robot proprioception must contain only finite values")

        axis_angle = self._quaternion_to_axis_angle(quaternion)
        return np.concatenate((position, axis_angle, gripper_position))

    def object_pose(self, object_name: str) -> NDArray[np.float64]:
        """Return one movable object's MuJoCo free-joint pose as xyz + quaternion."""

        _, joint_name, simulation = self._resolve_free_object_joint(object_name)
        pose = np.asarray(simulation.data.get_joint_qpos(joint_name), dtype=np.float64)
        if pose.shape != (7,) or not np.all(np.isfinite(pose)):
            raise RuntimeError(
                f"object {object_name!r} does not expose a finite 7-D free-joint pose"
            )
        return pose.copy()

    def set_object_pose(
        self,
        object_name: str,
        pose: NDArray[np.floating[Any]] | list[float] | tuple[float, ...],
    ) -> dict[str, Any]:
        """Set one movable object's pose, zero its velocity, and refresh observations."""

        robosuite_environment, joint_name, simulation = self._resolve_free_object_joint(
            object_name
        )
        pose_array = np.asarray(pose, dtype=np.float64)
        if pose_array.shape != (7,) or not np.all(np.isfinite(pose_array)):
            raise ValueError("object pose must be a finite 7-vector")
        quaternion_norm = float(np.linalg.norm(pose_array[3:]))
        if not np.isclose(quaternion_norm, 1.0, atol=1e-5):
            raise ValueError("object pose quaternion must have unit norm")

        simulation.data.set_joint_qpos(joint_name, pose_array.copy())
        joint_velocity = np.asarray(
            simulation.data.get_joint_qvel(joint_name), dtype=np.float64
        )
        simulation.data.set_joint_qvel(joint_name, np.zeros_like(joint_velocity))
        simulation.forward()

        observation_getter = getattr(robosuite_environment, "_get_observations", None)
        if not callable(observation_getter):
            raise RuntimeError("LIBERO backend does not provide _get_observations()")
        raw_observation = observation_getter(force_update=True)
        return dict(self._format_raw_observation(raw_observation))

    def camera_frame(
        self, observation: Mapping[str, Any], camera_key: str
    ) -> NDArray[np.uint8]:
        pixels = observation.get("pixels")
        if not isinstance(pixels, Mapping):
            raise ValueError("observation must contain a `pixels` mapping")
        if camera_key not in pixels:
            raise KeyError(f"camera {camera_key!r} is absent; available cameras: {list(pixels)}")

        frame = np.asarray(pixels[camera_key])
        if frame.ndim == 4 and frame.shape[0] == 1:
            frame = frame[0]
        expected_shape = (self.config.image_height, self.config.image_width, 3)
        if frame.shape != expected_shape:
            raise ValueError(f"camera frame must have shape {expected_shape}, got {frame.shape}")
        if frame.dtype != np.uint8:
            raise ValueError(f"camera frame must use uint8 pixels, got {frame.dtype}")

        if self.config.rotate_images_180:
            frame = frame[::-1, ::-1]
        return np.ascontiguousarray(frame)

    @staticmethod
    def _quaternion_to_axis_angle(quaternion: NDArray[np.float64]) -> NDArray[np.float64]:
        """Match the xyzw quaternion conversion used by the official OFT LIBERO evaluator."""

        value = np.asarray(quaternion, dtype=np.float64).copy()
        value[3] = np.clip(value[3], -1.0, 1.0)
        denominator = float(np.sqrt(max(0.0, 1.0 - value[3] * value[3])))
        if math.isclose(denominator, 0.0):
            return np.zeros(3, dtype=np.float64)
        return value[:3] * (2.0 * math.acos(float(value[3])) / denominator)

    def close(self) -> None:
        vector_env = self._vector_env
        self._single_env = None
        self._vector_env = None
        if vector_env is not None:
            vector_env.close()

    def __enter__(self) -> LiberoEnvironment:
        return self.open()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _require_single_env(self) -> Any:
        if self._single_env is None:
            raise RuntimeError("LIBERO environment is not open; call open() first")
        return self._single_env

    def _get_libero_backend(self) -> Any:
        """Return the original LIBERO backend after the first reset."""

        wrapper = self._require_single_env()
        backend = getattr(wrapper, "_env", None)
        if backend is None:
            raise RuntimeError("LIBERO backend is not initialized; call reset() first")
        for method_name in ("get_sim_state", "set_init_state"):
            if not callable(getattr(backend, method_name, None)):
                raise RuntimeError(f"LIBERO backend does not provide {method_name}()")
        return backend

    def _get_robosuite_environment(self) -> Any:
        """Return the stateful robosuite environment wrapped by LIBERO."""

        backend = self._get_libero_backend()
        robosuite_environment = getattr(backend, "env", backend)
        for attribute_name in ("cur_time", "done", "timestep"):
            if not hasattr(robosuite_environment, attribute_name):
                raise RuntimeError(
                    "LIBERO's robosuite environment does not expose "
                    f"{attribute_name!r} episode bookkeeping"
                )
        return robosuite_environment

    def _resolve_free_object_joint(self, object_name: str) -> tuple[Any, str, Any]:
        name = object_name.strip()
        if not name:
            raise ValueError("object_name must be a non-empty string")
        robosuite_environment = self._get_robosuite_environment()
        objects = getattr(robosuite_environment, "objects_dict", None)
        if not isinstance(objects, Mapping):
            raise RuntimeError("LIBERO environment does not expose objects_dict")
        if name not in objects:
            raise KeyError(
                f"movable object {name!r} is absent; available objects: {sorted(objects)}"
            )
        joints = tuple(getattr(objects[name], "joints", ()))
        if len(joints) != 1 or not isinstance(joints[0], str):
            raise RuntimeError(
                f"object {name!r} must expose exactly one named free joint, got {joints}"
            )
        simulation = getattr(robosuite_environment, "sim", None)
        if simulation is None:
            raise RuntimeError("LIBERO environment does not expose its MuJoCo simulation")
        return robosuite_environment, joints[0], simulation

    def _format_raw_observation(self, raw_observation: Any) -> Mapping[str, Any]:
        wrapper = self._require_single_env()
        formatter = getattr(wrapper, "_format_raw_obs", None)
        if not callable(formatter):
            raise RuntimeError("LeRobot LIBERO wrapper does not provide _format_raw_obs()")
        return self._require_mapping(formatter(raw_observation), "observation")

    @staticmethod
    def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
        if not isinstance(value, Mapping):
            raise RuntimeError(f"LIBERO {name} must be a mapping, got {type(value).__name__}")
        return value
