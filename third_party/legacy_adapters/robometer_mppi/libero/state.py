from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robometer_mppi.libero.environment import LiberoEnvironment


@dataclass(frozen=True)
class LiberoState:
    """Immutable MuJoCo state plus robosuite episode bookkeeping."""

    mujoco_state: NDArray[np.float64]
    timestep: int = 0
    elapsed_time: float = 0.0
    done: bool = False
    # Model transforms and Python controller/gripper state are absent from mjState.
    runtime_state: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        state = np.asarray(self.mujoco_state, dtype=np.float64)
        if state.ndim != 1 or state.size == 0:
            raise ValueError("mujoco_state must be a non-empty one-dimensional array")
        if not np.all(np.isfinite(state)):
            raise ValueError("mujoco_state must contain only finite values")
        if isinstance(self.timestep, bool) or not isinstance(self.timestep, int | np.integer):
            raise ValueError("timestep must be an integer")
        if self.timestep < 0:
            raise ValueError("timestep must be non-negative")
        if self.elapsed_time < 0 or not np.isfinite(self.elapsed_time):
            raise ValueError("elapsed_time must be finite and non-negative")
        if not isinstance(self.done, bool | np.bool_):
            raise ValueError("done must be a boolean")
        state = state.copy()
        state.setflags(write=False)
        object.__setattr__(self, "mujoco_state", state)
        object.__setattr__(self, "timestep", int(self.timestep))
        object.__setattr__(self, "elapsed_time", float(self.elapsed_time))
        object.__setattr__(self, "done", bool(self.done))
        object.__setattr__(self, "runtime_state", deepcopy(self.runtime_state))


def _components(value: Any) -> tuple:
    return tuple(value.values()) if isinstance(value, dict) else (value,)


def capture_runtime_state(base: Any) -> dict[str, Any] | None:
    """JSON-compatible snapshot, optional for lightweight fake environments."""
    if not hasattr(base, "sim") or not hasattr(base, "robots"):
        return None
    simulation = base.sim
    robots = []
    for robot in base.robots:
        goals = []
        for controller in _components(robot.controller):
            goals.append(
                {
                    name: (
                        None
                        if getattr(controller, name, None) is None
                        else np.asarray(getattr(controller, name)).tolist()
                    )
                    for name in ("goal_pos", "goal_ori")
                }
            )
        robots.append(
            {
                "grippers": [
                    np.asarray(g.current_action).tolist() for g in _components(robot.gripper)
                ],
                "goals": goals,
            }
        )
    return {
        "body_pos": np.asarray(simulation.model.body_pos).tolist(),
        "body_quat": np.asarray(simulation.model.body_quat).tolist(),
        "robots": robots,
        "actuation": {
            name: np.asarray(getattr(simulation.data, name)).tolist()
            for name in ("ctrl", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "act")
            if hasattr(simulation.data, name)
        },
    }


def restore_runtime_state(base: Any, saved: dict[str, Any]) -> None:
    simulation = base.sim
    for name in ("body_pos", "body_quat"):
        target = getattr(simulation.model, name)
        value = np.asarray(saved[name])
        if value.shape != target.shape:
            raise ValueError(f"Snapshot model layout mismatch: {name}")
        target[:] = value
    for name, value in saved["actuation"].items():
        target = getattr(simulation.data, name)
        if target.shape != np.asarray(value).shape:
            raise ValueError(f"Snapshot actuation layout mismatch: {name}")
        target[:] = value
    simulation.forward()
    if len(saved["robots"]) != len(base.robots):
        raise ValueError("Snapshot robot count mismatch")
    for robot, robot_state in zip(base.robots, saved["robots"], strict=True):
        for gripper, value in zip(_components(robot.gripper), robot_state["grippers"], strict=True):
            gripper.current_action = np.asarray(value).copy()
        for controller, goals in zip(
            _components(robot.controller), robot_state["goals"], strict=True
        ):
            controller.update(force=True)
            for name, value in goals.items():
                setattr(controller, name, None if value is None else np.asarray(value).copy())
            # The supported OFT/LIBERO OSC configuration uses no interpolators.
            if any(
                getattr(controller, name, None) is not None
                for name in ("interpolator_pos", "interpolator_ori")
            ):
                raise RuntimeError("Complete restoration requires non-interpolated OSC")
    # Forward/controller refresh may touch these buffers: restore the saved inputs last.
    for name, value in saved["actuation"].items():
        getattr(simulation.data, name)[:] = value


def capture_state(environment: LiberoEnvironment, *, include_runtime: bool = True) -> LiberoState:
    """Copy the current MuJoCo and robosuite episode state."""

    backend = environment._get_libero_backend()
    robosuite_environment = environment._get_robosuite_environment()
    return LiberoState(
        mujoco_state=np.asarray(backend.get_sim_state(), dtype=np.float64),
        timestep=robosuite_environment.timestep,
        elapsed_time=robosuite_environment.cur_time,
        done=robosuite_environment.done,
        runtime_state=capture_runtime_state(robosuite_environment) if include_runtime else None,
    )


def restore_state(
    environment: LiberoEnvironment,
    state: LiberoState,
    *,
    absolute_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Restore a snapshot and return the regenerated LeRobot observation."""

    if absolute_tolerance < 0 or not np.isfinite(absolute_tolerance):
        raise ValueError("absolute_tolerance must be finite and non-negative")

    backend = environment._get_libero_backend()
    robosuite_environment = environment._get_robosuite_environment()
    current = np.asarray(backend.get_sim_state(), dtype=np.float64)
    if current.shape != state.mujoco_state.shape:
        raise ValueError(
            "snapshot shape does not match this environment: "
            f"{state.mujoco_state.shape} != {current.shape}"
        )

    raw_observation = backend.set_init_state(state.mujoco_state.copy())
    if state.runtime_state is not None:
        restore_runtime_state(robosuite_environment, state.runtime_state)
        raw_observation = robosuite_environment._get_observations(force_update=True)
    robosuite_environment.timestep = state.timestep
    robosuite_environment.cur_time = state.elapsed_time
    robosuite_environment.done = state.done
    restored = np.asarray(backend.get_sim_state(), dtype=np.float64)
    maximum_error = float(np.max(np.abs(restored - state.mujoco_state)))
    if maximum_error > absolute_tolerance:
        raise RuntimeError(
            "LIBERO state restoration exceeded the allowed error: "
            f"{maximum_error:.3e} > {absolute_tolerance:.3e}"
        )

    observation = environment._format_raw_observation(raw_observation)
    return dict(observation)
