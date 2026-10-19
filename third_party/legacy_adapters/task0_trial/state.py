"""Trial-only extension of repository snapshots for reproducible sensor timing."""

import base64
from dataclasses import replace

import numpy as np

from robometer_mppi.libero.state import capture_state as repository_capture_state
from robometer_mppi.libero.state import restore_state as repository_restore_state

TRIAL_RUNTIME_KEY = "task0_observation_runtime_v1"
OBSERVABLE_FIELDS = (
    "_time_since_last_sample",
    "_current_delay",
    "_current_observed_value",
    "_sampled",
)
CONTROLLER_FIELDS = (
    "new_update",
    "ee_pos",
    "ee_ori_mat",
    "ee_pos_vel",
    "ee_ori_vel",
    "joint_pos",
    "joint_vel",
    "J_pos",
    "J_ori",
    "J_full",
    "mass_matrix",
    "initial_joint",
    "initial_ee_pos",
    "initial_ee_ori_mat",
    "torques",
    "action_scale",
    "action_input_transform",
    "action_output_transform",
)


def _pack(value):
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        return {
            "dtype": array.dtype.str,
            "shape": list(value.shape),
            "data": base64.b64encode(array.tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bool | int | float | str):
        return value
    raise TypeError(f"Unsupported trial snapshot value: {type(value).__name__}")


def _unpack(value):
    if isinstance(value, dict):
        return (
            np.frombuffer(base64.b64decode(value["data"]), dtype=np.dtype(value["dtype"]))
            .reshape(value["shape"])
            .copy()
        )
    return value


def _controllers(base):
    result = []
    for robot in base.robots:
        if isinstance(robot.controller, dict):
            raise RuntimeError("Trial snapshots require the validated single OSC controller")
        result.append(robot.controller)
    return result


def capture_state(env, *, include_runtime=True):
    snapshot = repository_capture_state(env, include_runtime=include_runtime)
    if not include_runtime or snapshot.runtime_state is None:
        return snapshot
    base = env._get_robosuite_environment()
    extra = {
        "observables": {
            name: {field: _pack(getattr(observable, field)) for field in OBSERVABLE_FIELDS}
            for name, observable in base._observables.items()
        },
        "obs_cache": {name: _pack(value) for name, value in base._obs_cache.items()},
        "controllers": [
            {
                field: _pack(getattr(controller, field))
                for field in CONTROLLER_FIELDS
                if hasattr(controller, field)
            }
            for controller in _controllers(base)
        ],
    }
    return replace(snapshot, runtime_state={**snapshot.runtime_state, TRIAL_RUNTIME_KEY: extra})


def restore_state(env, snapshot, *, absolute_tolerance=1e-10):
    observation = repository_restore_state(env, snapshot, absolute_tolerance=absolute_tolerance)
    extra = (snapshot.runtime_state or {}).get(TRIAL_RUNTIME_KEY)
    if extra is None:
        return observation  # Old recorded starts can be upgraded explicitly below.
    base = env._get_robosuite_environment()
    if set(extra["observables"]) != set(base._observables):
        raise RuntimeError("Snapshot observable layout differs from this trial environment")
    for name, fields in extra["observables"].items():
        observable = base._observables[name]
        for field, value in fields.items():
            setattr(observable, field, _unpack(value))
    # Preserve camera enabled/active flags selected by physics_only. They are
    # configuration, not sampling state, and must stay off inside candidate runs.
    base._obs_cache = {name: _unpack(value) for name, value in extra["obs_cache"].items()}
    controllers = _controllers(base)
    if len(controllers) != len(extra["controllers"]):
        raise RuntimeError("Snapshot controller count differs from this trial environment")
    for controller, fields in zip(controllers, extra["controllers"], strict=True):
        for field, value in fields.items():
            setattr(controller, field, _unpack(value))
    # The repository's forced refresh advances sensor clocks, even with fixed
    # MuJoCo time. Reuse the restored readings WITHOUT another forced update.
    raw = base._get_observations(force_update=False)
    return dict(env._format_raw_observation(raw))


def upgrade_snapshot(env, snapshot, *, absolute_tolerance=1e-10):
    """Add a consistent sensor phase to an old start; original clocks are unknown.

    This preserves the old physics/scene and supplies one explicit timing state
    for all future restores. It cannot reconstruct the original episode's clocks.
    """
    if TRIAL_RUNTIME_KEY in (snapshot.runtime_state or {}):
        return snapshot
    restore_state(env, snapshot, absolute_tolerance=absolute_tolerance)
    upgraded = capture_state(env)
    np.testing.assert_allclose(
        upgraded.mujoco_state,
        snapshot.mujoco_state,
        rtol=0,
        atol=absolute_tolerance,
        equal_nan=False,
    )
    return upgraded
