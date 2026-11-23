"""Prepared input for the frozen LIBERO trial snapshot adapter."""

from functools import partial
from types import SimpleNamespace

import numpy as np


def _map_arrays(runtime, convert):
    def fields(values):
        return {name: convert(value) for name, value in values.items()}

    return {
        "observables": {name: fields(values) for name, values in runtime["observables"].items()},
        "obs_cache": fields(runtime["obs_cache"]),
        "controllers": [fields(values) for values in runtime["controllers"]],
    }


def prepare_restore(snapshot, *, absolute_tolerance):
    """Decode one snapshot and present fresh writable arrays on each restore."""
    from task0_trial.state import TRIAL_RUNTIME_KEY, _unpack, restore_state

    runtime = snapshot.runtime_state or {}
    extra = runtime.get(TRIAL_RUNTIME_KEY)
    if extra is None:
        return partial(restore_state, snapshot=snapshot, absolute_tolerance=absolute_tolerance)
    templates = _map_arrays(extra, _unpack)

    def copy_array(value):
        return value.copy() if isinstance(value, np.ndarray) else value

    def restore(env):
        # The legacy adapter accepts already-decoded values and still applies all
        # its native restore, observation and validation steps.
        prepared = SimpleNamespace(
            mujoco_state=snapshot.mujoco_state, timestep=snapshot.timestep,
            elapsed_time=snapshot.elapsed_time, done=snapshot.done,
            runtime_state={**runtime, TRIAL_RUNTIME_KEY: _map_arrays(templates, copy_array)},
        )
        return restore_state(env, prepared, absolute_tolerance=absolute_tolerance)

    return restore
