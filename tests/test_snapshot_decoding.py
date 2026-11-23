from types import SimpleNamespace

import numpy as np

from phase_mppi.controllers.snapshot_decoding import prepare_restore
from task0_trial import state


def test_prepared_snapshot_decodes_once_and_restores_independent_arrays(monkeypatch):
    base = SimpleNamespace(
        robots=[SimpleNamespace(controller=SimpleNamespace())],
        _observables={"sensor": SimpleNamespace()},
        _get_observations=lambda *, force_update: {},
    )
    env = SimpleNamespace(_get_robosuite_environment=lambda: base, _format_raw_observation=dict)
    original = np.array([-0.0, 2.0], dtype=">f8")
    runtime = dict(
        observables={"sensor": {"_current_observed_value": state._pack(original)}},
        obs_cache={"sensor": state._pack(original)},
        controllers=[{"ee_pos": state._pack(original)}],
    )
    snapshot = SimpleNamespace(runtime_state={state.TRIAL_RUNTIME_KEY: runtime},
                               mujoco_state=np.zeros(1), timestep=0, elapsed_time=0., done=False)
    monkeypatch.setattr(state, "repository_restore_state", lambda *args, **kwargs: {})
    unpack = state._unpack
    calls = []

    def count_decode(value):
        if isinstance(value, dict):
            calls.append(value)
        return unpack(value)

    monkeypatch.setattr(state, "_unpack", count_decode)
    restore = prepare_restore(snapshot, absolute_tolerance=1e-7)
    restore(env)
    first = (base._observables["sensor"]._current_observed_value,
             base._obs_cache["sensor"], base.robots[0].controller.ee_pos)
    for value in first:
        assert value.dtype == original.dtype and value.tobytes() == original.tobytes()
        value[0] = 42
    restore(env)
    second = (base._observables["sensor"]._current_observed_value,
              base._obs_cache["sensor"], base.robots[0].controller.ee_pos)
    for before, after in zip(first, second, strict=True):
        assert after.dtype == original.dtype and after.tobytes() == original.tobytes()
        assert not np.shares_memory(before, after)
    assert len(calls) == 3


def test_prepared_restore_accepts_legacy_snapshot_without_trial_extension(monkeypatch):
    expected = {"observation": "legacy"}
    monkeypatch.setattr(state, "repository_restore_state", lambda *args, **kwargs: expected)
    snapshot = SimpleNamespace(runtime_state={})
    assert prepare_restore(snapshot, absolute_tolerance=1e-7)(None) is expected
