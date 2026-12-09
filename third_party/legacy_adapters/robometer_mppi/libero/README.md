# LIBERO environment and snapshots

[`environment.py`](environment.py) exposes the LeRobot 0.6.1 camera observations, proprioception, and action bounds used in the recorded runs. [`state.py`](state.py) captures MuJoCo and controller state, including gripper bookkeeping. The [snapshot extension](../../task0_trial/README.md) adds sensor and cache fields used when restoring nominal episodes.

[Shared state and action contracts](../../../../docs/architecture/contracts.md)
