# Phase-adaptive MPPI

`MPPI.act(observation, nominal_reference, phase_output, height_map)` returns one
action and diagnostics. The caller owns real execution, observation, map refresh
and phase updates. Rotation and gripper follow the aligned nominal sequence.

Read [the walkthrough and runtime contract](../../../docs/setup/mppi.md).

- `mppi.py`: masked sampling, bounded proposals, stable weighting, warm-start
  shift and deterministic fallback. No task-name branches or full-space mode.
- `costs.py`: normalized terminal goal, existing footprint/contact clearance,
  action smoothness and deviation from the original VLA reference.
- `config.py`: modest initial K/H, diagonal translation covariance, temperature
  and validated per-phase overrides. Values are starting settings, not tuned results.
- `rollouts.py`: batched prediction contract with actual trajectory lengths.
- `simulator.py`: lazy native LIBERO adapter using a separate simulator and the
  existing full snapshots; requires a successful per-reset preflight before use.

The remaining phase alignment/mask provider supplies the agreed portable
PhaseOutput. The currently merged live phase core has its own observation/decision
types; that provider must adapt them to the shared contract. The controller does
not invent phase labels or replace the unfinished component.

Portable tests and the recorded-map kinematic diagnostic are runnable locally.
Real MuJoCo isolation, closed-loop success and shifted-scene performance still
need evidence from the compatible simulator runtime. Full-dimensional MPPI is
not implemented here.
