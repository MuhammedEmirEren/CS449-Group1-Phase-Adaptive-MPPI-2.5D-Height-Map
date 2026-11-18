# MPPI configuration

`core.json` supplies starting settings for the phase-adaptive controller: K=64,
H=12, temperature=1, independent dx/dy/dz standard deviations of 0.25 normalized
input units. Covariance on active coordinates is diag(std squared). The mask
comes from PhaseOutput; this file supplies no substitute phase mask.

These deliberately modest budgets follow the earlier task-0 controller's
Gaussian sampling and residual warm-start design. They are not calibrated
all-task values. Inspect ESS, clipping, failure reasons and costs when tuning.
K counts both reserved candidates (original VLA and warm proposal); K=1/2 are
diagnostic cases with no random exploration. Use at least K=3 for search.

Goal and clearance use 5 cm and 1 cm reference scales. Weights are dimensionless:
goal=1, clearance=1, smoothness=0.01, nominal=0.01. The map's existing per-phase
clearance weight is applied exactly once. These scales make differences readable;
they are manual defaults and must be frozen after development-case tuning.

`phase_overrides` can change samples, horizon, temperature, noise_std and goal_axes.
The default goal is XYZ, with XY in MOVE_ABOVE/TRANSPORT and Z in LIFT. GRASP and
RELEASE retain the nominal gripper. Rotation/gripper perturbations are rejected.
Only one action is returned per call; execution-prefix length is fixed to one.

`reference_hold_steps` assigns extra control-step budgets after a recorded
segment ends. The checked-in configuration gives 40 steps to `MOVE_ABOVE`
and 24 to `PLACE` (2 s and 1.2 s at 20 Hz). Near those boundaries, MPPI pads
its prior with zero relative arm motion and the last same-phase gripper
command. It can still adjust the translation axes in that phase's mask.
The final command must agree with the phase, such as closed during `PLACE`.
The FSM's progress and timeout rules apply throughout. A missing or zero
budget makes that phase truncate at its boundary.

Strict replay references are required by default. A task-5 provisional reference
needs opt-in at loading, phase integration and controller construction, and stays
ineligible as a strict benchmark source. See [the controller guide](../../docs/setup/mppi.md).
