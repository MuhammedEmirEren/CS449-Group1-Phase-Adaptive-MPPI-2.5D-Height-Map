# MPPI configuration

`core.json` supplies starting settings for the phase-adaptive controller: K=64,
H=12, temperature=1, independent dx/dy/dz standard deviations of 0.25 normalized
input units. Covariance on active coordinates is diag(std squared). The mask
comes from PhaseOutput; this file supplies no substitute phase mask.

These deliberately modest budgets follow the earlier task-0 controller's
Gaussian sampling and residual warm-start design. They are not calibrated
all-task values. Inspect ESS, clipping, failure reasons and costs when tuning.
K counts both reserved candidates, the phase prior and the warm proposal.
K=1/2 are diagnostic cases with no random exploration. Use at least K=3 for search.

Goal and clearance use 5 cm and 1 cm reference scales. Weights are dimensionless:
goal=1, clearance=1, smoothness=0.01, nominal=0.01. The map's existing per-phase
clearance weight is applied exactly once. These scales make differences readable;
they are manual defaults and must be frozen after development-case tuning.

`phase_overrides` can change samples, horizon, temperature, noise_std and goal_axes.
The default goal is XYZ, with XY in MOVE_ABOVE/TRANSPORT and Z in LIFT. GRASP and
RELEASE retain the nominal gripper. Rotation/gripper perturbations are rejected.
Only one action is returned per call; execution-prefix length is fixed to one.

MOVE_ABOVE uses an X/Y noise standard deviation of 0.40 and temperature 0.5.
PLACE uses standard deviations of 0.35, 0.35 and 0.20 in X, Y and Z with
temperature 0.6. Larger noise explores a wider range of moves. Lower temperature
gives the better-scoring candidates more influence on the executed action.

All translation phases use reference continuation by default. Near the end
of a recorded segment, MPPI can pad its horizon with zero relative arm motion
and a gripper command consistent with the current phase. After the segment
ends, MPPI can plan from this neutral prior with the same phase mask and live
target. Set `reference_hold_phases` to an explicit list to limit this behavior.
Live FSM guards and progress checks govern when the phase advances or stops.

Strict replay references are required by default. A task-5 provisional reference
needs opt-in at loading, phase integration and controller construction, and stays
ineligible as a strict benchmark source. See [the controller guide](../../docs/setup/mppi.md).

## Cost ablations

`ablation-no-heightmap-k32-h5.json` and `ablation-no-nominal-cost-k32-h5.json`
copy `six-axis-k32-h5.json`, the settings of the 45-case warm-start
phase-adaptive rerun. Each sets one cost weight to zero: `clearance` for
`phase_adaptive_no_heightmap`, which also never builds the height map, and
`nominal` for `phase_adaptive_no_nominal_cost`. Both methods refuse a config
whose ablated weight is nonzero. See [the cost ablations guide](../../docs/setup/cost_ablations.md).
