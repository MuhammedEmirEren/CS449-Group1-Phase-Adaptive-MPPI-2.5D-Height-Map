# Phase-adaptive MPPI core

The controller refines a phase-aligned cached VLA sequence and returns its first
action. It uses the merged height-map/clearance implementation and the portable
PhaseOutput contract. The alignment/mask provider is a required input; no second
phase implementation is hidden inside this controller. Full-dimensional MPPI is
outside this implementation.

## Read the implementation in this order

1. `configs/mppi/core.json`: K, horizon, temperature, diagonal noise and cost scales.
2. `src/phase_mppi/controllers/mppi.py`, `MPPI.act`: the complete planning update.
3. `costs.py`: four physical/control cost terms and their normalization.
4. `rollouts.py`: what a predictor must return.
5. `simulator.py`: native LIBERO prediction and its isolation preflight.

## One planning step, intuitively

Suppose the bowl moved. The phase provider supplies a current target, a permitted
reference interval/cursor and a mask such as XY. The controller slices the
reference at that cursor. In translation phases MPPI can fill the remainder
with zero relative arm motion and a gripper command consistent with the phase.
When an enabled motion phase's reference includes a premature close or open,
use the last compatible command from that phase, or the compatible live command.
This keeps APPROACH open until GRASP and preserves possession through PLACE.
When cached actions are exhausted or the current phase has no segment, MPPI
can search from that neutral prior using the same mask, live target and costs.
The remaining gripper and retreat actions follow live phase guards.

During APPROACH, the goal also scores XY alignment across the predicted descent.
Outside the live grasp XY tolerance, the prior points toward the grasp target and
the planner samples only level or upward Z commands. Once the gripper is aligned,
the planner can descend with a neutral lateral prior and small XY corrections.
All candidates still pass through the same height-map clearance checks.

During `PLACE`, the prior guides the held bowl toward the live plate center.
The planner allows descent once the bowl is within the release XY tolerance,
and continues correcting XY as it lowers the bowl.
While descent is blocked, the goal cost uses the current end-effector height
as its vertical target. It scores lateral alignment throughout the prediction
in both parts of PLACE.
APPROACH and PLACE track lateral progress while centering and start a new
progress baseline for descent. The stall timer uses the active movement goal.

The first proposal is the reference. On the next real step, a remaining correction
from the previous plan can warm-start the proposal. It is reused only when the
same episode/phase/segment/mask continues with the next state and next cursor.
A cursor fixed at the end of a segment during a hold also keeps the warm start.
Other stalled or jumping cursors and phase changes discard it.

Sample Gaussian noise only for named, active translation coordinates. Candidate 0
is the phase prior and candidate 1 is the warm proposal. Other
candidates vary around the proposal. Clip active actions to actual controller
bounds and preserve every inactive coordinate of the phase prior. K=1 evaluates
only the reference candidate. K=2 also evaluates the warm proposal.

Each candidate is predicted from the same current state. The controller freezes
the live phase, target, carried geometry and current map across this short horizon;
it never calls the live FSM on imagined candidates. Score, weight and average the
candidate perturbations, return the first action, and shift the remaining
correction by one. The driver executes once, observes again, refreshes the map and
phase, and replans. No action is executed by `MPPI.act` itself.

## Costs and weighting

For executed length L, the lower-is-better task score is:

```text
goal       = squared terminal target error on selected world axes / goal_scale_m^2
clearance  = map phase weight * sum(step clearance violations^2) / (L * clearance_scale_m^2)
smoothness = mean(sum(((u[t] - u[t-1]) / input_half_range)^2)) over XYZ
nominal    = mean(sum(((u[t] - phase_prior[t]) / input_half_range)^2)) over XYZ
task_cost  = w_goal*goal + w_clearance*clearance + w_smooth*smoothness + w_nominal*nominal
```

The first smoothness difference uses `previous_action` when supplied; otherwise
the previously returned action on consecutive steps, or the first reference
action at a fresh/discontinuous start. Costs use actual terminal lengths and
exclude repeated terminal observations. Predicted steps from neutral reference
padding are scored like other executed prediction steps. The map handles
gripper/carried footprints and intended contacts.
Out-of-bounds rejection and the requirement for exact undercut/drawer checking
remain rejection conditions even if clearance's scalar weight is zero.

Let r=proposal-phase_prior and e=candidate-proposal on active coordinates. Add
`importance = temperature * sum(r * e / noise_variance)` before weighting. This
is the Gaussian proposal-to-nominal-prior log-ratio correction, up to a
candidate-independent constant. It vanishes on an uncorrected proposal. The
separate nominal cost is an explicit manual task regularizer.

```text
score[k]  = task_cost[k] + importance[k]
weight[k] = exp(-(score[k] - minimum_finite_score)/temperature), normalized
updated   = proposal + sum(weight[k] * (candidate[k] - proposal))
```

This follows the weighted-sampling update in
[Williams et al., Information Theoretic MPC (2017)](https://homes.cs.washington.edu/~bboots/files/InformationTheoreticMPC.pdf).
Clipping uses effective executable perturbations, and two samples are deterministic
anchors. These are practical projected-MPPI approximations to an unconstrained
Gaussian estimator; no exact path-integral optimality guarantee is claimed.
Noise is independent across time, with diagonal covariance on active translations.

NaN/Inf/failed-terminal candidates receive zero weight. If none remains, return
bounded reference action 0 with status=fallback/all_candidates_invalid and clear
the warm start. The driver must log and handle that status; it may stop/recover.
Backend exceptions propagate and clear corrections. Nonplanning phases, missing
references, ordinary exhaustion and native completion return action=None.
After a segment listed in `reference_hold_phases` ends, MPPI keeps the
configured planning horizon while the live FSM permits the phase. The phase
guard, stall check, and timeout govern continuation. The ledger records
`reference_hold_actions` by phase. A zero mask on a permitted reference
returns the nominal action without sampling, including any gripper command
recorded for `GRASP` or `RELEASE`.

## Connecting the native simulator

Use the existing compatible LIBERO/robosuite/MuJoCo environment from step 1 or the
live height-map check. No model download or GPU is needed to simulate cached
actions. Add `third_party/legacy_adapters` to Python's import path, as in the
existing live scripts. The Windows NumPy environment is sufficient for core
development, not evidence of compatibility with that robotics runtime.

Open and reset two LiberoEnvironment instances with identical configuration.
Only the driver steps the live instance. The worker is private to prediction.
Before calling the controller:

```python
from phase_mppi.controllers import MPPI, LiberoRollouts, load_config

# observation and phase_output come from the completed shared phase provider.
# nominal_ref is the portable NominalReference.from_registered(...) result.
# height_map was built/refreshed from the current live scene.
rollouts = LiberoRollouts(live_env, worker_env)
cursor = phase_output.alignment.cursor
preflight = rollouts.preflight(observation, nominal_ref.actions[cursor:cursor+3])
controller = MPPI(rollouts, load_config())
action, diagnostics = controller.act(observation, nominal_ref, phase_output, height_map)
```

Call preflight only for a running phase with an available prefix. It runs two
short candidates in both orders using native env.step, compares predicted poses,
lengths/failures and complete terminal snapshot hashes, and checks that live state
and host RNG are unchanged. Every candidate restores the full live snapshot into
the private worker, including controller/sensor state and Python/NumPy RNG. The
worker's original snapshot and host RNG are restored even after a step error.
On the pinned LIBERO-Spatial runtime, private rollout steps reuse the forward
pass immediately preceding a single-arm OSC controller refresh. The native
step sequence and forced restores still run. Other simulator builds and
controllers use the stock path. For a stock comparison in the evaluator,
pass `--no-reuse-forward`. The method identity records this setting.

Two independent experiments are off by default in `scripts/evaluate_cases.py`
and `scripts/inspect_case.py`.

- `--reuse-snapshot-decoding` decodes each packed rollout array once per worker
  batch and gives each candidate its own writable copy. It applies only to
  camera-free workers. Use it with `--camera-free-worker`.
- `--cache-table-layer` reuses the table raster when the exact table geometry
  and grid match. Moving objects and overhangs are rasterized as usual.

Omit the switches or pass `--no-reuse-snapshot-decoding --no-cache-table-layer`
to turn both off. You can also turn either one off by itself. The inspector
passes its launch settings to MPPI runs started from the browser.
Preflight is required again after every case/reset change, and its cost is
reported separately. Parallel workers run in separate processes because host
RNG is process-global.
Simulator/surrogate step counters count environment control steps (one env.step
per action), not the lower-level MuJoCo integration substeps inside each action.

After every successful real action, obtain a fresh observation, call the phase
provider, refresh the map and call act again. Pass the action actually executed
as previous_action if the driver modified the returned action. Reset MPPI at
every environment reset. The remaining phase provider must convert the merged
live core's observation/decision types into the agreed portable PhaseOutput,
including reference alignment and masks; raw live PhaseDecision is not that output.

Merely running MuJoCo does not certify collision checks. The native adapter leaves
exact_collision_checked false: task 4/undercuts therefore stay invalid until an
explicit geometry/contact policy supplies that evidence. Current-map clearance
also assumes other obstacles remain approximately static over the short horizon;
contacts/pushed objects need simulator checks and fresh maps after real actions.
The weighted-mean plan is not separately certified collision-free.

## Local diagnostic and notebook

With the downloaded Git LFS data and local core environment:

```powershell
.venv\Scripts\python scripts/check_mppi_core.py --task 0 --output outputs/mppi/task0_check
.venv\Scripts\python scripts/check_mppi_core.py --task 5 --init 2 --allow-provisional --output outputs/mppi/task5_check
.venv\Scripts\python -m pytest tests/test_mppi.py tests/test_mppi_simulator.py
```

Use a new output directory for each check. The small
`notebooks/05_phase_adaptive_mppi.ipynb` runs the same diagnostic without duplicating
controller logic. Run it from a checkout with Git LFS files, locally or in Colab.

The check uses real cached actions and archived geometry but a kinematic predictor:
it integrates controller-scaled pose deltas and holds finger opening fixed. Its
MOVE_ABOVE label, interval and EE+5cm target are diagnostic fixtures. It neither
shifts a physical scene nor detects phases, grasps, or official success. The full
JSON records all candidate terms, weights, ESS, clipping, configuration/reference
identity and backend counts. Simulator steps remain zero.

Source-reference eligibility is distinct from benchmark validity: a verified
reference used by a surrogate diagnostic does not make that diagnostic a LIBERO
benchmark. See [the validation record](../reports/mppi/acceptance.md).
