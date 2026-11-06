# Phase-adaptive MPPI: core validation

Recorded 2026-11-06, based on merged main `e2d6d56`. Core implementation is
`d848b7d`; the independent collection-bundle fix is `931edf1`.
[recorded_checks.json](recorded_checks.json) binds the tested implementation,
diagnostic/notebook and configuration using LF-normalized source hashes.
Validation used Python 3.12.14 and NumPy 2.5.4 in the portable Windows environment.

The phase-adaptive planning core and native rollout adapter are implemented.
Native LIBERO preflight/closed-loop acceptance has **not** been run in this
implementation session. Full-dimensional MPPI is outside this change.

## Existing project dependencies reviewed

- The nominal collection, exact verified/provisional loader and inherited complete
  controller/sensor/RNG snapshot machinery were retained.
- The merged live phase core supplies observation-driven guards/targets/possession.
  Its live types differ from the shared portable contract. The remaining
  alignment/mask provider must supply the agreed PhaseOutput and the live-core
  adaptation; no substitute implementation was added to the controller.
- The merged height-map module supplies current geometry, refresh and batched
  gripper/carried-object/contact-aware clearance. Its existing task-4/undercut
  exact-check requirement is respected.
- The earlier task-0 controller in the separate acceleration-experiments checkout
  informed the compact Gaussian sampling, reserved nominal/proposal candidates,
  one-step residual shift and manually weighted-cost design. No external project
  import, learned reward, model training or dependency upgrade was introduced.
- Scene-variation/reset validation and paired benchmarking remain separate inputs.

## Observed checks

| Check | Result | What it establishes |
| --- | --- | --- |
| Initial main test baseline | 238 passed, 1 existing collection-notebook staleness failure | Baseline before implementation |
| Final complete test suite | 270 passed | Existing tests plus 31 controller/backend cases |
| Ruff | Passed on src/scripts/tests | Static checks |
| Collection notebook | Existing outputs preserved; source bundle current and compiles | Later phase/map/planning modules excluded from step-1 runtime |
| New walkthrough notebook | All four code cells executed locally | Uses imported controller/diagnostic, no duplicate algorithm |
| Original dataset | 470/470 SHA-256 matches, 1,837,500,532 bytes | No raw recording changes |
| Core cold import | No MuJoCo/robosuite/LIBERO/Torch imports | NumPy-only development remains possible |
| Real-reference/map diagnostic | 10 case rows; protected coordinates unchanged in all ten | Shared data/map/controller compatibility with a kinematic predictor |
| Native simulator experiments | 0 | No physical success, shift robustness or speedup result claimed |

The old collection-bundle builder included newly merged height-map source files
in its broad Python glob, causing the pre-existing staleness failure. Excluding
heightmaps/controllers, like phases/evaluation, restores the frozen step-1 bundle
without changing the recorded notebook or raw dataset.

## Recorded-data diagnostic

Each task uses init 0, except task 5 init 2 with explicit provisional opt-in.
Each check uses K=64, H=12 and the real cached action prefix/archived map. The
MOVE_ABOVE decision, full-trace reference interval and EE+5cm-X goal are fixtures,
not detected phases or a physically shifted scene. Prediction integrates scaled
OSC pose deltas with fixed finger opening and no contact dynamics.

| Task IDs | References | Diagnostic result |
| --- | --- | --- |
| 0/1/2/3/6/7/8/9 | Strict verified | Finite weighted update; protected coordinates preserved |
| 4 | Strict verified | Expected all-candidates-invalid fallback: exact collision evidence required |
| 5, init 2 | Provisional development-only | Finite weighted update; strict eligibility remains false |

There were 640 candidate sequences and 7,680 **surrogate control steps**, with
zero native simulator steps. Every official_success field is null. The nine
optimized results are algorithm execution statuses, not nine successful robot
tasks. Full candidate cost/weight records are generated under
`outputs/mppi/validated_recorded_checks/`; only the small case/provenance summary
is versioned. No duplicate videos or raw arrays are tracked.

## Controller behavior covered by tests

Tests use the real portable phase facade and real map/clearance code, with
explicit synthetic predictors. They cover named/permuted coordinates, exact
nominal rotation/gripper schedules, bounds/clipping, diagonal noise, stable
flat/extreme/invalid weights, K=1, zero-mask nominal behavior, per-phase settings,
warm-start shifting/reset, changed phases, reference jumps/exhaustion, provisional
policy, native completion, nonplanning status and visible backend/schema errors.
Cost checks cover terminal lengths/padding, selected goal axes, obstacle ordering,
out-of-bounds rejection and exact-check requirements independent of scalar weight.

Three native-adapter control-flow tests use a fake simulator with sensor memory
and Python/NumPy randomness. They establish private-worker use, required preflight,
candidate-order checks, reset gating and state/RNG restoration on exceptions.
They are not evidence that any particular real MuJoCo version restores correctly.

## Reproduce

From the local core environment, with Git LFS data downloaded:

```powershell
.venv\Scripts\python -m pytest --basetemp=outputs/mppi/test_run
.venv\Scripts\python -m ruff check src scripts tests
.venv\Scripts\python scripts/build_nominal_notebook.py --check
.venv\Scripts\python scripts/verify_nominal_data.py
.venv\Scripts\python scripts/check_mppi_core.py --task 0 --output outputs/mppi/task0_check
.venv\Scripts\python scripts/check_mppi_core.py --task 5 --init 2 --allow-provisional --output outputs/mppi/task5_check
```

Create the parent outputs/mppi directory first for pytest on Windows, and use a
fresh analysis path per diagnostic. Open
`notebooks/05_phase_adaptive_mppi.ipynb` for the same walkthrough. See
[the runtime guide](../../setup/mppi.md) for native integration and formulas.

## Remaining runtime acceptance

1. Connect the completed phase-provider factory and confirm its portable types,
   actual phase segments, live targets, masks and possession state.
2. Run LiberoRollouts.preflight in the compatible robotics runtime for each
   episode/reset, retaining real controller/sensor/RNG/candidate-order evidence.
   The implementation requires a separate worker and uses native env.step.
3. Run actual closed-loop nominal task 0, then a semantically/physically validated
   shifted case. Log current-state phase/map refresh, fallback reasons and native
   success. The diagnostic EE target offset is not such a variant.
4. Tune weights, temperature, K/H and covariance on frozen development cases;
   current values are uncalibrated starting settings. Inspect ESS and clipping.
5. Supply exact collision evidence or keep drawer/undercut behavior in fallback.
   Validate failed grasp, drop, pushed objects and intended contacts online.
6. Add the separately requested future full-dimensional baseline and paired
   benchmark before making success/computation comparisons.

The map is frozen over each short planning horizon and does not model full-arm
self-collision or all side contacts. The weighted-mean proposal is not independently
collision-certified. Projected/clipped Gaussian weighting is an approximation,
not a proof of optimality or safety. These are runtime evaluation dependencies,
not reasons to relabel missing evidence as a pass.
