# 05 - Phase-adaptive and full-space MPPI

**Owners:** Emir, Ata, Sude. Both controllers are available through the evaluator.
Read [package E](../../docs/sources/05_phase-adaptive_and_full-space_mppi.pdf).

The phase-adaptive core is implemented in `src/phase_mppi/controllers/`, with
configuration, normalized goal/map/control costs, residual warm starts and a
separate native-simulator backend gated by per-reset isolation preflight.
Read [the walkthrough](../../docs/setup/mppi.md) and
[validation record](../../docs/reports/mppi/acceptance.md).
The live phase provider supplies PhaseOutput. The [timing pilot](../../docs/setup/benchmark_runs.md#six-axis-mppi-timing-on-510-cm-shifts)
compares both controllers with the same sample count and horizon. The suite-wide
and matched-wall-time comparisons remain open.

## Implement here

`src/phase_mppi/controllers/` owns sampling, candidate simulation, weighted
updates, receding horizon and deterministic fallbacks. Configurations belong in
`configs/mppi/`; paired protocols in `experiments/`; aggregation in
`src/phase_mppi/evaluation/`.

## Controller loop

1. Load a verified nominal reference for the task/init state; obtain current
   `WorldState`, `PhaseOutput` and `HeightMap`.
2. Form candidate sequences `U_k = U_ref + M * epsilon_k` with explicit seed,
   covariance, horizon H and K samples. Preserve nominal rotation/gripper when
   masked; clamp executable bounds and log the clamping fraction.
3. Evaluate candidates from identical private simulator snapshots. Restore all
   hidden/controller/sensor state and prove the real episode stays unchanged.
   Start with ordinary simulator stepping; optimize only after correctness.
4. Minimize manually weighted normalized terms: target XY/XYZ distance,
   footprint-aware clearance, action smoothness and nominal-action deviation.
   Record units/scales and individual terms. Excessive nominal penalty can prevent
   recovery; excessive clearance can prevent intended grasp/place contact.
5. With cost S and temperature lambda, stabilize weights using
   `w_k = exp(-(S_k - min(S))/lambda) / sum(exp(...))`, then update the proposal
   with the weighted perturbations. Document any MPPI control/noise likelihood
   correction term; do not claim the exponential cost alone establishes a
   particular path-integral derivation. Log ESS = `1 / sum(w_k**2)`.
6. Execute only the first selected action, observe actual state, update FSM/map,
   shift the horizon and replan. Do not repeat a terminal delta forever after
   the nominal reference is exhausted; use a bounded hold/fallback and report it.

Start with small K/H for correctness and then tune on development cases. Per-phase
sample allocation is a second experiment after a fixed-K comparison works.
If every cost is invalid, return a deterministic bounded nominal/hold action with
an explicit failure record. NaN candidates never receive fabricated success.

## Fair full-dimensional baseline

Use the same backend, costs, nominal start, limits, noise convention, temperature
and planning schedule. Reduced MPPI uses phase-specific continuous-arm masks;
full MPPI perturbs all six continuous OSC arm dimensions. Initially **both keep
gripper timing nominal**, so “full” means six continuous arm dimensions, not a
silently different seven-dimensional discrete/continuous optimization problem.
Any later gripper search is a separate ablation.

Report matched K/H results and matched wall-time budgets. Lower dimension does
not automatically reduce cost per rollout or guarantee fewer required samples.
Measure actual candidate sequences, simulated steps, planning time and success.
Do not equate surrogate trajectory samples with MuJoCo rollouts; record each
backend's counts separately.

## Integration order and handoffs

Static task-0 XY goal + map -> cached reference + MOVE_ABOVE -> one valid +5 cm
case -> APPROACH -> nominal GRASP -> LIFT -> TRANSPORT -> PLACE/RELEASE -> suite.
Only then compare all methods through step 2's frozen evaluator.

`MPPI.act(WorldState, NominalRef, PhaseOutput, HeightMap) -> action, diagnostics`.
Step 1 defines action semantics, step 2 owns state isolation/cases, step 3 supplies
live masks/targets, step 4 supplies geometry features. No controller imports
task-name-specific branches that bypass these contracts.

## Acceptance gate

- [ ] K=1, bounds, flat/extreme/invalid costs and phase changes are tested.
- [ ] Rollout isolation and candidate-order checks pass at strict tolerance.
- [ ] Nominal task 0 preserved; one valid shifted case completes end to end.
- [ ] Failed grasp, drop, collision, missing map and reference exhaustion are visible.
- [ ] Both MPPI modes produce paired per-case records across supported tasks 0-9.
- [ ] Success-vs-shift, success-vs-rollout/time and failure-phase plots include counts.

## Presentation questions

**Why MPPI?** It refines action sequences by sampling and evaluating nonlinear
rollouts, allowing non-differentiable map/contact costs and a VLA warm start.

**What does temperature change?** Small values concentrate weight on low-cost
candidates; larger values average more broadly. Either extreme can be unhelpful.

**Where might the speedup come from?** Fewer irrelevant perturbations might achieve
similar success with a smaller K; this is the hypothesis to measure, not a result.

**Why execute one action?** Replanning responds to geometry/contact errors and
phase changes before committing the rest of an inaccurate prediction.

**How is this different from earlier RoboMeter work?** Costs use explicit task,
geometry and nominal-reference features; the proposal adds no learned video reward,
IOC fitting or VLA fine-tuning.

