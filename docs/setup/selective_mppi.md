# Selective Phase-Adaptive MPPI

The [transition-readiness follow-up](selective_readiness.md) documents the Task 7 diagnosis, the separate readiness configuration, profiling, and matched evaluation.

Select `selective_phase_adaptive_mppi` in the evaluator or **Selective Phase-Adaptive MPPI** in the inspector. The method tests whether it can preserve native LIBERO success while reducing the number of sampled rollouts. It uses the same MPPI settings, costs, workers, live FSM, and reference aligner as `phase_adaptive_mppi`.

## What activates MPPI

The live FSM updates on every real observation. Each eligible occurrence of `MOVE_ABOVE`, `APPROACH`, `LIFT`, `TRANSPORT`, or `PLACE` starts in `REFERENCE_ONLY`. The gate runs only while the FSM permits planning and the mask and noise settings have at least one sampleable axis.

1. **Inspect the aligned commands.** Keep recorded rotation and translation within the current reference segment and enforce the motion phase's gripper mode. A leading descent command outside the live XY alignment band activates MPPI. If a later action in the probe would descend outside that band, shorten the probe at that action. An exhausted reference activates the planner's existing continuation where the FSM permits a reference hold. The experimental `stop` setting ends the trial at that point.
2. **Compare phase-relevant geometry.** Compare the live bowl during pickup and the live plate during transport or placement against the aligned recorded poses. For lift, check source support height. During carrying, compare the gripper-relative bowl offset. Check end-effector deviation on the current objective axes. A threshold crossing while the live objective error is outside its band activates MPPI. A moved or rotated nearby object can prompt a probe, including a shifted plate on a pickup path.
3. **Monitor live progress and contacts.** Track error over a rolling window and reset the window when the objective switches between centering and descent. A full window without enough progress, while the target is still outside its band plus the progress tolerance, activates MPPI. Consecutive penetrating, unexpected contacts also trigger it. Pending possession loss and recovery are handled by the existing FSM guards.
4. **Probe one guarded reference sequence when scheduled.** The isolated native rollout starts from the complete live snapshot. It checks progress on the current objective axes, footprint clearance, unexpected MuJoCo contacts, and consecutive loss of bilateral finger contact in carrying phases. An unsuccessful terminal prediction, excessive clearance violation, out-of-bounds footprint, exact-check requirement, unexpected contact, or confirmed predicted loss activates MPPI. Outside the objective band, the probe triggers on worsening beyond the phase tolerance or on inadequate progress when the recorded displacement predicts meaningful improvement. The required improvement is the smallest of the phase tolerance, half the expected improvement, and half the distance outside the band. Highly decisive live evidence can activate MPPI immediately and skip the probe.

MPPI stays active until the FSM leaves the phase, even if the monitored error improves. Every new phase occurrence starts with a fresh decision. The gate clears prior warm-start corrections on activation. Non-sampling phases continue through their existing gripper, hold, release, retreat, or recovery paths. The selective experiment uses the detector for sampled pickup motion on provisional Task 5. The existing task-specific grasp handling still applies.

The probe uses the guarded recording. MPPI can also shape its own prior toward the live target or pad it at the reference tail. An activating probe is reused for candidate zero only when its whole action sequence exactly matches that prior at the same live observation. Both paths use the existing snapshot and RNG isolation checks. The phase is held fixed during the short prediction, and the real FSM decides whether it has completed after the action is executed.

## Detector configuration

The default detector file is [`configs/mppi/selective.json`](../../configs/mppi/selective.json). Copy it to a new path and pass `--gate-config` for a separate run. Use `--mppi-config` independently to select the optimizer settings.

| Parameters | Defaults and behavior |
| --- | --- |
| `enabled` | `true`. Set to `false` to run the existing MPPI execution path under the experimental method name. |
| `target_shift_m`, `target_rotation_rad` | 0.035 m along the objective axes and 0.30 rad. |
| `support_height_shift_m`, `held_offset_m`, `reference_deviation_m` | 0.018 m, 0.025 m, and 0.060 m. |
| `obstacle_shift_m`, `obstacle_watch_radius_m` | Request a probe for another object shifted more than 0.020 m or rotated beyond the rotation threshold within 0.130 m of the reference preview. |
| `clearance_violation_m`, `contact_penetration_m` | 0.012 m excess over the existing map clearance margins and 0.001 m signed physical contact penetration. |
| `placement_error_band_m`, `prediction_min_gain_m` | A 0.015 m distance band for the PLACE descent objective and a 0.001 m minimum required gain before inadequate probe progress can trigger adaptation. |
| `progress_window_steps`, `progress_min_m` | A window of 16 control steps. Minimum progress is 5 mm in MOVE_ABOVE/TRANSPORT, 4 mm in APPROACH/PLACE, and 3 mm in LIFT. |
| `prediction_horizon`, `prediction_on_entry` | Five steps, bounded by the current reference segment and descent guard. Probe at phase entry by default. |
| `prediction_interval_steps`, `prediction_min_interval_steps` | Repeat every 16 steps, with at least eight steps between probes. Set the periodic interval to zero to use only entry and risk-triggered probes. |
| `confirmation_steps` | Three consecutive observed penetrations or predicted frames without bilateral contact. |
| `reference_exhaustion`, `diagnostics` | Use `activate_mppi` or `stop` for exhaustion and `phase` or `steps` for logging. Step logging includes every detector evaluation while following the reference. |

The detector reuses the live observer and archived state at the aligned cursor. It builds or refreshes a height map for a probe or planner call, reusing it when both need it at the same step. The inspector can still generate its usual start and final plotting maps.

## Run one case

The commands use Windows PowerShell and the existing WSL 2 launcher. On Ubuntu, start the command with `bash scripts/run_local_libero.sh`. See [the simulator setup](benchmark_runs.md) for dependencies.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/inspect_case.py --task 7 --init 0 --variant goal_only/x+0.05 --mode selective --mppi-config data/evaluation/libero-spatial-108/configs/task7-rerun-k32-h5.json --rollout-workers 8 --camera-free-worker --defer-video --output outputs/inspection/selective-task7-first
```

In the browser inspector, select **Selective Phase-Adaptive MPPI** and open **Phase timeline**. Each sampled phase shows whether and when MPPI started. Selecting a repaired phase jumps to the first activated step and shows the reason. `status.json` includes the trial ledger, and `selective/timeline.json` includes per-action mode and activation data.

## Compare paired runs

Use all three methods in one invocation for identical reset rules, episodes, runtime, camera settings, and MPPI configuration. Use a fresh output path. The five smoke cases include nominal, goal-only, coordinated, an object-only cookie-box pickup, and the provisional Task 5 shift that exhausted the recorded grasp in the prior evaluation. Use matching K and H for both MPPI methods.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/evaluate_cases.py --case-list configs/evaluation/selective-smoke.json --methods selective_phase_adaptive_mppi phase_adaptive_mppi nominal_replay --mppi-config data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json --rollout-workers 8 --camera-free-worker --no-rgb --traces --allow-provisional --output outputs/benchmarks/selective-smoke-new
```

After reviewing the smoke results, the same command can select the exact prior 108 cases with `--case-list data/evaluation/libero-spatial-108/ledger.jsonl`. The JSONL reader uses one entry per distinct case. The prior published outcomes used multiple K/H configurations. A new run with a common budget for both compared methods gives a controlled timing comparison and defines a new baseline. For the 45 larger shifts, use `--config configs/evaluation/shift-15-20cm.json --case-list data/manifests/variants/shift-15-20cm/cases.json`. Both commands need a separate output directory. Use `--list-cases` to inspect the exact selection before launching.

### Read the results

- `ledger.jsonl` keeps native success, real step count, trial wall time, map and planner time, termination, and total prediction work in the usual fields. The trial clock starts at reset after reference preparation. The optional `selective` field records each occurrence's half-open state-index interval, initial decision, trigger step and reasons, measurements, timings, and action and rollout counts. Step logs are optional. `ledger.csv` and trajectory NPZ files keep their usual columns and arrays.
- The detector time includes its own probes and any preflight first requested by the detector. Map time is measured separately. MPPI candidate counts represent newly simulated sequences. Total sequences include the detector and the isolation preflight. The raw ledger records all three counts and any reused anchors.
- `summary.json` adds `selective_comparison` when both MPPI methods are selected. It reports mean and median runtime, planning time, sampled calls and rollouts, detector overhead, per-phase activation rates, per-family results, and outcome disagreements. It shows all completed trials, completed pairs, and pairs where both methods succeeded. Reductions use `100 * (baseline - selective) / baseline` per case.

A short probe observes the current phase over a limited window. A nearby-object check uses object centers, and the 2.5D map approximates gripper and carried-object clearance. The gate can activate on healthy motion or miss a problem that first becomes visible later. The controller cannot adjust wrist rotation or fix a grasp via sampled gripper commands. Measuring the detector's missed or unnecessary activations requires a separate counterfactual experiment from matched phase-start snapshots.

## Five-case smoke results

The local run in `outputs/benchmarks/selective-smoke-v2` used a copy of `remaining-k32-h5.json` with `samples` set to 8 for both MPPI methods. It used horizon 5, eight CPU workers, state-only observations, and camera-free candidate workers. All three methods matched the same reset hash within each case. The reduced budget kept this development run separate from the published benchmark.

| Method | Native success | Mean / median wall time | Median candidate sequences | Median simulated steps |
| --- | --- | --- | --- | --- |
| Nominal VLA replay | 1/5 | 2.4 / 2.3 s | 0 | 0 |
| Phase-adaptive MPPI | 4/5 | 99.6 / 103.7 s | 836 | 4,172 |
| Selective Phase-Adaptive MPPI | 3/5 | 90.8 / 97.3 s | 688 | 3,427 |

For the three cases where both MPPI methods succeeded, median paired reductions were 2.5% in wall time and 10.2% in candidate sequences. The detector's median time across all five selective trials was 0.41 s. It activated during all five APPROACH occurrences and one of the three LIFT occurrences. On the nominal case, TRANSPORT switched to MPPI after ten reference-only actions because the aligned segment was exhausted.

On the Task 7 goal-only shift, the existing MPPI method succeeded and selective MPPI stalled during GRASP. Both MPPI methods stalled on the provisional Task 5 shift. The smoke run exposed a success regression at the tested budget. The 108-case and 45-case campaigns are ready for separate evaluation runs.

The portable suite passed 511 tests with three skips. A subsequent focused rerun passed 11 tests after tightening contact accumulation across observation gaps and keeping physical checks enabled on predictions of native success. The full smoke timing table predates those edge-case refinements. Three native WSL checks passed, covering probe equivalence and snapshot isolation, disabled-gate parity, and existing rollout isolation. A 20-step inspector run on the final code produced the expected reference-to-MPPI timeline and a verified deferred video.

## Implementation files

- New detector, method, and report modules in [`adaptation_gate.py`](../../src/phase_mppi/evaluation/adaptation_gate.py), [`selective_method.py`](../../src/phase_mppi/evaluation/selective_method.py), and [`selective_analysis.py`](../../src/phase_mppi/evaluation/selective_analysis.py).
- Shared rollout and planning support in [`simulator.py`](../../src/phase_mppi/controllers/simulator.py), [`rollouts.py`](../../src/phase_mppi/controllers/rollouts.py), [`mppi.py`](../../src/phase_mppi/controllers/mppi.py), and [`alignment.py`](../../src/phase_mppi/phases/alignment.py).
- Trial and benchmark integration in [`mppi_method.py`](../../src/phase_mppi/evaluation/mppi_method.py), [`runner.py`](../../src/phase_mppi/evaluation/runner.py), [`ledger.py`](../../src/phase_mppi/evaluation/ledger.py), and [`evaluate_cases.py`](../../scripts/evaluate_cases.py).
- Inspector integration in [`inspection.py`](../../src/phase_mppi/evaluation/inspection.py), [`inspection_plots.py`](../../src/phase_mppi/evaluation/inspection_plots.py), [`inspect_case.py`](../../scripts/inspect_case.py), [`index.html`](../../scripts/inspector/index.html), and [`app.js`](../../scripts/inspector/app.js).
- New [detector settings](../../configs/mppi/selective.json), [smoke-case list](../../configs/evaluation/selective-smoke.json), and [portable tests](../../tests/test_selective_mppi.py), with native regression checks added to [`test_evaluation_live.py`](../../tests/test_evaluation_live.py). The [project README](../../README.md) links to this guide.
