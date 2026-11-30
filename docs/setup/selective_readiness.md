# Selective MPPI with transition readiness

The readiness experiment uses [`selective-readiness.json`](../../configs/mppi/selective-readiness.json) through `--gate-config`. The earlier detector configuration and all recorded runs are available for comparison. [Original selective MPPI guide](selective_mppi.md)

## What happened on Task 7

The original K=8 goal-only benchmark used the same reset for both methods. The replay audit executed each saved action and checked the recorded end-effector position and quaternion, free-joint bowl and plate poses, finger positions, and phase at each action. It recovered the live FSM's separate body-frame grasp measurements, contacts, and reference cursors.

| Matched event | Phase-adaptive MPPI | Original selective MPPI |
| --- | ---: | ---: |
| State entering APPROACH | 13 | 3 |
| Handoff guard | Direct lateral alignment | Descent corridor |
| Lateral grasp error entering APPROACH | 44.1 mm | 120.6 mm |
| Height above grasp pose entering APPROACH | 208.4 mm | 203.4 mm |
| APPROACH actions | 29 | 48 |
| Lateral grasp error entering GRASP | 14.8 mm | 17.4 mm |
| Height above grasp pose entering GRASP | 18.0 mm | 20.0 mm |
| Grasp orientation error entering GRASP | 14.2° | 17.9° |
| Recorded cursor entering GRASP | 27 | 27 |
| First bilateral contact, actions after GRASP entry | 11 | 10 |

The selective detector's opening probe saw 8.4 mm of lateral progress, above its 4.3 mm requirement, with zero clearance violation. Its predicted terminal lateral error was still 118.7 mm. The probe used contiguous reference actions. The live cursor selected `0, 0, 1` over the first three replay steps, which ended with 120.6 mm of error. Both results pointed to a much wider handoff than the baseline's 44.1 mm. The probe was useful as a preview and its progress rule missed this handoff.

The two APPROACH exits used the same cursor 26, rotational command and open gripper command. The baseline XYZ command was `[0.00285, -0.00506, -0.52174]` and the selective command was `[0.02848, -0.01775, -0.54427]` in normalized controller inputs. Their bowl-frame end-effector offsets at GRASP entry were approximately `[51.1, 14.7, 40.7]` mm for the baseline and `[52.8, 12.0, 42.7]` mm for selective MPPI. The two finger joint positions were approximately `[0.0399, -0.0399]` in the published gripper coordinates for both. Both followed the recorded transition from open to close, contacted one side first, then achieved bilateral contact.

At the selective stall, the bowl had risen 11.6 mm and the gripper had risen 15.7 mm relative to the verification anchor. Relative translation drift was 8.05 mm, above the 6.40 mm limit from half the smaller movement norm. The baseline also slipped and reset its anchor once, then confirmed a new grasp with 0.91 mm of relative drift and 1.52 mm of bowl lift. This establishes why confirmation failed. The earlier handoff, different approach motions, and different points in the MPPI sampling stream are coupled in the saved runs. The traces alone cannot assign the slip to one of those factors.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/audit_selective_trace.py outputs/benchmarks/selective-smoke-v2 --task 7 --variant goal_only/x+0.05 --mppi-config .local/selective-smoke-k08-h05.json --output outputs/benchmarks/selective-reliability-audit/task7-new-audit.json
```

## Why the original savings were limited

In the three original commonly successful cases, APPROACH and PLACE entered MPPI immediately in every episode. The coordinated shift also activated MOVE_ABOVE and TRANSPORT immediately, leaving four sampled-motion actions eligible for reference only. The object shift avoided MPPI for twelve TRANSPORT actions, and the nominal run replayed fourteen MOVE_ABOVE actions, four LIFT actions and ten TRANSPORT actions before exhausting its TRANSPORT reference.

The original detector spent 13.16 seconds on the nominal case, where the detector was the first caller to start and validate private workers. The other two commonly successful trials spent 0.10 and 0.41 seconds on detection. Median candidate savings were 10.2% on the three pairs and median wall savings were 2.5%. Snapshot and map work, worker dispatch, real simulation, and guarded non-sampling phases contribute to wall time. A phase that succeeded after an activation has no observed replay counterfactual. The numbers above describe decisions and opportunities to test, rather than which activations were unnecessary.

## Readiness and runtime changes

- **MOVE_ABOVE and TRANSPORT.** Near a potential handoff, estimate lateral error from the live pose and the displacement over the archived reference preview. A preview that descends by more than 1.5 mm while ending outside 1.5 times the relevant lateral handoff band activates existing MPPI. The isolated prediction applies the same check if a probe runs. On the original Task 7 reset this gives a 67.5 mm readiness limit, versus 118.7 mm of lateral error in the old probe.
- **APPROACH.** Near the grasp band, check the first predicted crossing of the live XY and Z grasp bands. A crossing with lateral error above 75% of the XY band activates MPPI. Record vertical error, the bowl-frame gripper offset, orientation error, and finger deviation from the aligned recording. The orientation and finger limits are 0.30 rad and 4 mm. These last two signals are reported for diagnosis because the current optimizer cannot repair them directly.
- **LIFT.** Near the support clearance target or the end of the reference window, check for a predicted descent that leaves inadequate clearance. The existing probe also watches consecutive loss of bilateral finger contact, and the FSM handles actual loss of possession.
- **PLACE.** Near the handoff, flag a projected bowl bottom more than 5 mm below plate support, or a descent entering the 15 mm plate-height band while lateral error exceeds 75% of the release band. The clearance check also evaluates intended contact. The short preview estimates support and plate gap from the live gap and predicted EE height change. This assumes the held transform stays approximately rigid over the probe.

All original geometry, progress, contact, clearance, descent, and exhaustion checks still apply. A handoff is considered near if at most five recorded actions remain or the live error is near its phase boundary. During MOVE_ABOVE and APPROACH that means lateral grasp error within 1.5 times the grasp band. APPROACH also requires height error within twice the grasp height band. LIFT uses 20 mm from the target height, and TRANSPORT and PLACE use 1.5 times the release lateral band. The readiness configuration requests at most one dedicated handoff probe per phase occurrence, subject to the eight-action minimum spacing. Its default disables automatic entry and periodic probes. Entry and periodic probes remain configurable, and near-object, deviation, or contact evidence can still request a probe. A strong archived descent warning can activate MPPI before paying for a native prediction. A native probe previews contiguous guarded recorded commands, while real execution continues to select a cursor from live alignment at each step. The planner reuses the probe only if its full action sequence exactly matches the effective anchor at the same observation.

The readiness configuration reads archived pose arrays directly for routine comparisons. It refreshes the map only for a probe or a planner that needs it. For GRASP, RELEASE and RETREAT with a zero mask, an authorized nonempty reference and no provisional shortcut, the driver returns the same aligned command as the zero-mask planner path without building a map. The original driver still handles missing references, holds and recovery. The gate remains active until the FSM transitions to a new phase.

`--profile-mppi` reports live observation and FSM/alignment separately, along with map time, isolated probe wall time, detector geometry and reference comparison, readout checks, preflight, parent snapshot verification, candidate batch wall time, and MPPI cost calculation. Use the trial wall clock for comparisons. Worker capture, restoration and simulation elapsed sums overlap across processes and are nested inside batch wall time. Probe and preflight subtotals are nested within detector or planning time, depending on where the work occurred.

## Matched development runs

For the eight-sample run, copy `data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json` to a new path and set only `samples` to 8. The command below uses that copy in `.local`. For the 32-sample run, use the original `remaining-k32-h5.json` and a different output folder.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/evaluate_cases.py --case-list configs/evaluation/selective-smoke.json --methods selective_phase_adaptive_mppi phase_adaptive_mppi nominal_replay --gate-config configs/mppi/selective-readiness.json --mppi-config .local/selective-smoke-k08-h05.json --rollout-workers 8 --camera-free-worker --no-rgb --allow-provisional --traces --profile-mppi --output outputs/benchmarks/selective-readiness-k08-new
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/evaluate_cases.py --case-list configs/evaluation/selective-smoke.json --methods selective_phase_adaptive_mppi phase_adaptive_mppi nominal_replay --gate-config configs/mppi/selective-readiness.json --mppi-config data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json --rollout-workers 8 --camera-free-worker --no-rgb --allow-provisional --traces --profile-mppi --output outputs/benchmarks/selective-readiness-k32-new
```

`summary.json` reports controlled pairs, both-success pairs, phase activation counts and paired reductions in wall time, candidate sequences and hypothetical simulator steps. The five cases were used in detector development. Run independent cases before drawing conclusions about reliability. Replay the Task 7 development case after each comparison with `audit_selective_trace.py` to inspect handoff mechanisms.

At K=8 on Task 7, the new check activated MOVE_ABOVE at state zero. The archived preview descended 3.30 mm and ended 118.6 mm from lateral grasp alignment. The selective run reproduced the original baseline's 151 actions, phase labels, EE poses, finger states and bowl poses exactly. It restored success while using the same 892 candidate sequences. Early baseline control and its sampling history remain coupled in this comparison.

### K=8, H=5 results

The local run `outputs/benchmarks/selective-readiness-k08` used eight camera-free workers and state-only live observations. Both MPPI methods succeeded on the same four cases and stalled on Task 5. Nominal replay succeeded on the nominal case. Every stored array in all five existing MPPI traces and all five nominal-replay traces exactly matched the original K=8 run.

| Metric across all completed cases | Existing MPPI | Selective MPPI |
| --- | ---: | ---: |
| Native success | 4/5 | 4/5 |
| Median wall time | 96.36 s | 90.46 s |
| Median planning time | 69.66 s | 67.25 s |
| Median map time | 17.56 s | 14.09 s |
| Median prediction sequences | 836 | 782 |
| Median hypothetical simulator steps | 4,172 | 3,894 |

Across all five pairs, median reductions were 6.13% in wall time, 1.79% in prediction count, and 1.85% in hypothetical steps. Among the four shared successes the reductions were 6.15%, 4.13%, and 3.99%, respectively. The coordinated Task 0 shift took 93.82 seconds with selective MPPI and 85.64 seconds with existing MPPI even though prediction count dropped from 836 to 821.

Median detector time was 0.100 s, with a median of 0.090 s for native predictions. The median of archived reference comparison was 0.003 s and the median of other cheap checks was below 0.001 s. The original selective run's median detector time was 0.414 s. The readiness run usually performed preflight during planning, so some startup work moved out of the detector subtotal. Median selective wall components included 14.09 s for maps, 5.08 s for parent snapshot capture and verification, 1.25 s for candidate costs, and 2.59 s combined for live observation and FSM/alignment. Worker dispatch, restores and stepping accounted for a median of 60.62 s per episode. Exact anchor reuse occurred zero times in this run.

Selective activation counts were MOVE_ABOVE 5/5, APPROACH 5/5, LIFT 2/4, TRANSPORT 4/4 and PLACE 4/4. A phase can activate after replaying part of its reference. The ledger carries those action counts and timings separately.

### K=32, H=5 results

The local run `outputs/benchmarks/selective-readiness-k32` used the same five cases, settings and profiler with the normal 32-candidate budget.

| Metric across all completed cases | Existing MPPI | Selective MPPI |
| --- | ---: | ---: |
| Native success | 4/5 | 4/5 |
| Mean / median wall time | 138.84 / 143.68 s | 127.24 / 132.29 s |
| Mean / median planning time | 119.40 / 123.30 s | 109.63 / 114.84 s |
| Median map time | 12.82 s | 10.14 s |
| Median prediction sequences | 2,820 | 2,566 |
| Median hypothetical simulator steps | 14,084 | 12,814 |

Across all five pairs, median reductions were 7.93% in wall time, 6.02% in prediction sequences and 6.04% in hypothetical steps. Across the four shared successes, the reductions were 8.58%, 7.51% and 7.53%. Both methods succeeded on the same cases. Nominal replay succeeded on the nominal scene only.

Task 7 again reproduced every baseline trace array, with 134 real actions and 3,140 prediction sequences per method. It took 157.34 seconds with selective MPPI and 155.16 seconds with the baseline. The provisional Task 5 object shift exhausted the GRASP reference at 65 actions in both methods. At K=8 both methods instead stalled after 93 actions.

The median selective detector time was 0.099 s, with a median of 0.090 s for native predictions. Parent snapshot capture and verification took a median of 3.80 s and candidate cost calculation took 2.38 s. Worker batch wall time was 108.61 s. The median worker restoration elapsed sum was 53.99 s across overlapping workers. Probe reuse again occurred zero times. The medians for sampled planning calls were 88 for the baseline and 80 for selective MPPI.

Selective activation counts were MOVE_ABOVE 5/5, APPROACH 5/5, LIFT 1/4, TRANSPORT 4/4 and PLACE 4/4. The median episode activated MPPI in 80% of eligible phases and used it for 95.9% of eligible real actions. At K=8 those medians were 100% and 96.2%. Both comparisons match baseline reliability on this five-case development set. A held-out comparison is needed to estimate reliability and speed on new shifts.

## Regression checks

The full portable suite passed 514 tests with three skips. Three focused native WSL checks passed. They covered reference-probe equivalence, snapshot isolation, and exact disabled-gate parity with profiling enabled. For both budgets, the ledger checksum matched, every method shared its case's reset hash, and the selective preflight, probe and MPPI counts reconciled to the total simulated work. The detector's measured subtotals fit within its inclusive time on every trial.

## Preselected holdouts

See the [holdout evaluation protocol](selective_holdout_evaluation.md) for the checkpointed comparison, trace audit, and reporting commands.

The small-shift list selects one case per available task and variant family from the original 108-case scope. The large-shift list selects one per task from the 45-case scope, rotating the preferred family by task ID. Magnitude, axis and sign preferences alternate by task and family with deterministic ties. Both lists exclude the development cases and provisional Task 5 data. They use frozen case membership and task metadata, with no selection based on selective MPPI outcomes.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/evaluate_cases.py --case-list configs/evaluation/selective-readiness-holdout-small.json --methods selective_phase_adaptive_mppi phase_adaptive_mppi nominal_replay --gate-config configs/mppi/selective-readiness.json --mppi-config data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json --rollout-workers 8 --camera-free-worker --no-rgb --traces --profile-mppi --output outputs/benchmarks/selective-readiness-holdout-small
```

For the larger shifts, add `--config configs/evaluation/shift-15-20cm.json`, use `--case-list configs/evaluation/selective-readiness-holdout-large.json`, and give the run a new output folder. The full 108-case and 45-case command variants are in the [original evaluation guide](selective_mppi.md#compare-paired-runs).

## Changed files

- Readiness detector, experimental driver, and reporting in [`transition_readiness.py`](../../src/phase_mppi/evaluation/transition_readiness.py), [`adaptation_gate.py`](../../src/phase_mppi/evaluation/adaptation_gate.py), [`selective_method.py`](../../src/phase_mppi/evaluation/selective_method.py), and [`selective_analysis.py`](../../src/phase_mppi/evaluation/selective_analysis.py).
- Optional profiling and replay analysis in [`evaluate_cases.py`](../../scripts/evaluate_cases.py), [`audit_selective_trace.py`](../../scripts/audit_selective_trace.py), [`mppi_method.py`](../../src/phase_mppi/evaluation/mppi_method.py), [`mppi.py`](../../src/phase_mppi/controllers/mppi.py), [`simulator.py`](../../src/phase_mppi/controllers/simulator.py), and [`rollouts.py`](../../src/phase_mppi/controllers/rollouts.py).
- New [readiness config](../../configs/mppi/selective-readiness.json), [small-shift holdout](../../configs/evaluation/selective-readiness-holdout-small.json) and [large-shift holdout](../../configs/evaluation/selective-readiness-holdout-large.json), with tests in [`test_selective_mppi.py`](../../tests/test_selective_mppi.py) and [`test_evaluation_live.py`](../../tests/test_evaluation_live.py).
