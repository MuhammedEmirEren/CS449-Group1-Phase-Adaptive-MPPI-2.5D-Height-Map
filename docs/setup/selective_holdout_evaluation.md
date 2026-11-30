# Readiness-based selective MPPI holdout evaluation

The experiment scores the unchanged [readiness configuration](../../configs/mppi/selective-readiness.json) on the frozen [20-case small-shift list](../../configs/evaluation/selective-readiness-holdout-small.json) and [eight-case large-shift list](../../configs/evaluation/selective-readiness-holdout-large.json). Each case uses eight private CPU workers, K=32, H=5, the 320-action episode cap, the shared cost and phase settings, and camera-free live and candidate observations. Both methods record state/action traces and collect the same timing breakdown. Method order alternates by frozen case position. Trials execute serially on the same host.

## Run and resume

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/run_readiness_holdouts.py --output outputs/benchmarks/selective-readiness-holdouts
```

Run the same command to resume. The harness verifies the case lists, configuration and source digests against the run identity. Each trial promotes its record, trace and step diagnostics to a checksum-verified checkpoint after completion. An interrupted or infrastructure-failed attempt has its own directory and the next invocation retries that trial. A completed manipulation failure is a scored result. The harness requires the two methods to share an exact reset hash before accepting the pair. It uses the existing manifest hash-or-pose check to confirm the frozen reset.

The combined analysis can be produced once both cohort summaries are complete.

```powershell
$env:MPLCONFIGDIR = (Join-Path (Get-Location) ".local/readiness-matplotlib")
.venv\Scripts\python scripts/analyze_readiness_holdouts.py outputs/benchmarks/selective-readiness-holdouts --output outputs/benchmarks/selective-readiness-holdouts/report
```

Each cohort directory contains its frozen run identity, checkpoints, original attempts, ledger, and paired summary. Each completed attempt has `trace.npz` and `steps.json`, including measured phase guards, reference cursor, contact and possession evidence, and the lowest-score candidate's term values when the planner scores candidates. The report contains `analysis.json`, `groups.csv`, `phases.csv`, `disagreements.json` and four PNG plots.

## Counting and comparison rules

Success is native LIBERO success. Runtime, prediction sequences, and hypothetical steps use `100 × (baseline − selective) / baseline` on each exact reset pair. The report separates all completed pairs from pairs in which both methods succeed. Prediction sequences and hypothetical steps include the isolation preflight and detector. MPPI candidate sequences count new sampled trajectories. Detector predictions are separate.

A completed reference-only occurrence follows guarded replay until a successful handoff or native success. Immediate activation means MPPI starts before a reference-only action in that occurrence. Delayed activation means at least one reference-only action was executed. Activation is measured in control actions from phase entry and as a percentage of observed phase duration. Terminal failure and transition to recovery are separate counts.

The phase report pairs the same phase and ordinal occurrence within each case. Candidate and wall-time differences describe the observed runs, including any differences in phase duration. Gross candidate slots bypassed count 32 per reference-only action. That is a budget count. Whether a bypass was physically safe or an activation could have been omitted requires a counterfactual from the same phase-start state.

Per-phase elapsed wall time sums the measured decisions and real execution intervals. Episode time uses the evaluator's trial clock. Detector and planner subtotals have their own scopes. The per-worker capture, restore and stepping elapsed sums overlap and belong inside worker batch wall time.

Trace disagreements record the first normalized action difference over `1e-5` and the first measured divergence over 2 mm in end-effector or bowl position, 2° in end-effector orientation, or 3 mm in finger position. Later handoffs are compared by physical phase occurrence. Candidate clearance terms and measured placement or support gaps have different units. Replay-only frames lack sampled candidate terms.

## Small-shift results

| Metric across 20 completed pairs | Existing MPPI | Readiness MPPI |
| --- | ---: | ---: |
| Native success | 19/20 | 18/20 |
| Mean / median episode time | 149.54 / 152.57 s | 140.92 / 142.12 s |
| Total / median planning time | 2,569.85 / 131.34 s | 2,421.21 / 123.34 s |
| MPPI calls, total | 2,015 | 1,854 |
| MPPI candidate sequences, total | 64,480 | 59,328 |
| Detector prediction sequences, total | 0 | 27 |
| Hypothetical steps, total | 322,043 | 296,582 |
| Real control steps, total | 2,437 | 2,471 |
| Height-map time, total / median | 266.64 / 13.54 s | 225.91 / 11.42 s |
| Detector time, total / median | 0 / 0 s | 17.74 / 0.110 s |
| Eligible phases / control steps using MPPI, median | 100% / 100% | 80% / 91.1% |

Median paired runtime, prediction-sequence, and hypothetical-step reductions were 4.45%, 5.85%, and 5.76% across all 20 pairs. On 18 shared successes they were 4.99%, 5.85%, and 5.76%. Both methods stalled on the Task 3 coordinated Y −10 cm shift. The one disagreement was the Task 0 object-only case below.

MPPI activated in 19/20 MOVE_ABOVE, 20/20 APPROACH, 4/20 LIFT, 18/19 TRANSPORT, and 19/19 PLACE occurrences. In eight goal-only shifts, MOVE_ABOVE activated seven times on the descent-readiness check. Six of those activations came after reference replay. All eight APPROACH occurrences activated on descent outside live alignment, and six LIFT occurrences completed on replay. This shows which checks dominate even when the bowl starts at its nominal location. Their necessity depends on a controlled replay comparison from those phase starts.

## Large-shift and combined results

| Metric | Large existing | Large selective | Combined existing | Combined selective |
| --- | ---: | ---: | ---: | ---: |
| Native success | 8/8 | 8/8 | 27/28 | 26/28 |
| Mean / median episode time (s) | 159.73 / 162.50 | 150.00 / 150.74 | 152.45 / 154.99 | 143.52 / 144.86 |
| Total / median planning time (s) | 1,100.72 / 139.93 | 1,027.03 / 127.70 | 3,670.57 / 133.20 | 3,448.24 / 125.20 |
| MPPI calls, total | 856 | 805 | 2,871 | 2,659 |
| MPPI candidate sequences, total | 27,392 | 25,760 | 91,872 | 85,088 |
| Detector predictions, total | 0 | 8 | 0 | 35 |
| All prediction sequences, total | 27,424 | 25,800 | 91,984 | 85,235 |
| Hypothetical steps, total | 136,804 | 128,632 | 458,847 | 425,214 |
| Real control steps, total | 1,016 | 1,048 | 3,453 | 3,519 |
| Total / median height-map time (s) | 112.92 / 13.98 | 94.07 / 11.97 | 379.56 / 13.90 | 319.98 / 11.49 |
| Total / median detector time (s) | 0 / 0 | 15.16 / 0.113 | 0 / 0 | 32.89 / 0.112 |
| Median eligible phases / control steps using MPPI | 100% / 100% | 80% / 93.3% | 100% / 100% | 80% / 91.6% |

| Matched comparison | Pairs | Median wall reduction | Median MPPI candidate reduction | Median total prediction reduction | Median hypothetical-step reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small, all completed | 20 | 4.45% | 5.89% | 5.85% | 5.76% |
| Small, shared successes | 18 | 4.99% | 5.89% | 5.85% | 5.76% |
| Large, all and shared successes | 8 | 5.74% | 4.07% | 4.03% | 4.06% |
| Combined, all completed | 28 | 4.45% | 5.38% | 5.34% | 5.30% |
| Combined, shared successes | 26 | 4.99% | 5.38% | 5.34% | 5.30% |

All 56 trials are complete and the 28 pairs have identical reset hashes. Both methods passed the frozen manifest reset check on every trial. The observed difference is one lost selective success, or 3.6 percentage points across the pooled cases. There were 26 shared successes and one shared failure. The experiment shows a reduction in median runtime and predicted work on successful trials, with a reliability regression on one unseen scene. These cohorts are too small to establish reliability parity.

| Variant family, both shift sizes | Existing success | Selective success | Median wall reduction on shared successes |
| --- | ---: | ---: | ---: |
| Goal only | 13/13 | 13/13 | 6.27% |
| Object only | 8/8 | 7/8 | 3.98% |
| Coordinated layout | 6/7 | 6/7 | 2.34% |

The task and shift-magnitude breakdowns, mean reductions, and timing distributions for each group are in `report/analysis.json` and `report/groups.csv`. The combined figures weight each matched case equally.

## Why the rollout savings stayed small

| Phase | Occurrences | Completed on replay | Immediate MPPI | MPPI after replay | Mean / median activation position | Net sampled sequences saved | Net phase wall time saved (s) | Terminal failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOVE_ABOVE | 28 | 2 | 17 | 9 | 22.2% / 0% | 3,616 | 222.24 | 0 |
| APPROACH | 28 | 0 | 26 | 2 | 0.2% / 0% | −1,184 | −159.15 | 0 |
| GRASP | 28 | — | — | — | — | 0 | 37.53 | 0 |
| LIFT | 28 | 22 | 2 | 4 | 3.6% / 2.6% | 3,136 | 101.30 | 1 |
| TRANSPORT | 27 | 1 | 24 | 2 | 4.1% / 0% | 1,600 | 54.92 | 0 |
| PLACE | 27 | 0 | 26 | 1 | 1.6% / 0% | −384 | −13.85 | 0 |
| RELEASE | 27 | — | — | — | — | 0 | 6.03 | 1 |

Negative values mean selective MPPI spent more work in the phase. Activation position is relative to the phase's observed duration. GRASP and RELEASE were guarded zero-mask phases. Both methods had one terminal LIFT failure, and the selective method had the additional terminal RELEASE failure. The gate completed 22 of 28 LIFT occurrences on replay and sampled during every APPROACH and PLACE occurrence. A total of 8,896 gross candidate slots were bypassed. The measured net reduction was 6,784 sampled sequences, with APPROACH and PLACE using 1,568 extra sequences as execution durations changed downstream.

MOVE_ABOVE most frequently activated on phase-target geometry change (15 occurrences), followed by descent before readiness (11). APPROACH activated most often on descent outside live alignment (26). TRANSPORT was driven mainly by phase-target geometry (19) and off-reference robot state (9). PLACE most often activated on descent outside live alignment (18), followed by off-reference state (8). LIFT activations came from reference exhaustion (4) and changed held-bowl offset (2).

In the 13 goal-only cases, descent readiness activated MOVE_ABOVE 11 times, nine after replay. Descent outside live alignment activated all 13 APPROACH occurrences. Ten LIFT occurrences completed on replay. This points to the pickup handoff checks as the main barrier to more savings during goal-only shifts. The observation identifies a place to test the checks with a counterfactual, especially since an early pickup handoff caused the Task 7 development failure.

Combined median worker-batch wall time was 124.48 s for existing MPPI and 118.09 s for selective MPPI. Median parent snapshot time was 4.68 vs 4.41 s, candidate-cost time 3.41 vs 3.13 s, and map time 13.90 vs 11.49 s. Across all selective trials, 35 probes took 3.50 s. Of the 32.89 s charged to the detector, 29.07 s was native preflight on trials where the detector requested the first rollout. The median remained 0.112 s per trial. Exact anchor reuse occurred zero times.

## Trace findings

### Small shift, Task 0 object only Y −5 cm

Existing MPPI succeeded in 119 actions. Selective MPPI stopped in RELEASE at 116 actions with `reference_horizon_exhausted`. The traces match through grasp verification. Both reached LIFT at state 63, cursor 53, with bilateral contact, 22.60 mm of source clearance, and 3.34 mm of measured relative translation during grasp verification.

At that state, selective replay used a normalized vertical command of 0.830 compared with 0.695 from the baseline. The LIFT probe found 21.89 mm of progress and zero clearance violation in its three-action window. Its endpoint was 44.49 mm above the source support, below the 50 mm physical LIFT exit criterion. The gate permitted the predicted upward progress. The selective run entered TRANSPORT one action earlier with 54.34 mm of clearance, versus 56.31 mm for the baseline. It replayed five TRANSPORT actions before activating on `robot_off_reference`. Both transitioned to PLACE at cursor 64, with the selective bowl about 14 mm higher above plate support.

Both reached RELEASE at cursor 76 and exhausted the reference at cursor 78. At exhaustion the selective bowl bottom was 6.48 mm below plate support, with 13.63 mm of lateral error and bilateral contact. The existing release guard withheld the extra opening command because the placement violated its penetration limit. At the comparable baseline decision the bottom was 0.91 mm above the plate, with 12.20 mm of lateral error. Its extra opening command produced native success. The trace ties the first divergence to replaying LIFT and the proximate failure to the release guard. It also shows different TRANSPORT actions and downstream sampling history, so attributing the final penetration to LIFT alone requires a counterfactual.

## Follow-up experiments

1. Replay the Task 0 case from a common LIFT snapshot. Toggle optimization in LIFT and the first TRANSPORT actions separately, preserving the sampling stream for the downstream comparison. Track pose and possession into RELEASE. This separates the influence of the two replay intervals from the later search trajectory.
2. Test a separate gate configuration on development cases that judges geometry against the remaining swept path and the current phase's correctable axes. For goal-only shifts, test whether the same phase-start state can complete MOVE_ABOVE and APPROACH on guarded replay before adjusting either descent check. Keep the current readiness configuration as the reference.
3. Profile worker dispatch and snapshot restoration with exact trace parity as the first performance target. Compare the existing static map-cache and snapshot-decoding options in a separate matched run. Probe execution was a small component here and exact anchor reuse was rare enough to provide zero savings in this run.

This evaluation used the two prepared holdouts. The full frozen campaigns are available for a later comparison.
