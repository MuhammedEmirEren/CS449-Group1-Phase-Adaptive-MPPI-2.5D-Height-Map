# Experiment 2: elapsed-step reference alignment

**Question.** Does picking the recorded VLA action by measured physical progress
work better than picking it by the number of real control steps spent in the
current manipulation phase?

The original controller (`phase_adaptive_mppi`) compares live progress toward the
FSM's live target with the recorded phase-progress profile, then selects the
matching recorded action. The new method, `phase_adaptive_mppi_elapsed_reference`,
changes only that selection:

```
reference_index = min(segment_start + elapsed_phase_steps, segment_stop)
```

`segment_start` and `segment_stop` are the half-open recorded action segment
`[start, stop)` of the live FSM phase. `elapsed_phase_steps` counts the real
control steps executed since the FSM entered the current phase occurrence.

## What stays the same

- The recorded VLA trajectory, phase annotations and segments, masks, height map,
  live targets, nominal-deviation cost and the MPPI settings.
- Truncate/exhaustion behaviour. The final recorded action of a segment is offered
  once. Then the segment returns zero horizon, and the existing phase-specific
  padding, `reference_hold` and reference-tail actions apply.
- The live FSM decides all phase transitions. When a recorded segment ends, the
  phase does not change. The controller keeps working in the same phase until the
  FSM's own guards detect a transition.
- Warm-start compatibility. MPPI reuses its plan only when the phase, segment and
  mask are unchanged and the new cursor is the previous cursor plus one. With
  elapsed steps that holds on every step inside a phase, except at phase entry.

## Counter rules

- The counter resets on every new FSM phase occurrence. An occurrence is
  identified by the length of the FSM phase history, so `MOVE_ABOVE → RECOVER →
  MOVE_ABOVE` restarts the count.
- The entry step comes from the FSM's own phase-entry time (`entered_at`). Steps
  taken before planning is allowed, such as observation holds, still count.
  Synthetic providers that have no core memory fall back to the first alignment
  call (`entry_source: first_alignment`).
- Only real observations advance the counter. MPPI candidate rollouts never call
  the aligner. A repeated observation at the same state index returns the earlier
  result unchanged.
- The cursor never leaves the phase segment. The physical-progress look-ahead
  limit (`max_cursor_advance_steps`) is not used, because elapsed steps are not
  noisy.

## Run it

Use the same command as the other MPPI benchmarks and add the new method name. Each
comparison needs its own output directory:

```
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/evaluate_cases.py --case-list configs/evaluation/full-space-hard-cases.json --methods phase_adaptive_mppi_elapsed_reference phase_adaptive_mppi --mppi-config data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json --rollout-workers 8 --camera-free-worker --no-rgb --traces --allow-provisional --output outputs/benchmarks/elapsed-reference
```

The method identity matches `phase_adaptive_mppi` except for `name` and
`reference_index: "elapsed_steps"`. The baseline identity is unchanged, so earlier
ledgers remain comparable.

## Diagnostics

Each ledger record of the new method includes:

- `reference_alignment_steps`: one row per real control step, with
  - `reference_index`, the selected recorded action, and `segment`;
  - `elapsed_phase_steps`, `entry_index` and `entry_source`;
  - `progress_reference_index`, the index the physical-progress policy would have
    chosen (computed as a shadow, never executed), and
    `index_minus_progress_index`;
  - `physical_progress`, `usable_horizon`, `segment_overrun_steps`, which counts
    steps after the final recorded action;
  - `planning_reason`, `alignment_reason`, `reference_mode`,
    `reference_padding_steps` and `warm_start_used`.
- `reference_alignment`: a summary for each phase occurrence, covering steps,
  first and last reference index, exhausted steps, warm-start steps, and the mean
  and maximum offset from the progress index.

## Code

- Policy and cursor: [`alignment.py`](../../src/phase_mppi/phases/alignment.py)
  (`AlignmentPolicy.reference_index`, `PhaseAligner._elapsed`, `phase_entry`).
- Wiring: [`providers.py`](../../src/phase_mppi/phases/providers.py)
  (`build_components(reference_index=...)`) and
  [`mppi_method.py`](../../src/phase_mppi/evaluation/mppi_method.py)
  (`ElapsedReferencePhaseAdaptiveMPPI`).
- Tests: [`test_phase_alignment.py`](../../tests/test_phase_alignment.py),
  [`test_evaluation.py`](../../tests/test_evaluation.py) and
  [`test_evaluation_live.py`](../../tests/test_evaluation_live.py).

## Results (45 frozen hard cases, macOS, 2026-12-05)

Run with `scripts/run_elapsed_reference_campaign.py`, which runs both methods per case in
one process and archives results in
`data/evaluation/libero-spatial-108-phase-ablation/elapsed-reference/` (`comparison.json`,
`ledger.csv`, `cases/`). All 45 reset hashes matched between the two methods. The
same-machine baseline reproduced the archived WSL warm-start baseline exactly: 45/45 cases
had the same outcome, with 40 successes.

| | Physical progress (baseline) | Elapsed steps |
|---|---|---|
| Successes | 40/45 | 37/45 |
| Median steps | 124 | 148 |
| Median wall time | 66 s | 77 s |

Paired outcomes: 33 both succeed, 1 both fail, 7 succeed only with physical progress,
4 succeed only with elapsed steps. The exact McNemar test gives p ≈ 0.55, so the
difference is not significant.

Elapsed-step failures:
- `phase_stalled`: 6 (RECOVER 3, PLACE 2, LIFT 1)
- `phase_timeout` in PLACE: 1
- `possession_lost` in RECOVER: 1

Elapsed steps reach the end of the recorded segment before the FSM finishes the phase.
That happened on 40% of the 6,839 real control steps, which then ran on padding or
`reference_hold`. The rate was highest in PLACE (59%) and APPROACH (46%). On average,
the elapsed cursor was 2.5 actions ahead of the physical-progress cursor (median 1).
