# Paired evaluator: validation record

Recorded 2026-11-17 on branch `scene-variations` (base `1e4c4c2` plus this change) in a
live LIBERO simulator on macOS 15.7.4 arm64 (Python 3.12.14, MuJoCo 3.8.1, robosuite
1.4.0, hf-libero 0.1.4), no VLA, no GPU. Cases: variant manifest
[20261116T224228Z](../../../data/manifests/variants/20261116T224228Z/README.md)
(SHA-256 `12b57660...`). Configuration `configs/evaluation/evaluation.json`
(SHA-256 `50da03c7...`): cap 320 actions, reset-match tolerance `1e-7`, verified
references only. Contract: [evaluation.md](../../architecture/evaluation.md).

The only method run here is **nominal replay**: the recorded nominal actions executed
open loop on each case. It is the "ignore the shift" baseline and the evaluator's
end-to-end check, not a controller result.

## Reproduce

```bash
python scripts/evaluate_cases.py --tasks 0 --output outputs/evaluation/task0_a
python scripts/evaluate_cases.py --tasks 0 --compare outputs/evaluation/task0_a/ledger.jsonl --output outputs/evaluation/task0_b
python scripts/evaluate_cases.py --output outputs/evaluation/all_tasks
python -m pytest tests/test_evaluation.py tests/test_evaluation_live.py
```

Task 0 takes about 3 minutes, all ten tasks about 20 minutes.

## Observed results

| Check | Result | Evidence |
| --- | --- | --- |
| Task-0 run reproduces from the frozen manifest | Second CLI run: 0 differences in status, reason, success, steps, end reason, reset hash and final state hash for all 75 cases | [task0_repeat/summary.json](task0_repeat/summary.json) `reproduction` |
| Every completed trial starts from the manifest state | 378/378 reset hashes equal the manifest (`reset_match="hash"`) | [all_tasks/ledger.jsonl](all_tasks/ledger.jsonl) |
| All ten task IDs run through one CLI | 750 cases, 0 setup or runtime errors | [all_tasks/summary.json](all_tasks/summary.json) |
| Repeat independent of order and history | Live test: same ledger with the cases reversed and another case run in between | `tests/test_evaluation_live.py` |
| Fresh-VLA path | With the recorded OFT chunks standing in for the model it reproduces nominal replay exactly (steps, success, final state hash) on a nominal and a shifted case; one policy call per 8 actions | `tests/test_evaluation_live.py` |
| MPPI rollout isolation on a shifted scene | Preflight passes; 4 candidates x 6 steps equal in reversed order to `1e-7`; live state hash unchanged; the predicted end-effector path equals the path the live env then executes, to `1e-7` | `tests/test_evaluation_live.py` |
| Ledger guards | Invalid/unsupported/skipped/error cases never reach a denominator; a completed record must agree with official success | `tests/test_evaluation.py` |

The ledger files of the two task-0 runs differ only in wall-clock timings.

## Nominal replay on all 750 cases

| Status | Cases |
| --- | --- |
| success | 52 |
| failure | 326 (all `reference_exhausted`: the recorded actions ran out) |
| invalid_case | 140 (manifest reasons) |
| unsupported_case | 144 (`target_support_is_fixture`) |
| skipped | 88 (no verified reference: task 0 init 2, task 5 init 0/1 unavailable, task 5 init 2 provisional) |

Valid completed trials and success rate (case-weighted pooled 52/378 = 0.138;
task-weighted 0.131 over the 9 tasks with completed cases; task 5 has none):

| Group | Completed | Successes | Rate |
| --- | --- | --- | --- |
| nominal | 26 | 21 | 0.81 |
| shift 0.05 m | 210 | 24 | 0.11 |
| shift 0.10 m | 142 | 7 | 0.05 |
| `object_only` | 75 | 5 | 0.07 |
| `goal_only` | 161 | 2 | 0.01 |
| `coordinated_layout` | 116 | 24 | 0.21 |

Per task (completed / successes): 0: 30/6, 1: 60/8, 2: 38/6, 3: 69/11, 4: 24/1,
5: 0/0, 6: 56/6, 7: 24/3, 8: 53/9, 9: 24/2.

As expected, replaying the nominal path fails once the bowl or plate moves.
`coordinated_layout` keeps the relative layout, so some replays still hit; moving
only the plate almost never works.

## Finding: replay differs across platforms

5 of the 26 verified nominal references do not succeed when replayed here (task 1
init 2, task 4 init 0/1, task 8 init 2, task 9 init 0), although they passed the
recorded replay check on the Linux/Colab machine that recorded them. The start states
agree with the recordings to 1e-13 (5e-11 for task 5). The difference builds up while
stepping: the end effector stays within 1.5 mm of the recording (inside the 3 mm
replay tolerance), but the bowl comes to rest 1 to 5 mm elsewhere. LIBERO's success
then turns true 1 or 2 steps after the last recorded action, which open-loop replay
never takes, so the trial ends `reference_exhausted`.

Consequence: results from different machines are not paired. Every method of one
comparison must run on the same machine and library build, and the nominal row of
any table must come from that same run.

## Not yet validated

- No fresh VLA run: it needs the OFT policy on a GPU (Colab) through
  `--methods fresh_vla --policy-factory module:function`.
- No MPPI run: reduced/full MPPI need the live phase provider and online driver
  before they can be wrapped as evaluator methods.
- Failure phase, planning time, candidates and simulated steps stay empty until an
  MPPI method reports them.
- Only macOS was used.
