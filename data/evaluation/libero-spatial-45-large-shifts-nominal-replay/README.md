# Standalone nominal VLA replay on 45 LIBERO-Spatial shifts

Native success was **0/45 (0.0%)**. Mean and median evaluator wall times were **2.69 s** and **2.70 s**. All 45 trials exhausted the recorded actions before reaching native success. Timing includes reset and real rollout. Videos were rendered afterward and checked against the recorded state/action traces.

| Method | Successes |
| --- | ---: |
| Nominal VLA replay | 0/45 |
| Fresh OpenVLA-OFT | 5/45 |
| Phase-adaptive MPPI | 41/45 |
| Rule-based selective MPPI | 39/45 |
| Gemini Decision 1 | 39/45 |

The run used the [immutable case list](cases.json), [manifest](manifest.jsonl) and [protocol](protocol.json) with the original nominal replay method and its native stop rules. Task 5 uses provisional Init 2 and Task 2 goal-only X +15 cm uses verified Init 1. All 45 replayed action prefixes match the recorded commands exactly. The original MPPI, rule-based selector and Gemini carry the same reference trajectory hashes on all 45 cases. All 180 comparisons to the four historical methods share the frozen manifest hashes and satisfy the **1e-7** initial pose tolerance across EE position/orientation, gripper joints and bowl/plate poses. Exact live reset hash counts are reported separately. [Reset audit](reset_verification.json)

- [Replay metrics by task, shift magnitude and family](replay_metrics.json)
- [Replay ledger](ledger.jsonl), [CSV](ledger.csv) and [run identity](run.json)
- [Five-method comparison](comparison/comparison.json) and [combined CSV](comparison/ledger.csv)
- [Checksums covering the ledgers, configurations, 45 traces and 45 verified videos](checksums.json)

The completed run used the existing evaluator with the frozen plan and camera-free flags. Rendering replayed the saved action traces with the existing renderer. The wall times from other runs reflect separate compute environments.

```bash
bash scripts/run_local_libero.sh scripts/evaluate_cases.py \
  --config configs/evaluation/shift-15-20cm.json \
  --case-list data/manifests/variants/shift-15-20cm/cases.json \
  --methods nominal_replay --allow-provisional --no-rgb --traces \
  --output outputs/benchmarks/shift-15-20cm/new-nominal-replay
bash scripts/run_local_libero.sh scripts/render_benchmark_videos.py \
  outputs/benchmarks/shift-15-20cm/new-nominal-replay --method nominal_replay
```
