# Nominal VLA replay on 45 LIBERO-Spatial shifts of 15–20 cm

This run applies the stored nominal actions to the [45 frozen large-shift cases](cases.json). All 45 episodes exhausted the stored actions before LIBERO reported task completion. Mean and median evaluator wall times were 2.69 s and 2.70 s, including reset and execution. Videos were rendered afterward and verified against the saved state and action traces.

| Method | Successes |
| --- | ---: |
| Nominal VLA replay | 0/45 |
| Fresh OpenVLA-OFT | 5/45 |
| Phase-adaptive MPPI | 41/45 |
| Readiness-based selective MPPI | 39/45 |
| Gemini-selective MPPI | 39/45 |

## Matching and artifacts

Task 5 uses the provisional Init 2 reference. Task 2's goal-only X +15 cm case uses verified Init 1. Every replayed prefix matches the recorded commands. The other reference-based methods use the same trajectory hashes. All 180 paired comparisons satisfy the shared frozen manifest and `1e-7` initial-pose tolerance for end-effector, gripper, bowl, and plate state. The reset audit reports exact live-reset hashes separately. Wall times reflect the compute environments of the individual runs.

- [Frozen manifest](manifest.jsonl), [run protocol](protocol.json), and [reset audit](reset_verification.json)
- [Replay metrics by task, shift, and family](replay_metrics.json), [replay ledger](ledger.jsonl), and [CSV](ledger.csv)
- [Five-method comparison](comparison/comparison.json) and [combined CSV](comparison/ledger.csv)
- [Checksums for ledgers, configuration, traces, and videos](checksums.json)

## Reproduce the replay

```bash
bash scripts/run_local_libero.sh scripts/evaluate_cases.py \
  --config configs/evaluation/shift-15-20cm.json \
  --case-list data/manifests/variants/shift-15-20cm/cases.json \
  --methods nominal_replay --allow-provisional --no-rgb --traces \
  --output outputs/benchmarks/shift-15-20cm/new-nominal-replay
bash scripts/run_local_libero.sh scripts/render_benchmark_videos.py \
  outputs/benchmarks/shift-15-20cm/new-nominal-replay --method nominal_replay
```
