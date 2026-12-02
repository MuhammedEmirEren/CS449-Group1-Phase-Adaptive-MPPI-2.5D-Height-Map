# Phase-adaptive MPPI reruns on 45 shifted LIBERO-Spatial cases

These reruns use the [frozen case order](../../../configs/evaluation/full-space-hard-cases.json)
from the [full-space benchmark](../libero-spatial-108-full-space/README.md).
Each trial uses K=32, H=5, and eight camera-free rollout workers.

| Directory | Controller | Paired comparison |
| --- | --- | --- |
| `warm-start/` | Original phase-adaptive MPPI | Full-space MPPI |
| `cold-start/` | Phase-adaptive MPPI with plan warm starting disabled | Warm-start phase-adaptive MPPI |
| `reference-free/` | Phase-adaptive MPPI with live phase targets and no VLA trajectory | Warm-start phase-adaptive MPPI |

Each saved case contains its run settings, ledgers, summary, compact
state/action trace, and WSL memory and swap snapshots. Files under
`batches/` list the case ordinals and SHA-256 hashes for each checkpoint
batch. A finished run includes a paired `comparison.json` and a combined
`ledger.csv`. Paired comparisons require identical live reset hashes.

The no-reference archive also includes the per-attempt evaluator logs under
each case's `logs/` directory. Files under `reference-free/checkpoints/`
record the saved progress and the next case when the worker was paused.
