# Full-space MPPI on 45 shifted LIBERO-Spatial cases

The [frozen case list](../../../configs/evaluation/full-space-hard-cases.json)
takes all 30 fresh OpenVLA-OFT failures and the 15 successful fresh OFT trials
with the most control steps from the [published 108 cases](../libero-spatial-108/README.md).
Each full-space trial uses the six-axis controller with K=32, H=5, and eight
camera-free rollout workers. Task 5 uses its provisional Init 2 reference.

| Method | All cases | Fresh OFT failures | Long fresh OFT successes |
| --- | ---: | ---: | ---: |
| Full-space MPPI | 38/45 | 25/30 | 13/15 |
| Archived phase-adaptive MPPI | 44/45 | 29/30 | 15/15 |
| Fresh OpenVLA-OFT | 15/45 | 0/30 | 15/15 |
| Nominal replay | 2/45 | 1/30 | 1/15 |

Both MPPI methods succeeded on 38 cases. Archived phase-adaptive succeeded on
six more. Both failed on the Task 5 coordinated -10 cm X shift. Across all
seven full-space failures, the stop reasons were four recovery stalls, one
possession loss, one exhausted grasp reference, and one grasp where all
candidates were invalid.

Median wall time was 182.3 s for full-space and 308.9 s for the archived
phase-adaptive results. The archived phase-adaptive benchmark used K=48, H=8
for 30 cases and K=32, H=5 for 15. On those 15, the medians were 182.3 s for
full-space and 150.9 s for archived phase-adaptive. These timings also span
different sessions. The archived records do not contain system memory or swap
measurements.

[comparison.json](comparison.json) contains outcomes grouped by cohort, paired
success counts, and failure reasons. The [CSV ledger](ledger.csv) and
[JSONL ledger](ledger.jsonl) have 180 trial records. Each directory under
`cases/` contains the original full-space run settings, checksum-sealed
ledger, summary, and compact state/action trace. [checksums.json](checksums.json)
lists byte sizes and SHA-256 hashes for the saved artifacts.

## Phase-adaptive timing rerun

On the existing LIBERO simulator, run:

```sh
bash scripts/run_local_libero.sh scripts/run_full_space_baseline_rerun.py \
  data/evaluation/libero-spatial-108-full-space
```

The rerun uses the original phase-adaptive method and the same K=32, H=5
configuration as full-space. It saves each trial and WSL memory and swap
snapshots in `outputs/benchmarks/phase-adaptive-full-space-matched/`.
Relaunching the command resumes from the next unsaved trial. The report
identifies pairs with different live reset hashes.
