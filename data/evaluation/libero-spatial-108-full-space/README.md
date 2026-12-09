# Six-axis MPPI on 45 difficult 5–10 cm shifts

The [frozen case list](../../../configs/evaluation/full-space-hard-cases.json) selects all 30 failures and the 15 longest successful trials from fresh OpenVLA-OFT in the [108-case benchmark](../libero-spatial-108/README.md). Each full-space run samples all six continuous arm axes with 32 candidates, a five-step horizon, and eight camera-free workers. Task 5 uses its provisional Init 2 reference.

| Method | All cases | Fresh OFT failures | Long fresh OFT successes |
| --- | ---: | ---: | ---: |
| Full-space MPPI | 38/45 | 25/30 | 13/15 |
| Archived phase-adaptive MPPI | 44/45 | 29/30 | 15/15 |
| Fresh OpenVLA-OFT | 15/45 | 0/30 | 15/15 |
| Nominal replay | 2/45 | 1/30 | 1/15 |

Both MPPI methods solved 38 cases, and the archived phase-adaptive method solved six more. Both failed on Task 5's coordinated −10 cm X shift. Full-space failures included four recovery stalls, one loss of grasp, one exhausted grasp reference, and one grasp for which all candidates were invalid.

Median episode wall time was 182.3 s for full-space MPPI and 308.9 s for the historical phase-adaptive runs. The latter used 48 samples and an eight-step horizon on 30 cases. On the remaining 15 cases with 32 samples and a five-step horizon for both methods, the medians were 182.3 s and 150.9 s across separate sessions.

## Matched settings and saved artifacts

The [phase-adaptive warm-start rerun](../libero-spatial-108-phase-ablation/README.md) uses the same 32-sample, five-step profile as the full-space runs on all 45 cases. It succeeded on 40/45. Use the [local LIBERO setup](../../../docs/setup/inspect_case.md#ubuntu-linux-and-wsl-runtime) to run the command below.

```bash
bash scripts/run_local_libero.sh scripts/run_full_space_baseline_rerun.py \
  data/evaluation/libero-spatial-108-full-space
```

The command resumes from saved trials under `outputs/benchmarks/phase-adaptive-full-space-matched/`. It also records WSL memory and swap measurements and reports pairs with different reset hashes.

[Paired comparison](comparison.json) · [CSV ledger](ledger.csv) · [JSONL ledger](ledger.jsonl) · [Per-case settings and traces](cases/) · [Artifact checksums](checksums.json)
