# MPPI cost ablations

Two separate experiments remove one part of the phase-adaptive MPPI cost
(`J = w_g·goal + w_c·clearance + w_s·smoothness + w_n·nominal`). Each runs on the
45 frozen [full-space hard cases](../../configs/evaluation/full-space-hard-cases.json),
the same cases as the cold-start, warm-start and reference-free reruns. Each is
paired with the archived [warm-start rerun](../../data/evaluation/libero-spatial-108-phase-ablation/README.md).

| Experiment | Method | What changes | What stays |
| --- | --- | --- | --- |
| `no-heightmap` | `phase_adaptive_no_heightmap` | The 2.5D height map is never built or refreshed, and the clearance cost is removed. No candidate is rejected by the map. | Phases, masks, VLA reference prior, warm starts, goal, smoothness and nominal-deviation costs |
| `no-nominal-cost` | `phase_adaptive_no_nominal_cost` | The nominal-deviation cost weight is zero. | Sampling around the phase-aligned VLA reference, the importance correction, the height map, clearance, goal and smoothness costs |

Both use K=32, H=5, camera-free CPU rollout workers and the six-axis
configuration of the warm-start rerun. Each config in `configs/mppi/` differs
from [`six-axis-k32-h5.json`](../../configs/mppi/six-axis-k32-h5.json) in one
cost weight only. The campaign checks this before it starts. Both methods refuse
a config whose ablated weight is nonzero, so neither ablation can run by accident.
The original `phase_adaptive_mppi` method and its saved identity are unchanged.

The no-heightmap method still uses the live phase detector. It reads object
geometry for support height and possession checks, but it never builds a height
map. Without the map, the 2.5D undercut and drawer rejection is also off. Task 4
is not in the 45 cases.

## Run

Use the Ubuntu simulator from [the benchmark guide](benchmark_runs.md#local-run-the-simulator-without-vla).
From the repository root inside Ubuntu, run each experiment separately:

```bash
bash scripts/run_local_libero.sh scripts/cost_ablation_campaign.py --experiment no-heightmap
bash scripts/run_local_libero.sh scripts/cost_ablation_campaign.py --experiment no-nominal-cost
```

From Windows PowerShell with WSL, prefix each command with `wsl -d <distribution> --`.

The warm-start rerun used eight rollout workers. Each worker holds its own
simulator, so eight need far more memory than a default WSL setup. Add
`--rollout-workers N` (or set `CS449_ROLLOUT_WORKERS=N`) to use fewer. Serial and
parallel rollouts return the same candidates in the same order
(`tests/test_mppi_simulator.py`), so the worker count changes wall time only.
Keep the same count when you resume.
Each case is saved under `outputs/benchmarks/cost-ablation/` before the next one
starts, with WSL memory and swap snapshots. Rerun the same command to resume.
After the last case, the campaign writes `comparison/comparison.json`,
`ledger.jsonl`, `ledger.csv` and `examples.json`.

You can also start, pause and resume each experiment from the inspector tabs
**Ablation · No height map** and **Ablation · No nominal cost**.

## Archive and review

When all 45 cases and the comparison exist, copy them into the repository:

```bash
bash scripts/run_local_libero.sh scripts/cost_ablation_campaign.py --experiment no-heightmap --archive
```

This writes `data/evaluation/libero-spatial-108-phase-ablation/<experiment>/`
with every case folder, the comparison files and `checksums.json`. The inspector
reads this archive when there are no local results, so teammates can review the
experiment without a simulator. `--compare-only` rebuilds the comparison from
saved cases.

## Results

Both experiments ran on a Windows laptop in WSL2 Ubuntu 24.04 with about 3.8 GB of
memory and one rollout worker. Each took about four hours. All 45 cases in
each experiment have the same live reset hash as the warm-start rerun.

| Method | All 45 | 30 fresh OFT failures | 15 long fresh OFT successes |
| --- | --- | --- | --- |
| Warm-start phase-adaptive MPPI | 40/45 (89%) | 25/30 | 15/15 |
| No height map, no clearance cost | 43/45 (96%) | 28/30 | 15/15 |
| No nominal-deviation cost | 42/45 (93%) | 27/30 | 15/15 |

Paired with the warm-start rerun on all 45 cases:

| Ablation | Both succeed | Only ablation | Only warm start | Both fail |
| --- | --- | --- | --- | --- |
| No height map | 40 | 3 | 0 | 2 |
| No nominal cost | 40 | 2 | 0 | 3 |

- Without the height map, the ablation also solves task 3 `coordinated_layout/y-0.10`
  (warm start stalls in `LIFT`) and task 5 init 2 `coordinated_layout/x-0.10` and
  `object_only/x-0.05` (warm start stops in `RECOVER`). Its two failures are a
  `LIFT` stall and an exhausted reference horizon in `GRASP`. The warm-start
  rerun fails both of these cases too.
- Without the nominal cost, the ablation also solves task 3
  `coordinated_layout/y-0.10` and task 5 init 2 `coordinated_layout/y-0.10`
  (warm start exhausts the reference horizon in `GRASP`). Its three failures all
  stop in `RECOVER`: two stalls and one lost grasp.
- Steps and candidates barely change. Median steps are 124 (warm start), 123
  (no map) and 124 (no nominal). Median candidate rollouts are 3268, 3236 and
  3268. The no-map run spends no time on height-map refreshes, against a
  13 s median in the warm-start rerun.
- Motion measures barely change. The median mean squared action change is 0.0945
  (warm start), 0.0930 (no map) and 0.0993 (no nominal). Median plate shift and
  bowl shift before grasp stay at or near zero in all three runs. No trajectory
  is identical to its warm-start pair.
- These are small differences on one seed per case. With 3 and 2 discordant cases,
  all in favor of the ablation, an exact McNemar test gives p = 0.25 and p = 0.5.
  The data shows that neither term is needed on these 45 cases. It does not show
  that removing either term helps.
- Wall times are not comparable. These runs used one rollout worker on a laptop;
  the warm-start rerun used eight workers on another machine.

## Comparison report

`comparison.json` contains:

- `paired_with_warm_start`: outcomes on cases with identical live reset hashes
- `methods` and `cohorts`: success over all 45 cases, the 30 fresh OFT failures
  and the 15 long fresh OFT successes, for fresh OFT, nominal replay, the
  warm-start rerun and the ablation
- `failures`: failure phase and stop reason counts per method
- `timing`: median wall, planning and height-map time, steps and candidate
  rollouts on matched cases
- `motion`: trace medians on matched cases. These are the end-effector path
  length, the mean squared change between consecutive arm actions, the lowest
  end-effector height, the largest plate XY shift, and the largest bowl XY shift
  before `GRASP`. The shift measures show unintended contact with the scene.
- `configuration`: both controller hashes and the changed weight

Wall times from different computers are not comparable. The warm-start rerun
was measured on another machine. Compare steps, candidates and trace measures
across runs, and compare wall time only within one run.
