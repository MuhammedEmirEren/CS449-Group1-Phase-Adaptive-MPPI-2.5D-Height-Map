# Experiment 3: sampling-budget comparison

**Question.** With fewer sampled candidate sequences, does phase-adaptive
dimensionality reduction let MPPI match or beat full-space MPPI's manipulation
success?

## Setup

- **Methods:** full-space MPPI (`full_space_mppi`) and the original phase-adaptive
  MPPI (`phase_adaptive_mppi`), both unchanged.
- **Budgets:** K = 4, 8, 16 and 32 with H = 5. The configs are
  `configs/mppi/six-axis-k{4,8,16,32}-h5.json`. They differ only in `samples`;
  the costs, noise scales, temperatures, phase overrides, seed and live targets
  are identical.
- **Cases:** the frozen 45-case list in `configs/evaluation/full-space-hard-cases.json`.
- **Run settings:** eight camera-free CPU rollout workers, `--allow-provisional`
  for the task 5 init 2 reference, the default episode cap and the official
  success check.
- **Pairing:** each (case, K) runs both methods in one process, and every run
  of a case had the same reset hash.

Every budget keeps the two deterministic candidates. Candidate 0 is the phase
prior and candidate 1 is the warm proposal, so K = 4 leaves two random
candidates. Full-space samples all six arm coordinates. Phase-adaptive samples
only the coordinates in its phase mask. The `tests/test_mppi.py::*budget*`
tests check this for both methods and all four budgets, cold and warm. A
`(case, K)` run with fewer candidates than workers splits them across
`min(workers, K)` processes.

Run or resume the campaign with:

```
MUJOCO_GL=cgl .venv/bin/python -u scripts/run_sampling_budget_campaign.py
```

The script archives results in `data/evaluation/libero-spatial-108-sampling-budget/`.
Each `k{K}/cases/` directory holds the per-case results, `comparison.json` holds
the per-budget comparison, and `ledger.csv` holds every trial.

## Results (macOS, 2026-12-06)

In the tables, F = full-space and A = phase-adaptive.

| K | Full-space | Phase-adaptive | Only F / only A | McNemar p | Median steps F / A | Median wall s F / A | Candidates per step F / A |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 41/45 | 40/45 | 4 / 3 | 1.00 | 158 / 147 | 47 / 43 | 3.9 / 3.4 |
| 8 | 38/45 | 43/45 | 2 / 7 | 0.18 | 145 / 138 | 53 / 49 | 7.6 / 6.6 |
| 16 | 40/45 | 39/45 | 5 / 4 | 1.00 | 134 / 128 | 60 / 55 | 15.2 / 12.7 |
| 32 | 40/45 | 40/45 | 3 / 3 | 1.00 | 124 / 124 | 71 / 66 | 30.6 / 25.2 |

- **Same budget:** no difference between the methods is significant at any
  budget.
- **Phase-adaptive at small K:** it keeps its K = 32 success rate down to K = 4.
  Paired on the same reset hashes, phase-adaptive at K = 4 and full-space at
  K = 32 both succeed on 40/45. Each succeeds on 3 cases where the other fails.
- **Full-space at small K:** it is also insensitive to K, with 41/45 at K = 4.
  On these cases, the success rate does not depend on the budget for either
  method, so the experiment does not show a sample-efficiency advantage that
  comes from the dimensionality reduction.
- **Cost:** phase-adaptive uses fewer candidate rollouts per control step,
  because GRASP and RELEASE have no active coordinates. It also takes fewer
  steps and 5–10% less wall time at every budget.
- **Steps versus K:** a smaller K needs more control steps for both methods,
  from a median of 124 at K = 32 to 147–158 at K = 4. The wall time still drops
  from 66–71 s to 43–47 s.
- **Failures with small K:** at K = 4, more failures are
  `all_candidates_invalid` (2 GRASP and 1 PLACE for full-space, 2 PLACE for
  phase-adaptive), which means every candidate violated a constraint.

**Reproduction check.** The phase-adaptive K = 32 rerun matches the archived WSL
warm-start run on all 45 outcomes (40 successes). The full-space K = 32 rerun
matches the archived WSL run on 41/45 outcomes, with 40 successes here and 38 in
the archive. Reset hashes differ between WSL and macOS, so the archive is only a
reproduction reference. The comparisons above use the same-process pairs.
