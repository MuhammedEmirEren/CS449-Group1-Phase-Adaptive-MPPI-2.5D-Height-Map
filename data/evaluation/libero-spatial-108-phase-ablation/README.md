# Phase-adaptive MPPI ablations on 45 difficult 5–10 cm shifts

The original [six-axis comparison](../libero-spatial-108-full-space/README.md) defines these 45 difficult 5–10 cm cases. For the warm-start and cold-start comparison, the sampling profile uses 32 samples, a five-step horizon, and eight camera-free rollout workers.

| Controller | What changes | Successes |
| --- | --- | ---: |
| [Warm-start phase-adaptive MPPI](warm-start/) | Uses the nominal reference and reuses the previous plan as a proposal | 40/45 |
| [Cold-start phase-adaptive MPPI](cold-start/) | Uses the nominal reference and restarts planning at each control step | 37/45 |
| [Reference-free phase-adaptive MPPI](reference-free/) | Plans from live phase targets without a VLA trajectory | 0/45 |
| [No height map](no-heightmap/) | Disables the height map and clearance cost | 43/45 |
| [No nominal-deviation cost](no-nominal-cost/) | Sets the reference-deviation weight to zero | 42/45 |

The table uses the [published ablation totals](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/#ablations). Each saved case includes settings, ledgers, a summary, a compact state/action trace, and WSL memory and swap snapshots where recorded. Batch manifests record case ordinals and file hashes. Paired summaries use identical live reset hashes.

The [reference-free archive](reference-free/) also records per-attempt evaluator logs and checkpoints. The published study additionally covers progress-based versus elapsed-step alignment, clearance and nominal-deviation costs, and sampling budget.

The cost ablations used one rollout worker and archive their file hashes in `checksums.json`. [Cost ablation guide](../../../docs/setup/cost_ablations.md)
