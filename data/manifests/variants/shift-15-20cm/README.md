# LIBERO-Spatial 15–20 cm cases

The frozen plan contains five variants for each of the nine supported tasks
with usable references, for 45 cases at seed 0. Task 5 uses its provisional
Init 2 reference. The other cases use Init 0, except Task 2's Goal only X +15 cm
case, which uses replay-verified Init 1. Task 4's drawer profile is unsupported.

The screen evaluated 384 candidate starts with the existing physical and
language-relation checks, followed by a second reset for valid placements.
It tried signed 15 cm and 20 cm shifts first and checked the intervening
whole-centimeter shifts on Tasks 2, 7, and 9 when the endpoints yielded fewer
than five cases. Task 2 had four valid Init 0 shifts in the full range, so a
fifth was taken from the Init 1 screen. Cases were picked before running any
policy, favoring both endpoints, different shift families and directions,
and table-edge clearance. Reset stability is separate from task success.

- [Case list](cases.json) is the shared plan for Colab, the local evaluator, and the inspector.
- [Frozen manifest](manifest.jsonl) stores the exact selected reset hashes and object poses.
- [Screening audit](screening.csv) records all candidates, including invalid,
  unsupported, and erroring placements. [Summary](summary.json) records runtime
  provenance and the checked manifest checksum.

Use `scripts/build_variant_manifest.py --shifts-m 0.15 -0.15 0.20 -0.20`
with the relevant `--tasks`, `--inits`, and `--output` to reproduce endpoint
screening. `--no-figures --no-rgb` uses state observations for a faster screen.
Use `scripts/freeze_large_shift_cases.py` with the screening directories to
freeze their selected cases in a new output directory. See the
[benchmark workflow](../../../../docs/setup/benchmark_runs.md#1520-cm-evaluation)
for running and saving the experiments.
