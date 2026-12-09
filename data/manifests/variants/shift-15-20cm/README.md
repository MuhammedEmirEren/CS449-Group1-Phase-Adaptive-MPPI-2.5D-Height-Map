# Frozen LIBERO-Spatial cases with 15–20 cm shifts

This plan contains five scenes per supported task, for 45 cases at seed 0. Task 5 uses its provisional Init 2 reference. Task 2's goal-only X +15 cm case uses verified Init 1. The other cases use Init 0. Task 4's drawer manipulation is unsupported.

The screen evaluated 384 candidate starts using physical and language-relation checks and repeated every valid reset. It tried signed 15 cm and 20 cm shifts first, then checked intermediate whole-centimetre shifts on Tasks 2, 7, and 9. Task 2 had four valid Init 0 shifts in the range, so the final selection includes one from the Init 1 screen. The cases were frozen before policy runs, with a preference for both ends of the range, varied families and directions, and table-edge clearance.

- [Case list](cases.json) for Colab, the local evaluator, and the inspector
- [Frozen manifest](manifest.jsonl) with selected reset hashes and poses
- [Screening audit](screening.csv) with all placement outcomes and [summary](summary.json) with the runtime and manifest checksum

Use [`build_variant_manifest.py`](../../../../scripts/build_variant_manifest.py) with `--shifts-m 0.15 -0.15 0.20 -0.20` to reproduce endpoint screening. `--no-figures --no-rgb` uses state observations. Use [`freeze_large_shift_cases.py`](../../../../scripts/freeze_large_shift_cases.py) to write a new case list from the screening directories. [Benchmark workflow](../../../../docs/setup/benchmark_runs.md#1520-cm-evaluation)
