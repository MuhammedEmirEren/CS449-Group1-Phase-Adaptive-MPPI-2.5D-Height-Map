# Recording, validation, and evaluation commands

Run the commands from the repository root. Use the portable Python environment for inspecting saved data and the compatible LIBERO environment to create live runs. Fresh OpenVLA-OFT inference requires a policy worker, as configured in the Colab notebooks. [Setup guide](../docs/setup/README.md)

## Reproduce or inspect experiments

| Script | What it does |
| --- | --- |
| [`inspect_case.py`](inspect_case.py) | Serves the local inspector for single-case runs, matched videos, trajectories, phase timelines, and height maps |
| [`evaluate_cases.py`](evaluate_cases.py) | Runs methods on the frozen cases and writes trial ledgers, summaries, and optional traces and videos |
| [`evaluation_campaign.py`](evaluation_campaign.py) and [`compare_benchmark_runs.py`](compare_benchmark_runs.py) | Collect resumable campaigns and pair independently recorded method results |
| [`build_variant_manifest.py`](build_variant_manifest.py) and [`freeze_large_shift_cases.py`](freeze_large_shift_cases.py) | Screen scene shifts and freeze the selected benchmark cases |
| [`run_full_space_baseline_rerun.py`](run_full_space_baseline_rerun.py) | Runs the phase-adaptive timing comparison against the archived six-axis benchmark |
| [`render_benchmark_videos.py`](render_benchmark_videos.py) | Replays saved trajectories in LIBERO and checks the resulting states before exporting video |

[Inspector guide](../docs/setup/inspect_case.md) · [Benchmark workflow](../docs/setup/benchmark_runs.md)

## Prepare or validate data

| Script | What it does |
| --- | --- |
| [`build_nominal_notebook.py`](build_nominal_notebook.py) | Builds and checks the self-contained Colab recorder |
| [`register_nominal_run.py`](register_nominal_run.py) | Imports a new export and records checksums, original outcomes, and reference availability |
| [`verify_nominal_data.py`](verify_nominal_data.py) | Detects missing files, unresolved Git LFS pointers, and checksum mismatches |
| [`inspect_trajectory.py`](inspect_trajectory.py) and [`check_mppi_reference.py`](check_mppi_reference.py) | Inspect portable traces and resolve an exact reference case |
| [`evaluate_phases.py`](evaluate_phases.py) | Audits phase components on the frozen recorded cases |
| [`evaluate_heightmaps.py`](evaluate_heightmaps.py), [`check_heightmaps_live.py`](check_heightmaps_live.py), and [`check_heightmaps_variants.py`](check_heightmaps_variants.py) | Check map alignment, clearance, and live geometry refresh |
| [`check_mppi_core.py`](check_mppi_core.py) | Tests MPPI against a registered reference and archived map with a kinematic predictor |

[Nominal dataset guide](../docs/setup/nominal_dataset.md) · [Controller walkthrough](../docs/setup/mppi.md)
