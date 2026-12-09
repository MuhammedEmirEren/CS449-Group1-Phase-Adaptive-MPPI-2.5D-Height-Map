# Notebooks

| Notebook | Purpose |
| --- | --- |
| [Nominal trajectory recording](01_nominal_trajectory_recording.ipynb) | Runs frozen OpenVLA-OFT on the original LIBERO-Spatial scenes in Colab, then replays and exports the recordings |
| [Phase-adaptive MPPI diagnostic](05_phase_adaptive_mppi.ipynb) | Loads a registered demonstration and map and inspects candidate scores with a kinematic predictor |
| [Fresh OpenVLA-OFT on 5–10 cm shifts](06_fresh_vla_benchmark.ipynb) | Runs the frozen model on the Init 0 campaign and the separately selected Task 5 Init 2 cases |
| [Recover fresh VLA videos](06b_recover_fresh_vla_videos.ipynb) | Recovers benchmark video artifacts from the saved fresh-policy runs |
| [Fresh OpenVLA-OFT on 15–20 cm shifts](07_fresh_vla_large_shifts.ipynb) | Runs the 45-case large-shift benchmark and saves outcomes, traces, and failure clips to its own Drive folder |

Open the inference notebooks in Colab. The diagnostic notebook can use the local checkout and Git LFS data. To update the generated recording notebook, edit the runtime sources and run [`build_nominal_notebook.py`](../scripts/build_nominal_notebook.py). [Colab setup](../docs/setup/colab.md) · [Benchmark workflow](../docs/setup/benchmark_runs.md)
