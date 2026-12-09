# Setup and reproduction

| Goal | Guide |
| --- | --- |
| View a saved run or start a local LIBERO case | [Trajectory inspector](inspect_case.md) |
| Download and verify the shared nominal dataset | [Nominal dataset](nominal_dataset.md) |
| Record nominal demonstrations with OpenVLA-OFT | [Colab recording](colab.md) |
| Collect and compare fresh OFT, replay, and MPPI on frozen shifts | [Benchmark workflow](benchmark_runs.md) |
| Run the phase and map interfaces against a registered reference | [Phase integration](phase_integration.md) and [MPPI walkthrough](mppi.md) |
| Reproduce selective planning and its held-out checks | [Selective MPPI](selective_mppi.md) and [Holdout evaluation](selective_holdout_evaluation.md) |

The portable Python environment handles data loading, plotting, and unit tests. Native LIBERO runs use the compatible simulator setup for Ubuntu, WSL 2, or Apple Silicon. Fresh OpenVLA-OFT inference uses Colab with a separate CUDA policy environment. [Dependency provenance](dependencies.md) · [Environment initialization record](initialization.md)
