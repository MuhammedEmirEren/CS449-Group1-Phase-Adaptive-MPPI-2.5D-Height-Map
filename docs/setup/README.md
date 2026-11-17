# Setup and reproduction

For new experiments, follow [Colab VLA and local LIBERO benchmark runs](benchmark_runs.md).
It covers the shared case selection, durable run folders, trajectory traces and
offline comparison of independently collected results.

Use [Colab](colab.md) for step-1 model inference and nominal recording. Use the
local `.venv` for NumPy cache loading, development tests, notebook generation and
plots. Read [dependency provenance](dependencies.md) before changing pins, and
[initialization evidence](initialization.md) for what was actually tested here.

The first completed collection is already imported. Read
[using the nominal dataset](nominal_dataset.md) for exact-case reference loading,
validation outcomes and the explicit task-5 provisional-development policy.

[Phase integration](phase_integration.md) documents the portable contracts,
component callbacks, frozen case audits, artifact schemas and strict acceptance
exit codes. The current online mode is an explicit request preflight.

Local full-simulator execution later should use a separate Linux/WSL environment.
Ubuntu 22.04 WSL2 and GPU access are available on the development laptop, but no
robotics stack was installed there during initialization. Do not use the default
Docker WSL distribution or install OFT into the Windows development environment.

[Phase-adaptive MPPI](mppi.md) explains the implemented core, private simulator
preflight, phase-provider boundary, normalized costs and the small diagnostic
notebook. Portable checks require only the local core environment; native rollout
validation uses the existing compatible robotics runtime.

