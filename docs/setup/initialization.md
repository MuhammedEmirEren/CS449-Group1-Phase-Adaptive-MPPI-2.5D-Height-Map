# Initialization record - 2026-10-19

## Completed

- Cloned the user's empty GitHub repository directly into
  `C:\2026 Fall\CS449\Project`, branch `main`; retained its `origin` URL.
- Read the proposal and all five work-package PDFs; preserved unchanged copies
  and SHA-256 provenance. Visually checked the proposal/work-package layout.
- Inspected both earlier `experiments/` projects, diagnostic setup notebook,
  environment/worker/snapshot helpers and exact Spatial checkpoint manifest.
- Created the five numbered work-package plans, component folders/READMEs,
  architecture contracts, Colab guide, dependency notes and presentation questions.
- Installed the lightweight local `.venv` with NumPy, pytest, Ruff, plotting and
  video tools. Exact checked versions are in [local_versions.json](local_versions.json).
- Preserved five historical adapter modules byte-for-byte, with provenance and
  new minimal namespace initializers; no reward-model/private-executor dependency.
- Implemented portable NPZ/JSON trajectory loading, aligned nominal recording,
  full initial snapshot plus Python/NumPy RNG serialization, and bounded replay.
- Generated a deterministic self-contained step-1 Colab notebook, with all-task
  simulator smoke checks, explicit fixed starts, gripper/reset checks, pinned
  model/source identity, failed-attempt ledger, coverage/video/ZIP export.
- Created separate local commits for foundation, documentation/provenance,
  recorder/runtime and notebook/validation. No remote push was requested.

## Local validation

```powershell
.venv\Scripts\python -m pytest --basetemp=.local/pytest-final --tb=short
.venv\Scripts\python -m ruff check src scripts tests
.venv\Scripts\python scripts/build_nominal_notebook.py --check
.venv\Scripts\python -m pip check
git diff --check
```

Tests cover portable round trips, corruption/alignment/action bounds/quaternions,
successful-reference promotion, chunk reset/timing/caps, partial errors, replay
drift/termination, snapshot RNG, compatibility setup isolation and notebook bundle
compilation/provenance. `--basetemp` keeps test scratch files inside the workspace
under the managed filesystem restrictions; it is not required outside that sandbox.

Also checked that each intentional component directory has a README and Markdown
file links resolve. Generated environment/cache folders are excluded from this audit.

## What was not run

No Colab GPU session was launched. Actual fresh dependency resolution in Colab,
OFT model loading/inference, LIBERO all-task smoke, gripper/reset repeatability,
robot-task success and nominal replay remain runtime acceptance gates. Passing
local fake/analytic tests does not establish any of them. No result was imported
from another project's saved notebook output.

The new notebook pins current public OFT/Transformers/dlimp SHAs because the old
setup used floating branches. This improves identification but still requires
first-run Colab validation; it does not recreate unknown historical SHAs.

Steps 2-5 have implementation plans and module boundaries. The nominal task/reset
slice of step 2 is implemented to support recording; controlled variants, full
benchmarking, FSM, height-map costs and MPPI controllers are future project work.

## Development machine observations

Windows host: RTX 4070 Laptop GPU, 8,188 MiB VRAM, driver 595.79. Existing Ubuntu
22.04 WSL2 can see the GPU; system Python there is 3.10.12. The default WSL
distribution is Docker Desktop, so future Linux commands should explicitly select
Ubuntu. Following the user's clarification, step 1 targets Colab; no local OFT or
WSL robotics stack was installed. Driver-reported CUDA capability is distinct
from the OFT environment's CUDA runtime version.


## Follow-up: full ten-task collection

The user's follow-up clarified that nominal collection must cover all ten Spatial
tasks and retain the data needed for later stages. The initial task-0/video-focused
defaults were changed: all IDs 0-9, init states 0/1/2, seed 0, lossless camera
arrays and full scene/runtime archives are now enabled. This requests 30 episodes,
not every available initialization and not 30 guaranteed successes.

Added compiled geometry/mesh/camera records, moving world geometry, detailed
contact records, full per-state controller/cache snapshots with host RNG, full
predicted action chunks including unused suffixes, sidecar integrity hashes,
copied task BDDL and per-case coverage reports. The exact inventory and limits
are documented in docs/architecture/recorded_data.md. Colab execution is still
pending; these changes prepare collection rather than creating a dataset.

## Imported collection - 2026-10-20

Imported the user-provided 1,806,160,342-byte ZIP and preserved all 30 raw episodes
under ignored data/nominal/20261019T210917210892Z. ZIP CRC, file hashes, state/action
alignment, full snapshot/contact/geometry streams, chunk predictions and all 60
video frame counts passed local checks. Original outcomes remain 28 successes
and 26 strict references across nine tasks. The user explicitly authorized task 5
init 2 for provisional MPPI development; a separate bound reference decision makes
it available with opt-in, without changing its original strict-replay failure.

This import/audit did not run a new simulator or model. The executed notebook and
its user-added rescue cells/outputs were preserved and excluded from these commits.
See [dataset usage](nominal_dataset.md) and the tracked run manifest for evidence.
