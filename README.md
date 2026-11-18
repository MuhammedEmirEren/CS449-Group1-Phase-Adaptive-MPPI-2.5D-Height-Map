# CS449 Group 1: Phase-Adaptive MPPI with 2.5D Height-Map Costs

Adapt successful frozen OpenVLA-OFT trajectories to controlled LIBERO-Spatial
scene shifts, using manipulation phases to restrict MPPI perturbations and a
2.5D height map to penalize insufficient clearance. Compare against fresh
OpenVLA-OFT and full continuous-arm MPPI on the same cases.

**Current status:** the first Colab collection is imported and audited: 30 episodes,
28 original task successes and 26 strictly replay-verified references. Task 5 init 2
is additionally available through an explicit provisional MPPI-development opt-in.
See [the dataset record](data/manifests/20261019T210917210892Z/README.md).
Task 7 has reached native LIBERO success in a local MPPI trial with a +5 cm
goal shift. See the [single-case trajectory inspector](docs/setup/inspect_case.md)
to run and review selected scenes.

2.5D height maps and phase-aware clearance features are implemented and validated
offline on all 30 recorded episodes; see [the height-map contract](docs/architecture/heightmaps.md)
and [its validation record](docs/reports/heightmaps/acceptance.md).

Portable phase contracts, configuration validation, a composition facade and
an all-case audit runner are implemented. The local evaluator uses live phase
providers and current scene geometry. See [phase integration](docs/setup/phase_integration.md)
and [its validation record](docs/reports/phases/acceptance.md).

## Start here

1. Read [the implementation roadmap](work_packages/README.md).
2. Read [step 1](work_packages/01_vla_setup_and_nominal_trajectory_recording/README.md)
   and [the Colab run guide](docs/setup/colab.md).
3. Upload `notebooks/01_nominal_trajectory_recording.ipynb` to Google Colab.
   Defaults cover all ten Spatial tasks, init states 0/1/2, seed 0, with full data.
   A task-0-only pilot is optional. Use the same BF16-capable GPU class
   as the previous working experiment; A100 is the intended first run.
4. Download the complete run bundle, including failures and replay reports.
   Load its public NPZ/JSON traces locally before implementing the FSM.
5. Use [the study guide](docs/presentation/README.md) for presentation preparation.

## Download the recorded dataset

The complete collection is shared through Git LFS: all 30 episodes, about 1.71 GiB.
Install Git with Git LFS, then run:

```powershell
git lfs install
git clone https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map.git cs449
cd cs449
git lfs pull
```

For an existing checkout, run these commands from the repository root:

```powershell
git pull --ff-only
git lfs install
git lfs pull
```

The extracted files appear under `data/nominal/20261019T210917210892Z/`.
After installing the [local core environment](#local-core-environment), verify them:

```powershell
.venv\Scripts\python scripts/verify_nominal_data.py
```

Expect `passed: true` and `verified_files: 470`. No ZIP or Colab session is needed
to download the existing collection. See
[teammate setup](docs/setup/nominal_dataset.md#get-the-data-as-a-teammate) and
[using the registered references](docs/setup/nominal_dataset.md) for loader examples,
including the task-5 provisional policy. Successful references stay tied to their
exact task/init/seed; missing cases are not replaced with a different initialization.

Step 1 runs in **Google Colab**, as in the earlier project. Local Python covers
trajectory loading, tests, plotting and later component development. Local
LIBERO execution is a separate Linux/WSL environment task; the Windows core
environment does not install OpenVLA, TensorFlow, LeRobot or MuJoCo.

## Five work packages

| Step | Folder | Owners from proposal | Main handoff |
| --- | --- | --- | --- |
| 1 | [VLA and nominal trajectories](work_packages/01_vla_setup_and_nominal_trajectory_recording/README.md) | Emir, Ata | Frozen baseline, synchronized successful and failed traces |
| 2 | [Scene variations and environment](work_packages/02_scene_variations_and_environment_integration/README.md) | Yiğit, Serdar | Valid cases, repeatable reset, common evaluation |
| 3 | [FSM and action masks](work_packages/03_manipulation_fsm_and_phase_action_masks/README.md) | Sude, Ata, Emir | Live phase, target, perturbation mask |
| 4 | [Height maps and clearance](work_packages/04_2.5d_height_maps_and_clearance_costs/README.md) | Serdar, Yiğit | Current geometry grid, footprint clearance costs (implemented offline) |
| 5 | [Phase-adaptive and full-space MPPI](work_packages/05_phase_adaptive_and_full_space_mppi/README.md) | Emir, Ata, Sude | Paired controllers, evaluation and plots |

## Repository map

| Path | Purpose |
| --- | --- |
| `work_packages/` | What to implement, dependencies, acceptance gates and study notes |
| `src/phase_mppi/` | Shared contracts and trajectory IO; reserved module boundaries |
| `notebooks/` | Generated, self-contained Colab step-1 notebook |
| `scripts/` | Notebook builder and environment inspection |
| `configs/` | Model identity, nominal-run settings and future component configs |
| `docs/` | Architecture, setup, source provenance and presentation preparation |
| `data/` | Reproducibility manifests and the complete nominal collection using Git LFS |
| `outputs/` | Local videos, figures and metrics, ignored except README files |
| `tests/` | Meaningful IO/alignment, recording and notebook-packaging checks |
| `third_party/` | Minimal earlier environment/worker/state adapters with file hashes |
| `experiments/` | Reproducible experiment protocols and result claims |

## Local core environment

Use Python 3.10+ (3.12 used for initialization checks):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,plots]"
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts/build_nominal_notebook.py --check
```

The Colab environment is intentionally separate: the notebook preserves the
previous project's Python 3.10 OFT child environment, Torch 2.8/cu128 pins,
custom Transformers fork, Pillow preservation and Protobuf/W&B fixes.
See [dependency provenance](docs/setup/dependencies.md).

## Phase-adaptive MPPI core

For experiments, see [Colab VLA and local LIBERO benchmark runs](docs/setup/benchmark_runs.md).
The shared evaluator can collect local nominal replay and phase-adaptive MPPI,
then pair their case results with the fresh VLA runs from Colab.

The [core controller](src/phase_mppi/controllers/README.md) implements masked
Gaussian sampling, normalized task/map costs, stable weighted updates and
one-action receding-horizon corrections. The local evaluator connects it to the
live phase, alignment, mask and height-map providers. Candidate predictions run
in a separate LIBERO simulator after an isolation preflight. Full-dimensional
MPPI and completed benchmark results remain future work.

Read [the walkthrough](docs/setup/mppi.md) or open
[the small diagnostic notebook](notebooks/05_phase_adaptive_mppi.ipynb). With the
local environment and Git LFS data, run:

```powershell
.venv\Scripts\python scripts/check_mppi_core.py --task 0 --output outputs/mppi/task0_check
```

This is a real-reference/map interface check with a kinematic predictor, not a
robot task-success measurement. Use a fresh output path for each run.

## Scientific contract

Case key: `(libero_spatial, task_id, init_state_idx, seed, variant_id)`.
`state[t] --action[t]--> state[t+1]`; world positions are in metres.
Only official LIBERO success counts. Fresh VLA uses new images on every varied
scene; cached open-loop replay is a separate diagnostic. Failed runs stay in
the ledger, invalid variants have reasons, and nominal-cache coverage is reported.
OpenVLA stays frozen; costs are manually selected. The previous project's
RoboMeter training/reward work is background, outside this proposal's method.

See [shared interfaces](docs/architecture/contracts.md),
[the saved-data inventory](docs/architecture/recorded_data.md),
[source documents](docs/sources/README.md), and
[initialization evidence](docs/setup/initialization.md).

