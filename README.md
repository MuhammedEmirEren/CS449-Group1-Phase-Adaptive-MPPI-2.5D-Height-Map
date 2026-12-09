# Phase-Adaptive MPPI with 2.5D Height-Map Costs

**Ata Eren Kılıç, Muhammed Emir Eren, Serdar Kara, Sude Ergün, and Yusuf Yiğit Korkmaz**

Bilkent University · CS449 · Fall 2026

Move the plate ten centimetres and a robot replaying a successful demonstration still puts the bowl where the plate used to be. Move the bowl and the same demonstration can miss the grasp. This project adapts recorded OpenVLA-OFT trajectories to those changes in **LIBERO-Spatial**. It uses the robot's current manipulation phase to decide which parts of the motion to adjust.

[Project website](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/) · [Experiment explorer](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/explorer/) · [Final project video](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/#video)

## How the controller works

1. **Record a reference.** Frozen OpenVLA-OFT completes the task in the original scene. We save the executable commands, robot and object states, camera views, and simulator snapshots.
2. **Track progress in the shifted scene.** A finite-state machine uses geometry and gripper measurements to detect phases such as approach, grasp, lift, transport, and placement. It aligns the live motion with the corresponding part of the reference.
3. **Sample corrections for the active phase.** Model Predictive Path Integral (MPPI) control predicts candidate motions in isolated MuJoCo rollouts. The action mask allows, for example, vertical corrections during lift and horizontal corrections during transport while retaining nominal rotation and gripper commands.
4. **Score clearance and replan.** A world-frame 2.5D height map gives the top occupied height in each cell so the controller can score clearance for the gripper and carried bowl. MPPI also scores target progress, smoothness, and deviation from the demonstration. It executes one action, observes the result, and replans.

The conference presentation shows a bowl moved 5 cm in Task 3 and a plate moved 10 cm in Task 9. Both baselines fail on those two examples, and phase-adaptive MPPI completes both. [Conference presentation](docs/presentation/media/cs449-phase-adaptive-mppi-conference.mp4) · [English captions](docs/presentation/media/cs449-phase-adaptive-mppi-conference.vtt) · [Video walkthrough](docs/presentation/README.md) · [Architecture](docs/architecture/README.md)

## Evaluation

Each method starts from the same frozen case. **Nominal replay** executes saved actions open-loop. **Fresh OpenVLA-OFT** predicts new actions from the shifted scene. **Selective MPPI** uses a readiness rule or a Gemini selector to decide when to spend compute on replanning.

| Method | 5–10 cm shifts | 15–20 cm shifts |
| --- | ---: | ---: |
| Nominal VLA replay | 9/108 (8.3%) | 0/45 (0.0%) |
| Fresh OpenVLA-OFT | 78/108 (72.2%) | 5/45 (11.1%) |
| Phase-adaptive MPPI | **106/108 (98.1%)** | **41/45 (91.1%)** |
| Readiness-based selective MPPI | 100/108 (92.6%) | 39/45 (86.7%) |
| Gemini-selective MPPI | 102/108 (94.4%) | 39/45 (86.7%) |

Success uses LIBERO's native predicate. The 108-case set contains ten Task 5 cases with a provisional reference and seven Task 7 cases scored after controller retuning. Task 4 was excluded because the top-height map cannot represent the free space inside the drawer. The controller uses simulator geometry and contacts. [Evaluation protocol and limitations](docs/presentation/evaluation_results.md) · [Published results](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/#results)

A separate set of 45 difficult **5–10 cm** cases tests six-axis full-space MPPI, warm starting, reference dependence, alignment, cost terms, and sample budgets. Those 45 cases are drawn from the original benchmark. [Full-space comparison](data/evaluation/libero-spatial-108-full-space/README.md) · [Published ablations](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/#ablations)

The warm-start rerun succeeded on 40/45 cases. Removing the height map and clearance cost raised the count to 43/45, and removing the nominal-deviation cost raised it to 42/45. Both ablations retained all 40 warm-start successes. [Cost ablation guide](docs/setup/cost_ablations.md)

## Reproduce or inspect a run

- **Browse existing results.** The [experiment explorer](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/explorer/) shows saved trials, videos, and trajectory traces.
- **Run a local case.** Install the compatible LIBERO runtime and fetch the nominal dataset with Git LFS. The [inspector guide](docs/setup/inspect_case.md) covers Ubuntu, WSL 2, Apple Silicon, and saved-recording review on native Windows.
- **Run a benchmark.** Collect fresh OpenVLA-OFT runs in Colab and run replay and MPPI in the local simulator. Both use the frozen case lists. [Benchmark workflow](docs/setup/benchmark_runs.md) · [Notebooks](notebooks/README.md)

On Ubuntu or WSL 2, launch the local inspector from the repository root. Then open [http://127.0.0.1:8765](http://127.0.0.1:8765) and choose a task, initialization, seed, variant, and method.

```bash
bash scripts/run_local_libero.sh scripts/inspect_case.py --camera-free-worker
```

### Local core environment

Use Python 3.10 or later for portable trace analysis, plotting, and unit tests. Run these commands from the repository root on Linux or macOS.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,plots]"
.venv/bin/python -m pytest
```

On Windows, create the environment with `python -m venv .venv` and use `.venv\Scripts\python` for the other commands.

### Download the recorded dataset

After installing Git LFS, run `git lfs install` and `git lfs pull` to fetch the approximately 1.71 GiB nominal collection. Run `python scripts/verify_nominal_data.py` with the project environment to verify all 470 files. [Dataset and setup](data/README.md)

## Repository guide

| Location | Contents |
| --- | --- |
| [Source](src/phase_mppi/README.md) | Recording, scene variation, phase tracking, height maps, MPPI, and paired evaluation |
| [Work packages](work_packages/README.md) | What each of the five project components delivers, with validation evidence |
| [Configuration](configs/README.md) | Model, runtime, scene, phase, height-map, and controller settings |
| [Data](data/README.md) | Nominal episodes, frozen manifests, and benchmark archives |
| [Scripts](scripts/README.md) and [notebooks](notebooks/README.md) | Local inspection, validation, evaluation, and Colab inference |
| [Documentation](docs/README.md) | Architecture, reproduction guides, presentation, and proposal |
| [Tests](tests/README.md) | Portable checks and native LIBERO tests |
