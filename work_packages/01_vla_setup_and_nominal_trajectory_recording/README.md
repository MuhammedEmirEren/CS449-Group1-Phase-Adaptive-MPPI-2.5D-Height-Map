# 1. OpenVLA-OFT setup and nominal trajectory recording

This work package recorded frozen OpenVLA-OFT in the original LIBERO-Spatial scenes. The resulting trajectories supply both the open-loop replay baseline and the reference for MPPI. Fresh OpenVLA-OFT uses the same model to predict new action chunks from shifted-scene observations.

## What was recorded

The Colab notebook ran all ten Spatial tasks with initializations 0, 1, and 2 at seed 0. Its configuration uses 256 × 256 agent and wrist views, a 20 Hz control rate, eight actions per model call, and a 320-action cap. The recorder preserves predicted chunks, executable commands, synchronized states and camera frames, object geometry, contacts, and full simulator snapshots.

The collection contains **30 attempts**, including **28 original successes**. Replay checks promoted **26** to strictly verified references across nine tasks. Task 5, initialization 2, is available through explicit provisional opt-in. The archive retains the failed attempts and the original replay reports. [Dataset record](../../data/manifests/20261019T210917210892Z/README.md)

## How to use the recordings

A trace with `T` executed actions contains `T+1` states. Portable NumPy and JSON files support offline trajectory analysis, phase annotation, and map reconstruction. Full runtime snapshots can restore a matching simulator. References resolve by the original task, initialization, and seed.

- [Record another nominal collection in Colab](../../docs/setup/colab.md)
- [Download, verify, and load the existing collection](../../docs/setup/nominal_dataset.md)
- [Run fresh OpenVLA-OFT on frozen shifted scenes](../../docs/setup/benchmark_runs.md#colab-collect-the-fresh-vla-baseline)
- [Recorded fields and state alignment](../../docs/architecture/recorded_data.md)

[Original work-package specification](../../docs/sources/01_vla_setup_and_nominal_trajectory_recording.pdf)
