# Project data

| Collection | Contents |
| --- | --- |
| [Nominal recordings](nominal/README.md) | All 30 OpenVLA-OFT attempts, with camera views, actions, robot and object states, contacts, and simulator snapshots |
| [Frozen manifests](manifests/README.md) | Dataset inventories, reference decisions, case lists, and reset and validity checks |
| [108 matched 5–10 cm cases](evaluation/libero-spatial-108/README.md) | Replay, fresh OpenVLA-OFT, and phase-adaptive MPPI ledgers, traces, and video height maps |
| [45 matched 15–20 cm cases](evaluation/libero-spatial-45-large-shifts-nominal-replay/README.md) | Standalone replay traces and a combined five-method comparison |
| [45 hard 5–10 cm cases](evaluation/libero-spatial-108-full-space/README.md) | Six-axis full-space comparison and [phase and reference ablations](evaluation/libero-spatial-108-phase-ablation/README.md) |

The [experiment explorer](https://muhammedemireren.github.io/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map/explorer/) presents the published archive by experiment, case, and method.

## Download the nominal collection

After cloning the repository, run these commands from its root with Git LFS installed.

```bash
git lfs install
git lfs pull
```

The extracted recordings occupy about 1.71 GiB under `data/nominal/20261019T210917210892Z/`. Git LFS supplies the large arrays, compressed snapshots, and videos. Regular Git supplies the manifests and small metadata.

After installing the [local core environment](../README.md#local-core-environment), run `python scripts/verify_nominal_data.py` with that environment's interpreter. A complete download reports `passed: true` and `verified_files: 470`. [Download, verification, and loading guide](../docs/setup/nominal_dataset.md)
