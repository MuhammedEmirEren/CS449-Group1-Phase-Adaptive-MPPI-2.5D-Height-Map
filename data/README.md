# Data

The [shifted-scene evaluation dataset](evaluation/libero-spatial-108/README.md)
contains the final 108-case comparison, compact traces, configurations, and
height maps used in the project video. These files download with `git pull`.

Small reproducibility manifests live under `manifests/`. The complete first
collection is versioned under `nominal/20261019T210917210892Z/`: NPZ arrays,
compressed runtime snapshots and videos use Git LFS; small metadata files use
ordinary Git. All 30 episodes (about 1.71 GiB), including failures, are shared as
extracted files. No ZIP is needed.

## Download the data

Install Git with Git LFS, then clone from a parent directory of your choice:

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

The recordings appear under `data/nominal/20261019T210917210892Z/`, relative to
the repository root. After installing the
[local Python environment](../README.md#local-core-environment), verify all files:

```powershell
.venv\Scripts\python scripts/verify_nominal_data.py
```

Expect `passed: true` and `verified_files: 470`. On Linux/macOS use
`.venv/bin/python` instead. See
[the complete teammate guide](../docs/setup/nominal_dataset.md#get-the-data-as-a-teammate)
for troubleshooting and reference-loading examples.

Other run directories remain ignored until deliberately audited and registered.
Preserve each imported run's bytes and keep reference decisions in its manifest.
