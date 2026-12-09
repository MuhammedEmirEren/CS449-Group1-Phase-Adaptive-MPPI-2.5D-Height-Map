# Nominal OpenVLA-OFT recordings

The registered collection preserves 30 LIBERO-Spatial attempts from the original scenes, including failed trials. Each episode stores synchronized actions and states, agent and wrist videos, snapshots, and a replay report. Compact traces can be read with NumPy and JSON. The reference loader defaults to exact, replay-verified cases.

After cloning, run `git lfs install` and `git lfs pull` from the repository root to obtain the extracted recordings under `20261019T210917210892Z/`. Then run `python scripts/verify_nominal_data.py` with the project environment to check the file inventory.

[Collection manifest and reference decisions](../manifests/20261019T210917210892Z/README.md) · [Download and loading guide](../../docs/setup/nominal_dataset.md)
