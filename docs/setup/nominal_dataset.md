# Using the imported nominal dataset

The ZIP `20261019T210917210892Z.zip` is extracted under
`data/nominal/20261019T210917210892Z/`. All 30 episodes, including failures, are
preserved. The tracked [run manifest](../../data/manifests/20261019T210917210892Z/README.md)
contains the archive checksum, every file's checksum, original reports and audit.
All extracted files are now shared in this repository. Large NPZ arrays, compressed
runtime snapshots and videos use Git LFS; small metadata uses ordinary Git.
The original archive remains an external backup.

## Get the data as a teammate

Install Git with Git LFS (Git for Windows includes it), then run:

```powershell
git lfs install
git clone https://github.com/MuhammedEmirEren/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map.git
cd CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map
git lfs pull
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python scripts/verify_nominal_data.py
```

For an existing checkout, run `git pull --ff-only`, `git lfs install`, and
`git lfs pull`, then run the same verification command. On Linux/macOS use
`.venv/bin/python` in place of `.venv\Scripts\python`.

The collection contains 470 files (about 1.71 GiB): 270 binary recordings use LFS
and 200 small files use ordinary Git. Files appear directly under
`data/nominal/20261019T210917210892Z/`, including every successful and failed
episode. You do not need the ZIP, Google Drive access, Colab, the model or a GPU.
Do not use GitHub's source ZIP as the data-download procedure: use Git with LFS.

Verification must report `passed: true` and `verified_files: 470`. It streams
SHA-256 checks over the original inventory without changing any recording or
reference decision. If it reports `lfs_pointer` or missing files, check that
`git lfs pull` completed successfully; a pointer is not the actual recording.

GitHub Free/Pro currently includes 10 GiB of LFS storage and 10 GiB of monthly
download bandwidth. Each full teammate download uses about 1.71 GiB of the
repository owner's bandwidth allowance, shared with their other LFS usage.
Keep these recordings immutable: uploading modified binary files stores another
version. See [GitHub's LFS billing documentation](https://docs.github.com/en/billing/concepts/product-billing/git-lfs).

## Collection results versus reference availability

| Classification | Cases | Task coverage |
| --- | --- | --- |
| Original successful VLA episodes | 28/30 | 10/10 tasks had an original success |
| Strictly verified nominal references | 26/30 | 9/10 tasks |
| Explicit provisional MPPI-development reference | Task 5, init 2, seed 0 | Adds task 5 for development |
| Unavailable as references | Task 0 init 2; task 5 init 0/1 | Recordings retained for diagnosis |

Development availability is 27 cases across ten tasks when provisional use is
explicitly enabled. The original coverage remains 26 verified cases across nine
tasks. These are descriptive single-seed collection results, not an MPPI benchmark.

## Load an ordinary verified reference

```python
from pathlib import Path
from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.references import load_registered_reference

repo = Path(r"C:\2026 Fall\CS449\Project")
reference = load_registered_reference(
    repo, "20261019T210917210892Z", CaseKey(0, 0, 0)
)
nominal_actions = reference.actions       # Read-only (T, 7); copy before optimization.
nominal_states = reference.trajectory.arrays  # T+1 synchronized state records.
print(reference.diagnostics())
```

## Task 5, initialization 2: provisional development use

The user explicitly requested this case for MPPI development. Both its original
97-action episode and its saved replay reached official success. The replay
reported identical actions, termination, physics trajectory and EE path, but its
strict initial object-pose check failed. The original `replay.json` remains false.

```python
reference = load_registered_reference(
    repo,
    "20261019T210917210892Z",
    CaseKey(task_id=5, init_state_idx=2, seed=0),
    allow_provisional=True,
)
assert reference.validation_status == "provisional"
assert not reference.benchmark_eligible
nominal_actions = reference.actions.copy()
```

The explicit opt-in reads a case/trajectory/replay-bound authorization from the
manifest. Without it the loader rejects this case. `load_nominal()` remains strict.
Changed evidence or a different task/init/seed cannot reuse this authorization.
Original failed task-5 init 0/1 episodes are not promoted or substituted.

The initial pose inconsistency is about 0.118 mm in maximum bowl XYZ component
and 0.283 degrees in bowl orientation when compared offline with free-joint qpos.
The scalar `0.002215...` in the original report is a mixed pose-component error,
dominated by quaternion components; it must not be labelled a 2.2 mm error.
Derived-state synchronization is a plausible cause, not a proven simulator diagnosis.

For any MPPI implementation, read current object/goal poses from the live scene
and pass a strict candidate-rollout isolation preflight before optimizing actions.
Keep the provisional flag in experiment logs and exclude the case from strict
reference benchmark claims until a fresh strict replay passes. Loading this
reference does not implement or validate the future MPPI controller.

## Command-line checks

```powershell
.venv\Scripts\python scripts/check_mppi_reference.py --run-id 20261019T210917210892Z --task 0 --init 0
.venv\Scripts\python scripts/check_mppi_reference.py --run-id 20261019T210917210892Z --task 5 --init 2 --allow-provisional
```

To inspect an arbitrary successful or failed recording, use
`scripts/inspect_trajectory.py <episode-directory>`. The same files load without
the VLA model, simulator or GPU. Full runtime-state restoration still requires
compatible LIBERO/robosuite/MuJoCo and the separate runtime checks.

## Adding later task-5 data

Keep this run unchanged. Import a new run into its own directory/manifest; record
its actual success and replay evidence. A new verified case can then be selected
without changing the first collection's original outcomes or denominator.
New run directories remain ignored until their sharing policy is explicitly
added to `.gitignore` and `.gitattributes` after audit.
