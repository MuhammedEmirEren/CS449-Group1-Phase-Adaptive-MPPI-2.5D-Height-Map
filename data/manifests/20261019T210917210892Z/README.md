# Nominal collection 20261019T210917210892Z

Imported and audited on 2026-10-20. Raw recordings are preserved unchanged under
`data/nominal/20261019T210917210892Z/`, shared through Git LFS. The original ZIP remains at
`C:\2026 Fall\CS449\20261019T210917210892Z.zip`.

| Item | Recorded value |
| --- | --- |
| Archive size | 1,806,160,342 bytes |
| Archive SHA-256 | `1bf803a8cab2018a8efc42c9c78afc40d42347d270792fad998ae5a5ebc001c5` |
| Members | 501, ZIP CRC passed |
| Extracted content | 1,837,500,532 bytes |
| Requested/validated episodes | 30/30: Spatial tasks 0-9, init 0/1/2, seed 0 |
| Original task successes | 28/30 |
| Strictly replay-verified references | 26/30, covering nine tasks |
| Dataset content | Both lossless cameras, actions/chunks, robot/object state, scene geometry, contacts and full runtime snapshots |

The ZIP was copied to the user's Google Drive at
`My Drive/CS449/exports/20261019T210917210892Z.zip` before local download. A team
archive share URL has not been provided; `archive.json` leaves it unset. Teammates
can obtain all extracted files directly with `git lfs pull`, without that archive.
`distribution.json` records the Git/LFS storage split; `file_inventory.json` remains
the original source of truth for the bytes of every file.

## What was validated locally

Safe ZIP member paths and CRC; extracted-file identity against ZIP CRC/size;
saved trajectory and sidecar SHA-256 hashes; finite values and T/T+1 alignment;
lossless camera shapes; complete predicted chunks versus executed raw/converted
actions; per-step logs; every runtime snapshot's physics vector; scene transforms
and clocks; contact counts/geom IDs; requested case/ledger/model/config identity.
`file_inventory.json` records a hash and size for every extracted file.

This audit does not execute the simulator or model. Replay results are original
Colab evidence. Actual MPPI candidate-state isolation remains a separate runtime gate.

## Unverified cases

- `task00_init002_seed0`: original success, replay success and exact reported
  physics/EE paths, but initial object-pose discrepancy `9.628022686648807e-7`
  exceeded `1e-7`. Remains unavailable as a strict reference.
- `task05_init000_seed0`, `task05_init001_seed0`: valid recorded failures at the
  320-action cap. Retained; not successful nominal references.
- `task05_init002_seed0`: original success in 97 actions, replay success, matching
  actions/termination and zero reported physics/EE path error. Strict replay failed
  on initial object poses (`0.0022152435898502125`, mixed XYZ/quaternion components).

The task-5 discrepancy is mainly bowl orientation. Offline comparison of the
saved root free-joint qpos against the recorded derived body pose gives about
0.118233 mm maximum XYZ-component discrepancy and 0.282895 degrees quaternion
angle difference. This is consistent with derived-state synchronization effects,
but is an inference; it is not a fresh simulator verification. The replay checker
did not separately record its initial camera-equality results.

Original `coverage.json`, `coverage_by_case.json`, attempt ledger, metadata and
replay reports are preserved. Development-only reference decisions, if enabled,
are recorded separately in `reference_index.json` and an explicit authorization.

## Task-5 provisional MPPI selection

As explicitly requested by the user, `task05_init002_seed0` is now registered as
`provisional` for MPPI development. Its 97 executable actions and all recorded
states are accessible with `allow_provisional=True`; strict loaders still reject
it. The decision is bound to the original trajectory and replay SHA-256 hashes
in `task05_init002_seed0_provisional.json`.

`reference_availability.json` reports 26 verified + 1 provisional + 3 unavailable
cases: ten tasks covered for development including the opt-in. Benchmark eligibility
for the provisional case is false; strict coverage remains nine tasks and original
reports remain unchanged. Actual candidate-rollout isolation must pass separately.
See [loading examples](../../../docs/setup/nominal_dataset.md).

All 60 videos were additionally checked to have exactly T+1 frames, matching their
state arrays. Results are in `video_validation.json`.

## Important manifest files

- `archive.json`, `file_inventory.json`: identity, storage and reproducibility.
- `distribution.json`: extracted-data sharing through Git and Git LFS.
- `validation_report.json`: local audit of all 30 episodes and pose diagnostics.
- `episode_metadata.json`, `replay_reports.json`: small copies of raw per-episode evidence.
- `coverage.json`, `coverage_by_case.json`, `attempts.*`: original Colab outcomes.
- `reference_index.json`: exact task/init/seed reference selections and status.
- `run_config.json`, `runtime_manifest.json`, `worker.json`, package inventories:
  actual frozen model and installed source/runtime versions.

To download this already registered run after cloning:

```powershell
git lfs install
git lfs pull
.venv\Scripts\python scripts/verify_nominal_data.py
```

See [teammate setup](../../../docs/setup/nominal_dataset.md#get-the-data-as-a-teammate)
for the Python installation commands. The checksum command verifies all 470 files
against the original inventory and detects missing LFS downloads.

`register_nominal_run.py --archive <zip>` remains the import command for a new run;
it refuses to overwrite an existing manifest. Do not re-register this collection
or regenerate its reference decisions after downloading it.
