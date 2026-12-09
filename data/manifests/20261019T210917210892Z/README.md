# Nominal collection 20261019T210917210892Z

This collection records frozen OpenVLA-OFT on all ten original LIBERO-Spatial tasks at initializations 0, 1, and 2, with seed 0. The [extracted recordings](../../nominal/README.md) are available through Git LFS.

| Item | Recorded value |
| --- | --- |
| ZIP size | 1,806,160,342 bytes |
| ZIP SHA-256 | `1bf803a8cab2018a8efc42c9c78afc40d42347d270792fad998ae5a5ebc001c5` |
| ZIP members | 501, CRC verified |
| Extracted size | 1,837,500,532 bytes |
| Recorded and validated episodes | 30/30 |
| Original LIBERO successes | 28/30 |
| Strictly replay-verified references | 26/30 across nine tasks |

Each episode contains synchronized actions, robot and object states, both camera views, policy chunks, collision geometry, contacts, and runtime snapshots. The offline audit checked file integrity, array and event alignment, recorded identity, and the correspondence between raw and executed commands. The [video audit](video_validation.json) confirmed that all 60 videos contain one frame per recorded state, including the initial state. Replay results come from the original Colab run.

## Reference decisions

| Case | Reference status |
| --- | --- |
| `task00_init002_seed0` | Original and replay success. An initial object-pose discrepancy of `9.628022686648807e-7` exceeded the strict `1e-7` threshold. |
| `task05_init000_seed0` and `task05_init001_seed0` | Reached the 320-action cap without task success. |
| `task05_init002_seed0` | Original and replay success in 97 actions. Initial object poses differed by `0.0022152435898502125` in the recorded mixed position/quaternion metric. Registered as provisional for explicit opt-in. |

For Task 5 Init 2, the saved free-joint and derived body poses differ by about 0.118 mm in the largest XYZ component and 0.283° in orientation. The offline audit identifies derived-state synchronization as a possible explanation. The [provisional reference record](task05_init002_seed0_provisional.json) binds the approval to the original trajectory and replay report hashes. The published benchmark identifies the Task 5 cases that use this opt-in.

## Manifest files and verification

- [Archive identity](archive.json), [distribution record](distribution.json), and [file inventory](file_inventory.json)
- [Local validation report](validation_report.json), [episode metadata](episode_metadata.json), and [replay reports](replay_reports.json)
- [Original coverage](coverage.json), [per-case coverage](coverage_by_case.json), and [reference index](reference_index.json)
- [Run configuration](run_config.json), [runtime manifest](runtime_manifest.json), and [worker identity](worker.json)

Run `git lfs pull`, then run `python scripts/verify_nominal_data.py` from the repository root with the project environment. The verification covers 470 files. Use the [nominal dataset guide](../../../docs/setup/nominal_dataset.md) to load references or register a different collection.
