# LIBERO-Spatial benchmark on 108 matched 5–10 cm shifts

This archive compares three methods on 108 shifted LIBERO-Spatial scenes, for 324 completed trials. Nominal replay executes the stored commands. Fresh OpenVLA-OFT responds to observations of the shifted scene. Phase-adaptive MPPI uses the nominal trajectory as a reference and replans from the current simulator state.

| Method | Native successes |
| --- | ---: |
| Nominal VLA replay | 9/108 (8.3%) |
| Fresh OpenVLA-OFT | 78/108 (72.2%) |
| Phase-adaptive MPPI | 106/108 (98.1%) |

The scored set includes ten Task 5 cases using a provisional reference and the seven tuned Task 7 reruns. The archive retains the original Task 7 outcomes and 13 fresh OpenVLA-OFT successes deferred during case selection. [Evaluation protocol and limitations](../../../docs/presentation/evaluation_results.md)

## Saved artifacts

| Artifact | Contents |
| --- | --- |
| [CSV ledger](ledger.csv) and [JSONL ledger](ledger.jsonl) | Outcomes, steps, timing, reset and reference identity, and planning metadata |
| [Summary](summary.json) and [configurations](configs/) | Case selection, paired comparisons, and the three controller configurations used |
| [Trajectory traces](traces/) | One compact NumPy trace per method and case |
| [Height maps](heightmaps/) | Reset maps and grid metadata for the two video demonstrations |
| [Audit runs](audit/) | Original Task 7 MPPI and deferred fresh OpenVLA-OFT outcomes and traces |
| [Checksums](checksums.json) | Artifact byte sizes and SHA-256 hashes |

Read arrays with `numpy.load(path, allow_pickle=False)`. `ee_xyz` stores world-frame gripper positions in metres. Arrays ending in `pose_wxyz` store world-frame position followed by a WXYZ quaternion. The trace has an initial state and one state after each executed action. `action_phase[i]` describes the action taking state `i` to state `i + 1`. The baseline traces leave these labels unassigned.

Each map stores the top occupied world height per XY cell. Its metadata identifies the origin, spacing, and table height. The [presentation](../../../docs/presentation/README.md) uses the same reset map as a background for the gripper and bowl paths of the compared methods.
