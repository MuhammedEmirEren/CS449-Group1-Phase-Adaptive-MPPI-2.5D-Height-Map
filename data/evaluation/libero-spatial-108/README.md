# LIBERO-Spatial evaluation data

The final comparison contains 108 matched shifted cases and 324 completed
trials across nominal replay, fresh OpenVLA-OFT, and phase-adaptive MPPI.
The 108 cases include the 10 provisional-reference Task 5 trials. The final
MPPI outcomes use the seven tuned Task 7 reruns.

| Method | Successes |
| --- | ---: |
| Nominal VLA replay | 9/108 |
| Fresh OpenVLA-OFT | 78/108 |
| Phase-adaptive MPPI | 106/108 |

| File | Contents |
| --- | --- |
| [`ledger.csv`](ledger.csv) | Per-trial outcomes, step counts, and timings for spreadsheets |
| [`ledger.jsonl`](ledger.jsonl) | Complete evaluation records with reset, reference, and planning metadata |
| [`summary.json`](summary.json) | Results, paired comparisons, selection criteria, and settings by case |
| [`configs/`](configs/) | Each of the three MPPI configurations used in the final comparison |
| [`traces/`](traces/) | One compact NumPy trace per method and case |
| [`heightmaps/`](heightmaps/) | Reset height maps and grid metadata for the two video comparisons |
| [`audit/`](audit/) | The seven original Task 7 MPPI results and the 13 deferred fresh OpenVLA results, with their traces |
| [`checksums.json`](checksums.json) | Byte sizes and SHA-256 hashes for the evaluation artifacts |

Load trace and map arrays with `numpy.load(path, allow_pickle=False)`. Trace
arrays ending in `pose_wxyz` store world-frame object position followed by a
quaternion. `ee_xyz` stores world-frame gripper position in meters. There is
one state before the first action and one per executed action thereafter.
`action_phase[i]` describes the action that moves the simulator from state
`i` to state `i + 1`. The phase array is empty of labels for the baselines.

The reset maps store occupied world-frame height at each XY cell. The matching
JSON includes the grid origin, spacing, and table height. The video overlays
gripper and bowl positions using the reset map for each scene as a shared
background.

The [evaluation section](../../../docs/presentation/evaluation_results.md)
explains the case selection, the Task 7 tuning, and where the two MPPI failures
occurred.
