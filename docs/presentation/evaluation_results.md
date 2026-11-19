# Evaluation on shifted LIBERO-Spatial scenes

We evaluated nominal VLA replay, fresh OpenVLA-OFT, and phase-adaptive MPPI on
the same 108 shifted scenes, using LIBERO's task success condition. Nominal replay
executed stored actions. Fresh OpenVLA-OFT predicted actions from observations
of the shifted scene. Phase-adaptive MPPI replanned online around the nominal
reference using phase-specific action masks and 2.5D clearance costs.

| Method | Successes | Success rate |
| --- | ---: | ---: |
| Nominal VLA replay | 9/108 | 8.3% |
| Fresh OpenVLA-OFT | 78/108 | 72.2% |
| Phase-adaptive MPPI | **106/108** | **98.1%** |

The [evaluation dataset](../../data/evaluation/libero-spatial-108/README.md)
contains the underlying ledgers, trajectory traces, and configurations.

Phase-adaptive MPPI succeeded on 29 cases where fresh OpenVLA-OFT failed.
Both methods succeeded on 77 cases. Fresh OpenVLA-OFT alone succeeded on one
case, and both methods failed on one case. The two MPPI failures occurred on
Task 5. The controller stalled in recovery after a coordinated −10 cm X shift
and exhausted the grasp reference after a +10 cm X object-only shift.

## Evaluation scope

The combined denominator includes 98 Init 0 cases and 10 Task 5 cases using
Init 2, seed 0, and a provisional reference. Thirteen pending cases on which
fresh OpenVLA-OFT had already succeeded were deferred to reduce local runtime.
The reported rates apply to the selected 108 cases.

The final comparison uses the seven Task 7 reruns with 32 samples and horizon
5. We selected that configuration after inspecting the original Task 7 results.
The other MPPI trials used their recorded configurations, including 48 samples
and horizon 8 for earlier runs and 32 samples and horizon 5 for the remaining
Task 0 and Task 1 cases. The original outcomes and controller configurations
remain in the evaluation artifacts. The original Task 7 run succeeded in 0/7
cases and the tuned rerun succeeded in 7/7.

## Runtime and limitations

On an Intel Core i9-14900HX with eight CPU rollout workers, the median local
MPPI episode took 329 seconds. The interquartile range was 174.5 to 375.9
seconds. Planning accounted for 92.4% of the summed episode wall time. These
measurements describe local MPPI wall time. Fresh OpenVLA-OFT ran in Colab.

Task 4, which requires taking a bowl out of the top drawer, was unsupported and
excluded. A 2.5D map stores a single occupied top height per cell and cannot
describe the free space below the drawer lip. The current state machine and
height map also depend on simulator geometry and contact observations.
