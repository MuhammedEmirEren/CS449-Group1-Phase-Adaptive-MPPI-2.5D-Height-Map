# Project work packages

The five work packages follow the path from recording a nominal demonstration to evaluating the controller on shifted scenes. They share a case key, action convention, and simulator reset protocol so that recorded data can be reused across components.

| Work package | What it delivers | Validation |
| --- | --- | --- |
| [1. VLA and nominal trajectories](01_vla_setup_and_nominal_trajectory_recording/README.md) | A frozen OpenVLA-OFT setup and synchronized action, state, and video records | 30 recorded episodes, 28 original successes, and 26 strict replay references |
| [2. Scene variations and environment](02_scene_variations_and_environment_integration/README.md) | Physics-settled object, goal, and layout shifts, plus matched resets and evaluation | 436 valid shifted cases in the original screen, with rejection reasons recorded for other candidates |
| [3. Manipulation phases and action masks](03_manipulation_fsm_and_phase_action_masks/README.md) | Live phase detection, reference alignment, phase targets, and perturbation masks | Recorded phase audits and phase traces from the controller's live trials |
| [4. 2.5D maps and clearance costs](04_2.5d_height_maps_and_clearance_costs/README.md) | Layered world-frame maps and clearance features for the gripper and carried bowl | Offline checks and live map checks across all 436 valid original variants |
| [5. Phase-adaptive and full-space MPPI](05_phase_adaptive_and_full_space_mppi/README.md) | Receding-horizon control, six-axis comparison, and controller ablations | Matched evaluations on the 108-case and 45-case benchmarks |

For the combined results and project demonstrations, see the [project overview](../README.md) and [presentation](../docs/presentation/README.md).
