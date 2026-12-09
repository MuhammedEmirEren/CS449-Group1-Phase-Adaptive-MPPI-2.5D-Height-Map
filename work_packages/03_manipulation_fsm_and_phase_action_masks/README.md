# 3. Manipulation phases and action masks

The finite-state machine (FSM) uses current object poses, gripper measurements, contacts, and held-object motion to decide which part of the manipulation is underway. It updates targets from the shifted bowl, support, and plate. A bounded reference cursor aligns progress with the corresponding part of the recorded demonstration.

## States, guards and targets

| Example phase | What the controller checks or adjusts |
| --- | --- |
| Move above and approach | Align the gripper with the current bowl and descend toward the grasp pose |
| Grasp | Confirm contact and consistent bowl/gripper motion as the nominal gripper closes |
| Lift | Adjust height until the held bowl clears its support |
| Transport | Adjust horizontal motion toward the live plate |
| Place and release | Lower the bowl to the target and verify release and task progress |

The mask acts on the sampled correction in `candidate = reference + mask * noise`. For example, the transport mask lets MPPI sample XY corrections while preserving the other reference commands. Dwell times, hysteresis, contact confirmation, and recovery paths stabilize phase transitions and handle failures such as loss of the bowl.

The same phase logic labels the saved nominal trajectories and runs in the local controller. The phase audit retains all 30 recorded cases and classifies which references can be used. Live phase transitions, masks, and stop reasons appear in the inspector and benchmark traces. The drawer task remains unsupported in the reported controller evaluations.

[Phase architecture](../../docs/architecture/phases.md) · [Integration guide](../../docs/setup/phase_integration.md) · [Validation record](../../docs/reports/phases/acceptance.md) · [Original work-package specification](../../docs/sources/03_manipulation_fsm_and_phase_action_masks.pdf)
