# Nominal collection: exact saved-data inventory

The default notebook selects **all ten LIBERO-Spatial tasks (0-9)**, fixed
initializations **0, 1, 2**, and seed **0**: 30 requested episodes. It does not
claim to cover every available fixed state or guarantee 30 successes. All failed
attempts and runtime errors remain in the ledger. No actual Colab collection has
been executed during repository preparation.

Keep `SAVE_CAMERA_ARRAYS=True` and `SAVE_FULL_SCENE_DATA=True` for this collection.
One episode with T executed actions has T+1 state records, including the final
observation. State t precedes action t everywhere, including frame and snapshot indices.

| Artifact | Saved content | Later consumers |
| --- | --- | --- |
| `trajectory.npz` actions | Raw and executable `(T,7)` actions; chunk IDs/cursors and inference time | Nominal reference, MPPI, debugging action conversion |
| `trajectory.npz` robot | EE XYZ/quaternion, joint position/velocity, gripper position/velocity, 8-D proprioception | FSM, phase annotation, controller diagnostics |
| `trajectory.npz` scene | Named object/support body poses, grasp flag, contact count, simulation time, official success, native physics state | FSM events, geometry overlays, success evaluation |
| `trajectory.npz` cameras | Lossless agent and wrist RGB inputs at every state, before the official OFT processor | Offline inference reproduction and inspection |
| `policy_chunks.npz` | Full raw/executable `(calls,8,7)` predictions, input state indices and inference times, including unexecuted suffixes | Reference/chunk timing analysis and future planning experiments |
| `agent.mp4`, `wrist.mp4` | Synchronized diagnostic videos, one frame per state | Presentation and visual verification |
| `initial_snapshot.npz` | Full inherited starting simulator/controller/gripper/sensor-cache state and Python/NumPy RNG | Nominal replay and restoring the exact recorded start |
| `runtime_states.jsonl.gz` | The same full inherited snapshot and host RNG at every state index | Restore a particular phase/state for later experiments |
| `scene_geometry.npz` | Collision geom types/sizes/body IDs/flags/local transforms, body hierarchy, compiled mesh vertices/faces, camera parameters | Offline world-height-map reconstruction and collision-footprint analysis |
| `scene_geometry.json` | Body/geom/camera names, robot-root bodies, frame/units/type conventions and fidelity notes | Geometry labels, filtering robot/carried objects, camera interpretation |
| `scene_states.npz` | Every state's geom/camera world poses, qpos/qvel/actuation and clock | Moving/elevated supports, articulated drawer geometry, map refresh |
| `contacts.jsonl.gz` | Per-state contact geom pairs, signed distances, world contact positions and contact frames | Grasp/contact/placement guards and collision diagnosis |
| `scene_model.xml` | Simulator XML when the installed binding exposes it | Model inspection; assets may still need installed LIBERO packages |
| `metadata.json`, `steps.jsonl` | Case identity, language, role/body names, goals, initial predicates, scaling/frame/quaternion conventions, bounds, timings, termination, hashes and error status | Shared integration, trustworthy alignment and reproducibility |
| `replay.json` | Initial-state error, bounded EE drift, action/termination equality and official success | Verification before nominal-reference promotion |

The full runtime snapshots use the reviewed historical adapter plus sensor-cache
extension. They include more than the native MuJoCo physics vector: controller
goals/memory, gripper action, observation clocks/cache, body transforms and applied
actuation are retained. Restore requires compatible simulator code/assets; the
archive is not a standalone cross-version simulator implementation. Real Colab
replay must still pass before relying on those snapshots.

The lossless camera arrays are the exact RGB inputs supplied by the environment
adapter to the policy client. The worker's resized/cropped tensor intermediates
are not separately exported; reconstruct them with the pinned official processor
and recorded conventions. Contacts include geometry and distance, not contact
forces. The inventory covers the planned FSM/map/MPPI interfaces; a new research
requirement may need additional sensors or logging.

## Suite-level evidence

- `registry.json`: installed task IDs, actual instructions, BDDL hashes and counts
  of available fixed initialization states. `task_definitions/` contains copied BDDL.
- `run_config.json`, `runtime_manifest.json`, `worker.json` and package inventories:
  actual model, source code, dependency versions and run settings.
- `attempts.jsonl`/CSV: every selected case's success/failure/error and replay status.
- `coverage.json`: whether each of the ten tasks has any verified nominal.
- `coverage_by_case.json`: missing verified references for each requested task/init/seed.

Coverage is complete only after actual official successes and matching replay
reports exist. A notebook that supports all ten tasks is not itself proof that
the policy successfully solved all ten.

## Loading locally

`load_trajectory(episode_directory)` loads NumPy/JSON data without a GPU or model,
checks alignment and verifies archived sidecar checksums. `load_nominal(...)`
additionally requires complete official success and a passing replay report tied
to the same trajectory hash. `restore_recorded_state(env, episode_directory, t)`
restores a saved full runtime state only when a compatible simulator is available.
