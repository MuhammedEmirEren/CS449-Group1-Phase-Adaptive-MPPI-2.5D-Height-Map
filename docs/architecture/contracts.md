# Shared integration contracts, version 1

These contracts distinguish the implemented step-1 subset from planned APIs.

## Identity and status

`CaseKey(suite='libero_spatial', task_id, init_state_idx, seed, variant_id)` is
immutable. Never infer the initialization index from seed. Every result includes
requested/realized variation, reset/config hash, method, runtime/model/code identity,
official success and status. Valid completed trials may succeed or fail. Invalid
cases, unsupported tasks and runtime errors have separate statuses and reasons.

## Coordinate and action semantics

| Quantity | Convention |
| --- | --- |
| Object/EE XYZ | World frame, metres |
| EE quaternion | XYZW from the robosuite observation |
| MuJoCo free-joint quaternion | WXYZ; saved object arrays explicitly use this |
| Arm action | Relative normalized OSC_POSE translation/axis-angle inputs |
| Action order | Runtime-validated `[dx,dy,dz,drot_x,drot_y,drot_z,gripper]` |
| Gripper after inherited conversion | +1 close, -1 open; threshold tie preserved |
| Frequency | Recorded from installed controller/environment, expected 20 Hz |
| Camera frames | Inherited 180-degree input rotation; video stores those same inputs |
| Image preprocessing | Official OFT 224px/center crop, two images; trace records pre-processor frames |

Action units are not world metres/radians. Save controller input/output scales,
frame information and bounds from the actual installed controller before recording.
Do not apply an extra gripper inversion after the inherited policy client.

## Portable nominal trace (implemented)

An episode directory contains `metadata.json`, `trajectory.npz`, `steps.jsonl`,
`agent.mp4`, `wrist.mp4`, `initial_snapshot.npz`, `policy_chunks.npz`, scene archives
and optional `replay.json`. See [the full inventory](recorded_data.md).

- Actions/raw actions: `(T,7)`; state fields: first axis `T+1`.
- State index t is read **before** action t; final state T is retained.
- Fields: EE position/quaternion, joint position/velocity, gripper position/velocity,
  8-D proprioception, named object body poses, simulation time, official success,
  native physics vector, grasp/contact counts. Objects have a saved name/order map.
- Per-action fields: chunk ID, cursor, raw/executable action, inference latency.
- Frames: video index equals state index. `agent_frames` and `wrist_frames`
  preserve lossless policy input arrays, enabled by default; metadata records omission.
- Full scene data, enabled by default: compiled geometry/meshes, camera parameters,
  per-state geometry/camera world transforms, qpos/qvel/actuation, detailed contacts,
  and a full inherited runtime snapshot with host RNG at every state index.
- Complete raw/executable eight-action predictions are saved separately, including
  the unexecuted suffix of the final policy chunk.
- JSON contains case, language, success/status, controller metadata, model identity,
  schema version, array hashes and run-config identity.
- NumPy loader rejects misaligned shapes, nonfinite numbers, unsupported schemas,
  malformed quaternion arrays and action-bound violations. No pickle loading.
- `load_nominal(path)` accepts only a successful complete nominal episode whose
  replay report passed; `load_trajectory(path)` also loads failed/partial diagnostics.

Snapshot serialization saves full inherited runtime state, Python/NumPy RNG and
MuJoCo state as numeric NPZ plus JSON, with per-state records in compressed JSONL.
`restore_recorded_state(env, episode, t)` exposes an indexed full snapshot restore.
It is backend/version specific. A portable
trace can be studied without restoring that snapshot.

## Runtime contracts

| API | Data | State |
| --- | --- | --- |
| `list_tasks()` | Installed TaskSpecs, BDDL/instruction/fixed-state counts | Step-1 slice implemented |
| `reset_fixed(env, init_state_idx, seed)` | Observation and complete snapshot | Implemented |
| `run_vla(env, policy, case, ...)` | Complete or partial recorded episode | Nominal implemented |
| `load_nominal(path)` | Validated successful replay-verified trace | Implemented |
| `reset_case / apply_variant / validate_variant` | Read-only WorldState and VariantReport | Implemented; [contract](variants.md) |
| `FSM.update` | PhaseOutput: phase, world target, mask[D], cursor/progress, held state, reason/status | Portable facade and separate live core implemented; alignment/mask provider integration pending |
| `build_map / clearance_features` | HeightMap and batched diagnostics | Implemented offline; [contract](heightmaps.md) |
| `MPPI.act` | One executable action or explicit stop + cost/timing/sample diagnostics | Phase-adaptive core implemented; [runtime contract](../setup/mppi.md); native acceptance pending |
| `evaluate` | Paired ledger with counts, failure/invalid reasons | Implemented for nominal replay and fresh VLA; [contract](evaluation.md) |

`WorldState` should expose EE/joints/gripper, named object/support geometry,
contact/grasp flags and controller/time metadata without allowing consumers to
mutate the live simulator. Map records have origin/resolution, occupancy height,
validity/layers, frame and source-state identity. Candidate diagnostics retain
cost components, actual simulator steps, violations, K/H and backend.

The [phase integration contract](phases.md) freezes the portable step-3 types,
configuration envelope and composition API. It distinguishes tested interface
validation from the pending live guards, target geometry, alignment and masks.

## Verification tolerances

Start/reset comparisons use `1e-7` absolute tolerance for inherited numerical
state and EE/input arrays. Bounded nominal replay uses the inherited `0.003 m`
maximum **per-coordinate** EE drift over the entire path, identical actions and
matching native success; report Euclidean max/RMS drift separately. This is not
an MPPI isolation tolerance. Candidate-order and live-state isolation need their
own strict `1e-7` tests before any real-simulator MPPI claims.

