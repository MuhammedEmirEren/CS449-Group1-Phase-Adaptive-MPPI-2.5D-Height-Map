"""Aligned nominal collection and bounded replay, for the Colab simulator runtime."""

import gzip
import json
import random
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

from phase_mppi.environment.archive import SceneArchive
from phase_mppi.environment.nominal import (
    action_metadata, read_state, reset_fixed, scene_roles, write_json,
)
from phase_mppi.vla.trajectory import STATE_FIELDS, load_trajectory, save_trajectory, sha256_file


def snapshot_metadata(snapshot):
    rng = np.random.get_state()
    return dict(timestep=snapshot.timestep, elapsed_time=snapshot.elapsed_time,
                done=snapshot.done, runtime_state=snapshot.runtime_state,
                python_rng=random.getstate(), numpy_rng=[rng[0], rng[1].tolist(), *rng[2:]])


def save_snapshot(path, snapshot):
    np.savez_compressed(path, mujoco_state=snapshot.mujoco_state,
                        metadata=np.asarray(json.dumps(snapshot_metadata(snapshot))))


def restore_snapshot(env, path):
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"]))
        physics = archive["mujoco_state"].copy()
    return _restore_parts(env, physics, metadata)


def restore_recorded_state(env, episode_directory, state_index):
    """Restore an archived state t, including controller/cache state and host RNG."""
    if isinstance(state_index, bool) or not isinstance(state_index, int) or state_index < 0:
        raise ValueError("state_index must be a nonnegative integer")
    trace = load_trajectory(episode_directory)
    if state_index > len(trace.arrays["actions"]):
        raise IndexError(state_index)
    if env.task_description != trace.metadata["instruction"]:
        raise ValueError("snapshot environment language/task mismatch")
    with gzip.open(Path(episode_directory) / "runtime_states.jsonl.gz", "rt",
                   encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["state_index"] == state_index:
                return _restore_parts(env, np.asarray(row["mujoco_state"]), row["metadata"])
    raise IndexError(f"runtime state {state_index} was not archived")


def _restore_parts(env, physics, metadata):
    from robometer_mppi.libero.state import LiberoState
    from task0_trial.state import restore_state

    state = LiberoState(physics, **{
        key: metadata[key] for key in ("timestep", "elapsed_time", "done", "runtime_state")})
    observation = restore_state(env, state, absolute_tolerance=1e-7)

    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, list) else value

    random.setstate(tuples(metadata["python_rng"]))
    rng = metadata["numpy_rng"]
    np.random.set_state((rng[0], np.asarray(rng[1], dtype=np.uint32), *rng[2:]))
    return observation


def run_vla(env, policy, case, output_dir, *, max_steps=320, save_camera_arrays=True,
            save_full_scene_data=True, identity=None):
    """Run one nominal case; preserve partial traces on failure without swallowing the error."""
    import imageio.v2 as imageio

    if case.variant_id != "nominal":
        raise ValueError("varied-scene reset is not implemented in this nominal collector")
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    obs, snapshot = reset_fixed(env, case.init_state_idx, case.seed)
    roles = scene_roles(env)
    semantics = action_metadata(env)
    save_snapshot(output / "initial_snapshot.npz", snapshot)
    states = [read_state(env, obs, roles)]
    arrays = {name: [] for name in
              ("actions", "raw_actions", "chunk_id", "chunk_cursor", "inference_seconds")}
    predictions = []
    frames = {"agent_frames": [], "wrist_frames": []}
    started = perf_counter()
    status, error = "complete", None
    final_terminated, final_truncated = False, False
    writers = []
    scene_archive = None
    archive_report = None
    try:
        if states[0]["success"]:
            raise RuntimeError("initial scene already satisfies the task; invalid nominal attempt")
        if save_full_scene_data:
            scene_archive = SceneArchive(env, output, snapshot_metadata)
            scene_archive.capture(env, 0)
        for camera in ("agent", "wrist"):
            writers.append(imageio.get_writer(str(output / f"{camera}.mp4"),
                                              fps=env.config.fps, macro_block_size=None))

        def record_images(observation):
            for key, frame, writer in zip(frames, [env.agent_frame(observation),
                                                  env.wrist_frame(observation)], writers):
                writer.append_data(frame)
                if save_camera_arrays:
                    frames[key].append(frame.copy())

        record_images(obs)
        # Each episode owns fresh buffers, including a fresh chunk cursor.
        chunk, cursor, chunk_id = None, 8, -1
        with (output / "steps.jsonl").open("w", encoding="utf-8") as ledger:
            for step in range(max_steps):
                if states[-1]["success"]:
                    break
                if cursor == 8:
                    chunk = policy.predict_action_chunk(
                        env.agent_frame(obs), env.wrist_frame(obs), env.proprioception(obs),
                        env.task_description)
                    predictions.append(dict(state_index=step,
                                            actions=np.asarray(chunk.actions).copy(),
                                            raw_actions=np.asarray(chunk.raw_actions).copy(),
                                            inference_seconds=float(chunk.inference_seconds)))
                    cursor, chunk_id = 0, chunk_id + 1
                action = np.asarray(chunk.actions[cursor], dtype=float).copy()
                raw = np.asarray(chunk.raw_actions[cursor], dtype=float).copy()
                next_obs, _, terminated, truncated, info = env.step(action)
                state = read_state(env, next_obs, roles)
                if "is_success" not in info or bool(info["is_success"]) != state["success"]:
                    raise RuntimeError("wrapper/native LIBERO success disagreement")
                latency = float(chunk.inference_seconds) if cursor == 0 else 0.0
                for key, value in zip(arrays, (action, raw, chunk_id, cursor, latency)):
                    arrays[key].append(value)
                states.append(state)
                final_terminated, final_truncated = bool(terminated), bool(truncated)
                if scene_archive is not None:
                    scene_archive.capture(env, len(states) - 1)
                record_images(next_obs)
                ledger.write(json.dumps(dict(step=step, chunk_id=chunk_id, chunk_cursor=cursor,
                                             action=action.tolist(), raw_action=raw.tolist(),
                                             inference_seconds=latency,
                                             terminated=final_terminated,
                                             truncated=final_truncated,
                                             success=state["success"])) + "\n")
                ledger.flush()
                obs, cursor = next_obs, cursor + 1
                if step % 20 == 0 or state["success"]:
                    print(f"{case.slug}: step={step + 1} success={state['success']}", flush=True)
                if terminated or truncated or state["success"]:
                    break
    except Exception as exc:
        status, error = "runtime_error", f"{type(exc).__name__}: {exc}"
        (output / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        close_errors = []
        for writer in writers:
            try:
                writer.close()
            except Exception as exc:
                close_errors.append(repr(exc))
        if close_errors:
            status, error = "runtime_error", f"video finalization errors: {close_errors}"
        if scene_archive is not None:
            try:
                archive_report = scene_archive.close()
            except Exception as exc:
                status, error = "runtime_error", f"scene archive finalization error: {exc!r}"
        values = {key: np.asarray([state[key] for state in states]) for key in STATE_FIELDS}
        values.update({key: np.asarray(value) for key, value in arrays.items()})
        for key in ("actions", "raw_actions"):
            values[key] = values[key].reshape(-1, 7)
        camera_arrays_complete = (save_camera_arrays and
                                  all(len(v) == len(states) for v in frames.values()))
        if camera_arrays_complete:
            values.update({key: np.asarray(value) for key, value in frames.items()})
        np.savez_compressed(output / "policy_chunks.npz",
                            actions=np.asarray([p["actions"] for p in predictions]).reshape(-1, 8, 7),
                            raw_actions=np.asarray([p["raw_actions"] for p in predictions]).reshape(
                                -1, 8, 7),
                            state_index=np.asarray([p["state_index"] for p in predictions], dtype=int),
                            inference_seconds=np.asarray([p["inference_seconds"] for p in predictions]))
        metadata = dict(case=case.to_dict(), status=status, error=error,
                        success=bool(any(state["success"] for state in states)),
                        instruction=env.task_description, object_names=list(roles["bodies"]),
                        object_bodies=roles["bodies"], scene_goal=roles["goal_state"],
                        scene_initial=roles.get("initial_state", []),
                        scene_roles={key: roles.get(key) for key in ("bowl", "plate")},
                        action_metadata=semantics, camera_arrays_saved=camera_arrays_complete,
                        full_scene_data_requested=save_full_scene_data, scene_archive=archive_report,
                        video_finalization_errors=close_errors,
                        camera_video_index="state index t; state[t] precedes action[t]",
                        reset_hash=sha256_file(output / "initial_snapshot.npz"),
                        max_steps=max_steps, steps=len(values["actions"]),
                        model_calls=len(predictions),
                        final_terminated=final_terminated, final_truncated=final_truncated,
                        seconds=perf_counter() - started, identity=identity or {})
        sidecars = ["initial_snapshot.npz", "policy_chunks.npz"]
        if archive_report is not None:
            sidecars += archive_report["files"]
        metadata["artifact_sha256"] = {name: sha256_file(output / name) for name in sidecars}
        save_trajectory(output, values, metadata)
    return metadata


def verify_replay(env, path, *, ee_atol=0.003, initial_atol=1e-7):
    """Replay exact executable actions. Report bounded geometry, not exact determinism."""
    path = Path(path)
    trace = load_trajectory(path)
    if not len(trace.arrays["actions"]):
        raise ValueError("cannot replay an empty episode")
    if env.task_description != trace.metadata["instruction"]:
        raise ValueError("replay environment language/task mismatch")
    roles = scene_roles(env)
    if list(roles["bodies"]) != trace.metadata["object_names"]:
        raise ValueError("replay scene object order mismatch")
    obs = restore_snapshot(env, path / "initial_snapshot.npz")
    initial = read_state(env, obs, roles)
    initial_fields = ("sim_state", "ee_xyz", "ee_quat_xyzw", "proprio", "object_poses_wxyz")
    initial_error = {key: float(np.max(np.abs(initial[key] - trace.arrays[key][0])))
                     for key in initial_fields}
    initial_ok = max(initial_error.values()) <= initial_atol
    if trace.metadata.get("camera_arrays_saved"):
        initial_ok &= bool(np.array_equal(env.agent_frame(obs), trace.arrays["agent_frames"][0]))
        initial_ok &= bool(np.array_equal(env.wrist_frame(obs), trace.arrays["wrist_frames"][0]))
    xyz, physics, successes, executed = [initial["ee_xyz"]], [initial["sim_state"]], [], []
    for action in trace.arrays["actions"]:
        obs, _, terminated, truncated, info = env.step(action.copy())
        state = read_state(env, obs, roles)
        xyz.append(state["ee_xyz"])
        physics.append(state["sim_state"])
        successes.append(bool(info["is_success"]))
        executed.append(action.copy())
        if terminated or truncated:
            break
    n = len(xyz)
    error = np.asarray(xyz) - trace.arrays["ee_xyz"][:n]
    euclidean = np.linalg.norm(error, axis=1)
    same_actions = bool(np.array_equal(np.asarray(executed), trace.arrays["actions"]))
    same_success = bool(any(successes)) == bool(trace.metadata["success"])
    same_termination = (bool(terminated) == trace.metadata["final_terminated"]
                        and bool(truncated) == trace.metadata["final_truncated"])
    report = dict(passed=bool(initial_ok and same_actions and same_success and same_termination
                              and np.max(np.abs(error)) <= ee_atol),
                  initial_errors=initial_error, initial_atol=initial_atol,
                  actions_equal=same_actions, official_success=bool(any(successes)),
                  termination_matches=same_termination,
                  success_matches=same_success, ee_coordinate_atol=ee_atol,
                  max_coordinate_error_m=float(np.max(np.abs(error))),
                  max_euclidean_error_m=float(euclidean.max()),
                  rms_euclidean_error_m=float(np.sqrt(np.mean(euclidean**2))),
                  max_sim_state_error=float(np.max(np.abs(
                      np.asarray(physics) - trace.arrays["sim_state"][:n]))),
                  trajectory_sha256=trace.metadata["trajectory_sha256"],
                  limitation="bounded EE replay; not proof of MPPI candidate isolation")
    write_json(path / "replay.json", report)
    return report

