"""Run methods on frozen cases in the live simulator and write one ledger record per trial.

Every trial starts with ``reset_case`` on the frozen manifest's case and must reproduce
the manifest's start state. Invalid, unsupported, skipped and erroring cases get their
own status and reason; only a valid completed trial is a success or a failure.
"""

import hashlib
import subprocess
import traceback
from collections.abc import Mapping
from time import perf_counter

import numpy as np

from phase_mppi.evaluation.ledger import (
    COUNTERS, REPO, TIMINGS, check_record, load_evaluation_config, new_record,
)
from phase_mppi.evaluation.methods import MethodSkip

MANIFEST_STATUS = dict(invalid="invalid_case", unsupported="unsupported_case",
                       error="setup_error")


def open_task_env(task_id, run_id):
    """A LIBERO env with the nominal run's camera size and frequency."""
    import json

    from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig

    pilot = json.loads((REPO / "data/nominal" / run_id / "run_config.json")
                       .read_text(encoding="utf-8"))["pilot"]
    return LiberoEnvironment(LiberoTaskConfig(
        suite="libero_spatial", task_id=task_id, fps=pilot["fps"],
        image_height=pilot["image_size"], image_width=pilot["image_size"])).open()


def runtime_identity(sources):
    from importlib.metadata import PackageNotFoundError, version
    import platform

    def package(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    return dict(platform=platform.platform(), python=platform.python_version(),
                packages={p: package(p) for p in ("mujoco", "robosuite", "hf-libero", "lerobot",
                                                  "numpy", "torch", "bddl", "robomimic")},
                code_revision=git("rev-parse", "HEAD"),
                code_dirty=bool(git("status", "--porcelain", "src", "configs", "scripts")),
                source_sha256={p: hashlib.sha256((REPO / p).read_bytes()).hexdigest()
                               for p in sources})


def _reset_match(report, row, tolerance):
    if report.reset_hash == row["reset_hash"]:
        return "hash", 0.0
    recorded = row["object_poses_wxyz"]
    if set(recorded) != set(report.object_poses_wxyz):
        return None, float("inf")
    error = max(float(np.max(np.abs(np.subtract(report.object_poses_wxyz[k], v))))
                for k, v in recorded.items())
    return ("poses" if error <= tolerance else None), error


def _add(target, values, keys, label):
    for key, value in (values or {}).items():
        if key not in keys:
            raise ValueError(f"unknown {label} {key!r}")
        target[key] += value


def run_trial(env, method, case, row, config, variant_config=None, video_path=None, trace_path=None,
              *, on_frame=None, should_stop=None):
    """One method on one case; always returns a checked record, never raises for the case."""
    from phase_mppi.environment.cases import _base, reset_case, snapshot_hash

    record = new_record(method.name, case, config.episode_cap,
                        manifest_status=row["status"] if row else None,
                        manifest_reset_hash=row.get("reset_hash") if row else None)

    def done(status, reason=None, error=None):
        record.update(status=status, reason=reason, error=error)
        return check_record(record)

    if row is None:
        return done("setup_error", "case_not_in_manifest")
    if row["status"] != "valid":
        return done(MANIFEST_STATUS[row["status"]], ",".join(row["reasons"]) or row["status"])
    try:
        record["method_case"] = method.prepare(case)
    except MethodSkip as skip:
        return done("skipped", skip.reason, str(skip))
    except Exception as error:
        return done("setup_error", "method_prepare_failed", f"{type(error).__name__}: {error}")
    timings, counters = record["timings_s"], record["counters"]
    started = perf_counter()
    try:
        obs, world, report = reset_case(env, case, variant_config)
        timings["reset"] = perf_counter() - started
        record["reset_hash"] = report.reset_hash
        match, error = _reset_match(report, row, config.reset_match_tolerance)
        record["reset_match"] = match
        if match is None:
            return done("setup_error", "reset_mismatch",
                        f"object poses differ from the manifest by {error:.3g}")
        if world.official_success:
            return done("setup_error", "starts_successful")
    except Exception as error:
        return done("setup_error", "reset_failed", f"{type(error).__name__}: {error}")
    status, reason, error_text, video = None, None, None, None
    trace = record_execution = trial_diagnostics = None
    try:
        if video_path is not None:
            import imageio.v2 as imageio

            video_path.parent.mkdir(parents=True, exist_ok=True)
            video = imageio.get_writer(str(video_path), fps=env.config.fps,
                                       macro_block_size=None)
        method.start(env, case, world, obs)
        record_execution = getattr(method, "record_execution", None)
        trial_diagnostics = getattr(method, "trial_diagnostics", None)
        base = _base(env)
        if trace_path is not None:
            from phase_mppi.evaluation.traces import TrialTrace

            trace = TrialTrace(env, world, obs)
        end = "episode_cap"
        if video is not None:
            video.append_data(env.agent_frame(obs))
        if on_frame is not None:
            on_frame(env, obs, 0, None, False)
        while record["steps"] < config.episode_cap:
            if should_stop is not None and should_stop():
                end = "stopped_by_user"
                break
            decision = method.act(env, obs)
            _add(timings, decision.timings_s, TIMINGS, "timing")
            _add(counters, decision.counters, COUNTERS, "counter")
            if decision.planning is not None:
                record["planning"] = dict(decision.planning)
            record["failure_phase"] = decision.phase
            if should_stop is not None and should_stop():
                end = "stopped_by_user"
                break
            if decision.action is None:
                end, reason = "method_stopped", decision.reason or "method_stopped"
                break
            action = np.asarray(decision.action, dtype=float).copy()
            tick = perf_counter()
            obs, _, terminated, truncated, info = env.step(action)
            timings["simulation"] += perf_counter() - tick
            record["steps"] += 1
            if record_execution is not None:
                record_execution()
            if video is not None:
                video.append_data(env.agent_frame(obs))
            success = bool(base._check_success())
            if "is_success" not in info or bool(info["is_success"]) != success:
                raise RuntimeError("wrapper/native LIBERO success disagreement")
            if trace is not None:
                trace.add(env, obs, action, success, decision.phase)
            if on_frame is not None:
                on_frame(env, obs, record["steps"], decision, success)
            if success:
                end = "success"
                break
            if terminated or truncated:
                end = "terminated" if terminated else "truncated"
                break
        stopped = end == "stopped_by_user"
        record.update(end_reason=end, official_success=None if stopped else end == "success")
        if trace is not None:
            trace.save(trace_path)
        status = "skipped" if stopped else ("success" if end == "success" else "failure")
        if status == "success":
            record["failure_phase"] = None
        reason = None if status == "success" else (reason or end)
    except Exception as error:
        status, reason = "runtime_error", "exception"
        error_text = f"{type(error).__name__}: {error}\n{traceback.format_exc(limit=4)}"
        record.update(official_success=None, end_reason=None)
    finally:
        try:
            method.finish()
            if video is not None:
                video.close()
        finally:
            record["final_state_hash"] = snapshot_hash(env)[0]
            timings["total"] = perf_counter() - started
    result = done(status, reason, error_text)
    if trial_diagnostics is not None:
        result.update(trial_diagnostics(result) or {})
    return result


def iter_evaluate(methods, cases, manifest, *, config=None, variant_config=None,
                  open_env=None, video_dir=None, trace_dir=None):
    """Yield records task by task: one env per task, every method on every case in order."""
    from phase_mppi.environment.variants import load_variant_config

    config = config or load_evaluation_config()
    variant_config = variant_config or load_variant_config()
    if variant_config.config_sha256 != manifest.variant_config_sha256:
        raise ValueError("the variant configuration differs from the one that froze the manifest")
    methods = list(methods) if isinstance(methods, (list, tuple)) else [methods]
    if len({m.name for m in methods}) != len(methods):
        raise ValueError("method names must be unique within a ledger")
    open_env = open_env or (lambda task: open_task_env(task, config.nominal_run_id))
    tasks = []
    for case in cases:
        if case.task_id not in tasks:
            tasks.append(case.task_id)
    for task in tasks:
        env = open_env(task)
        try:
            for case in (c for c in cases if c.task_id == task):
                row = manifest.row(case)
                for method in methods:
                    stem = f"{case.slug}_{case.variant_id.replace('/', '_')}"
                    video = None if video_dir is None else (
                        video_dir / method.name / f"{stem}.mp4")
                    trace = None if trace_dir is None else trace_dir / method.name / f"{stem}.npz"
                    yield run_trial(env, method, case, row, config, variant_config, video, trace)
        finally:
            env.close()


def evaluate(methods, cases, manifest, **options):
    """The shared ``evaluate(method, cases) -> ledger`` entry point (a list of records)."""
    return list(iter_evaluate(methods, cases, manifest, **options))


def method_identities(methods):
    out = {}
    for method in methods:
        identity = method.identity()
        if not isinstance(identity, Mapping):
            raise ValueError(f"{method.name}: identity must be a mapping")
        out[method.name] = dict(identity)
    return out
