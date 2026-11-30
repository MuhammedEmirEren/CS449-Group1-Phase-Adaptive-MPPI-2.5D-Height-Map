"""Run the two frozen readiness holdouts with one durable checkpoint per trial."""

import argparse
import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from types import SimpleNamespace

from evaluate_cases import MPPI_SOURCES, REPO, SOURCES, build_methods, explicit_cases

from phase_mppi.controllers.simulator import disable_candidate_cameras
from phase_mppi.environment.variants import load_variant_config
from phase_mppi.evaluation.ledger import (
    COMPLETED, VariantManifest, check_record, evaluation_cases, finite,
    load_evaluation_config, paired, summarize, write_csv,
)
from phase_mppi.evaluation.runner import method_identities, open_task_env, run_trial, runtime_identity
from phase_mppi.evaluation.selective_analysis import BASELINE, SELECTIVE_METHOD, summarize_selective
from phase_mppi.phases.contracts import plain

SCOPE = {
    "small": ("configs/evaluation/evaluation.json", 20),
    "large": ("configs/evaluation/shift-15-20cm.json", 8),
}
GATE_CONFIG = "configs/mppi/selective-readiness.json"
MPPI_CONFIG = "data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json"
METHODS = (BASELINE, SELECTIVE_METHOD)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_text(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save(path, data):
    atomic_text(path, json.dumps(finite(data), sort_keys=True, indent=2) + "\n")


class MeasuredMethod:
    """Observe the existing driver and planner without participating in decisions."""

    def __init__(self, method):
        self.method = method
        self.method.on_plan = self.on_plan
        self.steps = []
        self.current = None

    def __getattr__(self, name):
        return getattr(self.method, name)

    def on_plan(self, output, height_map, report):
        decision, obs = output.decision, output.observation
        scores = report.get("scores", ())
        best = min((i for i, value in enumerate(scores) if value is not None),
                   key=scores.__getitem__, default=None)
        costs = report.get("cost_terms", {})
        self.current = dict(
            step=obs.state_index, phase=output.phase.value, fsm_reason=decision.reason,
            status=decision.status.value, cursor=output.alignment.cursor,
            remaining_reference_steps=output.alignment.usable_horizon,
            alignment_reason=output.alignment.reason, mask=output.action_mask,
            target_xyz=output.target_pose.xyz if output.target_pose else None,
            target_quat_xyzw=output.target_pose.quat_xyzw if output.target_pose else None,
            guard_metrics=plain(decision.guard_metrics), ee_xyz=obs.ee_pose.xyz,
            ee_quat_xyzw=obs.ee_pose.quat_xyzw, gripper_qpos=obs.gripper_qpos,
            bowl_pose_wxyz=obs.object_poses_wxyz[obs.roles["bowl"]],
            plate_pose_wxyz=obs.object_poses_wxyz[obs.roles["plate"]],
            candidate_sequences=report.get("candidate_sequences", 0),
            candidate_simulated_steps=report.get("simulator_steps", 0),
            best_candidate_costs={} if best is None else {key: values[best] for key, values in costs.items()},
            selective=report.get("selective"),
            nominal_action=report.get("nominal_action"))

    def act(self, env, obs):
        started = perf_counter()
        self.current = None
        decision = self.method.act(env, obs)
        if self.current is None:
            raise RuntimeError("Missing phase diagnostics from the on-plan callback")
        self.current.update(action=None if decision.action is None else decision.action.tolist(),
                            result=decision.reason, counters=decision.counters,
                            timings_s=decision.timings_s, decision_wall_s=perf_counter() - started,
                            executed=False)
        self.steps.append(self.current)
        self.action_started = perf_counter()
        return decision

    def on_frame(self, env, obs, step, decision, success):
        if decision is not None:
            self.current.update(executed=True, native_success=success,
                                execution_wall_s=perf_counter() - self.action_started)


def checkpoint(output, index, case, method, manifest, config, variants):
    name = f"{index:02d}-{method.name}"
    path = output / "checkpoints" / f"{name}.json"
    if path.exists():
        point = json.loads(path.read_text(encoding="utf-8"))
        trace, steps = (output / point[key] for key in ("trace", "steps"))
        row = check_record(point["record"])
        if (row["case"] != case.to_dict() or row["method"] != method.name
                or row["status"] not in COMPLETED or sha(trace) != point["trace_sha256"]
                or sha(steps) != point["steps_sha256"]):
            raise ValueError(f"Inconsistent checkpoint {path}")
        return row
    attempt = Path(mkdtemp(prefix=f"{name}-", dir=output / "attempts"))
    trace, steps = attempt / "trace.npz", attempt / "steps.json"
    print(f"{utc()} start {name} task{case.task_id} {case.variant_id}", flush=True)
    wrapped = MeasuredMethod(method)
    env = open_task_env(case.task_id, config.nominal_run_id)
    try:
        env._require_single_env()._ensure_env()
        disable_candidate_cameras(env)
        row = run_trial(env, wrapped, case, manifest.row(case), config, variants,
                        trace_path=trace, on_frame=wrapped.on_frame)
    finally:
        env.close()
    save(steps, wrapped.steps)
    save(attempt / "record.json", row)
    if row["status"] not in COMPLETED:
        raise RuntimeError(f"Trial returned {row['status']}: {row['reason']}. See {attempt}")
    save(path, dict(record=row, trace=trace.relative_to(output).as_posix(),
                    steps=steps.relative_to(output).as_posix(), trace_sha256=sha(trace),
                    steps_sha256=sha(steps), finished_utc=utc()))
    print(f"{utc()} done {name} {row['status']} steps={row['steps']} "
          f"wall={row['timings_s']['total']:.1f}s {row['reason'] or ''}", flush=True)
    return row


def cohort(name, output):
    config_path, expected = SCOPE[name]
    config = load_evaluation_config(REPO / config_path)
    case_path = f"configs/evaluation/selective-readiness-holdout-{name}.json"
    manifest = VariantManifest(config.variant_manifest)
    cases = evaluation_cases(manifest, config, {"explicit_cases": explicit_cases(REPO / case_path)})
    variants = load_variant_config()
    if (len(cases) != expected or any(manifest.row(c)["status"] != "valid" for c in cases)
            or variants.config_sha256 != manifest.variant_config_sha256):
        raise ValueError("Frozen holdout does not match its protocol")
    options = SimpleNamespace(
        mppi_config=REPO / MPPI_CONFIG, gate_config=REPO / GATE_CONFIG, allow_provisional=False,
        rollout_workers=8, camera_free_worker=True, reuse_forward=True,
        reuse_snapshot_decoding=False, cache_table_layer=False, profile_mppi=True)
    methods = build_methods(METHODS, config, options)
    identities = method_identities(methods)
    for key in ("controller_config_sha256", "phase_config_sha256", "heightmap_config_sha256"):
        if identities[BASELINE][key] != identities[SELECTIVE_METHOD][key]:
            raise ValueError(f"Unequal method setting: {key}")
    if (identities[BASELINE]["samples"], identities[BASELINE]["horizon"]) != (32, 5):
        raise ValueError("Unexpected sampling budget")
    sources = tuple(dict.fromkeys(SOURCES + MPPI_SOURCES + (config_path, case_path, GATE_CONFIG, MPPI_CONFIG,
        "scripts/run_readiness_holdouts.py") + tuple(
        f"src/phase_mppi/evaluation/{file}.py" for file in
        ("adaptation_gate", "selective_method", "selective_analysis", "transition_readiness"))))
    identity = dict(
        config=config.to_dict(), manifest=manifest.identity(), methods=identities,
        artifacts=dict(traces=True, live_rgb=False, videos=False, profile_mppi=True, per_step=True),
        runtime=runtime_identity(sources), cases=[case.to_dict() for case in cases],
        order="alternate method order by frozen case position")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = output / "run.json"
        if run.exists():
            stored = json.loads(run.read_text(encoding="utf-8"))
            started = stored.pop("started_utc")
            if stored != identity:
                raise ValueError(f"Run protocol or source changed since {started}. Use a new output directory.")
        else:
            save(run, dict(identity, started_utc=utc()))
        for directory in ("attempts", "checkpoints"):
            (output / directory).mkdir(exist_ok=True)
        records = []
        for index, case in enumerate(cases, 1):
            ordered = methods if index % 2 else reversed(methods)
            pair = [checkpoint(output, index, case, m, manifest, config, variants) for m in ordered]
            if not pair[0]["reset_hash"] or pair[0]["reset_hash"] != pair[1]["reset_hash"]:
                raise RuntimeError(f"Reset mismatch for {case}. Both attempts retained in {output}.")
            records.extend(pair)
            atomic_text(output / "ledger.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        write_csv(output / "ledger.csv", records)
        save(output / "summary.json", dict(
            finished_utc=utc(), ledger_sha256=sha(output / "ledger.jsonl"), methods=summarize(records),
            paired=paired(records, *METHODS), selective_comparison=summarize_selective(records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new campaign directory or matching checkpoint root")
    parser.add_argument("--cohort", choices=("both", *SCOPE), default="both")
    args = parser.parse_args()
    for name in SCOPE if args.cohort == "both" else (args.cohort,):
        cohort(name, args.output.resolve() / name)


if __name__ == "__main__":
    main()
