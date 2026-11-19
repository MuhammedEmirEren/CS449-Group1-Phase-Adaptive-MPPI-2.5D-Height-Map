"""Resume the fixed CS449 benchmark using saved Colab shards and local LIBERO."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from compare_benchmark_runs import combine, video_examples
from phase_mppi.common.contracts import CaseKey
from phase_mppi.evaluation.inspection import save_json
from phase_mppi.evaluation.ledger import (
    COMPLETED, VariantManifest, case_key, evaluation_cases, load_evaluation_config,
    read_jsonl, write_csv, write_jsonl,
)

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs" / "benchmarks" / "init0"
EVALUATION_SAMPLES = 48
ROLLOUT_WORKERS = 8
RUN_NAME = f"task5-rim-grasp-k{EVALUATION_SAMPLES}"
GROUPS = {"task5": ("Task 5 · Init 2", 10), "init0": ("Init 0 benchmark", 111)}
METHODS = ("nominal_replay", "phase_adaptive_mppi")


def read_json(path):
    return json.loads(path.read_bytes())


def stem(case):
    key = CaseKey(**case)
    return f"{key.slug}_{key.variant_id.replace('/', '_')}"


def ordered_cases(cases):
    return sorted(cases, key=lambda case: -case["task_id"])


def trace_summary(path):
    with np.load(path, allow_pickle=False) as trace:
        phases = trace["action_phase"]
        boundaries = np.flatnonzero(phases[1:] != phases[:-1]) + 1
        spans = [
            dict(phase=str(phases[start]), first=int(start + 1), last=int(stop))
            for start, stop in zip(np.r_[0, boundaries], np.r_[boundaries, len(phases)])
            if start < stop and phases[start]
        ]
        bowl, plate = trace["bowl_pose_wxyz"], trace["plate_pose_wxyz"]
        error_mm = np.linalg.norm(bowl[:, :2] - plate[:, :2], axis=1) * 1000
        if not np.isfinite(error_mm).all():
            return {"phases": spans}
        end = len(error_mm) - 1
        samples = np.unique(np.r_[np.linspace(0, end, min(end + 1, 100), dtype=int),
                                  error_mm.argmin(), boundaries])
        return dict(phases=spans, bowl_plate_xy_mm=[
            [int(step), round(float(error_mm[step]), 1)] for step in samples])


class EvaluationCampaign:
    def __init__(self, root=ROOT):
        self.root = root
        self.run_root = root / "evaluation_runs" / RUN_NAME
        self.config_path = self.run_root / "mppi.json"
        self.control = self.run_root / ".evaluation"
        self.state_path = self.control / "state.json"
        self.pause_path = self.control / "pause"
        self.log_path = self.control / "latest.log"
        self.protocol = load_evaluation_config()
        self.manifest = VariantManifest(self.protocol.variant_manifest)

    def folder(self, group):
        if group == "init0":
            return self.root
        if group == "task5":
            return self.root / "task05_init002_provisional_10"
        raise ValueError("Unknown evaluation group.")

    def results_folder(self, group):
        return self.run_root / group

    def read_shard(self, path, cases, methods):
        ledger = path / "ledger.jsonl"
        summary, run = read_json(path / "summary.json"), read_json(path / "run.json")
        if (not summary.get("finished_utc")
                or summary.get("ledger_sha256") != hashlib.sha256(ledger.read_bytes()).hexdigest()):
            raise ValueError(f"{path.name}: incomplete shard or ledger checksum mismatch.")
        if run["manifest"] != self.manifest.identity() or set(run["methods"]) != set(methods):
            raise ValueError(f"{path.name}: different manifest or evaluation methods.")
        for key in ("nominal_run_id", "episode_cap", "reset_match_tolerance"):
            if run["config"].get(key) != getattr(self.protocol, key):
                raise ValueError(f"{path.name}: incompatible protocol field {key}.")
        rows = read_jsonl(ledger)
        expected = {(method, case_key(case)) for method in methods for case in cases}
        actual = {(row["method"], case_key(row["case"])) for row in rows}
        if len(rows) != len(expected) or actual != expected:
            raise ValueError(f"{path.name}: ledger does not cover exactly the intended cases.")
        if any(row["status"] not in COMPLETED for row in rows):
            failed = next(row for row in rows if row["status"] not in COMPLETED)
            raise ValueError(f"{path.name}: {failed['method']} {failed['status']} "
                             f"({failed.get('reason') or 'see ledger'}).")
        return rows

    def inputs(self, group):
        folder = self.folder(group)
        plan = read_json(folder / "cases.json")
        if plan["manifest"] != self.manifest.identity():
            raise ValueError(f"{group}: the frozen cases belong to a different manifest.")
        cases = plan["cases"]
        expected = [case.to_dict() for case in evaluation_cases(
            self.manifest, self.protocol, plan["selection"])]
        if cases != expected or len(cases) != GROUPS[group][1]:
            raise ValueError(f"{group}: the imported case list does not match this campaign.")
        if group == "task5" and any(
            (case["task_id"], case["init_state_idx"], case["seed"]) != (5, 2, 0)
            for case in cases
        ):
            raise ValueError("The provisional campaign must contain Task 5 init 2 seed 0 only.")
        fresh = folder / "fresh_vla"
        source, outcomes = [], []
        for task in sorted({case["task_id"] for case in cases}):
            path = fresh / f"task{task:02d}"
            rows = self.read_shard(path, [case for case in cases if case["task_id"] == task],
                                   ("fresh_vla",))
            source.append(path)
            outcomes.extend(rows)
        failures = {case_key(row["case"]) for row in outcomes if row["status"] == "failure"}
        declared = read_json(fresh / "vla_failures.json")
        if len(declared) != len(failures) or {case_key(case) for case in declared} != failures:
            raise ValueError(f"{group}: vla_failures.json differs from the saved ledgers.")
        videos = sum(self.has_video(fresh / f"task{case['task_id']:02d}" / "videos" /
                                    "fresh_vla" / f"{stem(case)}.mp4")
                     for case in cases if case_key(case) in failures)
        return cases, source, failures, videos

    @staticmethod
    def has_video(path):
        return path.is_file() and path.stat().st_size > 0

    @contextmanager
    def lock(self):
        self.control.mkdir(parents=True, exist_ok=True)
        with (self.control / "worker.lock").open("a+b") as stream:
            try:
                if os.name == "nt":
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            except OSError as error:
                if os.name != "nt" or error.errno != 13:
                    raise
                yield False
            else:
                try:
                    yield True
                finally:
                    if os.name == "nt":
                        stream.seek(0)
                        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(stream, fcntl.LOCK_UN)

    def running(self):
        with self.lock() as available:
            return not available

    def status(self):
        active = self.running()
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if active:
            state["state"] = "pausing" if self.pause_path.is_file() else "running"
        elif state["state"] == "running":
            state["state"] = "interrupted"
        groups = []
        for group, (label, total) in GROUPS.items():
            info = dict(id=group, label=label, total=total, local=0)
            try:
                cases, _, failures, videos = self.inputs(group)
                info.update(fresh_success=total - len(failures), fresh_failure=len(failures),
                            fresh_videos=videos, tasks=[])
                local = self.results_folder(group) / "local"
                for task in sorted({case["task_id"] for case in cases}, reverse=True):
                    task_cases = [case for case in cases if case["task_id"] == task]
                    entries = [dict(id=stem(case), variant=case["variant_id"],
                                    fresh="failure" if case_key(case) in failures else "success",
                                    saved=(local / stem(case) / "summary.json").is_file())
                               for case in task_cases]
                    done = sum(entry["saved"] for entry in entries)
                    info["local"] += done
                    info["tasks"].append(dict(id=task, total=len(task_cases), local=done, cases=entries))
                report_path = self.results_folder(group) / "comparison" / "comparison.json"
                if report_path.is_file():
                    report = read_json(report_path)
                    info["comparison"] = {key: report[key] for key in ("methods", "paired")}
            except (OSError, ValueError, KeyError, TypeError) as error:
                info["input_error"] = str(error)
            groups.append(info)
        state["groups"] = groups
        state["campaign"] = RUN_NAME
        state["rollout_workers"] = ROLLOUT_WORKERS
        state["has_log"] = self.log_path.is_file()
        state["can_run"] = (not active and not any(group.get("input_error") for group in groups)
                            and not all(group.get("comparison") for group in groups))
        return state

    def _case_paths(self, group, name):
        source = self.folder(group)
        case = next((case for case in read_json(source / "cases.json")["cases"]
                     if stem(case) == name), None)
        if case is None:
            raise FileNotFoundError(name)
        local = self.results_folder(group) / "local" / name
        if not local.is_dir():
            state = read_json(self.state_path) if self.state_path.is_file() else {}
            if state.get("group") == group and state.get("current") == name:
                attempts = self.control / "attempts" / group / name
                latest = max(attempts.glob("*/run"), key=lambda path: path.parent.stat().st_mtime_ns,
                             default=None)
                local = latest or local
        fresh = source / "fresh_vla" / f"task{case['task_id']:02d}"
        return case, fresh, local

    def case_details(self, group, name):
        case, fresh, local = self._case_paths(group, name)
        methods = {}
        for method, folder in (("fresh_vla", fresh), *((method, local) for method in METHODS)):
            ledger = folder / "ledger.jsonl"
            if not ledger.is_file():
                continue
            # A running evaluator flushes one line per finished method.
            try:
                data = ledger.read_bytes()
            except FileNotFoundError:
                continue  # The worker may have just published the completed shard.
            lines = data.split(b"\n")[:-1]
            row = next((row for row in map(json.loads, lines)
                        if row["method"] == method and row["case"] == case), None)
            if row is None:
                continue
            trace = folder / "traces" / method / f"{name}.npz"
            video = folder / "videos" / method / f"{name}.mp4"
            trace_available = trace.is_file()
            row.update(has_trace=trace_available, has_video=self.has_video(video))
            if trace_available:
                try:
                    row["trace"] = trace_summary(trace)
                except FileNotFoundError:
                    row["has_trace"] = False
            methods[method] = row
        return dict(case=case, methods=methods)

    def case_artifact(self, group, name, method, kind):
        _, fresh, local = self._case_paths(group, name)
        folder = fresh if method == "fresh_vla" else local
        subdir, suffix = ("traces", "npz") if kind == "trace" else ("videos", "mp4")
        return folder / subdir / method / f"{name}.{suffix}"

    def video_source(self, group, name, method):
        if method not in METHODS:
            raise ValueError("Choose a saved local method.")
        case, _, _ = self._case_paths(group, name)
        folder = self.results_folder(group) / "local" / name
        if not (folder / "summary.json").is_file():
            raise ValueError("Wait for this case to finish saving.")
        self.read_shard(folder, [case], METHODS)
        if not (folder / "traces" / method / f"{name}.npz").is_file():
            raise FileNotFoundError("This case has no saved trace.")
        return folder

    def local_case(self, group, case):
        folder = self.results_folder(group)
        name = stem(case)
        destination = folder / "local" / name
        if destination.exists():
            return self.read_shard(destination, [case], METHODS)
        attempts = self.control / "attempts" / group / name
        attempts.mkdir(parents=True, exist_ok=True)
        for previous in sorted(attempts.glob("*/run"), reverse=True):
            try:
                rows = self.read_shard(previous, [case], METHODS)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            previous.replace(destination)
            return rows
        attempt = attempts / uuid4().hex
        attempt.mkdir()
        run = attempt / "run"
        config = self.config_path
        if not config.is_file():
            raise FileNotFoundError(f"Frozen MPPI settings are missing at {config}.")
        command = [
            sys.executable, "-u", str(REPO / "scripts" / "evaluate_cases.py"),
            "--tasks", str(case["task_id"]), "--inits", str(case["init_state_idx"]),
            "--seed", str(case["seed"]), "--variants", case["variant_id"],
            "--methods", *METHODS, "--mppi-config", str(config), "--traces",
            "--rollout-workers", str(ROLLOUT_WORKERS), "--camera-free-worker", "--no-rgb",
            "--output", str(run),
        ]
        if group == "task5":
            command.append("--allow-provisional")
        with self.log_path.open("wb") as log:
            result = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        (attempt / "evaluation.log").write_bytes(self.log_path.read_bytes())
        if result.returncode:
            raise RuntimeError(f"{name}: evaluator exited with code {result.returncode}. See the evaluation log.")
        rows = self.read_shard(run, [case], METHODS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        run.replace(destination)
        return rows

    def compare(self, group, cases, source):
        folder = self.results_folder(group)
        destination = folder / "comparison"
        if destination.exists():
            read_json(destination / "comparison.json")
            return
        local = [folder / "local" / stem(case) for case in cases]
        rows, report = combine([*source, *local], self.protocol, self.manifest,
                               allow_provisional=group == "task5", allow_parallel_worker_changes=True)
        report["campaign"] = group
        report["provisional"] = group == "task5"
        staging = self.control / f"comparison-{group}-{uuid4().hex}"
        staging.mkdir()
        write_jsonl(staging / "ledger.jsonl", rows)
        write_csv(staging / "ledger.csv", rows)
        save_json(staging / "comparison.json", report)
        save_json(staging / "examples.json", video_examples(rows))
        staging.replace(destination)

    def run(self):
        with self.lock() as available:
            if not available:
                raise RuntimeError("The evaluation worker is already running.")
            try:
                groups = {group: self.inputs(group) for group in GROUPS}
                if not self.config_path.is_file():
                    config = read_json(self.root / "mppi.json")
                    config.update(samples=EVALUATION_SAMPLES, transport_live_xy_prior=True)
                    save_json(self.config_path, config)
                from evaluate_cases import MPPI_SOURCES, SOURCES

                config = read_json(self.config_path)
                if config.get("transport_live_xy_prior") is not True:
                    raise ValueError("This campaign requires the live transport prior.")
                if config.get("samples") != EVALUATION_SAMPLES or any(
                        phase.get("samples", EVALUATION_SAMPLES) != EVALUATION_SAMPLES
                        for phase in config.get("phase_overrides", {}).values()):
                    raise ValueError(f"This campaign requires {EVALUATION_SAMPLES} MPPI samples in every phase.")
                inputs = [self.config_path, *(REPO / path for path in (*SOURCES, *MPPI_SOURCES))]
                config_hash = hashlib.sha256(b"".join(
                    hashlib.sha256(path.read_bytes()).digest() for path in inputs)).hexdigest()
                identity = self.control / "evaluation-sha256"
                if identity.is_file() and identity.read_text().strip() != config_hash:
                    raise ValueError("Evaluation code or MPPI settings changed after this campaign started.")
                identity.write_text(config_hash + "\n", encoding="utf-8")
                for group, (cases, source, _, _) in groups.items():
                    for index, case in enumerate(ordered_cases(cases), 1):
                        if self.pause_path.is_file():
                            save_json(self.state_path, {"state": "paused"})
                            return
                        save_json(self.state_path, dict(state="running", group=group,
                                  current=stem(case), index=index, total=len(cases)))
                        self.local_case(group, case)
                    self.compare(group, cases, source)
                save_json(self.state_path, {"state": "complete"})
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    EvaluationCampaign(parser.parse_args().root).run()
