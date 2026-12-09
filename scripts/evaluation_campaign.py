"""Resume the fixed CS449 benchmark using saved Colab shards and local LIBERO."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from functools import cached_property
from pathlib import Path
from uuid import uuid4

import numpy as np

if os.name == "nt":
    import msvcrt
else:
    import fcntl

from compare_benchmark_runs import combine, video_examples
from phase_mppi.common.contracts import CaseKey
from phase_mppi.controllers.config import load_config
from phase_mppi.evaluation.inspection import save_json
from phase_mppi.evaluation.ledger import (
    COMPLETED, VariantManifest, case_key, evaluation_cases, load_evaluation_config,
    paired, read_jsonl, summarize, write_csv, write_jsonl,
)

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs" / "benchmarks" / "init0"
LARGE_SHIFT_ROOT = ROOT.with_name("shift-15-20cm")
LARGE_SHIFT_CONFIG = REPO / "configs/evaluation/shift-15-20cm.json"
LARGE_SHIFT_PLAN = REPO / "data/manifests/variants/shift-15-20cm/cases.json"
LARGE_SHIFT_GROUPS = {"large-shifts": "15–20 cm · Replay-verified starts",
                      "large-shifts-task5": "15–20 cm · Task 5, provisional Init 2"}
LARGE_SHIFT_REPLAY = REPO / "data/evaluation/libero-spatial-45-large-shifts-nominal-replay"
LARGE_SHIFT_ARCHIVES = {
    "fresh_vla": "libero-spatial-45-large-shifts-fresh-vla",
    "phase_adaptive_mppi": "libero-spatial-45-large-shifts",
    "selective_phase_adaptive_mppi": "libero-spatial-45-large-shifts-selective",
    "gemini_decision_1": "gemini-decision-1/shift-15-20cm",
}
EVALUATION_SAMPLES = 48
ROLLOUT_WORKERS = 8
RUN_NAME = f"task5-rim-grasp-k{EVALUATION_SAMPLES}"
GROUPS = {"task5": ("Task 5 · Init 2", 10), "init0": ("Init 0 benchmark", 111)}
METHODS = ("nominal_replay", "phase_adaptive_mppi")
FULL_SPACE_GROUP = "full-space"
FULL_SPACE_ROOT = ROOT.with_name("full-space-hard-cases")
FULL_SPACE_PLAN = REPO / "configs/evaluation/full-space-hard-cases.json"
ADAPTIVE_RERUN_METHOD = "phase_adaptive_rerun"
COLD_START_METHOD = "phase_adaptive_cold_start"
REFERENCE_FREE_METHOD = "phase_adaptive_reference_free"
PUBLISHED_108 = REPO / "data/evaluation/libero-spatial-108"
FULL_SPACE_CASES = 45
FULL_SPACE_SUCCESSES = 15
RERUN_GROUP = "task7-rerun-k32-h5"
FINAL_COMPARISON = "comparison-with-task7-rerun"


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


def case_method_details(row, trace, video):
    result = dict(row, has_trace=trace.is_file(), has_video=EvaluationCampaign.has_video(video))
    if result["has_trace"]:
        try:
            result["trace"] = trace_summary(trace)
        except (FileNotFoundError, ValueError):
            result["has_trace"] = False
    return result


def partial_ledger(path):
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    return list(map(json.loads, data.split(b"\n")[:-1]))


class EvaluationCampaign:
    local_methods = METHODS
    worker_args = ()
    worker_env = {}

    def __init__(self, root=ROOT, *, protocol_path=None, run_name=RUN_NAME):
        self.root = root
        self.protocol_path = protocol_path
        self.run_root = root / "evaluation_runs" / run_name
        self.config_path = self.run_root / "mppi.json"
        self.control = self.run_root / ".evaluation"
        self.state_path = self.control / "state.json"
        self.pause_path = self.control / "pause"
        self.deferred_path = self.control / "deferred-cases.json"
        self.budget_plan_path = self.control / "budget-plan.json"
        self.log_path = self.control / "latest.log"
        self.protocol = load_evaluation_config(protocol_path)
        self.manifest = VariantManifest(self.protocol.variant_manifest)

    @staticmethod
    def allows_provisional(group, case=None):
        return group in ("task5", "large-shifts-task5")

    def folder(self, group):
        if group in ("init0", RERUN_GROUP):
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
        return self.fresh_inputs(folder, cases)

    def fresh_inputs(self, folder, cases, *, shared=False):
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
        keys = [case_key(case) for case in declared]
        if shared:
            planned = {case_key(case) for case in cases}
            keys = [key for key in keys if key in planned]
        if len(keys) != len(failures) or set(keys) != failures:
            raise ValueError(f"{folder.name}: vla_failures.json differs from the saved ledgers.")
        videos = sum(self.has_video(fresh / f"task{case['task_id']:02d}" / "videos" /
                                    "fresh_vla" / f"{stem(case)}.mp4")
                     for case in cases if case_key(case) in failures)
        return cases, source, failures, videos

    def deferred_cases(self, group, cases, failures):
        if not self.deferred_path.is_file():
            return []
        requested = read_json(self.deferred_path).get(group, [])
        successful = {stem(case): case for case in cases if case_key(case) not in failures}
        if len(requested) != len(set(requested)) or set(requested) - successful.keys():
            raise ValueError(f"{group}: defer only known cases where fresh OpenVLA succeeded.")
        local = self.results_folder(group) / "local"
        attempts = self.control / "attempts" / group
        return [successful[name] for name in requested if not (local / name).exists()
                and not any((attempts / name).glob("*/run/ledger.jsonl"))]

    def budget_selection(self, scheduled, entry, name):
        by_name = {stem(case): case for case in scheduled}
        cases = entry["cases"]
        filename = entry["config"]
        if set(cases) - by_name.keys() or len(cases) != len(set(cases)):
            raise ValueError(f"{name}: invalid cases in the MPPI budget plan")
        if not filename or Path(filename).name != filename:
            raise ValueError(f"{name}: expected a config file in the campaign folder")
        config = self.run_root / filename
        if hashlib.sha256(config.read_bytes()).hexdigest() != entry["config_sha256"]:
            raise ValueError(f"{name}: MPPI budget config changed after scheduling")
        return [by_name[case] for case in cases], config

    def budget_plan(self, scheduled):
        if not self.budget_plan_path.is_file():
            return {}, [], None
        plan = read_json(self.budget_plan_path)
        remaining, fast_config = self.budget_selection(scheduled, plan["remaining"], "remaining")
        budgets = dict.fromkeys(map(stem, remaining), fast_config)
        load_config(fast_config)
        if not plan["rerun"].get("enabled", True):
            return budgets, [], None
        rerun, rerun_config = self.budget_selection(scheduled, plan["rerun"], "rerun")
        load_config(rerun_config)
        return budgets, rerun, rerun_config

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

    def group_progress(self, group, label, cases, failures, videos):
        info = dict(id=group, label=label, total=len(cases), local=0, tasks=[])
        if failures is not None:
            info.update(fresh_videos=videos, fresh_success=len(cases) - len(failures),
                        fresh_failure=len(failures))
        local = self.results_folder(group) / "local"
        for task in sorted({case["task_id"] for case in cases}, reverse=True):
            entries = []
            for case in (case for case in cases if case["task_id"] == task):
                name = stem(case)
                summary = local / name / "summary.json"
                entry = dict(id=name, variant=case["variant_id"], init=case["init_state_idx"],
                             fresh=("pending" if failures is None else
                                    "failure" if case_key(case) in failures else "success"),
                             saved=summary.is_file())
                if group == RERUN_GROUP and entry["saved"]:
                    outcome = read_json(summary)["methods"]["phase_adaptive_mppi"]["pooled"]
                    entry["mppi"] = "success" if outcome["successes"] else "failure"
                entries.append(entry)
            done = sum(entry["saved"] for entry in entries)
            info["local"] += done
            info["tasks"].append(dict(id=task, total=len(entries), local=done, cases=entries))
        final_path = self.results_folder(group) / FINAL_COMPARISON / "comparison.json"
        report_path = self.results_folder(group) / "comparison" / "comparison.json"
        if group == "init0" and final_path.is_file():
            info["includes_task7_rerun"] = True
            report_path = final_path
        if report_path.is_file():
            report = read_json(report_path)
            info["comparison"] = {key: report[key] for key in ("methods", "paired")}
        return info

    def rerun_progress(self, cases, failures, plan):
        cases, path = self.budget_selection(cases, plan, "rerun")
        config = load_config(path)
        failures = failures.intersection(map(case_key, cases))
        fresh = self.folder(RERUN_GROUP) / "fresh_vla"
        videos = sum(self.has_video(fresh / f"task{case['task_id']:02d}" / "videos" /
                                    "fresh_vla" / f"{stem(case)}.mp4")
                     for case in cases if case_key(case) in failures)
        label = f"Task 7 rerun · K={config.samples}, H={config.horizon}"
        return self.group_progress(RERUN_GROUP, label, cases, failures, videos)

    def status(self):
        active = self.running()
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if active:
            state["state"] = "pausing" if self.pause_path.is_file() else "running"
        elif state["state"] == "running":
            state["state"] = "interrupted"
        groups = []
        rerun = read_json(self.budget_plan_path)["rerun"] if self.budget_plan_path.is_file() else {}
        for group, (label, total) in GROUPS.items():
            try:
                cases, _, failures, videos = self.inputs(group)
                info = self.group_progress(group, label, cases, failures, videos)
            except (OSError, ValueError, KeyError, TypeError) as error:
                info = dict(id=group, label=label, total=total, local=0, input_error=str(error))
            groups.append(info)
            if group == "init0" and "input_error" not in info and rerun.get("cases") and (
                    rerun.get("enabled", True) or (self.results_folder(RERUN_GROUP) / "local").is_dir()):
                try:
                    groups.insert(0, self.rerun_progress(cases, failures, rerun))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    groups.insert(0, dict(id=RERUN_GROUP, label="Task 7 rerun", total=len(rerun["cases"]),
                                          local=0, input_error=str(error)))
        state["groups"] = groups
        state["campaign"] = RUN_NAME
        state["rollout_workers"] = ROLLOUT_WORKERS
        state["has_log"] = self.log_path.is_file()
        standard_groups = (group for group in groups if group["id"] in GROUPS)
        rerun_pending = (rerun.get("enabled", True) and rerun.get("cases")
                         and not (self.results_folder(RERUN_GROUP) / "comparison/comparison.json").is_file())
        state["can_run"] = (not active and not any(group.get("input_error") for group in groups)
                            and (rerun_pending or not all(group.get("comparison") for group in standard_groups)))
        return state

    def _case_paths(self, group, name):
        source = self.folder(group)
        if group == RERUN_GROUP and (not self.budget_plan_path.is_file()
                                      or name not in read_json(self.budget_plan_path)["rerun"]["cases"]):
            raise FileNotFoundError(name)
        case = next((case for case in self.case_list(group)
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

    def case_list(self, group):
        return read_json(self.folder(group) / "cases.json")["cases"]

    def case_details(self, group, name):
        case, fresh, local = self._case_paths(group, name)
        methods = {}
        for method, folder in (("fresh_vla", fresh), *((method, local) for method in METHODS)):
            # A running evaluator flushes one line per finished method.
            row = next((row for row in partial_ledger(folder / "ledger.jsonl")
                        if row["method"] == method and row["case"] == case), None)
            if row is None:
                continue
            trace = folder / "traces" / method / f"{name}.npz"
            video = folder / "videos" / method / f"{name}.mp4"
            methods[method] = case_method_details(row, trace, video)
        return dict(case=case, methods=methods)

    def case_artifact(self, group, name, method, kind):
        _, fresh, local = self._case_paths(group, name)
        folder = fresh if method == "fresh_vla" else local
        subdir, suffix = ("traces", "npz") if kind == "trace" else ("videos", "mp4")
        return folder / subdir / method / f"{name}.{suffix}"

    def video_source(self, group, name, method):
        if method not in self.local_methods:
            raise ValueError("Choose a saved local method.")
        case, _, _ = self._case_paths(group, name)
        folder = self.results_folder(group) / "local" / name
        if not (folder / "summary.json").is_file():
            raise ValueError("Wait for this case to finish saving.")
        self.read_shard(folder, [case], self.local_methods)
        if not (folder / "traces" / method / f"{name}.npz").is_file():
            raise FileNotFoundError("This case has no saved trace.")
        return folder

    def local_case(self, group, case, config):
        folder = self.results_folder(group)
        name = stem(case)
        destination = folder / "local" / name
        config_id = load_config(config).sha256

        def read_result(path):
            rows = self.read_shard(path, [case], self.local_methods)
            identities = read_json(path / "run.json")["methods"]
            if any(identity["controller_config_sha256"] != config_id
                   for method, identity in identities.items() if method != "nominal_replay"):
                raise ValueError(f"{path.name}: saved MPPI settings differ from the case plan")
            return rows

        if destination.exists():
            return read_result(destination)
        attempts = self.control / "attempts" / group / name
        attempts.mkdir(parents=True, exist_ok=True)
        for previous in sorted(attempts.glob("*/run"), reverse=True):
            try:
                rows = read_result(previous)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            previous.replace(destination)
            return rows
        attempt = attempts / uuid4().hex
        attempt.mkdir()
        run = attempt / "run"
        command = self.evaluator_command(group, case, config, run)
        env = {**os.environ, **self.worker_env}
        with self.log_path.open("wb") as log:
            result = subprocess.run(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
        (attempt / "evaluation.log").write_bytes(self.log_path.read_bytes())
        if result.returncode:
            raise RuntimeError(f"{name}: evaluator exited with code {result.returncode}. See the evaluation log.")
        rows = read_result(run)
        destination.parent.mkdir(parents=True, exist_ok=True)
        run.replace(destination)
        return rows

    def evaluator_command(self, group, case, config, output):
        command = [
            sys.executable, "-u", str(REPO / "scripts" / "evaluate_cases.py"),
            "--tasks", str(case["task_id"]), "--inits", str(case["init_state_idx"]),
            "--seed", str(case["seed"]), "--variants", case["variant_id"],
            "--methods", *self.local_methods, "--mppi-config", str(config), "--traces",
            "--rollout-workers", str(ROLLOUT_WORKERS), "--camera-free-worker", "--no-rgb",
            "--output", str(output),
        ]
        if self.protocol_path is not None:
            command.extend(["--config", str(self.protocol_path)])
        if self.allows_provisional(group, case):
            command.append("--allow-provisional")
        command.extend(self.worker_args)
        return command

    def compare(self, group, cases, source, deferred, config_by_name=None, *, rerun=(), rerun_config=None):
        folder = self.results_folder(group)
        destination = folder / (FINAL_COMPARISON if rerun else "comparison")
        if destination.exists():
            read_json(destination / "comparison.json")
            return
        local = [folder / "local" / stem(case) for case in cases]
        case_settings = None
        if config_by_name or rerun:
            config_by_name = config_by_name or {}
            config_ids = {path: load_config(path).sha256 for path in {*config_by_name.values(), self.config_path}}
            case_settings = {case_key(case): config_ids[config_by_name.get(stem(case), self.config_path)]
                             for case in cases}
        rerun_sources = None
        if rerun:
            if group != "init0" or not {case_key(case) for case in rerun} <= {case_key(case) for case in cases}:
                raise ValueError("The Task 7 rerun must match cases in the Init 0 comparison")
            config = load_config(rerun_config)
            rerun_sources = {self.results_folder(RERUN_GROUP) / "local" / stem(case): config.sha256
                             for case in rerun}
        rows, report = combine([*source, *local], self.protocol, self.manifest,
                               allow_provisional=self.allows_provisional(group), allow_parallel_worker_changes=True,
                               matched_cases=cases if deferred else None, mppi_config_by_case=case_settings,
                               mppi_reruns=rerun_sources)
        report["campaign"] = group
        report["provisional"] = self.allows_provisional(group)
        if rerun:
            report["rerun_replacement"] = dict(task_id=7, cases=rerun, method="phase_adaptive_mppi",
                samples=config.samples, horizon=config.horizon,
                controller_config_sha256=config.sha256,
                selection_note="Task 7 was tuned and rerun after inspecting its original results. "
                               "The original comparison and both baseline outcomes are preserved.")
        if deferred:
            report["coverage"] = dict(
                planned_cases=len(cases) + len(deferred), matched_cases=len(cases), deferred_cases=deferred,
                selection_reason="Deferred pending cases with fresh OpenVLA success to reduce local runtime.",
            )
        staging = self.control / f"comparison-{group}-{uuid4().hex}"
        staging.mkdir()
        write_jsonl(staging / "ledger.jsonl", rows)
        write_csv(staging / "ledger.csv", rows)
        save_json(staging / "comparison.json", report)
        save_json(staging / "examples.json", video_examples(rows))
        staging.replace(destination)

    def run_cases(self, group, cases, config_by_name, default_config, state_fields):
        for index, case in enumerate(cases, 1):
            if self.pause_path.is_file():
                save_json(self.state_path, dict(state="paused", **state_fields))
                return False
            name = stem(case)
            config = config_by_name.get(name, default_config)
            settings = load_config(config)
            save_json(self.state_path, dict(state="running", group=group, current=name, index=index,
                      total=len(cases), mppi_budget=dict(samples=settings.samples, horizon=settings.horizon),
                      **state_fields))
            self.local_case(group, case, config)
        return True

    def pin_local_sources(self, *, extra_sources=()):
        from evaluate_cases import MPPI_SOURCES, SOURCES

        inputs = [self.config_path, *(REPO / path for path in (*SOURCES, *MPPI_SOURCES, *extra_sources))]
        if self.protocol_path is not None:
            inputs.append(self.protocol_path)
        config_hash = hashlib.sha256(b"".join(
            hashlib.sha256(path.read_bytes()).digest() for path in inputs)).hexdigest()
        identity = self.control / "evaluation-sha256"
        if identity.is_file() and identity.read_text().strip() != config_hash:
            raise ValueError("Evaluation code or MPPI settings changed after this campaign started.")
        identity.write_text(config_hash + "\n", encoding="utf-8")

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
                config = read_json(self.config_path)
                if config.get("transport_live_xy_prior") is not True:
                    raise ValueError("This campaign requires the live transport prior.")
                if config.get("samples") != EVALUATION_SAMPLES or any(
                        phase.get("samples", EVALUATION_SAMPLES) != EVALUATION_SAMPLES
                        for phase in config.get("phase_overrides", {}).values()):
                    raise ValueError(f"This campaign requires {EVALUATION_SAMPLES} MPPI samples in every phase.")
                self.pin_local_sources()
                deferred_by_group = {group: self.deferred_cases(group, cases, failures)
                                     for group, (cases, _, failures, _) in groups.items()}
                state_fields = dict(deferred_cases={group: [stem(case) for case in cases]
                                                    for group, cases in deferred_by_group.items() if cases})
                queues = {group: ordered_cases([case for case in cases if case not in deferred_by_group[group]])
                          for group, (cases, _, _, _) in groups.items()}
                budgets, rerun, rerun_config = self.budget_plan(queues["init0"])
                for group, scheduled in queues.items():
                    config_by_name = budgets if group == "init0" else {}
                    if not self.run_cases(group, scheduled, config_by_name, self.config_path, state_fields):
                        return
                    if group == "init0" and rerun:
                        if not self.run_cases(RERUN_GROUP, rerun, {}, rerun_config, state_fields):
                            return
                        task_sources = [self.folder(group) / "fresh_vla" / f"task{task:02d}"
                                        for task in sorted({case["task_id"] for case in rerun})]
                        self.compare(RERUN_GROUP, rerun, task_sources, [])
                    self.compare(group, scheduled, groups[group][1], deferred_by_group[group], config_by_name)
                    if group == "init0" and rerun:
                        self.compare(group, scheduled, groups[group][1], deferred_by_group[group], config_by_name,
                                     rerun=rerun, rerun_config=rerun_config)
                save_json(self.state_path, dict(state="complete", **state_fields))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise


class LargeShiftCampaign(EvaluationCampaign):
    def __init__(self, root=LARGE_SHIFT_ROOT, *, archive=None, selective_archive=None, fresh_archive=None):
        super().__init__(root, protocol_path=LARGE_SHIFT_CONFIG, run_name="fixed-k32-h5")
        self.archive = archive or REPO / "data/evaluation/libero-spatial-45-large-shifts"
        self.selective_archive = selective_archive or self.archive.with_name(self.archive.name + "-selective")
        self.fresh_archive = fresh_archive or self.archive.with_name(self.archive.name + "-fresh-vla")
        self.config_path = REPO / "data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json"
        self.plan = read_json(LARGE_SHIFT_PLAN)
        expected = [case.to_dict() for case in evaluation_cases(
            self.manifest, self.protocol, self.plan["selection"])]
        if self.plan["manifest"] != self.manifest.identity() or self.plan["cases"] != expected:
            raise ValueError("The 15–20 cm case list differs from its frozen manifest.")

    def folder(self, group):
        if group not in LARGE_SHIFT_GROUPS:
            raise ValueError("Unknown large-shift evaluation group.")
        return self.root

    def case_list(self, group):
        self.folder(group)
        provisional = self.allows_provisional(group)
        return [case for case in self.plan["cases"] if (case["task_id"] == 5) == provisional]

    def archived_only(self):
        return (((self.archive / "cases").is_dir() or (self.selective_archive / "cases").is_dir()
                 or self.fresh_archive_available())
                and not (self.root / "fresh_vla/vla_failures.json").is_file())

    def fresh_archive_available(self):
        return (self.fresh_archive / "fresh_vla/vla_failures.json").is_file()

    def archived_fresh_rows(self, group):
        if not self.fresh_archive_available():
            return {}
        if read_json(self.fresh_archive / "cases.json") != self.plan:
            raise ValueError("The archived fresh OpenVLA-OFT cases differ from the frozen plan.")
        cases = self.case_list(group)
        _, shards, _, _ = self.fresh_inputs(self.fresh_archive, cases, shared=True)
        return {stem(row["case"]): (folder, row)
                for folder in shards for row in read_jsonl(folder / "ledger.jsonl")}

    def archived_case(self, group, name, method="phase_adaptive_mppi"):
        case = next((case for case in self.case_list(group) if stem(case) == name), None)
        if case is None or method not in ("phase_adaptive_mppi", "selective_phase_adaptive_mppi"):
            raise FileNotFoundError(name)
        archive = self.selective_archive if method == "selective_phase_adaptive_mppi" else self.archive
        folder = archive / "cases" / name
        row = None
        if (folder / "summary.json").is_file():
            row, = self.read_shard(folder, [case], (method,))
        return case, folder, row

    def archive_status(self):
        groups = []
        fresh_available = self.fresh_archive_available()
        selective_available = (self.selective_archive / "cases").is_dir()
        for group, label in LARGE_SHIFT_GROUPS.items():
            cases = self.case_list(group)
            info = dict(id=group, label=label, total=len(cases), local=0, videos=0,
                        tasks=[], archive_only=True, fresh_available=fresh_available,
                        fresh_local=0, fresh_videos=0, selective_available=selective_available,
                        selective_local=0, selective_videos=0)
            try:
                fresh = self.archived_fresh_rows(group)
            except (OSError, ValueError, KeyError, TypeError) as error:
                info["fresh_input_error"] = str(error)
                fresh = {}
            info["fresh_local"] = len(fresh)
            info["fresh_videos"] = sum(self.has_video(folder / "videos/fresh_vla" / f"{name}.mp4")
                                       for name, (folder, _) in fresh.items())
            rows = [row for _, row in fresh.values()]
            try:
                for task in sorted({case["task_id"] for case in cases}):
                    entries = []
                    for case in (case for case in cases if case["task_id"] == task):
                        name = stem(case)
                        _, folder, row = self.archived_case(group, name)
                        entries.append(dict(id=name, variant=case["variant_id"],
                                            init=case["init_state_idx"], saved=row is not None,
                                            fresh=fresh[name][1]["status"] if name in fresh else "unavailable",
                                            mppi=row["status"] if row else "pending",
                                            provisional=self.allows_provisional(group)))
                        if row is not None:
                            rows.append(row)
                            info["videos"] += self.has_video(
                                folder / "videos/phase_adaptive_mppi" / f"{name}.mp4")
                        if selective_available:
                            method = "selective_phase_adaptive_mppi"
                            _, selective_folder, selective = self.archived_case(group, name, method)
                            entries[-1]["selective"] = selective["status"] if selective else "pending"
                            if selective is not None:
                                rows.append(selective)
                                info["selective_local"] += 1
                                info["selective_videos"] += self.has_video(
                                    selective_folder / "videos" / method / f"{name}.mp4")
                    count = sum(entry["saved"] for entry in entries)
                    info["local"] += count
                    info["tasks"].append(dict(id=task, total=len(entries), local=count, cases=entries))
                info["scores"] = summarize(rows)
            except (OSError, ValueError, KeyError, TypeError) as error:
                info["input_error"] = str(error)
            groups.append(info)
        finished = all(group["local"] == group["total"] and not group.get("input_error")
                       and (not selective_available or group["selective_local"] == group["total"])
                       and (not fresh_available or group["fresh_local"] == group["total"])
                       for group in groups)
        return dict(state="complete" if finished else "saved", groups=groups,
                    can_run=False, has_log=False, archive_only=True, fresh_available=fresh_available,
                    selective_available=selective_available,
                    run_unavailable_reason="Results use the same frozen cases. Timings come from separate runs."
                        if fresh_available else "Viewing saved benchmark results.")

    def case_details(self, group, name):
        if (published := self.published_comparison()) is not None:
            return self.published_case_details(group, name, published)
        if not self.archived_only():
            return super().case_details(group, name)
        case, _, _ = self.archived_case(group, name)
        selective_available = (self.selective_archive / "cases").is_dir()
        methods = {method: dict(method=method, status="unavailable", can_render_video=False,
                               reason="This method was not run in the saved benchmark.")
                   for method in ("fresh_vla", "nominal_replay")}
        try:
            fresh = self.archived_fresh_rows(group).get(name)
        except (OSError, ValueError, KeyError, TypeError) as error:
            methods["fresh_vla"]["reason"] = str(error)
        else:
            if fresh is not None:
                folder, row = fresh
                trace = folder / "traces/fresh_vla" / f"{name}.npz"
                video = folder / "videos/fresh_vla" / f"{name}.mp4"
                methods["fresh_vla"] = dict(case_method_details(row, trace, video),
                    provenance="Saved 15–20 cm Colab run", can_render_video=False)
        for method in ("phase_adaptive_mppi", "selective_phase_adaptive_mppi"):
            _, folder, row = self.archived_case(group, name, method)
            if row is not None:
                trace = folder / "traces" / method / f"{name}.npz"
                video = folder / "videos" / method / f"{name}.mp4"
                methods[method] = dict(case_method_details(row, trace, video),
                    provenance="Saved 45-case large-shift benchmark", can_render_video=False)
        return dict(case=case, methods=methods, archive_only=True,
                    fresh_available=self.fresh_archive_available(), selective_available=selective_available)

    def case_artifact(self, group, name, method, kind):
        if self.published_comparison() is not None:
            return self.published_case_artifact(group, name, method, kind)
        if not self.archived_only():
            return super().case_artifact(group, name, method, kind)
        if method == "fresh_vla":
            result = self.archived_fresh_rows(group).get(name)
            if result is None:
                raise FileNotFoundError(name)
            folder, row = result
        else:
            _, folder, row = self.archived_case(group, name, method)
        if row is None or kind not in ("trace", "video"):
            raise FileNotFoundError(name)
        subdir, suffix = ("traces", "npz") if kind == "trace" else ("videos", "mp4")
        return folder / subdir / method / f"{name}.{suffix}"

    def video_source(self, group, name, method):
        if self.archived_only():
            raise ValueError("Open the saved video included with this benchmark case.")
        return super().video_source(group, name, method)

    def inputs(self, group):
        folder = self.folder(group)
        if not (folder / "fresh_vla/vla_failures.json").is_file():
            raise ValueError("Run the 15–20 cm Colab notebook and copy its campaign folder into "
                             "outputs/benchmarks/shift-15-20cm to start local evaluation.")
        if read_json(folder / "cases.json") != self.plan:
            raise ValueError("The imported 15–20 cm case list differs from the frozen plan.")
        return self.fresh_inputs(folder, self.case_list(group), shared=True)

    def published_comparison(self):
        directory = LARGE_SHIFT_REPLAY / "comparison"
        return directory if (directory / "comparison.json").is_file() else None

    def published_status(self, directory, active):
        rows = read_jsonl(directory / "ledger.jsonl")
        by_case = {(stem(row["case"]), row["method"]): row["status"] for row in rows}
        group = dict(id="large-shifts", label="15–20 cm · Frozen benchmark", tasks=[],
                     total=len(self.plan["cases"]), local=len(self.plan["cases"]),
                     comparison=read_json(directory / "comparison.json"), published=True)
        for task in sorted({case["task_id"] for case in self.plan["cases"]}, reverse=True):
            entries = []
            for case in self.plan["cases"]:
                if case["task_id"] != task:
                    continue
                name = stem(case)
                entries.append(dict(id=name, variant=case["variant_id"], init=case["init_state_idx"],
                                    provisional=task == 5, saved=True,
                                    fresh=by_case[name, "fresh_vla"],
                                    replay=by_case[name, "nominal_replay"],
                                    mppi=by_case[name, "phase_adaptive_mppi"]))
            group["tasks"].append(dict(id=task, total=len(entries), local=len(entries), cases=entries))
        state = ("pausing" if self.pause_path.is_file() else "running") if active else "complete"
        return dict(state=state, groups=[group], rollout_workers=ROLLOUT_WORKERS, can_run=False,
                    has_log=self.log_path.is_file(), mppi_budget=dict(samples=32, horizon=5))

    def published_case(self, group, name):
        cases = self.plan["cases"] if group == "large-shifts" else self.case_list(group)
        case = next((case for case in cases if stem(case) == name), None)
        if case is None:
            raise FileNotFoundError(name)
        return case

    def published_case_details(self, group, name, directory):
        case = self.published_case(group, name)
        methods = {}
        for row in read_jsonl(directory / "ledger.jsonl"):
            if row["case"] != case:
                continue
            method = row["method"]
            trace = self.case_artifact(group, name, method, "trace")
            video = self.case_artifact(group, name, method, "video")
            methods[method] = dict(case_method_details(row, trace, video), can_render_video=False)
        return dict(case=case, methods=methods)

    def published_case_artifact(self, group, name, method, kind):
        case = self.published_case(group, name)
        if method == "nominal_replay":
            folder = LARGE_SHIFT_REPLAY
        elif method in LARGE_SHIFT_ARCHIVES:
            archive = LARGE_SHIFT_REPLAY.parent / LARGE_SHIFT_ARCHIVES[method]
            folder = (archive / "fresh_vla" / f"task{case['task_id']:02d}" if method == "fresh_vla"
                      else archive / "cases" / name)
        else:
            raise FileNotFoundError(method)
        subdir, suffix = ("traces", "npz") if kind == "trace" else ("videos", "mp4")
        return folder / subdir / method / f"{name}.{suffix}"

    def status(self):
        if (directory := self.published_comparison()) is not None:
            return self.published_status(directory, self.running())
        if self.archived_only():
            return self.archive_status()
        active = self.running()
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if active:
            state["state"] = "pausing" if self.pause_path.is_file() else "running"
        elif state["state"] in ("running", "pausing"):
            state["state"] = "interrupted"
        groups = []
        for group, label in LARGE_SHIFT_GROUPS.items():
            cases = self.case_list(group)
            if not cases:
                continue
            try:
                _, _, failures, videos = self.inputs(group)
                info = self.group_progress(group, label, cases, failures, videos)
            except (OSError, ValueError, KeyError, TypeError) as error:
                info = self.group_progress(group, label, cases, None, 0)
                info["input_error"] = str(error)
            groups.append(info)
        settings = load_config(self.config_path)
        state.update(groups=groups, rollout_workers=ROLLOUT_WORKERS, has_log=self.log_path.is_file(),
                     mppi_budget=dict(samples=settings.samples, horizon=settings.horizon),
                     can_run=not active and all(not group.get("input_error") for group in groups)
                     and any(not group.get("comparison") for group in groups))
        return state

    def run(self):
        with self.lock() as available:
            if not available:
                raise RuntimeError("The evaluation worker is already running.")
            try:
                inputs = {group: self.inputs(group) for group in LARGE_SHIFT_GROUPS if self.case_list(group)}
                self.pin_local_sources()
                for group, (cases, sources, _, _) in inputs.items():
                    if not self.run_cases(group, ordered_cases(cases), {}, self.config_path, {}):
                        return
                    self.compare(group, cases, sources, [])
                save_json(self.state_path, dict(state="complete"))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise


class FullSpaceCampaign(EvaluationCampaign):
    local_methods = ("full_space_mppi",)
    worker_args = ("--profile-mppi",)
    worker_env = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def __init__(self, root=FULL_SPACE_ROOT, *, timing_rerun=None, cold_start=None, reference_free=None):
        super().__init__(root, run_name="six-axis-k32-h5")
        self.config_path = REPO / "configs/mppi/six-axis-k32-h5.json"
        self.reruns = {name: campaign for name, campaign in
                       ((ADAPTIVE_RERUN_METHOD, timing_rerun), (COLD_START_METHOD, cold_start),
                        (REFERENCE_FREE_METHOD, reference_free))
                       if campaign is not None}

    @staticmethod
    def allows_provisional(group, case=None):
        return case is not None and (case["task_id"], case["init_state_idx"], case["seed"]) == (5, 2, 0)

    def folder(self, group):
        if group != FULL_SPACE_GROUP:
            raise ValueError("Unknown full-space evaluation group.")
        return PUBLISHED_108

    def case_list(self, group):
        self.folder(group)
        return read_json(FULL_SPACE_PLAN)["cases"]

    @cached_property
    def archived(self):
        archive = self.folder(FULL_SPACE_GROUP)
        ledger = archive / "ledger.jsonl"
        digest = hashlib.sha256(ledger.read_bytes()).hexdigest()
        if read_json(archive / "checksums.json")["ledger.jsonl"]["sha256"] != digest:
            raise ValueError("Published 108-case ledger checksum differs.")
        if read_json(archive / "summary.json")["manifest"] != self.manifest.identity():
            raise ValueError("Published cases belong to a different manifest.")
        cases = self.case_list(FULL_SPACE_GROUP)
        keys = {case_key(case) for case in cases}
        rows = read_jsonl(ledger)
        fresh = [row for row in rows if row["method"] == "fresh_vla"]
        failed = {case_key(row["case"]) for row in fresh if row["status"] == "failure"}
        longest = sorted((row for row in fresh if row["status"] == "success"),
                         key=lambda row: (-row["steps"], case_key(row["case"])))[:FULL_SPACE_SUCCESSES]
        expected = failed | {case_key(row["case"]) for row in longest}
        if len(cases) != FULL_SPACE_CASES or len(keys) != len(cases) or keys != expected:
            raise ValueError("The full-space plan must include every fresh OFT failure and the 15 longest successes.")
        archived = {stem(case): {} for case in cases}
        for row in rows:
            key = CaseKey(**row["case"])
            if case_key(key) not in keys:
                continue
            case_rows = archived[stem(row["case"])]
            if (row["method"] in case_rows or row["status"] not in COMPLETED
                    or row["manifest_reset_hash"] != self.manifest.row(key)["reset_hash"]
                    or row["episode_cap"] != self.protocol.episode_cap):
                raise ValueError(f"{key}: incompatible archived trial.")
            case_rows[row["method"]] = row
        for name, methods in archived.items():
            if set(methods) != {"fresh_vla", *METHODS}:
                raise ValueError(f"{name}: expected exactly three published trials.")
        return archived

    def cohorts(self, rows):
        failed = {case_key(methods["fresh_vla"]["case"]) for methods in self.archived.values()
                  if methods["fresh_vla"]["status"] == "failure"}
        return {
            "fresh_failures": summarize([row for row in rows if case_key(row["case"]) in failed]),
            "fresh_successes": summarize([row for row in rows if case_key(row["case"]) not in failed]),
        }

    def _archived_video(self, case, method, name):
        if method == "fresh_vla":
            source = ROOT / "task05_init002_provisional_10" if self.allows_provisional(FULL_SPACE_GROUP, case) else ROOT
            candidates = [source / "fresh_vla" / f"task{case['task_id']:02d}",
                          source / "fresh_vla" / "video_recovery" / f"task{case['task_id']:02d}"]
        else:
            local = self._archived_local(case, method, name)
            candidates = [local] if local is not None else []
        for folder in candidates:
            video = folder / "videos" / method / f"{name}.mp4"
            if self.has_video(video):
                return video
        return PUBLISHED_108 / "videos" / method / f"{name}.mp4"

    def _archived_local(self, case, method, name):
        root = ROOT / "evaluation_runs" / RUN_NAME
        group = "task5" if self.allows_provisional(FULL_SPACE_GROUP, case) else "init0"
        groups = (RERUN_GROUP, group) if case["task_id"] == 7 else (group,)
        expected = self.archived[name][method]
        for item in groups:
            shard = root / item / "local" / name
            if ((shard / "summary.json").is_file()
                    and expected in partial_ledger(shard / "ledger.jsonl")
                    and (shard / "traces" / method / f"{name}.npz").is_file()):
                return shard
        return None

    def case_details(self, group, name):
        case, _, local = self._case_paths(group, name)
        methods = {}
        for method, row in self.archived[name].items():
            trace = PUBLISHED_108 / "traces" / method / f"{name}.npz"
            video = self._archived_video(case, method, name)
            methods[method] = dict(case_method_details(row, trace, video),
                                   provenance="Published 108-case benchmark",
                                   can_render_video=method in METHODS and self._archived_local(case, method, name) is not None)
        for row in partial_ledger(local / "ledger.jsonl"):
            method = row["method"]
            trace = local / "traces" / method / f"{name}.npz"
            video = local / "videos" / method / f"{name}.mp4"
            methods[method] = dict(case_method_details(row, trace, video),
                                   provenance="Local six-axis run", can_render_video=(local / "summary.json").is_file())
        for method, campaign in self.reruns.items():
            row = campaign.saved_result(name)
            if row is None:
                continue
            directory = campaign.checkpoint(name)
            trace = directory / "traces" / row["method"] / f"{name}.npz"
            video = directory / "videos" / row["method"] / f"{name}.mp4"
            result = case_method_details(row, trace, video)
            provenance = {
                ADAPTIVE_RERUN_METHOD: "Local K=32, H=5 rerun",
                COLD_START_METHOD: "Previous-plan warm start disabled",
                REFERENCE_FREE_METHOD: "Live phase targets with no VLA trajectory",
            }
            original = method == ADAPTIVE_RERUN_METHOD
            result.update(method=method, provenance=provenance[method], can_render_video=False)
            reference = methods.get("full_space_mppi" if original else ADAPTIVE_RERUN_METHOD)
            if reference is not None:
                result["same_reset"] = row["reset_hash"] == reference["reset_hash"]
                result["reset_reference"] = "full-space MPPI" if original else "original phase-adaptive rerun"
            if (directory / "memory.json").is_file():
                memory = read_json(directory / "memory.json")
                result["swap_pages"] = {key: memory["after"]["swap_pages"][key] - value
                                        for key, value in memory["before"]["swap_pages"].items()}
            methods[method] = result
        return dict(case=case, methods=methods)

    def case_artifact(self, group, name, method, kind):
        if method in (ADAPTIVE_RERUN_METHOD, COLD_START_METHOD, REFERENCE_FREE_METHOD):
            self._case_paths(group, name)
            campaign = self.reruns.get(method)
            if campaign is None or (row := campaign.saved_result(name)) is None:
                raise FileNotFoundError(name)
            directory = campaign.checkpoint(name)
            subdir, suffix = ("traces", "npz") if kind == "trace" else ("videos", "mp4")
            return directory / subdir / row["method"] / f"{name}.{suffix}"
        if method in self.local_methods:
            return super().case_artifact(group, name, method, kind)
        case, _, _ = self._case_paths(group, name)
        if method not in self.archived[name]:
            raise FileNotFoundError(method)
        if kind == "video":
            return self._archived_video(case, method, name)
        return PUBLISHED_108 / "traces" / method / f"{name}.npz"

    def video_source(self, group, name, method):
        if method in self.local_methods:
            return super().video_source(group, name, method)
        case, _, _ = self._case_paths(group, name)
        folder = self._archived_local(case, method, name) if method in METHODS else None
        if folder is None:
            raise FileNotFoundError("No matching local recording is available for this published result.")
        self.read_shard(folder, [case], METHODS)
        return folder

    def status(self):
        active = self.running()
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if active:
            state["state"] = "pausing" if self.pause_path.is_file() else "running"
        elif state["state"] in ("running", "pausing"):
            state["state"] = "interrupted"
        group = FULL_SPACE_GROUP
        label = "45 hard cases · 5–10 cm shifts"
        try:
            cases = self.case_list(group)
            archive = self.archived
            failed = [case for case in cases if archive[stem(case)]["fresh_vla"]["status"] == "failure"]
            videos = sum(self.has_video(self._archived_video(case, "fresh_vla", stem(case))) for case in failed)
            info = self.group_progress(group, label, cases, {case_key(case) for case in failed}, videos)
            info["tasks"].reverse()
            local = self.results_folder(group) / "local"
            methods, full_rows = [], []
            rerun_rows = {method: {} for method in self.reruns}
            for task in info["tasks"]:
                for entry in task["cases"]:
                    rows = archive[entry["id"]]
                    entry["adaptive"] = rows["phase_adaptive_mppi"]["status"]
                    entry["provisional"] = self.allows_provisional(group, rows["nominal_replay"]["case"])
                    methods.extend(rows.values())
                    if entry["saved"]:
                        result, = partial_ledger(local / entry["id"] / "ledger.jsonl")
                        entry["mppi"] = result["status"]
                        methods.append(result)
                        full_rows.append(result)
                    for method, campaign in self.reruns.items():
                        if (rerun := campaign.saved_result(entry["id"])) is not None:
                            rerun_rows[method][entry["id"]] = rerun
                            methods.append(dict(rerun, method=method))
            info["scores"] = summarize(methods)
            info["cohorts"] = self.cohorts(methods)
            info["reruns"] = {
                method: campaign.progress(rerun_rows[method], full_rows if method == ADAPTIVE_RERUN_METHOD
                                          else rerun_rows.get(ADAPTIVE_RERUN_METHOD, {}).values(), total=len(cases))
                for method, campaign in self.reruns.items()
            }
        except (OSError, ValueError, KeyError, TypeError) as error:
            info = dict(id=group, label=label, total=FULL_SPACE_CASES, local=0, input_error=str(error))
        config = load_config(self.config_path)
        state.update(groups=[info], rollout_workers=ROLLOUT_WORKERS, has_log=self.log_path.is_file(),
                     mppi_budget=dict(samples=config.samples, horizon=config.horizon),
                     can_run=not active and not info.get("input_error") and "comparison" not in info)
        return state

    def run(self):
        with self.lock() as available:
            if not available:
                raise RuntimeError("The full-space evaluation worker is already running.")
            try:
                group = FULL_SPACE_GROUP
                cases = self.case_list(group)
                archive = self.archived
                self.pin_local_sources()
                if not self.run_cases(group, cases, {}, self.config_path, {}):
                    return
                folder = self.results_folder(group)
                rows = []
                for case in cases:
                    name = stem(case)
                    local, = self.read_shard(folder / "local" / name, [case], self.local_methods)
                    published = archive[name]
                    if local["manifest_reset_hash"] != published["fresh_vla"]["manifest_reset_hash"]:
                        raise ValueError(f"{name}: local reset belongs to a different published case.")
                    rows.extend((*published.values(), local))
                methods = ("fresh_vla", *METHODS, *self.local_methods)
                failures = {
                    method: [
                        dict(phase=phase, reason=reason, count=count) for (phase, reason), count in Counter(
                            (row["failure_phase"], row["reason"]) for row in rows
                            if row["method"] == method and row["status"] == "failure"
                        ).most_common()
                    ] for method in methods
                }
                report = dict(manifest=self.manifest.identity(), campaign=group, cases=cases,
                              methods=summarize(rows), cohorts=self.cohorts(rows), failures=failures,
                              paired=[paired(rows, a, b) for a, b in itertools.combinations(methods, 2)],
                              timing_note="Published baselines were measured with their original settings "
                                          "and runtimes. Local full-space MPPI uses K=32, H=5.")
                destination = folder / "comparison"
                if not destination.exists():
                    staging = self.control / f"comparison-{uuid4().hex}"
                    staging.mkdir()
                    write_jsonl(staging / "ledger.jsonl", rows)
                    write_csv(staging / "ledger.csv", rows)
                    save_json(staging / "comparison.json", report)
                    save_json(staging / "examples.json", video_examples(rows))
                    staging.replace(destination)
                save_json(self.state_path, dict(state="complete"))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--large-shifts", action="store_true")
    modes.add_argument("--full-space", action="store_true")
    args = parser.parse_args()
    if args.full_space:
        campaign = FullSpaceCampaign(args.root or FULL_SPACE_ROOT)
    elif args.large_shifts:
        campaign = LargeShiftCampaign(args.root or LARGE_SHIFT_ROOT)
    else:
        campaign = EvaluationCampaign(args.root or ROOT)
    campaign.run()
