"""Resume selective MPPI on the published 108 small-shift cases."""

import argparse
import hashlib
import itertools
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]

from evaluation_campaign import EvaluationCampaign, read_json, stem, trace_summary  # noqa: E402
from phase_mppi.controllers.config import load_config  # noqa: E402
from phase_mppi.evaluation.adaptation_gate import load_gate_config  # noqa: E402
from phase_mppi.evaluation.ledger import (  # noqa: E402
    COMPLETED, VariantManifest, finite, load_evaluation_config,
    paired, read_jsonl, summarize, write_csv,
)
from phase_mppi.evaluation.selective_analysis import BASELINE, summarize_selective  # noqa: E402
from phase_mppi.evaluation.selective_method import SELECTIVE_METHOD  # noqa: E402

GROUP = "selective"
SOURCE = REPO / "data/evaluation/libero-spatial-108"
ROOT = REPO / "data/evaluation/libero-spatial-108-selective"
CONTROL = REPO / "outputs/benchmarks/libero-spatial-108-selective"
GATE = REPO / "configs/mppi/selective-readiness.json"
METHODS = ("fresh_vla", "nominal_replay", BASELINE, SELECTIVE_METHOD)
RESET_ARRAYS = ("ee_xyz", "ee_quat_xyzw", "gripper_qpos", "bowl_pose_wxyz", "plate_pose_wxyz")
TIMING_NOTE = ("The previous methods are archived results, not simultaneous reruns. "
               "Wall-time differences also reflect the recorded runtime and code versions.")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def save(path, value):
    atomic_text(path, json.dumps(finite(value), indent=2, sort_keys=True) + "\n")


def scoring_sources():
    from evaluate_cases import MPPI_SOURCES, SOURCES

    return (*SOURCES, *MPPI_SOURCES, *(f"src/phase_mppi/evaluation/{name}.py" for name in (
        "adaptation_gate", "selective_method", "selective_analysis", "transition_readiness")))


class SelectiveEvaluationCampaign(EvaluationCampaign):
    """The tracked case directories are the checkpoints and the portable UI data."""

    method = SELECTIVE_METHOD
    group = GROUP
    baseline_method = BASELINE

    def __init__(self, root=ROOT, *, source=SOURCE, control=CONTROL):
        self.root, self.source, self.control = Path(root), Path(source), Path(control)
        self.state_path = self.control / "state.json"
        self.pause_path = self.control / "pause"
        self.log_path = self.control / "latest.log"
        self.protocol = load_evaluation_config()
        self.manifest = VariantManifest(self.protocol.variant_manifest)
        self.original = read_json(self.source / "summary.json")
        self.baselines = read_jsonl(self.source / "ledger.jsonl")
        self.by_case = {}
        for row in self.baselines:
            name = stem(row["case"])
            methods = self.by_case.setdefault(name, {})
            if row["method"] in methods or row["status"] not in COMPLETED:
                raise ValueError("The published comparison contains duplicate or incomplete trials.")
            methods[row["method"]] = row
        if len(self.by_case) != 108 or len(self.baselines) != 324:
            raise ValueError("Expected the original 108-case, 324-trial comparison.")
        if self.original["manifest"] != self.manifest.identity():
            raise ValueError("The original comparison uses a different scene manifest.")
        self.settings = self.original["mppi_by_case"]
        if set(self.settings) != set(self.by_case):
            raise ValueError("Missing historical per-case optimizer settings.")
        for name, methods in self.by_case.items():
            if set(methods) != set(METHODS[:-1]):
                raise ValueError(f"{name}: missing historical method.")
            case = methods[BASELINE]["case"]
            if (abs(methods[BASELINE]["shift_m"]) not in (0.05, 0.10)
                    or case["task_id"] == 4 or case["seed"] != 0
                    or case["init_state_idx"] != (2 if case["task_id"] == 5 else 0)):
                raise ValueError(f"{name}: unexpected original case.")
        self.cases = [self.by_case[name][BASELINE]["case"] for name in sorted(self.by_case)]
        self._records_cache = {}

    def case_list(self, group=GROUP):
        self._group(group)
        return self.cases

    @staticmethod
    def _group(group):
        if group != GROUP:
            raise ValueError("Unknown selective evaluation group.")

    def results_folder(self, group=GROUP):
        self._group(group)
        return self.root

    def case_directory(self, name):
        if name not in self.by_case:
            raise FileNotFoundError("Unknown selective evaluation case.")
        return self.root / "cases" / name

    def config_for(self, name):
        setting = self.settings[name]
        path = (self.source / setting["config"]).resolve()
        if not path.is_relative_to(self.source.resolve()):
            raise ValueError("Historical configuration is outside the saved dataset.")
        config = load_config(path)
        if (config.sha256 != setting["controller_config_sha256"]
                or config.samples != setting["samples"] or config.horizon != setting["horizon"]):
            raise ValueError(f"{name}: historical optimizer configuration changed.")
        return path

    def _checkpoint(self, name, directory=None, *, verify=False):
        directory = directory or self.case_directory(name)
        checkpoint = directory / "checkpoint.json"
        if not checkpoint.is_file():
            return None
        files = (checkpoint, directory / "run.json", directory / "summary.json", directory / "ledger.jsonl",
                 directory / "traces" / self.method / f"{name}.npz")
        signature = tuple((path.stat().st_mtime_ns, path.stat().st_size) for path in files)
        if not verify and directory == self.case_directory(name) and self._records_cache.get(name, (None,))[0] == signature:
            return self._records_cache[name][1]
        saved = read_json(checkpoint)
        for relative, digest in saved["sha256"].items():
            path = (directory / relative).resolve()
            if not path.is_relative_to(directory.resolve()) or sha(path) != digest:
                raise ValueError(f"{name}: saved artifact checksum mismatch ({relative}).")
        rows = read_jsonl(directory / "ledger.jsonl")
        if (len(rows) != 1 or rows[0]["method"] != self.method
                or rows[0]["case"] != self.by_case[name][self.baseline_method]["case"]
                or rows[0]["status"] not in COMPLETED):
            raise ValueError(f"{name}: invalid saved selective trial.")
        self.validate_run_identity(read_json(directory / "run.json"), name)
        if directory == self.case_directory(name):
            self._records_cache[name] = signature, rows[0]
        return rows[0]

    def status(self):
        active = self.running()
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if active:
            state["state"] = "pausing" if self.pause_path.is_file() else "running"
        elif state["state"] in ("running", "pausing"):
            state["state"] = "interrupted"
        group = dict(id=GROUP, label="Selective MPPI · 5–10 cm · Original 108 cases",
                     total=108, local=0, videos=0, tasks=[])
        complete = False
        try:
            records = {name: self._checkpoint(name) for name in self.by_case}
            for task in sorted({case["task_id"] for case in self.cases}):
                entries = []
                for case in (case for case in self.cases if case["task_id"] == task):
                    name = stem(case)
                    methods, row = self.by_case[name], records[name]
                    entries.append(dict(id=name, variant=case["variant_id"], init=case["init_state_idx"],
                                        fresh=methods["fresh_vla"]["status"], mppi=methods[BASELINE]["status"],
                                        selective=row["status"] if row else "pending", saved=row is not None))
                    group["videos"] += self.video_ready(name)
                count = sum(entry["saved"] for entry in entries)
                group["local"] += count
                group["tasks"].append(dict(id=task, total=len(entries), local=count, cases=entries))
            report = self.root / "comparison.json"
            if report.is_file():
                group["comparison"] = read_json(report)
            if not active and group["local"] == group["videos"] == group["total"]:
                comparison = group.get("comparison", {})
                manifest = self.root / "checksums.json"
                if (comparison.get("finished_utc") and manifest.is_file()
                        and comparison.get("completed_cases") == comparison.get("saved_videos") == group["total"]):
                    # The checksum manifest is published last, after the aggregate files.
                    entry = read_json(manifest).get(report.name, {})
                    complete = entry.get("sha256") == sha(report)
        except (OSError, ValueError, KeyError, TypeError) as error:
            group["input_error"] = str(error)
        if complete:
            state.update(state="complete")
            state.pop("error", None)
        elif not active and (state["state"] == "complete" or (
                state["state"] != "error" and group["local"] == group["videos"] == group["total"])):
            state.update(state="interrupted")
        current = state.get("current")
        workers = self.settings[current]["workers"] if current in self.settings else None
        state.update(groups=[group], campaign=GROUP, rollout_workers=workers,
                     worker_counts=sorted({settings["workers"] for settings in self.settings.values()}),
                     has_log=self.log_path.is_file(), timing_note=TIMING_NOTE,
                     can_run=not active and not complete and "input_error" not in group)
        if os.name == "nt" and not complete:
            state.update(can_run=False, run_unavailable_reason=(
                "Run the inspector through the existing WSL LIBERO environment to start simulations. "
                "Saved results remain available here on Windows."))
        return state

    def case_details(self, group, name):
        self._group(group)
        self.case_directory(name)
        methods = {}
        rows = dict(self.by_case[name])
        selective = self._checkpoint(name)
        if selective is not None:
            rows[SELECTIVE_METHOD] = selective
        for method, row in rows.items():
            trace = self.case_artifact(group, name, method, "trace")
            video = self.case_artifact(group, name, method, "video")
            entry = dict(row, has_trace=trace.is_file(), has_video=(self.video_ready(name) if method == SELECTIVE_METHOD
                                                                 else self.has_video(video)), can_render_video=False)
            if entry["has_trace"]:
                entry["trace"] = trace_summary(trace)
            methods[method] = entry
        return dict(case=self.by_case[name][BASELINE]["case"], methods=methods,
                    settings=self.settings[name], timing_note=TIMING_NOTE)

    def case_artifact(self, group, name, method, kind):
        self._group(group)
        self.case_directory(name)
        if method not in METHODS or kind not in ("trace", "video"):
            raise FileNotFoundError("Unknown saved artifact.")
        folder = self.case_directory(name) if method == SELECTIVE_METHOD else self.source
        subdir, suffix = ("traces", "npz") if kind == "trace" else ("videos", "mp4")
        return folder / subdir / method / f"{name}.{suffix}"

    def video_source(self, group, name, method):
        raise ValueError("Continue the selective evaluation to render any pending verified videos.")

    def video_ready(self, name, *, verify=False):
        directory = self.case_directory(name)
        checkpoint = directory / "video.json"
        video = self.case_artifact(self.group, name, self.method, "video")
        if not checkpoint.is_file() or not video.is_file():
            return False
        info = read_json(checkpoint)
        if video.stat().st_size != info["bytes"]:
            raise ValueError(f"{name}: saved video size changed.")
        if verify and sha(video) != info["sha256"]:
            raise ValueError(f"{name}: saved video checksum mismatch.")
        return True

    def render_video(self, name):
        if self.video_ready(name, verify=True):
            return
        directory = self.case_directory(name)
        if self._checkpoint(name) is None:
            raise ValueError("Complete the scored case before rendering its video.")
        video = self.case_artifact(self.group, name, self.method, "video")
        command = [sys.executable, "-u", str(REPO / "scripts/render_benchmark_videos.py"),
                   str(directory), "--method", self.method]
        started = perf_counter()
        with self.log_path.open("wb") as log:
            process = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode or not self.has_video(video):
            raise RuntimeError(f"{name}: video verification failed; the scored trial is saved. See the evaluation log.")
        save(directory / "video.json", dict(verified_utc=utc(), bytes=video.stat().st_size,
                                             sha256=sha(video), rendering_wall_s=perf_counter() - started,
                                             tolerance=self.protocol.reset_match_tolerance))
        (directory / "video_errors.json").unlink(missing_ok=True)

    def _identity(self):
        paths = {*scoring_sources(), "configs/phases/fsm.json", "configs/heightmaps/heightmap.json",
                 "configs/mppi/selective-readiness.json"}
        paths = {path for path in paths if (REPO / path).is_file()}
        return dict(schema_version=1, method=SELECTIVE_METHOD, cases=self.cases,
                    source_dataset="data/evaluation/libero-spatial-108",
                    baseline_ledger_sha256=sha(self.source / "ledger.jsonl"),
                    baseline_summary_sha256=sha(self.source / "summary.json"),
                    manifest=self.manifest.identity(), config=self.protocol.to_dict(),
                    gate_sha256=sha(GATE), mppi_by_case=self.settings,
                    rollout_workers=sorted({settings["workers"] for settings in self.settings.values()}),
                    artifacts=dict(traces=True, videos=False, live_rgb=False, profile_mppi=True),
                    source_sha256={path: sha(REPO / path) for path in sorted(paths)},
                    timing_note=TIMING_NOTE)

    def prepare(self):
        self.root.mkdir(parents=True, exist_ok=True)
        identity = self._identity()
        path = self.root / "protocol.json"
        if path.is_file():
            if read_json(path) != identity:
                raise ValueError("The source data, controller, or protocol changed after this experiment started.")
        else:
            for name in self.by_case:
                self.config_for(name)
            (self.root / "configs").mkdir(exist_ok=True)
            shutil.copyfile(GATE, self.root / "configs/selective-readiness.json")
            save(path, identity)
        if sha(self.root / "configs/selective-readiness.json") != identity["gate_sha256"]:
            raise ValueError("The saved detector configuration changed.")

    def save_runtime(self):
        from phase_mppi.evaluation.runner import runtime_identity

        model = platform.processor()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            model = next((line.partition(":")[2].strip() for line in cpuinfo.read_text().splitlines()
                          if line.startswith("model name")), model)
        runtime = dict(runtime_identity(scoring_sources()), cpu_model=model, logical_cpus=os.cpu_count())
        path = self.root / "runtime.json"
        if path.is_file():
            recorded = read_json(path)
            fields = ("cpu_model", "logical_cpus", "platform", "python", "packages")
            if any(recorded.get(field) != runtime.get(field) for field in fields):
                raise ValueError("The experiment runtime changed; preserve this dataset and start a separate run.")
        else:
            save(path, runtime)

    def validate_run_identity(self, run, name):
        protocol = read_json(self.root / "protocol.json")
        recorded_sources = run.get("runtime", {}).get("source_sha256", {})
        if any(recorded_sources.get(path) != protocol["source_sha256"].get(path) for path in scoring_sources()):
            raise ValueError(f"{name}: trial source code does not match the frozen experiment.")
        if run.get("artifacts") != protocol["artifacts"]:
            raise ValueError(f"{name}: trial recording or profiling options changed.")
        identity = run["methods"][SELECTIVE_METHOD]
        _, gate_sha256 = load_gate_config(self.root / "configs/selective-readiness.json")
        if identity["controller_config_sha256"] != self.settings[name]["controller_config_sha256"]:
            raise ValueError(f"{name}: optimizer settings do not match the original case.")
        if identity["gate_config_sha256"] != gate_sha256:
            raise ValueError(f"{name}: unexpected selective detector.")
        expected = dict(rollout_workers=self.settings[name]["workers"], camera_free_worker=True,
                        reuse_forward=True, reuse_snapshot_decoding=False, cache_table_layer=False,
                        samples=self.settings[name]["samples"], horizon=self.settings[name]["horizon"],
                        allow_provisional=self.by_case[name][BASELINE]["case"]["task_id"] == 5)
        if any(identity.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{name}: trial worker or optimizer options changed.")

    def _validate_trial(self, directory, name):
        rows = self.read_shard(directory, [self.by_case[name][self.baseline_method]["case"]], [self.method])
        row, run = rows[0], read_json(directory / "run.json")
        self.validate_run_identity(run, name)
        original = self.by_case[name][self.baseline_method]
        if (row["manifest_reset_hash"] != original["manifest_reset_hash"]
                or row["method_case"]["trajectory_sha256"] != original["method_case"]["trajectory_sha256"]):
            raise ValueError(f"{name}: scene or nominal reference differs from the original experiment.")
        trace_path = directory / "traces" / self.method / f"{name}.npz"
        source_path = self.case_artifact(self.group, name, self.baseline_method, "trace")
        with np.load(trace_path, allow_pickle=False) as actual, np.load(source_path, allow_pickle=False) as expected:
            for key in RESET_ARRAYS:
                if not np.allclose(actual[key][0], expected[key][0], rtol=0,
                                   atol=self.protocol.reset_match_tolerance):
                    raise ValueError(f"{name}: initial {key} differs from the original trial.")
            if len(actual["actions"]) != row["steps"] or bool(actual["official_success"][-1]) != row["official_success"]:
                raise ValueError(f"{name}: trace does not match its completed outcome.")
        paths = [directory / filename for filename in ("run.json", "summary.json", "ledger.jsonl")]
        paths.append(trace_path)
        save(directory / "checkpoint.json", dict(finished_utc=utc(),
            original_reset_hash=original["reset_hash"], reset_hash_equal=row["reset_hash"] == original["reset_hash"],
            initial_state_arrays_match=True, tolerance=self.protocol.reset_match_tolerance,
            sha256={path.relative_to(directory).as_posix(): sha(path) for path in paths}))
        return row

    def run_case(self, name):
        existing = self._checkpoint(name)
        if existing is not None:
            return existing
        destination = self.case_directory(name)
        attempts = self.control / "attempts" / name
        attempts.mkdir(parents=True, exist_ok=True)
        for previous in sorted(attempts.glob("*/run")):
            if not (previous / "summary.json").is_file():
                continue
            try:
                row = self._validate_trial(previous, name)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            previous.replace(destination)
            return row
        case = self.by_case[name][self.baseline_method]["case"]
        attempt = attempts / uuid4().hex
        attempt.mkdir()
        output = attempt / "run"
        command = [sys.executable, "-u", str(REPO / "scripts/evaluate_cases.py"),
                   "--tasks", str(case["task_id"]), "--inits", str(case["init_state_idx"]),
                   "--seed", str(case["seed"]), "--variants", case["variant_id"],
                   "--methods", self.method, "--mppi-config", str(self.config_for(name)),
                   *self.selector_args(),
                   "--rollout-workers", str(self.settings[name]["workers"]),
                   "--camera-free-worker", "--no-rgb", "--traces", "--profile-mppi", "--output", str(output)]
        if case["task_id"] == 5:
            command.append("--allow-provisional")
        with self.log_path.open("wb") as log:
            process = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        shutil.copyfile(self.log_path, attempt / "evaluation.log")
        if process.returncode:
            raise RuntimeError(f"{name}: evaluator exited with code {process.returncode}. See the evaluation log.")
        row = self._validate_trial(output, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.replace(destination)
        return row

    def selector_args(self):
        return ["--gate-config", str(self.root / "configs/selective-readiness.json")]

    def export(self):
        selective = [row for name in self.by_case if (row := self._checkpoint(name, verify=True)) is not None]
        records = self.baselines + selective
        atomic_text(self.root / "ledger.jsonl", "".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
        temporary = self.root / "ledger.csv.tmp"
        write_csv(temporary, records)
        temporary.replace(self.root / "ledger.csv")
        report = dict(schema_version=1, completed_cases=len(selective), total_cases=108,
                      methods=summarize(records), paired=[paired(records, a, b) for a, b in itertools.combinations(METHODS, 2)],
                      selective_comparison=summarize_selective(records), timing_note=TIMING_NOTE,
                      ledger_sha256=sha(self.root / "ledger.jsonl"), updated_utc=utc())
        report["saved_videos"] = sum(self.video_ready(name, verify=True) for name in self.by_case)
        if len(selective) == report["saved_videos"] == 108:
            report["finished_utc"] = utc()
        save(self.root / "comparison.json", report)
        save(self.root / "examples.json", {name: [row["case"] for row in selective if row["status"] == name]
                                            for name in ("success", "failure")})
        paths = [path for path in self.root.rglob("*") if path.is_file()
                 and path.name not in ("checksums.json", "video_errors.json")
                 and not path.name.endswith((".tmp", ".pending.mp4", ".log"))]
        save(self.root / "checksums.json", {path.relative_to(self.root).as_posix():
                                          dict(bytes=path.stat().st_size, sha256=sha(path)) for path in sorted(paths)})

    def run(self, limit_cases=None):
        with self.lock() as available:
            if not available:
                raise RuntimeError("The selective evaluation is already running.")
            try:
                self._records_cache.clear()
                self.prepare()
                self.save_runtime()
                completed = 0
                for index, case in enumerate(self.cases, 1):
                    name = stem(case)
                    if self._checkpoint(name) is not None and self.video_ready(name, verify=True):
                        continue
                    if self.pause_path.is_file() or (limit_cases is not None and completed >= limit_cases):
                        self.export()
                        save(self.state_path, dict(state="paused"))
                        return
                    settings = self.settings[name]
                    save(self.state_path, dict(state="running", group=self.group, current=name, index=index, total=len(self.cases),
                                              mppi_budget=dict(samples=settings["samples"], horizon=settings["horizon"],
                                                               workers=settings["workers"])))
                    if self._checkpoint(name) is None:
                        print(f"{utc()} [{index}/{len(self.cases)}] {name}", flush=True)
                        row = self.run_case(name)
                        self.export()
                        print(f"{utc()} {row['status']} steps={row['steps']} wall={row['timings_s']['total']:.1f}s", flush=True)
                    save(self.state_path, dict(state="running", stage="rendering", group=self.group,
                                              current=name, index=index, total=len(self.cases)))
                    print(f"{utc()} verifying saved video for {name}", flush=True)
                    self.render_video(name)
                    self.export()
                    completed += 1
                self.export()
                save(self.state_path, dict(state="complete"))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save(self.state_path, dict(state="error", error=str(error)))
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="resume all unfinished cases")
    parser.add_argument("--limit-cases", type=int, help="pause after this many newly completed cases")
    args = parser.parse_args()
    if args.limit_cases is not None and args.limit_cases < 1:
        parser.error("--limit-cases must be positive")
    campaign = SelectiveEvaluationCampaign()
    if args.run:
        campaign.pause_path.unlink(missing_ok=True)
        campaign.run(args.limit_cases)
    else:
        print(json.dumps(campaign.status(), indent=2))


if __name__ == "__main__":
    main()
