"""Run and review the MPPI cost ablations on the 45 full-space hard cases.

Two separate experiments change exactly one part of the warm-start
phase-adaptive rerun (K=32, H=5, eight camera-free workers):

* ``no-heightmap``: the 2.5D height map is never built and the clearance cost is
  removed (``phase_adaptive_no_heightmap``).
* ``no-nominal-cost``: the nominal-deviation cost is removed while the VLA
  reference still guides sampling (``phase_adaptive_no_nominal_cost``).

Each case is saved before the next one starts, so rerunning the same command
resumes. Finished cases can be archived under
``data/evaluation/libero-spatial-108-phase-ablation/`` for review without a
simulator.

    bash scripts/run_local_libero.sh scripts/cost_ablation_campaign.py --experiment no-heightmap
    bash scripts/run_local_libero.sh scripts/cost_ablation_campaign.py --experiment no-heightmap --archive
"""

import argparse
import hashlib
import itertools
import json
import os
import shutil
import statistics
import sys
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from uuid import uuid4

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]

from evaluation_campaign import (  # noqa: E402
    FULL_SPACE_GROUP, METHODS, PUBLISHED_108, ROLLOUT_WORKERS, EvaluationCampaign, FullSpaceCampaign,
    case_method_details, partial_ledger, read_json, stem,
)
from phase_mppi.controllers.config import load_config  # noqa: E402
from phase_mppi.evaluation.inspection import save_json  # noqa: E402
from phase_mppi.evaluation.ledger import (  # noqa: E402
    COMPLETED, case_key, paired, summarize, write_csv, write_jsonl,
)

ABLATION_ROOT = REPO / "data/evaluation/libero-spatial-108-phase-ablation"
WARM_START = ABLATION_ROOT / "warm-start"
BASELINE_METHOD = "phase_adaptive_mppi"
BASELINE_CONFIG = REPO / "configs/mppi/six-axis-k32-h5.json"
DEFAULT_ROOT = REPO / "outputs/benchmarks/cost-ablation"
ARCHIVE_FILES = ("comparison.json", "ledger.csv", "ledger.jsonl", "examples.json")
WORKERS_ENV = "CS449_ROLLOUT_WORKERS"
MEMORY_FIELDS = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
SWAP_FIELDS = ("pswpin", "pswpout")


@dataclass(frozen=True)
class Experiment:
    id: str
    method: str
    weight: str
    label: str
    description: str

    @property
    def config(self):
        return REPO / f"configs/mppi/ablation-{self.id}-k32-h5.json"

    @property
    def archive(self):
        return ABLATION_ROOT / self.id


EXPERIMENTS = {spec.id: spec for spec in (
    Experiment("no-heightmap", "phase_adaptive_no_heightmap", "clearance",
               "No height map · no clearance cost",
               "The 2.5D height map is never built and the clearance cost is removed. "
               "Phases, masks, the VLA reference prior, warm starts, goal, smoothness and "
               "nominal-deviation costs are unchanged."),
    Experiment("no-nominal-cost", "phase_adaptive_no_nominal_cost", "nominal",
               "No nominal-deviation cost",
               "The nominal-deviation cost is removed. MPPI still samples around the "
               "phase-aligned VLA reference, and the height map, clearance, goal and "
               "smoothness costs are unchanged."),
)}


def linux_metrics(path, fields):
    return {name.rstrip(":"): int(value) for name, value, *_ in
            (line.split() for line in path.read_text().splitlines())
            if name.rstrip(":") in fields}


def memory_snapshot():
    try:
        return dict(memory_kib=linux_metrics(Path("/proc/meminfo"), MEMORY_FIELDS),
                    swap_pages=linux_metrics(Path("/proc/vmstat"), SWAP_FIELDS))
    except OSError:
        return None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace_metrics(path):
    """Motion and object-disturbance measures computed from a compact trace."""
    with np.load(path, allow_pickle=False) as trace:
        actions, phases = trace["actions"][:, :6], trace["action_phase"]
        ee, bowl, plate = trace["ee_xyz"], trace["bowl_pose_wxyz"], trace["plate_pose_wxyz"]
    if not len(actions) or not all(np.isfinite(value).all() for value in (actions, ee, bowl, plate)):
        return None
    grasp = np.flatnonzero(np.isin(phases, ("GRASP", "LIFT")))
    before_grasp = grasp[0] + 1 if len(grasp) else len(bowl)
    plate_shift = np.linalg.norm(plate[:, :2] - plate[0, :2], axis=1)
    bowl_shift = np.linalg.norm(bowl[:before_grasp, :2] - bowl[0, :2], axis=1)
    jerk = np.sum(np.diff(actions, axis=0) ** 2, axis=1) if len(actions) > 1 else np.zeros(1)
    return dict(ee_path_m=round(float(np.linalg.norm(np.diff(ee, axis=0), axis=1).sum()), 4),
                action_change_mean=round(float(jerk.mean()), 5),
                min_ee_z_m=round(float(ee[:, 2].min()), 4),
                plate_max_shift_mm=round(float(plate_shift.max() * 1000), 1),
                bowl_shift_before_grasp_mm=round(float(bowl_shift.max() * 1000), 1))


def median(values):
    values = [value for value in values if value is not None]
    return round(statistics.median(values), 4) if values else None


class CostAblationCampaign(FullSpaceCampaign):
    """Run one ablation and compare it with the archived warm-start rerun."""

    def __init__(self, experiment, root=DEFAULT_ROOT, *, rollout_workers=None):
        if experiment not in EXPERIMENTS:
            raise ValueError("Unknown cost ablation.")
        self.spec = EXPERIMENTS[experiment]
        self.experiment = experiment
        self.local_methods = (self.spec.method,)
        EvaluationCampaign.__init__(self, root, run_name=f"{experiment}-k32-h5")
        self.config_path = self.spec.config
        self.archive = self.spec.archive
        # Serial and parallel rollouts return identical candidates, so the worker count only
        # changes wall time. Fewer workers fit computers with less memory than the 8-worker host.
        workers = rollout_workers or int(os.environ.get(WORKERS_ENV, ROLLOUT_WORKERS))
        if not 1 <= workers <= ROLLOUT_WORKERS:
            raise ValueError(f"Rollout workers must be between 1 and {ROLLOUT_WORKERS}.")
        self.rollout_workers = workers
        self.worker_args = (*FullSpaceCampaign.worker_args, "--rollout-workers", str(workers))

    # Case selection and archived inputs -------------------------------------------------

    def _group(self, group):
        if group not in (self.experiment, FULL_SPACE_GROUP):
            raise ValueError("Unknown cost ablation group.")
        return group

    def folder(self, group):
        self._group(group)
        return PUBLISHED_108

    def case_list(self, group):
        return super().case_list(FULL_SPACE_GROUP if self._group(group) else group)

    def check_config(self):
        """The ablation config must equal the warm-start config except one zeroed weight."""
        baseline, ablation = read_json(BASELINE_CONFIG), read_json(self.config_path)
        weight = self.spec.weight
        if not baseline["costs"][weight] or ablation["costs"][weight] != 0:
            raise ValueError(f"{self.config_path.name}: the {weight} weight must be zero.")
        expected = json.loads(json.dumps(baseline))
        expected["costs"][weight] = ablation["costs"][weight]
        if ablation != expected:
            raise ValueError(f"{self.config_path.name}: only the {weight} weight may differ from "
                             f"{BASELINE_CONFIG.name}.")
        return dict(baseline=str(BASELINE_CONFIG.relative_to(REPO).as_posix()),
                    baseline_controller_sha256=load_config(BASELINE_CONFIG).sha256,
                    ablation=str(self.config_path.relative_to(REPO).as_posix()),
                    ablation_controller_sha256=load_config(self.config_path).sha256,
                    changed_weight=weight, baseline_value=baseline["costs"][weight], ablation_value=0.0)

    @cached_property
    def warm_start(self):
        expected = load_config(BASELINE_CONFIG).sha256
        rows = {}
        for case in self.case_list(self.experiment):
            name = stem(case)
            folder = WARM_START / "cases" / name
            row, = self.read_shard(folder, [case], (BASELINE_METHOD,))
            identity = read_json(folder / "run.json")["methods"][BASELINE_METHOD]
            if identity["controller_config_sha256"] != expected:
                raise ValueError(f"{name}: the warm-start rerun used different MPPI settings.")
            rows[name] = row
        return rows

    # Ablation results: local run first, then the repository archive ---------------------

    def result_folder(self, name):
        local = self.results_folder(self.experiment) / "local" / name
        if (local / "summary.json").is_file():
            return local
        archived = self.archive / "cases" / name
        return archived if (archived / "summary.json").is_file() else None

    def checked_rows(self, folder, case):
        rows = self.read_shard(folder, [case], self.local_methods)
        identity = read_json(folder / "run.json")["methods"][self.spec.method]
        if identity["controller_config_sha256"] != load_config(self.config_path).sha256:
            raise ValueError(f"{folder.name}: saved MPPI settings differ from the ablation config.")
        return rows

    def ablation_row(self, case):
        folder = self.result_folder(stem(case))
        return None if folder is None else self.checked_rows(folder, case)[0]

    def local_case(self, group, case, config):
        name = stem(case)
        local = self.results_folder(group) / "local" / name
        archived = self.archive / "cases" / name
        if not local.exists() and (archived / "summary.json").is_file():
            return self.checked_rows(archived, case)
        if local.exists():
            return super().local_case(group, case, config)
        before = memory_snapshot()
        rows = super().local_case(group, case, config)
        save_json(local / "memory.json", dict(before=before, after=memory_snapshot()))
        return rows

    # Comparison -------------------------------------------------------------------------

    def comparison_folder(self, group=None):
        local = self.results_folder(self.experiment) / "comparison"
        if (local / "comparison.json").is_file():
            return local
        return self.archive

    def comparison(self):
        path = self.comparison_folder() / "comparison.json"
        return read_json(path) if path.is_file() else None

    def trace_path(self, name, method):
        if method == self.spec.method:
            folder = self.result_folder(name)
            return None if folder is None else folder / "traces" / method / f"{name}.npz"
        if method == BASELINE_METHOD:
            return WARM_START / "cases" / name / "traces" / method / f"{name}.npz"
        return PUBLISHED_108 / "traces" / method / f"{name}.npz"

    def method_rows(self, case):
        name = stem(case)
        published = self.archived[name]
        rows = [published["fresh_vla"], published["nominal_replay"], self.warm_start[name]]
        ablation = self.ablation_row(case)
        if ablation is not None:
            if ablation["manifest_reset_hash"] != published["fresh_vla"]["manifest_reset_hash"]:
                raise ValueError(f"{name}: the ablation reset belongs to a different published case.")
            rows.append(ablation)
        return rows

    def timing(self, rows):
        report = {}
        for method in (BASELINE_METHOD, self.spec.method):
            selected = [row for row in rows if row["method"] == method and row["status"] in COMPLETED]
            report[method] = dict(
                cases=len(selected),
                median_total_s=median([row["timings_s"]["total"] for row in selected]),
                median_planning_s=median([row["timings_s"]["planning"] for row in selected]),
                median_map_s=median([row["timings_s"]["map"] for row in selected]),
                median_steps=median([row["steps"] for row in selected]),
                median_candidates=median([row["counters"]["candidates"] for row in selected]),
                fallbacks=sum(row["counters"]["fallbacks"] for row in selected))
        return report

    def motion(self, rows):
        report = {}
        for method in (BASELINE_METHOD, self.spec.method):
            metrics = []
            for row in rows:
                if row["method"] != method or row["status"] not in COMPLETED:
                    continue
                path = self.trace_path(stem(row["case"]), method)
                if path is not None and path.is_file():
                    metrics.append(trace_metrics(path))
            metrics = [item for item in metrics if item]
            report[method] = dict(cases=len(metrics), **{
                f"median_{key}": median([item[key] for item in metrics])
                for key in (metrics[0] if metrics else {})})
        return report

    def failures(self, rows):
        return {method: [dict(phase=phase, reason=reason, count=count)
                         for (phase, reason), count in Counter(
                             (row["failure_phase"], row["reason"]) for row in rows
                             if row["method"] == method and row["status"] == "failure").most_common()]
                for method in ("fresh_vla", *METHODS, self.spec.method)}

    def examples(self, rows, limit=4):
        by_case = {}
        for row in rows:
            by_case.setdefault(case_key(row["case"]), {})[row["method"]] = row
        changed = [methods for methods in by_case.values()
                   if {BASELINE_METHOD, self.spec.method} <= methods.keys()
                   and methods[BASELINE_METHOD]["status"] != methods[self.spec.method]["status"]]
        return [dict(case=methods[BASELINE_METHOD]["case"],
                     outcomes={name: row["status"] for name, row in methods.items()})
                for methods in changed[:limit]]

    def report(self, cases, rows):
        matched, different = [], []
        by_name = {}
        for row in rows:
            by_name.setdefault(stem(row["case"]), {})[row["method"]] = row
        for case in cases:
            methods = by_name[stem(case)]
            baseline, ablation = methods[BASELINE_METHOD], methods.get(self.spec.method)
            if ablation is None:
                continue
            if baseline["reset_hash"] == ablation["reset_hash"]:
                matched.extend((baseline, ablation))
            else:
                different.append(stem(case))
        methods = ("fresh_vla", *METHODS, self.spec.method)
        return dict(
            experiment=self.experiment, label=self.spec.label, description=self.spec.description,
            method=self.spec.method, baseline=BASELINE_METHOD, manifest=self.manifest.identity(),
            cases=cases, configuration=self.check_config(),
            methods=summarize(rows), cohorts=self.cohorts(rows), failures=self.failures(rows),
            paired_with_warm_start=paired(matched, self.spec.method, BASELINE_METHOD),
            paired=[paired(rows, a, b) for a, b in itertools.combinations(methods, 2)],
            matched_cases=len(matched) // 2, different_resets=different,
            timing=self.timing(matched), motion=self.motion(matched),
            notes=dict(
                baseline="phase_adaptive_mppi rows are the archived warm-start rerun with K=32, H=5. "
                         "fresh_vla and nominal_replay rows come from the published 108-case benchmark.",
                pairing="Paired ablation results require identical live reset hashes.",
                timing="The warm-start rerun and the ablation may have run on different computers. "
                       "Compare steps and candidates across runs; compare wall time only within a run.",
                motion="Trace medians on matched completed cases: EE path length, mean squared change "
                       "between consecutive arm actions, lowest EE height, largest plate XY shift, and "
                       "largest bowl XY shift before GRASP."))

    def compare(self, cases):
        rows = [row for case in cases for row in self.method_rows(case)]
        destination = self.results_folder(self.experiment) / "comparison"
        staging = self.control / f"comparison-{uuid4().hex}"
        staging.mkdir(parents=True)
        write_jsonl(staging / "ledger.jsonl", rows)
        write_csv(staging / "ledger.csv", rows)
        save_json(staging / "comparison.json", self.report(cases, rows))
        save_json(staging / "examples.json", self.examples(rows))
        if destination.exists():
            shutil.rmtree(destination)
        staging.replace(destination)

    # Inspector --------------------------------------------------------------------------

    def status(self):
        active = self.running()
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if active:
            state["state"] = "pausing" if self.pause_path.is_file() else "running"
        elif state["state"] in ("running", "pausing"):
            state["state"] = "interrupted"
        group, label = self.experiment, f"{self.spec.label} · 45 hard cases"
        try:
            cases = self.case_list(group)
            rows, tasks = [], {}
            for case in cases:
                name = stem(case)
                case_rows = self.method_rows(case)
                rows.extend(case_rows)
                by_method = {row["method"]: row for row in case_rows}
                ablation = by_method.get(self.spec.method)
                folder = self.result_folder(name)
                tasks.setdefault(case["task_id"], []).append(dict(
                    id=name, variant=case["variant_id"], init=case["init_state_idx"],
                    fresh=by_method["fresh_vla"]["status"], adaptive=by_method[BASELINE_METHOD]["status"],
                    mppi=ablation["status"] if ablation else None, saved=ablation is not None,
                    archived=folder is not None and folder.is_relative_to(self.archive),
                    provisional=self.allows_provisional(group, case)))
            info = dict(id=group, label=label, total=len(cases), local=sum(
                entry["saved"] for entries in tasks.values() for entry in entries), tasks=[
                dict(id=task, total=len(entries), local=sum(entry["saved"] for entry in entries), cases=entries)
                for task, entries in sorted(tasks.items())])
            info["scores"] = summarize(rows)
            info["cohorts"] = self.cohorts(rows)
            info["ablation"] = dict(method=self.spec.method, label=self.spec.label,
                                    description=self.spec.description, weight=self.spec.weight)
            info["paired_with_warm_start"] = paired(
                [row for row in rows if row["method"] in (BASELINE_METHOD, self.spec.method)],
                self.spec.method, BASELINE_METHOD)
            report = self.comparison()
            if report is not None:
                info["comparison"] = {key: report[key] for key in (
                    "methods", "paired_with_warm_start", "timing", "motion", "different_resets", "matched_cases")}
            complete = info["local"] == info["total"]
            if complete and not active and state["state"] == "ready":
                state["state"] = "complete" if report is not None else "saved"
        except (OSError, ValueError, KeyError, TypeError) as error:
            info = dict(id=group, label=label, total=len(self.case_list(group)), local=0, input_error=str(error))
            complete = False
        config = load_config(self.config_path)
        state.update(groups=[info], rollout_workers=self.rollout_workers, has_log=self.log_path.is_file(),
                     mppi_budget=dict(samples=config.samples, horizon=config.horizon),
                     can_run=not active and not info.get("input_error")
                     and not (complete and "comparison" in info))
        return state

    def case_details(self, group, name):
        case, _, attempt = self._case_paths(group, name)
        methods = {}
        provenance = {"fresh_vla": "Published 108-case benchmark",
                      "nominal_replay": "Published 108-case benchmark",
                      BASELINE_METHOD: "Warm-start phase-adaptive rerun · K=32, H=5"}
        rows = {row["method"]: row for row in self.method_rows(case)}
        folder = self.result_folder(name)
        if self.spec.method not in rows:
            # A running evaluator flushes one line per finished method.
            for row in partial_ledger(attempt / "ledger.jsonl"):
                rows[row["method"]] = row
        for method, row in rows.items():
            trace = self.trace_path(name, method) if method != self.spec.method or folder else (
                attempt / "traces" / method / f"{name}.npz")
            video = self.case_artifact(group, name, method, "video")
            details = case_method_details(row, trace, video)
            if details["has_trace"]:
                details["trace_metrics"] = trace_metrics(trace)
            local = folder is not None and not folder.is_relative_to(self.archive)
            details["provenance"] = provenance.get(method) or (
                "Local ablation run" if folder is None or local else "Saved ablation archive")
            details["can_render_video"] = (method == self.spec.method and local) or (
                method in METHODS and method != BASELINE_METHOD
                and self._archived_local(case, method, name) is not None)
            methods[method] = details
        return dict(case=case, methods=methods, ablation=self.spec.method)

    def case_artifact(self, group, name, method, kind):
        if kind not in ("trace", "video"):
            raise FileNotFoundError(kind)
        case, _, attempt = self._case_paths(group, name)
        if method in (self.spec.method, BASELINE_METHOD):
            if kind == "trace":
                path = self.trace_path(name, method)
                return path if path is not None else attempt / "traces" / method / f"{name}.npz"
            folder = (self.result_folder(name) or attempt) if method == self.spec.method else (
                WARM_START / "cases" / name)
            return folder / "videos" / method / f"{name}.mp4"
        if method not in self.archived[name]:
            raise FileNotFoundError(method)
        if kind == "video":
            return self._archived_video(case, method, name)
        return PUBLISHED_108 / "traces" / method / f"{name}.npz"

    def video_source(self, group, name, method):
        if method == self.spec.method:
            folder = self.result_folder(name)
            if folder is not None and folder.is_relative_to(self.archive):
                raise ValueError("Saved archive results are read-only. Rerun the case locally to render a clip.")
            return EvaluationCampaign.video_source(self, group, name, method)
        if method == BASELINE_METHOD:
            raise FileNotFoundError("The warm-start archive has no recordings to render.")
        return super().video_source(group, name, method)

    # Running and archiving --------------------------------------------------------------

    def run(self):
        with self.lock() as available:
            if not available:
                raise RuntimeError("The cost ablation worker is already running.")
            try:
                group = self.experiment
                cases = self.case_list(group)
                self.check_config()
                self.archived, self.warm_start  # Validate every baseline before the first trial.
                self.pin_local_sources()
                if not self.run_cases(group, cases, {}, self.config_path, dict(experiment=group)):
                    return
                self.compare(cases)
                save_json(self.state_path, dict(state="complete", experiment=group))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise

    def archive_results(self):
        """Copy finished local cases and the comparison into the repository archive."""
        cases = self.case_list(self.experiment)
        local = self.results_folder(self.experiment) / "local"
        comparison = self.results_folder(self.experiment) / "comparison"
        names = [stem(case) for case in cases]
        missing = [name for name in names if self.result_folder(name) is None]
        if missing or not (comparison / "comparison.json").is_file():
            raise ValueError(f"Finish all {len(names)} cases and the comparison before archiving "
                             f"({len(missing)} cases missing).")
        checksums = {}
        for case, name in zip(cases, names):
            source, target = local / name, self.archive / "cases" / name
            if source.is_dir() and not target.exists():
                self.checked_rows(source, case)
                shutil.copytree(source, target)
            for path in sorted(target.rglob("*")):
                if path.is_file():
                    key = path.relative_to(self.archive).as_posix()
                    checksums[key] = dict(bytes=path.stat().st_size, sha256=sha256(path))
        for filename in ARCHIVE_FILES:
            shutil.copy2(comparison / filename, self.archive / filename)
            checksums[filename] = dict(bytes=(self.archive / filename).stat().st_size,
                                       sha256=sha256(self.archive / filename))
        save_json(self.archive / "checksums.json", checksums)
        return self.archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="local checkpoint root")
    parser.add_argument("--rollout-workers", type=int, choices=range(1, ROLLOUT_WORKERS + 1),
                        help=f"private CPU simulators per case (default {ROLLOUT_WORKERS} or ${WORKERS_ENV})")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--archive", action="store_true", help="copy finished results into data/evaluation")
    modes.add_argument("--compare-only", action="store_true", help="rebuild the comparison from saved cases")
    args = parser.parse_args(argv)
    campaign = CostAblationCampaign(args.experiment, args.root, rollout_workers=args.rollout_workers)
    if args.archive:
        print(f"Archived results: {campaign.archive_results()}")
    elif args.compare_only:
        cases = campaign.case_list(args.experiment)
        missing = [stem(case) for case in cases if campaign.result_folder(stem(case)) is None]
        if missing:
            parser.error(f"{len(missing)} cases have no saved result")
        campaign.compare(cases)
        print(json.dumps(campaign.comparison()["paired_with_warm_start"], indent=2))
    else:
        campaign.run()


if __name__ == "__main__":
    main()
