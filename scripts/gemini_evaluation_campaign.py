"""Gemini Decision 1 campaigns on the two published selective benchmarks."""

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from evaluation_campaign import LARGE_SHIFT_CONFIG, LargeShiftCampaign, case_method_details, read_json, stem  # noqa: E402
from selective_evaluation_campaign import (  # noqa: E402
    RESET_ARRAYS, ROOT as SMALL_SOURCE, SOURCE, SelectiveEvaluationCampaign, atomic_text, save, scoring_sources, sha, utc,
)
from phase_mppi.controllers.config import load_config  # noqa: E402
from phase_mppi.evaluation.gemini_analysis import comparison  # noqa: E402
from phase_mppi.evaluation.gemini_decision import METHOD, READINESS, load_selector  # noqa: E402
from phase_mppi.evaluation.ledger import case_key, read_jsonl, write_csv  # noqa: E402
from phase_mppi.evaluation.selective_method import SELECTIVE_METHOD  # noqa: E402

EXPERIMENT = REPO / "data/evaluation/gemini-decision-1"
FROZEN = EXPERIMENT / "selector.json"
GROUPS = {"gemini-small": "5–10 cm", "gemini-large": "15–20 cm"}
MODEL_SOURCES = tuple(f"src/phase_mppi/evaluation/{name}.py" for name in ("gemini_decision", "gemini_method"))


def verified_resets(root):
    """Case keys whose initial poses passed the tolerance check when the trial was checkpointed."""
    keys = set()
    for checkpoint in (root / "cases").glob("*/checkpoint.json"):
        if read_json(checkpoint).get("initial_state_arrays_match") is True:
            keys.update(case_key(r["case"]) for r in read_jsonl(checkpoint.parent / "ledger.jsonl") if r["method"] == METHOD)
    return keys


class GeminiCampaign(SelectiveEvaluationCampaign):
    method = METHOD
    baseline_method = SELECTIVE_METHOD

    def __init__(self, group):
        self.group = group
        self.label = GROUPS[group]
        small = group == "gemini-small"
        reference = SelectiveEvaluationCampaign() if small else LargeShiftCampaign()
        self.cases = reference.cases if small else reference.plan["cases"]
        self.source = SMALL_SOURCE if small else reference.selective_archive
        self.protocol, self.manifest = reference.protocol, reference.manifest
        self.root = EXPERIMENT / ("shift-5-10cm" if small else "shift-15-20cm")
        self.control = REPO / "outputs/benchmarks" / group
        self.state_path, self.pause_path, self.log_path = (self.control / n for n in ("state.json", "pause", "latest.log"))
        self.baselines = [r for r in read_jsonl(self.source / "ledger.jsonl") if r["method"] == SELECTIVE_METHOD]
        self.by_case = {stem(r["case"]): {SELECTIVE_METHOD: r} for r in self.baselines}
        if (len(self.cases) != (108 if small else 45) or len(self.baselines) != len(self.cases)
                or any(self.by_case[stem(c)][SELECTIVE_METHOD]["case"] != c for c in self.cases)):
            raise ValueError("Selective archive and published case list do not match")
        self.settings = (reference.settings if small else {name: dict(workers=8, samples=32, horizon=5,
                         config="configs/remaining-k32-h5.json") for name in self.by_case})
        self._records_cache = {}

    def _group(self, group):
        if group != self.group:
            raise ValueError("Unknown Gemini benchmark")

    def comparison_folder(self, group):
        self._group(group)
        return self.root

    def config_for(self, name):
        path = (SOURCE / self.settings[name]["config"]).resolve()
        if not path.is_relative_to(SOURCE):
            raise ValueError("Invalid archived optimizer path")
        cfg = load_config(path)
        identity = self.archived_identity(name)
        s = self.settings[name]
        if ((cfg.sha256, cfg.samples, cfg.horizon, s["workers"]) != tuple(identity[k] for k in (
                "controller_config_sha256", "samples", "horizon", "rollout_workers"))
                or (cfg.samples, cfg.horizon) != (s["samples"], s["horizon"])):
            raise ValueError(f"{name}: archived per-case optimizer mismatch")
        return path

    def archived_identity(self, name):
        return read_json(self.source / "cases" / name / "run.json")["methods"][SELECTIVE_METHOD]

    def selector_args(self):
        return ["--gemini-config", str(FROZEN)] + (["--config", str(LARGE_SHIFT_CONFIG)]
                                                   if self.group == "gemini-large" else [])

    def unavailable(self):
        if not FROZEN.is_file() or not (EXPERIMENT / "development.json").is_file():
            return "Select and freeze a configuration from disjoint live development trials first."
        if not os.getenv("GEMINI_API_KEY"):
            return "Set GEMINI_API_KEY in the inspector's environment to run (not needed for review)."
        if os.name == "nt" or any(find_spec(m) is None for m in ("libero", "mujoco", "robosuite")):
            return "Start the inspector in the project's LIBERO simulator environment."
        return None

    def prepare(self):
        if reason := self.unavailable():
            raise ValueError(reason)
        selector, digest = load_selector(FROZEN)
        sources = {p: sha(REPO / p) for p in (*scoring_sources(), *MODEL_SOURCES)}
        freeze = read_json(EXPERIMENT / "development.json")
        if (digest != freeze["selector_sha256"]
                or sources != freeze["source_sha256"]):
            raise ValueError("Frozen selector or scoring sources changed since development")
        for name in self.by_case:
            self.config_for(name)
        protocol = dict(selector_sha256=digest, manifest=self.manifest.identity(), cases=self.cases,
                        mppi_by_case=self.settings, gate_sha256=sha(READINESS),
                        source_sha256=sources, baseline_ledger_sha256=sha(self.source / "ledger.jsonl"))
        path = self.root / "protocol.json"
        if path.exists() and read_json(path) != protocol:
            raise ValueError("Cannot mix different Gemini experiment protocols on resume")
        save(path, protocol)

    def validate_run_identity(self, run, name):
        selector, digest = load_selector(FROZEN)
        protocol = read_json(self.root / "protocol.json")
        if (digest != protocol["selector_sha256"] or any(run["runtime"]["source_sha256"].get(p) != h
                for p, h in protocol["source_sha256"].items())):
            raise ValueError(f"{name}: trial differs from the frozen configuration or scoring source")
        expected = dict(self.archived_identity(name), name=METHOD, selector=asdict(selector), selector_sha256=digest)
        if (run["methods"][METHOD] != expected or run["artifacts"] != dict(
                traces=True, videos=False, live_rgb=False, profile_mppi=True)):
            raise ValueError(f"{name}: Gemini changed more than the selector")

    def _validate_trial(self, directory, name):
        previous = self.by_case[name][SELECTIVE_METHOD]
        row, = self.read_shard(directory, [previous["case"]], [METHOD])
        if row["reset_hash"] != previous["reset_hash"]:
            audit = dict(case=row["case"], rule_reset_hash=previous["reset_hash"], gemini_reset_hash=row["reset_hash"],
                         tolerance=self.protocol.reset_match_tolerance)
            # Save the discrepancy even if the trace is missing or fails the pose check.
            save(directory / "reset_mismatch.json", audit)
            with np.load(directory / "traces" / METHOD / f"{name}.npz", allow_pickle=False) as actual, np.load(
                    self.case_artifact(self.group, name, SELECTIVE_METHOD, "trace"), allow_pickle=False) as expected:
                audit["max_abs_reset_delta"] = {k: float(np.max(np.abs(actual[k][0] - expected[k][0]))) for k in RESET_ARRAYS}
            save(directory / "reset_mismatch.json", audit)
        return super()._validate_trial(directory, name)

    def case_artifact(self, group, name, method, kind):
        self._group(group)
        current = self.case_directory(name)
        if method not in (SELECTIVE_METHOD, METHOD) or kind not in ("trace", "video"):
            raise FileNotFoundError("Unknown Gemini comparison artifact")
        directory = current if method == METHOD else self.source / "cases" / name
        suffix = "npz" if kind == "trace" else "mp4"
        return directory / f"{kind}s" / method / f"{name}.{suffix}"

    def case_details(self, group, name):
        self._group(group)
        self.case_directory(name)
        rows = self.by_case[name].copy()
        if row := self._checkpoint(name):
            rows[METHOD] = row
        methods = {}
        for method, record in rows.items():
            trace = self.case_artifact(group, name, method, "trace")
            video = self.case_artifact(group, name, method, "video")
            methods[method] = dict(case_method_details(record, trace, video), can_render_video=False)
        return dict(case=rows[SELECTIVE_METHOD]["case"], settings=self.settings[name], methods=methods)

    def status(self):
        state = read_json(self.state_path) if self.state_path.exists() else dict(state="ready")
        active = self.running()
        tasks = defaultdict(list)
        group = dict(id=self.group, label=f"{self.label} · Gemini Decision 1", total=len(self.cases),
                     local=0, videos=0, tasks=[])
        try:
            for c in self.cases:
                n = stem(c)
                r = self._checkpoint(n)
                tasks[c["task_id"]].append(dict(id=n, variant=c["variant_id"], init=c["init_state_idx"],
                    selective=self.by_case[n][SELECTIVE_METHOD]["status"], gemini=r["status"] if r else "pending",
                    saved=r is not None))
                group["local"] += r is not None
                group["videos"] += self.video_ready(n)
            group["tasks"] = [dict(id=k, cases=v, total=len(v), local=sum(e["saved"] for e in v)) for k, v in tasks.items()]
            if (self.root / "comparison.json").is_file():
                group["comparison"] = read_json(self.root / "comparison.json")
        except (KeyError, OSError, ValueError) as error:
            group["input_error"] = str(error)
        complete = (group["local"] == group["videos"] == group["total"] and (self.root / "checksums.json").is_file())
        if active:
            state["state"] = "pausing" if self.pause_path.exists() else "running"
        elif complete:
            state["state"] = "complete"
        elif state["state"] in ("running", "pausing", "complete"):
            state["state"] = "interrupted"
        reason = group.get("input_error") or self.unavailable()
        return dict(state, groups=[group], can_run=not (active or complete or reason),
                    run_unavailable_reason=reason, rollout_workers=state.get("mppi_budget", {}).get("workers"),
                    has_log=self.log_path.is_file())

    def export(self):
        rows = self.baselines + [r for n in self.by_case if (r := self._checkpoint(n, verify=True)) is not None]
        report = comparison(rows, verified_resets(self.root))
        report["saved_videos"] = sum(self.video_ready(n, verify=True) for n in self.by_case)
        atomic_text(self.root / "ledger.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        tmp = self.root / "ledger.csv.tmp"
        write_csv(tmp, rows)
        tmp.replace(self.root / "ledger.csv")
        save(self.root / "comparison.json", report)
        if report["completed_cases"] == report["saved_videos"] == len(self.cases):
            paths = [p for p in self.root.rglob("*") if p.is_file() and p.name != "checksums.json"]
            save(self.root / "checksums.json", {p.relative_to(self.root).as_posix(): sha(p) for p in paths})
            all_groups = [EXPERIMENT / d for d in ("shift-5-10cm", "shift-15-20cm")]
            if all((d / "checksums.json").is_file() for d in all_groups):
                save(EXPERIMENT / "comparison-153.json", dict(comparison([row for d in all_groups
                    for row in read_jsonl(d / "ledger.jsonl")], set().union(*map(verified_resets, all_groups))),
                    finished_utc=utc()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    campaign = GeminiCampaign(args.group)
    if args.run:
        campaign.run()
    else:
        print(json.dumps(campaign.status(), indent=2))