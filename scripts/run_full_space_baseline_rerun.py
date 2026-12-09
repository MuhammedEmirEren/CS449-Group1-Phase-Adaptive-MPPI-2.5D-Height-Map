"""Rerun original phase-adaptive MPPI on the completed 45-case full-space set."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import sleep

from evaluation_campaign import (
    COLD_START_METHOD, FULL_SPACE_GROUP, FULL_SPACE_ROOT, REFERENCE_FREE_METHOD, REPO,
    FullSpaceCampaign, partial_ledger, read_json, stem,
)
from evaluate_phase_ablation_case import PHASE_CONFIG_SOURCES, SOURCE as ABLATION_SOURCE
from evaluate_phase_ablation_case import REFERENCE_FREE_SOURCE

from phase_mppi.evaluation.inspection import save_json
from phase_mppi.evaluation.ledger import paired, summarize, write_csv

DEFAULT_ROOT = FULL_SPACE_ROOT.with_name("phase-adaptive-full-space-matched")
COLD_START_ROOT = FULL_SPACE_ROOT.with_name("phase-adaptive-full-space-cold-start")
REFERENCE_FREE_ROOT = FULL_SPACE_ROOT.with_name("phase-adaptive-full-space-reference-free")
MEMORY_FIELDS = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
SWAP_FIELDS = ("pswpin", "pswpout")


def linux_metrics(path, fields):
    return {name.rstrip(":"): int(value) for name, value, *_ in
            (line.split() for line in path.read_text().splitlines())
            if name.rstrip(":") in fields}


def memory_snapshot():
    return {
        "memory_kib": linux_metrics(Path("/proc/meminfo"), MEMORY_FIELDS),
        "swap_pages": linux_metrics(Path("/proc/vmstat"), SWAP_FIELDS),
    }


class PhaseAdaptiveRerun(FullSpaceCampaign):
    local_methods = ("phase_adaptive_mppi",)
    memory_note = ("Per-trial WSL memory and cumulative swap snapshots are saved with the rerun. "
                   "No equivalent snapshots exist for the archived full-space runs.")

    def checkpoint(self, name):
        return self.results_folder(FULL_SPACE_GROUP) / "local" / name

    def saved_result(self, name):
        directory = self.checkpoint(name)
        if not (directory / "summary.json").is_file():
            return None
        row, = partial_ledger(directory / "ledger.jsonl")
        return row

    def progress(self, rows, reference, *, total):
        state = read_json(self.state_path) if self.state_path.is_file() else {"state": "ready"}
        if state["state"] in ("queued", "running") and not self.running():
            # The worker may have sealed its final report since the first read.
            state = read_json(self.state_path)
            if state["state"] in ("queued", "running"):
                state["state"] = "interrupted"
        reference_by_case = {stem(row["case"]): row for row in reference}
        pairs = [(row, reference_by_case[name]) for name, row in rows.items()
                 if name in reference_by_case and row["reset_hash"] == reference_by_case[name]["reset_hash"]]
        state.update(saved=len(rows), total=total, has_log=self.log_path.is_file())
        if pairs:
            state["paired_timings"] = {
                method: {metric: median(row["timings_s"][metric] for row in column)
                         for metric in ("total", "planning")}
                for method, column in zip(("adaptive", "reference"), zip(*pairs), strict=True)
            }
            state["paired_cases"] = len(pairs)
        folder = self.results_folder(FULL_SPACE_GROUP)
        state["has_report"] = (folder / "comparison.json").is_file() and (folder / "ledger.csv").is_file()
        return state

    def local_case(self, group, case, config):
        destination = self.checkpoint(stem(case))
        if destination.exists():
            return super().local_case(group, case, config)
        before = memory_snapshot()
        rows = super().local_case(group, case, config)
        save_json(destination / "memory.json", dict(before=before, after=memory_snapshot()))
        return rows

    def run(self, archived_root):
        group = FULL_SPACE_GROUP
        cases = self.case_list(group)
        full_space = FullSpaceCampaign()
        reference_rows = [
            full_space.read_shard(archived_root / "cases" / stem(case), [case], full_space.local_methods)[0]
            for case in cases
        ]
        with self.lock() as available:
            if not available:
                raise RuntimeError("The phase-adaptive rerun is already running.")
            try:
                self.pin_local_sources()
                self.pause_path.unlink(missing_ok=True)
                self.run_matched(cases, reference_rows)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise

    def run_matched(self, cases, reference_rows):
        group = FULL_SPACE_GROUP
        if not self.run_cases(group, cases, {}, self.config_path, {}):
            return
        folder = self.results_folder(group)
        folder.mkdir(parents=True, exist_ok=True)
        rerun_rows = [self.local_case(group, case, self.config_path)[0] for case in cases]
        matched_rows, different_resets = [], []
        for rerun, reference in zip(rerun_rows, reference_rows, strict=True):
            if rerun["reset_hash"] == reference["reset_hash"]:
                matched_rows.extend((rerun, reference))
            else:
                different_resets.append(rerun["case"])
        combined = rerun_rows + reference_rows
        report = dict(
            methods=summarize(combined),
            paired=paired(matched_rows, self.local_methods[0], reference_rows[0]["method"]),
            matched_methods=summarize(matched_rows),
            different_resets=different_resets,
            timing_note="Both runs use K=32, H=5 and were measured in separate sessions. "
                        "Matched results require identical live reset hashes.",
            memory_note=self.memory_note,
        )
        write_csv(folder / "ledger.csv", combined)
        save_json(folder / "comparison.json", report)
        save_json(self.state_path, dict(state="complete"))


class PhaseAblationRerun(PhaseAdaptiveRerun):
    memory_note = "Per-trial WSL memory and cumulative swap snapshots are saved for both runs."
    extra_sources = (ABLATION_SOURCE, *PHASE_CONFIG_SOURCES)

    def evaluator_command(self, group, case, config, output):
        command = [sys.executable, "-u", str(REPO / ABLATION_SOURCE), self.local_methods[0],
                   json.dumps(case), str(config), str(output)]
        if self.allows_provisional(group, case):
            command.append("--allow-provisional")
        return command

    def run_after(self, prerequisite, *, reference=None):
        reference = prerequisite if reference is None else reference
        with self.lock() as available:
            if not available:
                raise RuntimeError("The ablation is already queued or running.")
            try:
                self.pin_local_sources(extra_sources=self.extra_sources)
                self.pause_path.unlink(missing_ok=True)
                cases = self.case_list(FULL_SPACE_GROUP)
                save_json(self.state_path, dict(state="queued", total=len(cases)))
                while True:
                    if self.pause_path.is_file():
                        save_json(self.state_path, dict(state="paused"))
                        return
                    if not prerequisite.state_path.is_file():
                        raise ValueError("The prerequisite run has no state file.")
                    state = read_json(prerequisite.state_path)
                    if state["state"] == "complete" and not prerequisite.running():
                        break
                    if state["state"] == "error":
                        raise RuntimeError(f"The prerequisite run failed: {state['error']}")
                    sleep(10)
                reference_rows = [reference.read_shard(reference.checkpoint(stem(case)), [case],
                                                       reference.local_methods)[0] for case in cases]
                self.run_matched(cases, reference_rows)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise


class ColdStartRerun(PhaseAblationRerun):
    local_methods = (COLD_START_METHOD,)


class ReferenceFreeRerun(PhaseAblationRerun):
    local_methods = (REFERENCE_FREE_METHOD,)
    extra_sources = (*PhaseAblationRerun.extra_sources, REFERENCE_FREE_SOURCE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, help="Directory containing the completed full-space cases")
    parser.add_argument("--output", type=Path, help="Checkpoint root for the selected rerun")
    queue = parser.add_mutually_exclusive_group()
    queue.add_argument("--cold-start-after", type=Path, help="Queue after this phase-adaptive root")
    queue.add_argument("--reference-free-after", type=Path, help="Queue after this cold-start root")
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_ROOT,
                        help="Warm-start comparison root for --reference-free-after")
    args = parser.parse_args()
    if args.archive is not None and (args.cold_start_after is not None or args.reference_free_after is not None):
        parser.error("queued ablations compare with local phase-adaptive checkpoints")
    if args.reference_free_after is not None:
        ReferenceFreeRerun(args.output or REFERENCE_FREE_ROOT).run_after(
            ColdStartRerun(args.reference_free_after), reference=PhaseAdaptiveRerun(args.reference_root),
        )
    elif args.cold_start_after is not None:
        ColdStartRerun(args.output or COLD_START_ROOT).run_after(PhaseAdaptiveRerun(args.cold_start_after))
    elif args.archive is None:
        parser.error("the full-space archive is required for the warm-start rerun")
    else:
        PhaseAdaptiveRerun(args.output or DEFAULT_ROOT).run(args.archive)
