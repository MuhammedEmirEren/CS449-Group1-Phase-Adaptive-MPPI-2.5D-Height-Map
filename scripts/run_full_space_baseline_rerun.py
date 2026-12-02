"""Rerun original phase-adaptive MPPI on the completed 45-case full-space set."""

import argparse
from pathlib import Path

from evaluation_campaign import FULL_SPACE_GROUP, FULL_SPACE_ROOT, FullSpaceCampaign, stem

from phase_mppi.evaluation.inspection import save_json
from phase_mppi.evaluation.ledger import paired, summarize, write_csv

DEFAULT_ROOT = FULL_SPACE_ROOT.with_name("phase-adaptive-full-space-matched")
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

    def local_case(self, group, case, config):
        destination = self.results_folder(group) / "local" / stem(case)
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
                if not self.run_cases(group, cases, {}, self.config_path, {}):
                    return
                folder = self.results_folder(group)
                folder.mkdir(parents=True, exist_ok=True)
                rerun_rows = [
                    self.local_case(group, case, self.config_path)[0] for case in cases
                ]
                matched_rows, different_resets = [], []
                for rerun, full in zip(rerun_rows, reference_rows, strict=True):
                    if rerun["reset_hash"] == full["reset_hash"]:
                        matched_rows.extend((rerun, full))
                    else:
                        different_resets.append(rerun["case"])
                combined = rerun_rows + reference_rows
                report = dict(
                    methods=summarize(combined),
                    paired=paired(matched_rows, "phase_adaptive_mppi", "full_space_mppi"),
                    matched_methods=summarize(matched_rows),
                    different_resets=different_resets,
                    timing_note="Both runs use K=32, H=5 and were measured in separate sessions. "
                                "Matched results require identical live reset hashes.",
                    memory_note="Per-trial WSL memory and cumulative swap snapshots are saved with the rerun. "
                                "No equivalent snapshots exist for the archived full-space runs.",
                )
                write_csv(folder / "ledger.csv", combined)
                save_json(folder / "comparison.json", report)
                save_json(self.state_path, dict(state="complete"))
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                save_json(self.state_path, dict(state="error", error=str(error)))
                raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing the completed full-space cases")
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT, help="Checkpoint root for the rerun")
    args = parser.parse_args()
    PhaseAdaptiveRerun(args.output).run(args.archive)
