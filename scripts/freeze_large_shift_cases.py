"""Select up to five 15–20 cm variants per task from checked LIBERO screening manifests."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from build_variant_manifest import REPO

from phase_mppi.environment.variants import NOMINAL, VariantSpec  # noqa: E402
from phase_mppi.evaluation.ledger import VariantManifest, case_key  # noqa: E402
from phase_mppi.phases.guards import load_profile  # noqa: E402


def select_cases(rows):
    eligible = [row for row in rows if row["status"] == "valid"]
    specs = {row["variant_id"]: VariantSpec.parse(row["variant_id"]) for row in eligible}

    def rank(group):
        group_specs = [specs[row["variant_id"]] for row in group]
        sizes = Counter(abs(spec.shift_m) for spec in group_specs)
        return (sum(size in sizes for size in (0.15, 0.20)), sizes[0.15] + sizes[0.20],
                min(sizes[0.15], sizes[0.20]),
                len({spec.family for spec in group_specs}), len({spec.axis for spec in group_specs}),
                len({spec.shift_m > 0 for spec in group_specs}),
                len(sizes),
                min((row["checks"]["table_edge_clearance_m"] for row in group), default=0),
                -sum(row["max_realization_error_m"] for row in group))

    # The input order breaks ties reproducibly.
    return max(combinations(eligible, min(5, len(eligible))), key=rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screens", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries, rows = [], {}
    for path in args.screens:
        manifest = VariantManifest(path.resolve())
        summaries.append(json.loads((path / "summary.json").read_bytes()))
        for key, row in manifest.rows.items():
            if row["variant_id"] != NOMINAL:
                if key in rows:
                    parser.error(f"duplicate screened case: {key}")
                if row["status"] == "valid" and row["checks"].get("repeat_reset_hash_equal") is not True:
                    parser.error(f"screening must verify repeat resets: {key}")
                if not 0.15 <= abs(VariantSpec.parse(row["variant_id"]).shift_m) <= 0.20:
                    parser.error(f"out-of-range screened case: {key}")
                rows[key] = row
    config_hashes = {summary["variant_config_sha256"] for summary in summaries}
    if len(config_hashes) != 1:
        parser.error("all inputs must use the same validation rules")

    refs = json.loads((REPO / "data/manifests/20261019T210917210892Z/reference_index.json")
                      .read_bytes())["references"]
    starts, optional_starts = set(), set()
    for entry in refs:
        suite, task, init, seed, _ = case_key(entry["case"])
        expected_init, quality = (2, "provisional") if task == 5 else (0, "verified")
        if (seed != 0 or entry["validation_status"] != quality
                or not load_profile(task, allow_provisional=task == 5).supported):
            continue
        if init == expected_init:
            starts.add((suite, task, init, seed))
        elif task != 5:
            optional_starts.add((suite, task, init, seed))
    screened_starts = {key[:-1] for key in rows}
    if not starts <= screened_starts <= starts | optional_starts:
        parser.error("screen the supported starts and use verified starts for any additional cases")

    chosen = []
    counts = {}
    for start in sorted(starts):
        candidates = [row for key, row in sorted(rows.items()) if key[:2] == start[:2]]
        choice = list(select_cases([row for row in candidates if case_key(row["case"])[:-1] == start]))
        if len(choice) < 5:
            used = {row["variant_id"] for row in choice}
            extra = [row for row in candidates if row["status"] == "valid" and row["variant_id"] not in used]
            extra.sort(key=lambda row: (row["case"]["init_state_idx"],
                                        -row["checks"]["table_edge_clearance_m"],
                                        row["max_realization_error_m"]))
            for row in extra:
                if row["variant_id"] not in used:
                    choice.append(row)
                    used.add(row["variant_id"])
                if len(choice) == 5:
                    break
        chosen.extend(choice)
        counts[str(start[1])] = dict(Counter(row["status"] for row in candidates), selected=len(choice))
    chosen_keys = {case_key(row["case"]) for row in chosen}
    data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in chosen).encode("utf-8")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.jsonl").write_bytes(data)
    summary = dict(manifest_sha256=hashlib.sha256(data).hexdigest(),
                   variant_config_sha256=config_hashes.pop(), screened=len(rows),
                   cases=len(chosen), counts_by_task=counts,
                   screening_runs=[{key: summary[key] for key in (
                       "tasks", "inits", "seed", "runtime", "manifest_sha256", "screened_shifts_m")}
                       for summary in summaries])
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plan = dict(manifest=VariantManifest(args.output.resolve()).identity(),
                selection=dict(tasks=sorted({row["case"]["task_id"] for row in chosen}),
                               inits=sorted({row["case"]["init_state_idx"] for row in chosen}), seed=0,
                               variants=["valid"]), cases=[row["case"] for row in chosen])
    (args.output / "cases.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    with (args.output / "screening.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["task", "init", "variant", "status", "reasons", "repeat_reset_hash_equal",
                         "selected", "error"])
        for key, row in sorted(rows.items()):
            writer.writerow([key[1], key[2], key[-1], row["status"], ";".join(row["reasons"]),
                             row.get("checks", {}).get("repeat_reset_hash_equal"), key in chosen_keys,
                             row.get("error", "")])
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
