"""Run Experiment 2 (elapsed-step reference alignment) on the 45 frozen hard cases.

Each case runs in its own ``evaluate_cases.py`` process with the same settings as
the warm-start phase-adaptive baseline in
``data/evaluation/libero-spatial-108-phase-ablation/warm-start``. Both methods run
in that process on the same machine, because reset hashes differ bit-for-bit
between platforms. The archived WSL baseline is then a reproduction check only.
Finished cases are skipped, so an interrupted campaign resumes.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "configs/evaluation/full-space-hard-cases.json"
ABLATION = REPO / "data/evaluation/libero-spatial-108-phase-ablation"
BASELINE = ABLATION / "warm-start"
OUTPUT = ABLATION / "elapsed-reference"
METHOD = "phase_adaptive_mppi_elapsed_reference"
BASELINE_METHOD = "phase_adaptive_mppi"
SETTINGS = ("--mppi-config", "configs/mppi/six-axis-k32-h5.json", "--rollout-workers", "8",
            "--camera-free-worker", "--no-rgb", "--traces", "--profile-mppi", "--allow-provisional")


def label(case):
    return (f"task{case['task_id']:02d}_init{case['init_state_idx']:03d}_seed{case['seed']}_"
            f"{case['variant_id'].replace('/', '_')}")


def key(case):
    return (case["task_id"], case["init_state_idx"], case["seed"], case["variant_id"])


def run_case(ordinal, case, scratch):
    target = OUTPUT / "cases" / label(case)
    if (target / "summary.json").is_file():
        return "done"
    scratch.mkdir(parents=True, exist_ok=True)
    case_list = scratch / f"{label(case)}.json"
    case_list.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
    work = scratch / label(case)
    shutil.rmtree(work, ignore_errors=True)
    command = [sys.executable, "scripts/evaluate_cases.py", "--case-list", str(case_list),
               "--methods", METHOD, BASELINE_METHOD, *SETTINGS, "--output", str(work)]
    print(f"[{ordinal:02d}/45] {label(case)}", flush=True)
    with (scratch / f"{label(case)}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    if not (work / "summary.json").is_file():
        print(f"  no summary (exit {code}); see {scratch / (label(case) + '.log')}", flush=True)
        return "error"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(work), str(target))
    for line in (target / "ledger.jsonl").read_text().splitlines():
        record = json.loads(line)
        print(f"  {record['method']:<38} {record['status']} steps={record['steps']} "
              f"reason={record['reason']} wall={record['timings_s']['total']:.0f}s", flush=True)
    return "done"


def records(directory, method):
    rows = {}
    for path in sorted((directory / "cases").glob("*/ledger.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["method"] == method:
                rows[key(row["case"] | {"variant_id": row["variant_id"]})] = row
    return rows


def compare(cases):
    new, old = records(OUTPUT, METHOD), records(OUTPUT, BASELINE_METHOD)
    archived = records(BASELINE, BASELINE_METHOD)
    pairs, mismatched, outcomes = [], [], {}
    for case in cases:
        a, b = old.get(key(case)), new.get(key(case))
        if a is None or b is None:
            continue
        if a["reset_hash"] != b["reset_hash"]:
            mismatched.append(label(case))
            continue
        pairs.append((case, a, b))
        pair = (a["official_success"], b["official_success"])
        outcomes[str(pair)] = outcomes.get(str(pair), 0) + 1
    failures = {}
    for _, _, b in pairs:
        if not b["official_success"]:
            reason = f"{b.get('failure_phase')}:{b['reason']}"
            failures[reason] = failures.get(reason, 0) + 1
    result = dict(
        baseline=f"{BASELINE_METHOD} (same machine and process)", method=METHOD,
        planned_cases=len(cases),
        completed_cases=len(new), paired_cases=len(pairs), reset_hash_mismatches=mismatched,
        baseline_successes=sum(a["official_success"] for _, a, _ in pairs),
        elapsed_reference_successes=sum(b["official_success"] for _, _, b in pairs),
        outcome_pairs_baseline_then_elapsed=outcomes,
        elapsed_reference_failures=failures,
        median_steps=dict(baseline=median([a["steps"] for _, a, _ in pairs]) if pairs else None,
                          elapsed_reference=median([b["steps"] for _, _, b in pairs]) if pairs else None),
        median_wall_time_s=dict(
            baseline=median([a["timings_s"]["total"] for _, a, _ in pairs]) if pairs else None,
            elapsed_reference=median([b["timings_s"]["total"] for _, _, b in pairs]) if pairs else None),
        archived_wsl_baseline=dict(
            cases=sum(key(c) in archived for c, _, _ in pairs),
            same_outcome=sum(archived[key(c)]["official_success"] == a["official_success"]
                             for c, a, _ in pairs if key(c) in archived),
            successes=sum(archived[key(c)]["official_success"] for c, _, _ in pairs
                          if key(c) in archived)),
        cases=[dict(case=label(c), baseline_success=a["official_success"],
                    elapsed_reference_success=b["official_success"], baseline_steps=a["steps"],
                    elapsed_reference_steps=b["steps"], elapsed_reference_failure_phase=b.get("failure_phase"),
                    elapsed_reference_reason=b["reason"],
                    exhausted_steps=b.get("reference_alignment", {}).get("exhausted_steps"))
               for c, a, b in pairs])
    (OUTPUT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    header = None
    with (OUTPUT / "ledger.csv").open("w", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            path = OUTPUT / "cases" / label(case) / "ledger.csv"
            if path.is_file():
                lines = path.read_text(encoding="utf-8").splitlines()
                if header is None:
                    header = lines[0]
                    stream.write(header + "\n")
                stream.writelines(line + "\n" for line in lines[1:])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=1, help="first 1-based case ordinal")
    parser.add_argument("--last", type=int, default=45, help="last 1-based case ordinal")
    parser.add_argument("--scratch", type=Path, default=REPO / "outputs/elapsed-reference-work")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if not args.compare_only:
        for ordinal in range(args.first, args.last + 1):
            run_case(ordinal, cases[ordinal - 1], args.scratch)
    result = compare(cases)
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()
