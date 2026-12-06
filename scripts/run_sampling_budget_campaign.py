"""Run Experiment 3 (sampling-budget comparison) on the 45 frozen hard cases.

Full-space and original phase-adaptive MPPI run with K = 4, 8, 16 and 32 sampled
candidate sequences and H = 5. The four configs in ``configs/mppi`` differ only in
``samples``. Each (case, K) pair runs both methods in one ``evaluate_cases.py``
process, so the two methods share the reset hash, simulator, workers and seed.
Cases run in order and every budget of a case runs before the next case, so a
partial campaign still covers all budgets. Finished runs are skipped, so an
interrupted campaign resumes.
"""

import argparse
import json
import shutil
import subprocess
import sys
from math import comb
from pathlib import Path
from statistics import median

REPO = Path(__file__).resolve().parents[1]
CASES = REPO / "configs/evaluation/full-space-hard-cases.json"
OUTPUT = REPO / "data/evaluation/libero-spatial-108-sampling-budget"
BUDGETS = (4, 8, 16, 32)
HORIZON = 5
FULL, ADAPTIVE = "full_space_mppi", "phase_adaptive_mppi"
METHODS = (FULL, ADAPTIVE)
SETTINGS = ("--rollout-workers", "8", "--camera-free-worker", "--no-rgb", "--traces",
            "--profile-mppi", "--allow-provisional")
# K=32 archives from earlier campaigns, used only as reproduction checks.
ARCHIVED_K32 = {
    FULL: REPO / "data/evaluation/libero-spatial-108-full-space",
    ADAPTIVE: REPO / "data/evaluation/libero-spatial-108-phase-ablation/warm-start",
}


def label(case):
    return (f"task{case['task_id']:02d}_init{case['init_state_idx']:03d}_seed{case['seed']}_"
            f"{case['variant_id'].replace('/', '_')}")


def key(case):
    return (case["task_id"], case["init_state_idx"], case["seed"], case["variant_id"])


def config_path(samples):
    return f"configs/mppi/six-axis-k{samples}-h{HORIZON}.json"


def run(ordinal, total, case, samples, scratch):
    target = OUTPUT / f"k{samples}" / "cases" / label(case)
    if (target / "summary.json").is_file():
        return
    scratch.mkdir(parents=True, exist_ok=True)
    name = f"k{samples}_{label(case)}"
    case_list = scratch / f"{label(case)}.json"
    case_list.write_text(json.dumps({"cases": [case]}), encoding="utf-8")
    work = scratch / name
    shutil.rmtree(work, ignore_errors=True)
    command = [sys.executable, "scripts/evaluate_cases.py", "--case-list", str(case_list),
               "--methods", *METHODS, "--mppi-config", config_path(samples), *SETTINGS,
               "--output", str(work)]
    print(f"[{ordinal:02d}/{total}] K={samples:<2} {label(case)}", flush=True)
    with (scratch / f"{name}.log").open("w", encoding="utf-8") as log:
        code = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    if not (work / "summary.json").is_file():
        print(f"  no summary (exit {code}); see {scratch / (name + '.log')}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(work), str(target))
    for line in (target / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        print(f"  {record['method']:<20} {record['status']:<8} steps={record['steps']} "
              f"reason={record['reason']} wall={record['timings_s']['total']:.0f}s", flush=True)


def records(directory, method):
    rows = {}
    for path in sorted((directory / "cases").glob("*/ledger.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["method"] == method:
                rows[key(row["case"] | {"variant_id": row["variant_id"]})] = row
    return rows


def mcnemar(only_a, only_b):
    """Exact two-sided McNemar p-value from the discordant pair counts."""
    n = only_a + only_b
    if not n:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def method_summary(rows):
    steps = [row["steps"] for row in rows]
    candidates = [row["counters"].get("candidates", 0) for row in rows]
    simulated = [row["counters"].get("simulated_steps", 0) for row in rows]
    failures = {}
    for row in rows:
        if not row["official_success"]:
            reason = f"{row.get('failure_phase')}:{row['reason']}"
            failures[reason] = failures.get(reason, 0) + 1
    return dict(
        successes=sum(row["official_success"] for row in rows),
        median_steps=median(steps), median_wall_time_s=median(row["timings_s"]["total"] for row in rows),
        median_planning_time_s=median(row["timings_s"].get("planning", 0.0) for row in rows),
        median_candidate_sequences=median(candidates),
        median_simulated_steps=median(simulated),
        candidate_sequences_per_step=sum(candidates) / sum(steps),
        failures=dict(sorted(failures.items())))


def budget(samples, cases):
    directory = OUTPUT / f"k{samples}"
    full, adaptive = records(directory, FULL), records(directory, ADAPTIVE)
    pairs, mismatched = [], []
    for case in cases:
        a, b = full.get(key(case)), adaptive.get(key(case))
        if a is None or b is None:
            continue
        if a["reset_hash"] != b["reset_hash"]:
            mismatched.append(label(case))
            continue
        pairs.append((case, a, b))
    if not pairs:
        return dict(samples=samples, paired_cases=0)
    outcomes = {}
    for _, a, b in pairs:
        pair = f"full={a['official_success']}, adaptive={b['official_success']}"
        outcomes[pair] = outcomes.get(pair, 0) + 1
    only_full = sum(a["official_success"] and not b["official_success"] for _, a, b in pairs)
    only_adaptive = sum(b["official_success"] and not a["official_success"] for _, a, b in pairs)
    result = dict(samples=samples, horizon=HORIZON, config=config_path(samples),
                  paired_cases=len(pairs), reset_hash_mismatches=mismatched,
                  full_space=method_summary([a for _, a, _ in pairs]),
                  phase_adaptive=method_summary([b for _, _, b in pairs]),
                  outcome_pairs=outcomes, only_full_space=only_full, only_phase_adaptive=only_adaptive,
                  mcnemar_p=mcnemar(only_full, only_adaptive),
                  cases=[dict(case=label(c), full_space_success=a["official_success"],
                              phase_adaptive_success=b["official_success"],
                              full_space_steps=a["steps"], phase_adaptive_steps=b["steps"],
                              full_space_failure=None if a["official_success"]
                              else f"{a.get('failure_phase')}:{a['reason']}",
                              phase_adaptive_failure=None if b["official_success"]
                              else f"{b.get('failure_phase')}:{b['reason']}")
                         for c, a, b in pairs])
    if samples == 32:
        checks = {}
        for method, (name, rows) in zip(METHODS, (("full_space", full), ("phase_adaptive", adaptive))):
            archived = records(ARCHIVED_K32[method], method)
            shared = [c for c in cases if key(c) in archived and key(c) in rows]
            checks[name] = dict(archive=str(ARCHIVED_K32[method].relative_to(REPO)), cases=len(shared),
                                same_outcome=sum(archived[key(c)]["official_success"]
                                                 == rows[key(c)]["official_success"] for c in shared),
                                archived_successes=sum(archived[key(c)]["official_success"] for c in shared),
                                rerun_successes=sum(rows[key(c)]["official_success"] for c in shared))
        result["archived_k32_reproduction"] = checks
    return result


def compare(cases):
    budgets = [budget(samples, cases) for samples in BUDGETS]
    result = dict(question=("Does phase-adaptive dimensionality reduction let MPPI match or beat "
                            "full-space MPPI with fewer sampled candidate sequences?"),
                  methods=list(METHODS), case_list=str(CASES.relative_to(REPO)), planned_cases=len(cases),
                  budgets=budgets)
    (OUTPUT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (OUTPUT / "ledger.csv").open("w", encoding="utf-8", newline="\n") as stream:
        header = None
        for samples in BUDGETS:
            for case in cases:
                path = OUTPUT / f"k{samples}" / "cases" / label(case) / "ledger.csv"
                if not path.is_file():
                    continue
                lines = path.read_text(encoding="utf-8").splitlines()
                if header is None:
                    header = lines[0]
                    stream.write(f"samples,{header}\n")
                stream.writelines(f"{samples},{line}\n" for line in lines[1:])
    return result


def table(result):
    lines = ["  K | full-space | phase-adaptive | McNemar p | median steps F/A | median wall s F/A"]
    for row in result["budgets"]:
        if not row["paired_cases"]:
            lines.append(f"{row['samples']:>3} | no paired cases")
            continue
        f, a, n = row["full_space"], row["phase_adaptive"], row["paired_cases"]
        lines.append(f"{row['samples']:>3} | {f['successes']:>4}/{n:<5} | {a['successes']:>8}/{n:<5} | "
                     f"{row['mcnemar_p']:>9.3f} | {f['median_steps']:>6} / {a['median_steps']:<6} | "
                     f"{f['median_wall_time_s']:>5.0f} / {a['median_wall_time_s']:.0f}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=1, help="first 1-based case ordinal")
    parser.add_argument("--last", type=int, default=45, help="last 1-based case ordinal")
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS, choices=BUDGETS)
    parser.add_argument("--scratch", type=Path, default=REPO / "outputs/sampling-budget-work")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args(argv)
    cases = json.loads(CASES.read_text(encoding="utf-8"))["cases"]
    if not args.compare_only:
        for ordinal in range(args.first, args.last + 1):
            for samples in args.budgets:
                run(ordinal, len(cases), cases[ordinal - 1], samples, args.scratch)
    print(table(compare(cases)), flush=True)


if __name__ == "__main__":
    main()
