"""Summarize verified readiness holdout pairs and plot their measured effects."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median

import numpy as np

BASELINE = "phase_adaptive_mppi"
SELECTIVE = "selective_phase_adaptive_mppi"
NAMES = (BASELINE, SELECTIVE)
METHOD_LABELS = ("Existing MPPI", "Readiness MPPI")
COHORTS = {"small": 20, "large": 8}
MOTION = ("MOVE_ABOVE", "APPROACH", "LIFT", "TRANSPORT", "PLACE")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def measure(values):
    if not values:
        return None
    return dict(count=len(values), mean=mean(values), median=median(values), total=sum(values))


def case_key(case):
    return tuple(case[k] for k in ("suite", "task_id", "init_state_idx", "seed", "variant_id"))


def phase_occurrences(entry):
    diag = entry["record"].get("selective", {}).get("phases", [])
    occurrences = []
    indices = Counter()
    for ordinal, (name, group) in enumerate(groupby(entry["steps"], key=lambda s: s["phase"])):
        steps = list(group)
        indices[name] += 1
        end = steps[-1]["step"] + int(steps[-1]["executed"])
        result = dict(
            phase=name, ordinal=indices[name], start_step=steps[0]["step"], end_step=end,
            wall_s=sum(s["decision_wall_s"] + s.get("execution_wall_s", 0.0) for s in steps),
            planning_s=sum(s["timings_s"].get("planning", 0.0) for s in steps),
            maps_s=sum(s["timings_s"].get("map", 0.0) for s in steps),
            candidates=sum(s["candidate_sequences"] for s in steps),
            hypothetical_steps=sum(s["candidate_simulated_steps"] for s in steps),
            first=steps[0], last=steps[-1])
        if diag:
            row = diag[ordinal]
            if (row["phase"], row["start_step"], row["end_step"]) != (name, steps[0]["step"], end):
                raise ValueError("Phase checkpoint and step observations disagree")
            result["gate"] = row
        occurrences.append(result)
    if diag and len(diag) != len(occurrences):
        raise ValueError("Missing selective phase records")
    for i, phase in enumerate(occurrences):
        phase["recovery"] = i + 1 < len(occurrences) and occurrences[i + 1]["phase"] == "RECOVER"
        phase["failure"] = i + 1 == len(occurrences) and entry["record"]["status"] == "failure"
    return occurrences


def load_pairs(root):
    pairs = []
    protocol = None
    for cohort, n in COHORTS.items():
        folder = root / cohort
        run, summary = read(folder / "run.json"), read(folder / "summary.json")
        settings = (run["methods"], run["artifacts"], run["config"]["episode_cap"],
                    run["runtime"]["platform"], run["runtime"]["packages"])
        if protocol is not None and settings != protocol:
            raise ValueError(f"{cohort} changed evaluation settings")
        protocol = settings
        if set(run["methods"]) != set(NAMES) or any(
            (method["samples"], method["horizon"], method["rollout_workers"]) != (32, 5, 8)
            for method in run["methods"].values()
        ):
            raise ValueError(f"{cohort} changed the selected methods or budgets")
        ledger = (folder / "ledger.jsonl").read_bytes()
        if len(run["cases"]) != n or hashlib.sha256(ledger).hexdigest() != summary["ledger_sha256"]:
            raise ValueError(f"{cohort} ledger is incomplete or inconsistent")
        ledger_rows = [json.loads(line) for line in ledger.splitlines()]
        ledger_index = {(case_key(row["case"]), row["method"]): row for row in ledger_rows}
        if len(ledger_rows) != 2 * n or len(ledger_index) != 2 * n:
            raise ValueError(f"{cohort} ledger has missing or duplicate trials")
        checkpoints = sorted((folder / "checkpoints").glob("*.json"))
        if len(checkpoints) != 2 * n:
            raise ValueError(f"{cohort} expected {2*n} checkpoints")
        by_case = defaultdict(dict)
        for path in checkpoints:
            data = read(path)
            trace, steps = (folder / data[k] for k in ("trace", "steps"))
            for file, field in ((trace, "trace_sha256"), (steps, "steps_sha256")):
                if hashlib.sha256(file.read_bytes()).hexdigest() != data[field]:
                    raise ValueError(f"{path} has changed artifacts")
            row = data["record"]
            key, method = case_key(row["case"]), row["method"]
            if method not in NAMES or method in by_case[key] or row["status"] not in ("success", "failure"):
                raise ValueError(f"Invalid paired row in {path}")
            if ledger_index.get((key, method)) != row:
                raise ValueError(f"Ledger and checkpoint disagree in {path}")
            entry = dict(record=row, steps=read(steps), trace=str(trace), step_file=str(steps))
            entry["phases"] = phase_occurrences(entry)
            if sum(s["executed"] for s in entry["steps"]) != row["steps"]:
                raise ValueError(f"Real step count mismatch in {path}")
            by_case[key][method] = entry
        if set(by_case) != {case_key(case) for case in run["cases"]}:
            raise ValueError(f"{cohort} frozen case membership changed")
        for case in run["cases"]:
            a, b = (by_case[case_key(case)][name] for name in NAMES)
            if not a["record"]["reset_hash"] or a["record"]["reset_hash"] != b["record"]["reset_hash"]:
                raise ValueError(f"Unmatched reset: {case}")
            pairs.append(dict(cohort=cohort, case=case, baseline=a, selective=b))
    if len({case_key(p["case"]) for p in pairs}) != len(pairs):
        raise ValueError("The cohorts overlap")
    return pairs


def values(entry):
    row = entry["record"]
    gate = row.get("selective", {})
    candidates = sum(p["candidates"] for p in entry["phases"])
    sampling = sum(bool(s["candidate_sequences"]) and s["executed"] for s in entry["steps"])
    result = dict(
        wall_s=row["timings_s"]["total"], planning_s=row["timings_s"]["planning"],
        map_s=row["timings_s"]["map"], real_steps=row["steps"],
        prediction_sequences=row["counters"]["candidates"],
        hypothetical_steps=row["counters"]["simulated_steps"],
        mppi_candidate_sequences=candidates,
        planning_calls=gate.get("mppi_planning_calls", row.get("mppi_planning_calls", sampling)),
        detector_predictions=gate.get("detector_rollouts", 0), detector_s=gate.get("detection_s", 0.0),
        detector_prediction_s=gate.get("detector_prediction_s", 0.0),
        eligible_phase_percent=gate.get("activated_phase_percent") if gate else (100.0 if candidates else None),
        eligible_step_percent=gate.get("mppi_step_percent") if gate else (100.0 if sampling else None))
    return dict(result, **row.get("performance", {}))


def both_succeed(pair):
    return all(pair[key]["record"]["official_success"] for key in ("baseline", "selective"))


def reduction(before, after):
    return 100 * (before - after) / before if before else None


def summarize(pairs):
    outcomes = Counter(f"{p['baseline']['record']['status']}/{p['selective']['record']['status']}" for p in pairs)
    result = dict(pairs=len(pairs), outcomes=dict(outcomes))
    paired_values = []
    for method in ("baseline", "selective"):
        raw = [values(p[method]) for p in pairs]
        successes = sum(p[method]["record"]["official_success"] for p in pairs)
        result[method] = dict(successes=successes, success_rate=successes / len(pairs) if pairs else None,
            metrics={name: measure([x[name] for x in raw if x.get(name) is not None])
                     for name in sorted({key for x in raw for key in x})})
        paired_values.append(raw)
    reductions = {}
    for metric in ("wall_s", "prediction_sequences", "mppi_candidate_sequences", "hypothetical_steps"):
        vals = [reduction(a[metric], b[metric]) for a, b in zip(*paired_values)]
        reductions[metric] = measure([v for v in vals if v is not None])
    result["paired_reduction_percent"] = reductions
    return result


def phases(pairs):
    seen = defaultdict(list)
    differences = defaultdict(list)
    for pair in pairs:
        base = {(p["phase"], p["ordinal"]): p for p in pair["baseline"]["phases"]}
        for p in pair["selective"]["phases"]:
            name = p["phase"]
            seen[name].append(p)
            if a := base.get((name, p["ordinal"])):
                differences[name].append((a["candidates"] - p["candidates"], a["wall_s"] - p["wall_s"]))
    results = {}
    for name, rows in seen.items():
        eligible = [p["gate"] for p in rows if p.get("gate", {}).get("eligible")]
        activated = [g for g in eligible if g["activation_step"] is not None]
        replay_complete = sum(g["activation_step"] is None and g["reference_steps"] > 0
                              and g["status"] in ("completed", "success") for g in eligible)
        later = sum(g["reference_steps"] > 0 for g in activated)
        diffs = differences[name]
        offset = [g["activation_step"] - g["start_step"] for g in activated]
        results[name] = dict(
            occurrences=len(rows), eligible=len(eligible), guarded_only=len(rows) - len(eligible),
            reference_only_completed=replay_complete, activated_immediately=len(activated) - later,
            activated_after_reference=later, nonactivated_incomplete=len(eligible)-len(activated)-replay_complete,
            activation_offset_steps=measure(offset),
            activation_phase_percent=measure([100 * t / max(1, g["end_step"] - g["start_step"])
                                              for t, g in zip(offset, activated)]),
            activation_reasons=dict(Counter(r for g in activated for r in g["activation_reasons"])),
            gross_candidate_slots_bypassed=32 * sum(g["reference_steps"] for g in eligible),
            detector_predictions=sum(g["detector_rollouts"] for g in eligible),
            detector_s=sum(g["detection_s"] for g in eligible),
            paired_occurrences=len(diffs), paired_net_mppi_candidates=measure([d[0] for d in diffs]),
            paired_wall_s_saved=measure([d[1] for d in diffs]),
            terminal_failures=sum(p["failure"] for p in rows),
            transitions_to_recovery=sum(p["recovery"] for p in rows),
            terminal_failure_rate=sum(p["failure"] for p in rows) / len(rows))
    return results


def grouping(pairs, key):
    buckets = defaultdict(list)
    for pair in pairs:
        buckets[key(pair)].append(pair)
    return {k: subset(v) for k, v in sorted(buckets.items())}


def subset(pairs):
    shared = [p for p in pairs if both_succeed(p)]
    return dict(all_completed=summarize(pairs), both_success=summarize(shared),
                phases_all=phases(pairs), phases_both_success=phases(shared))


def pose_difference(x, y):
    return dict(
        ee_mm=1000 * float(np.linalg.norm(np.subtract(x["ee_xyz"], y["ee_xyz"]))),
        bowl_mm=1000 * float(np.linalg.norm(np.subtract(x["bowl_pose_wxyz"][:3], y["bowl_pose_wxyz"][:3]))),
        orientation_deg=float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(
            x["ee_quat_xyzw"], y["ee_quat_xyzw"])), 0, 1)))),
        finger_mm=1000 * float(np.max(np.abs(np.subtract(x["gripper_qpos"], y["gripper_qpos"])))))


def disagreement(pair):
    a, b = (pair[key] for key in ("baseline", "selective"))
    first_action = first_pose = None
    for x, y in zip(a["steps"], b["steps"]):
        if first_action is None and x["action"] is not None and y["action"] is not None:
            delta = float(np.max(np.abs(np.subtract(x["action"], y["action"]))))
            if delta > 1e-5:
                first_action = dict(baseline=x, selective=y, max_action_delta=delta)
        if first_pose is None:
            delta = pose_difference(x, y)
            if (delta["ee_mm"] > 2 or delta["bowl_mm"] > 2
                    or delta["orientation_deg"] > 2 or delta["finger_mm"] > 3):
                first_pose = dict(baseline=x, selective=y, pose_difference=delta)
        if first_action and first_pose:
            break
    def method(entry):
        row = entry["record"]
        return dict(status=row["status"], reason=row["reason"], failure_phase=row["failure_phase"],
                    steps=row["steps"], trace=entry["trace"], step_file=entry["step_file"],
                    phases=[{k: p[k] for k in ("phase", "ordinal", "start_step", "end_step",
                                               "first", "last", "recovery", "failure")}
                            | ({"gate": p["gate"]} if "gate" in p else {})
                            for p in entry["phases"]])
    return dict(case=pair["case"], cohort=pair["cohort"], first_action_fork=first_action,
                first_measured_pose_fork=first_pose, baseline=method(a), selective=method(b))


def plots(report, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    cohorts = ("small", "large", "combined")
    cohort_labels = ("Small shift", "Large shift", "Combined")
    colors = ("#334f73", "#007f70")
    x = np.arange(len(cohorts))
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for i, name in enumerate(("baseline", "selective")):
        rows = [report[k]["all_completed"][name] for k in cohorts]
        bars = ax.bar(x + (i - .5) * .32, [100 * row["success_rate"] for row in rows],
                      .32, color=colors[i], label=METHOD_LABELS[i])
        ax.bar_label(bars, labels=[f"{row['successes']}/{row['metrics']['wall_s']['count']}"
                                  for row in rows], padding=3)
    ax.set(xticks=x, xticklabels=cohort_labels, ylabel="Native LIBERO success (%)", ylim=(0, 113))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "success.png", dpi=175)
    plt.close(fig)

    pair_rows = report["case_results"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), sharex=True, layout="constrained")
    for ax, cohort in zip(axes, COHORTS):
        rows = [r for r in pair_rows if r["cohort"] == cohort]
        times = [r["reductions"]["wall_s"] for r in rows]
        y = np.arange(len(rows))
        ax.barh(y, times, color=[colors[1] if r["both_success"] else "#8995a4" for r in rows])
        ax.axvline(0, color="#202830", lw=.9)
        ax.set(yticks=y, yticklabels=[f"T{r['case']['task_id']} {r['case']['variant_id']}" for r in rows],
               title=f"{cohort.title()} shifts", xlabel="Paired wall-time reduction (%)")
        ax.invert_yaxis()
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle("Runtime by case (green denotes shared success)")
    fig.savefig(output / "runtime.png", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("prediction_sequences", "hypothetical_steps"),
                                 ("Prediction sequences", "Hypothetical steps")):
        for i, scope in enumerate(("all_completed", "both_success")):
            reductions = [report[k][scope]["paired_reduction_percent"][metric] for k in cohorts]
            if any(item is not None for item in reductions):
                ax.bar(x + (i - .5) * .32, [item["median"] if item else np.nan for item in reductions], .32,
                       color=colors[i], label=("All pairs", "Shared successes")[i])
        ax.axhline(0, color="#202830", lw=.8)
        ax.set(xticks=x, xticklabels=cohort_labels, title=title)
    axes[0].set_ylabel("Median paired reduction (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    fig.savefig(output / "rollouts.png", dpi=175)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    for ax, cohort in zip(axes, COHORTS):
        rows = [report[cohort]["phases_all"].get(name, {}) for name in MOTION]
        bottom = np.zeros(len(MOTION))
        for field, label, color in (("activated_immediately", "MPPI at first opportunity", colors[0]),
                                    ("activated_after_reference", "MPPI after replay", "#d69131"),
                                    ("reference_only_completed", "Completed on replay", colors[1]),
                                    ("nonactivated_incomplete", "Replay incomplete", "#8995a4")):
            height = [row.get(field, 0) for row in rows]
            ax.bar(np.arange(len(MOTION)), height, bottom=bottom, color=color, label=label)
            bottom += height
        ax.set(xticks=np.arange(len(MOTION)), xticklabels=MOTION, title=f"{cohort.title()} shifts")
        ax.tick_params(axis="x", labelrotation=26, labelsize=8)
    axes[0].set_ylabel("Eligible phase occurrences")
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "phase_activation.png", dpi=175)
    plt.close(fig)


def export_tables(report, output):
    def rows_for_group(cohort, label, entries):
        for key, group in entries.items():
            for scope in ("all_completed", "both_success"):
                section = group[scope]
                reductions = section["paired_reduction_percent"]
                yield dict(cohort=cohort, group=label, value=key, scope=scope, pairs=section["pairs"],
                           baseline_successes=section["baseline"]["successes"],
                           selective_successes=section["selective"]["successes"],
                           **{metric + "_reduction_pct": stats["median"] if stats else None
                              for metric, stats in reductions.items()})

    group_rows, phase_rows = [], []
    for cohort in (*COHORTS, "combined"):
        for label in ("by_task", "by_family", "by_magnitude_m"):
            group_rows.extend(rows_for_group(cohort, label, report[cohort][label]))
        for scope in ("phases_all", "phases_both_success"):
            for phase, values in report[cohort][scope].items():
                phase_rows.append(dict(cohort=cohort, scope=scope, phase=phase, **{
                    key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                    for key, value in values.items()}))
    for filename, rows in (("groups.csv", group_rows), ("phases.csv", phase_rows)):
        with (output / filename).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pairs = load_pairs(args.campaign)
    report = {k: subset([p for p in pairs if p["cohort"] == k]) for k in COHORTS}
    report["combined"] = subset(pairs)
    for scope in (*COHORTS, "combined"):
        selected = pairs if scope == "combined" else [p for p in pairs if p["cohort"] == scope]
        report[scope].update(
            by_task=grouping(selected, lambda p: str(p["case"]["task_id"])),
            by_family=grouping(selected, lambda p: p["baseline"]["record"]["family"]),
            by_magnitude_m=grouping(selected, lambda p: f"{abs(p['baseline']['record']['shift_m']):.2f}"))
    report["case_results"] = []
    disagreements = []
    for pair in pairs:
        a, b = (pair[k] for k in ("baseline", "selective"))
        metrics_a, metrics_b = values(a), values(b)
        report["case_results"].append(dict(
            cohort=pair["cohort"], case=pair["case"], both_success=both_succeed(pair),
            baseline_status=a["record"]["status"], selective_status=b["record"]["status"],
            baseline_reason=a["record"]["reason"], selective_reason=b["record"]["reason"],
            baseline_trace=a["trace"], selective_trace=b["trace"],
            baseline_steps=a["step_file"], selective_steps=b["step_file"],
            baseline=metrics_a, selective=metrics_b, reset_hash=a["record"]["reset_hash"],
            reductions={m: reduction(metrics_a[m], metrics_b[m])
                        for m in ("wall_s", "prediction_sequences", "hypothetical_steps")}))
        if a["record"]["status"] != b["record"]["status"]:
            disagreements.append(disagreement(pair))
    report["goal_only_pickup"] = {key: phases([p for p in pairs
        if p["baseline"]["record"]["family"] == "goal_only" and (key == "combined" or p["cohort"] == key)])
        for key in (*COHORTS, "combined")}
    args.output.mkdir(parents=True)
    for name, data in (("analysis.json", report), ("disagreements.json", disagreements)):
        (args.output / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    export_tables(report, args.output)
    plots(report, args.output)


if __name__ == "__main__":
    main()
