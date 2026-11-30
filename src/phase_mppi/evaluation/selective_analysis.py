"""Controlled paired statistics for the selective-MPPI experiment."""

from collections import Counter
from statistics import mean, median

from phase_mppi.evaluation.ledger import COMPLETED, case_key
from phase_mppi.evaluation.selective_method import SELECTIVE_METHOD

BASELINE = "phase_adaptive_mppi"


def _stats(values):
    return dict(mean=mean(values), median=median(values)) if values else None


def _measurements(rows):
    reports = [row["selective"] for row in rows if "selective" in row]
    calls = [row.get("mppi_planning_calls", row.get("selective", {}).get("mppi_planning_calls"))
             for row in rows]
    profiles = [row["performance"] for row in rows if "performance" in row]
    return dict(
        episodes=len(rows), successes=sum(row["official_success"] for row in rows),
        runtime_s=_stats([row["timings_s"]["total"] for row in rows]),
        planning_s=_stats([row["timings_s"]["planning"] for row in rows]),
        map_s=_stats([row["timings_s"]["map"] for row in rows]),
        mppi_planning_calls=_stats([count for count in calls if count is not None]),
        candidate_rollouts=_stats([row["counters"]["candidates"] for row in rows]),
        simulated_steps=_stats([row["counters"]["simulated_steps"] for row in rows]),
        detector_s=_stats([report["detection_s"] for report in reports]),
        detector_prediction_s=_stats([report["detector_prediction_s"] for report in reports
                                      if "detector_prediction_s" in report]),
        performance={key: _stats([profile.get(key, 0.0) for profile in profiles])
                     for key in sorted({key for profile in profiles for key in profile})},
        detector_rollouts=_stats([report["detector_rollouts"] for report in reports]),
        mppi_candidate_rollouts=_stats([report["mppi_candidate_rollouts"] for report in reports]),
        activated_phase_percent=_stats([report["activated_phase_percent"] for report in reports
                                        if report["activated_phase_percent"] is not None]),
        mppi_step_percent=_stats([report["mppi_step_percent"] for report in reports
                                 if report["mppi_step_percent"] is not None]))


def _reduction(before, after):
    return 100 * (before - after) / before if before else None


def _paired_metrics(pairs):
    reductions, rollout_reductions, step_reductions = [], [], []
    for a, b in pairs:
        reductions.append(_reduction(a["timings_s"]["total"], b["timings_s"]["total"]))
        rollout_reductions.append(_reduction(a["counters"]["candidates"], b["counters"]["candidates"]))
        step_reductions.append(_reduction(a["counters"]["simulated_steps"], b["counters"]["simulated_steps"]))
    return dict(
        pairs=len(pairs), baseline=_measurements([a for a, _ in pairs]),
        selective=_measurements([b for _, b in pairs]),
        paired_runtime_reduction_percent=_stats([v for v in reductions if v is not None]),
        paired_candidate_reduction_percent=_stats([v for v in rollout_reductions if v is not None]),
        paired_simulated_step_reduction_percent=_stats([v for v in step_reductions if v is not None]),
        success_difference_percentage_points=100 * mean(
            int(b["official_success"]) - int(a["official_success"]) for a, b in pairs) if pairs else None)


def summarize_selective(records):
    methods = (BASELINE, SELECTIVE_METHOD)
    rows = {name: {} for name in methods}
    for row in records:
        if row["method"] in rows and row["status"] in COMPLETED:
            rows[row["method"]][case_key(row["case"])] = row
    baseline, selective = (rows[name] for name in methods)
    pairs = [(row, selective[key]) for key, row in baseline.items() if key in selective]
    both_success = [(a, b) for a, b in pairs if a["official_success"] and b["official_success"]]
    phase_counts = Counter()
    activation_counts = Counter()
    for row in selective.values():
        for phase in row.get("selective", {}).get("phases", ()):
            if phase["eligible"]:
                name = phase["phase"]
                phase_counts[name] += 1
                activation_counts[name] += phase["activation_step"] is not None
    return dict(
        all_completed={name: _measurements(list(rows[name].values())) for name in methods},
        paired_completed=_paired_metrics(pairs), paired_both_success=_paired_metrics(both_success),
        by_family={family: _paired_metrics([(a, b) for a, b in pairs if a["family"] == family])
                   for family in sorted({a["family"] for a, _ in pairs})},
        by_phase={name: dict(eligible=phase_counts[name], activated=activation_counts[name],
                             activation_percent=100 * activation_counts[name] / phase_counts[name])
                  for name in sorted(phase_counts)},
        selective_only_success=[b["case"] for a, b in pairs if b["official_success"]
                                and not a["official_success"]],
        baseline_only_success=[a["case"] for a, b in pairs if a["official_success"]
                               and not b["official_success"]])
