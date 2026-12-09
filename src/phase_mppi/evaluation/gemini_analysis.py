"""Paired Gemini/rule comparisons, including API time in measured episode wall time."""

from phase_mppi.evaluation.gemini_decision import METHOD
from phase_mppi.evaluation.ledger import COMPLETED, case_key, paired, summarize
from phase_mppi.evaluation.selective_method import SELECTIVE_METHOD


def metrics(rows):
    gates = [row["selective"] for row in rows]
    api = [row["gemini"] for row in rows if row["method"] == METHOD]
    queries = sum(g["queries"] for g in api)
    failures = sum(g["fallbacks"] for g in api)
    latency = sum(g["latency_s"] for g in api)
    eligible = sum(g["eligible_phases"] for g in gates)
    active = sum(g["activated_phases"] for g in gates)
    return dict(cases=len(rows), successes=sum(row["official_success"] for row in rows),
                total_wall_s=sum(row["timings_s"]["total"] for row in rows),
                mppi_planning_s=sum(g["mppi_planning_s"] for g in gates),
                candidate_sequences=sum(g["mppi_candidate_rollouts"] for g in gates),
                hypothetical_steps=sum(row["counters"]["simulated_steps"] for row in rows),
                activated_phases=active, eligible_phases=eligible,
                activated_phase_percent=100 * active / eligible if eligible else None,
                api_queries=queries, api_latency_s=latency, mean_api_latency_s=latency / queries if queries else None,
                api_fallbacks=failures, api_fallback_rate=failures / queries if queries else None,
                rule_fallback_steps=sum(g.get("fallback_steps", 0) for g in api))


def comparison(rows, verified_resets=()):
    """Pair each Gemini trial with its archived rule-based trial.

    A case is matched when the reset hashes are equal, or when its key is in
    ``verified_resets``: the campaign checked every initial pose array against
    the archived trace within the protocol tolerance (the same check the
    earlier selective experiments used). Hash differences stay listed either way.
    """
    verified_resets = set(verified_resets)
    methods = (SELECTIVE_METHOD, METHOD)
    by_method = {m: {} for m in methods}
    for row in rows:
        lookup = by_method[row["method"]]
        key = case_key(row["case"])
        if key in lookup or row["status"] not in COMPLETED:
            raise ValueError("Duplicate or incomplete trial in Gemini comparison")
        lookup[key] = row
    old, new = (by_method[m] for m in methods)
    if new.keys() - old.keys():
        raise ValueError("Gemini case has no archived baseline")
    matched, mismatches = [], []
    for key, row in new.items():
        previous = old[key]
        if (previous["manifest_reset_hash"] != row["manifest_reset_hash"]
                or previous["method_case"]["trajectory_sha256"] != row["method_case"]["trajectory_sha256"]):
            raise ValueError(f"Different scene or nominal trajectory: {key}")
        equal = previous["reset_hash"] == row["reset_hash"] and bool(row["reset_hash"])
        if not equal:
            mismatches.append(dict(case=row["case"], baseline=previous["reset_hash"], gemini=row["reset_hash"],
                                   within_tolerance=key in verified_resets))
        if equal or key in verified_resets:
            matched.append(key)
    both = [k for k in matched if old[k]["official_success"] and new[k]["official_success"]]
    return dict(methods=summarize(rows), completed_cases=len(new), total_cases=len(old),
                reset_hash_mismatches=mismatches, matched_cases=len(matched),
                tolerance_matched_cases=sum(m["within_tolerance"] for m in mismatches),
                unmatched_resets=sum(not m["within_tolerance"] for m in mismatches),
                all_cases={m: metrics(list(by_method[m].values())) for m in methods},
                matched={m: metrics([by_method[m][k] for k in matched]) for m in methods},
                both_success={m: metrics([by_method[m][k] for k in both]) for m in methods},
                outcomes=paired([by_method[m][k] for k in matched for m in methods], *methods),
                timing_note="Historical wall times may reflect different machines or runtime conditions; not a controlled speedup.")