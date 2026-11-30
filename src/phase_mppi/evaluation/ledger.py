"""Paired-evaluation ledger: configuration, frozen case list, trial records and summaries.

Portable (no simulator imports). ``runner.py`` produces the records in a live
simulator; everything here reads, checks, aggregates and compares them, so ledgers
from any method or machine can be compared without extra scripts.
"""

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from phase_mppi.common.contracts import CaseKey
from phase_mppi.environment.variants import NOMINAL, VariantSpec

REPO = Path(__file__).resolve().parents[3]
DEFAULT_PATH = REPO / "configs/evaluation/evaluation.json"
SCHEMA_VERSION = 1

# A valid completed trial either succeeds or fails. Everything else is not a policy
# outcome and never enters a success-rate denominator.
COMPLETED = ("success", "failure")
STATUSES = COMPLETED + ("invalid_case", "unsupported_case", "skipped", "setup_error",
                        "runtime_error")
END_REASONS = ("success", "episode_cap", "terminated", "truncated", "method_stopped")
TIMINGS = ("reset", "inference", "fsm", "map", "planning", "simulation", "total")
COUNTERS = ("candidates", "simulated_steps", "fallbacks", "violations")
# Fields that must agree when the same ledger is reproduced.
OUTCOME_FIELDS = ("status", "reason", "official_success", "steps", "end_reason",
                  "reset_hash", "final_state_hash")


@dataclass(frozen=True)
class EvaluationConfig:
    variant_manifest: str
    nominal_run_id: str
    episode_cap: int
    reset_match_tolerance: float
    allow_provisional_references: bool
    config_sha256: str

    def to_dict(self):
        return dict(variant_manifest=self.variant_manifest, nominal_run_id=self.nominal_run_id,
                    episode_cap=self.episode_cap,
                    reset_match_tolerance=self.reset_match_tolerance,
                    allow_provisional_references=self.allow_provisional_references,
                    config_sha256=self.config_sha256)


def load_evaluation_config(path=None):
    path = Path(path or DEFAULT_PATH)
    raw = path.read_bytes()
    data = json.loads(raw)
    if data.get("schema_version") != 1 or data.get("kind") != "paired_evaluation":
        raise ValueError("unsupported evaluation configuration schema")
    p = {k: v["value"] for k, v in data["parameters"].items()}
    missing = set(EvaluationConfig.__dataclass_fields__) - set(p) - {"config_sha256"}
    if missing:
        raise ValueError(f"evaluation configuration lacks {sorted(missing)}")
    cap = p["episode_cap"]
    if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= 1000:
        raise ValueError("episode_cap must be an integer in [1, 1000] (robosuite horizon)")
    tol = p["reset_match_tolerance"]
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 < tol <= 1e-7:
        raise ValueError("reset_match_tolerance must be positive and at most 1e-7")
    if not isinstance(p["allow_provisional_references"], bool):
        raise ValueError("allow_provisional_references must be a boolean")
    run_id = p["nominal_run_id"]
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id:
        raise ValueError("nominal_run_id must be a single directory name")
    return EvaluationConfig(variant_manifest=str(p["variant_manifest"]), nominal_run_id=run_id,
                            episode_cap=cap, reset_match_tolerance=float(tol),
                            allow_provisional_references=p["allow_provisional_references"],
                            config_sha256=hashlib.sha256(raw).hexdigest())


def case_key(case):
    """Hashable key for a CaseKey or its dict."""
    if isinstance(case, CaseKey):
        case = case.to_dict()
    return (case["suite"], case["task_id"], case["init_state_idx"], case["seed"],
            case["variant_id"])


class VariantManifest:
    """A frozen variant manifest, checked against the SHA-256 its summary recorded."""

    def __init__(self, directory):
        directory = Path(directory)
        if not directory.is_absolute():
            directory = REPO / directory
        raw = (directory / "manifest.jsonl").read_bytes()
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if summary.get("manifest_sha256") != self.sha256:
            raise ValueError(f"{directory.name}: manifest.jsonl does not match its summary")
        self.directory, self.name = directory, directory.name
        self.variant_config_sha256 = summary["variant_config_sha256"]
        self.rows = {}
        for line in raw.decode("utf-8").splitlines():
            row = json.loads(line)
            key = case_key(row["case"])
            if key in self.rows:
                raise ValueError(f"duplicate case in manifest: {key}")
            self.rows[key] = row

    def row(self, case):
        return self.rows.get(case_key(case))

    def cases(self, tasks=None, inits=None, seed=None, variants="all"):
        """CaseKeys in manifest order. ``variants``: 'all', 'nominal', 'valid' or a list of IDs."""
        selected = []
        for row in self.rows.values():
            case = CaseKey(**row["case"])
            if ((tasks is not None and case.task_id not in tasks)
                    or (inits is not None and case.init_state_idx not in inits)
                    or (seed is not None and case.seed != seed)):
                continue
            if variants == "nominal" and case.variant_id != NOMINAL:
                continue
            if variants == "valid" and row["status"] != "valid":
                continue
            if not isinstance(variants, str) and case.variant_id not in variants:
                continue
            selected.append(case)
        return selected

    def identity(self):
        return dict(name=self.name, manifest_sha256=self.sha256,
                    variant_config_sha256=self.variant_config_sha256)


def evaluation_cases(manifest, config, selection):
    """Resolve the same evaluation order for the runner and comparison."""
    if "explicit_cases" in selection:
        cases = [CaseKey(**case) for case in selection["explicit_cases"]]
        keys = [case_key(case) for case in cases]
        if len(set(keys)) != len(keys) or any(key not in manifest.rows for key in keys):
            raise ValueError("explicit cases must be unique and belong to the frozen manifest")
        return cases
    variants = selection["variants"]
    mode = variants[0] if len(variants) == 1 else None
    cases = manifest.cases(tasks=set(selection["tasks"]), inits=set(selection["inits"]),
                           seed=selection["seed"],
                           variants="valid" if mode == "eligible" else
                           mode if mode in ("all", "valid", "nominal") else variants)
    if mode == "eligible":
        from phase_mppi.phases.guards import load_profile

        index_path = REPO / "data/manifests" / config.nominal_run_id / "reference_index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        verified = {case_key(entry["case"])[:-1] for entry in index["references"]
                    if entry["validation_status"] == "verified"}
        supported = {task: load_profile(task).supported for task in {case.task_id for case in cases}}
        cases = [case for case in cases if case.variant_id != NOMINAL and supported[case.task_id]
                 and case_key(case)[:-1] in verified]
    return cases


def case_fields(case):
    """Variant columns shared by every record of the case."""
    spec = VariantSpec.parse(case.variant_id)
    return dict(case=case.to_dict(), variant_id=case.variant_id,
                family=spec.family if spec else NOMINAL, axis=spec.axis if spec else None,
                shift_m=spec.shift_m if spec else 0.0)


def new_record(method, case, episode_cap, **values):
    """A complete record with every schema field; ``values`` override the defaults."""
    record = dict(
        schema_version=SCHEMA_VERSION, method=method, **case_fields(case),
        status=None, reason=None, official_success=None, steps=0, episode_cap=episode_cap,
        end_reason=None, failure_phase=None, manifest_status=None, manifest_reset_hash=None,
        reset_hash=None, reset_match=None, final_state_hash=None, method_case=None,
        planning=None, timings_s={k: 0.0 for k in TIMINGS},
        counters={k: 0 for k in COUNTERS}, error=None)
    unknown = set(values) - set(record)
    if unknown:
        raise ValueError(f"unknown ledger fields: {sorted(unknown)}")
    record.update(values)
    return record


def check_record(record):
    """Reject records that would silently corrupt a denominator."""
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported ledger schema")
    status = record["status"]
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    CaseKey(**record["case"])
    if status in COMPLETED:
        if record["official_success"] is not (status == "success"):
            raise ValueError("a completed trial's status must equal its official success")
        if record["end_reason"] not in END_REASONS:
            raise ValueError("a completed trial needs an end reason")
        if (status == "success") != (record["end_reason"] == "success"):
            raise ValueError("only a successful trial may end with success")
        if not 0 <= record["steps"] <= record["episode_cap"]:
            raise ValueError("steps must lie within the episode cap")
    else:
        if record["official_success"] is not None:
            raise ValueError("a case that did not complete has no success value")
        if not record["reason"]:
            raise ValueError(f"status {status} needs a reason")
    return record


def write_jsonl(path, records):
    with Path(path).open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(check_record(record), sort_keys=True) + "\n")


def read_jsonl(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [check_record(json.loads(line)) for line in lines if line.strip()]


CSV_COLUMNS = ("method", "task_id", "init_state_idx", "seed", "variant_id", "family", "axis",
               "shift_m", "status", "reason", "official_success", "steps", "end_reason",
               "failure_phase", "reset_match") + tuple(f"{k}_s" for k in TIMINGS) + COUNTERS


def write_csv(path, records):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            row = {k: r[k] for k in CSV_COLUMNS if k in r}
            row.update({k: r["case"][k] for k in ("task_id", "init_state_idx", "seed")})
            row.update({f"{k}_s": round(r["timings_s"][k], 6) for k in TIMINGS})
            row.update(r["counters"])
            writer.writerow(row)


def _group(records):
    counts = Counter(r["status"] for r in records)
    completed = counts["success"] + counts["failure"]
    steps = [r["steps"] for r in records if r["status"] in COMPLETED]
    return dict(cases=len(records), status_counts={s: counts[s] for s in STATUSES if counts[s]},
                valid_completed=completed, successes=counts["success"],
                success_rate=counts["success"] / completed if completed else None,
                mean_steps=sum(steps) / len(steps) if steps else None)


def _shift_label(r):
    return NOMINAL if r["variant_id"] == NOMINAL else f"{abs(r['shift_m']):.2f}"


def summarize(records):
    """Per method: pooled, per task/family/shift magnitude, plus timing and counter totals.

    The pooled ``success_rate`` weights every valid completed case equally;
    ``task_weighted_success_rate`` averages per-task rates over the tasks that have at
    least one valid completed case, so each such task counts equally.
    """
    summary = {}
    for method in sorted({r["method"] for r in records}):
        rows = [r for r in records if r["method"] == method]
        pooled = _group(rows)
        by = {}
        for name, key in (("task", lambda r: f"task{r['case']['task_id']:02d}"),
                          ("family", lambda r: r["family"]), ("shift_m", _shift_label)):
            keys = sorted({key(r) for r in rows})
            by[name] = {k: _group([r for r in rows if key(r) == k]) for k in keys}
        rates = [g["success_rate"] for g in by["task"].values() if g["success_rate"] is not None]
        pooled["task_weighted_success_rate"] = sum(rates) / len(rates) if rates else None
        pooled["tasks_with_completed_cases"] = len(rates)
        summary[method] = dict(
            pooled=pooled, by_task=by["task"], by_family=by["family"], by_shift=by["shift_m"],
            reasons=dict(Counter(r["reason"] for r in rows
                                 if r["status"] not in COMPLETED).most_common()),
            timings_s={k: sum(r["timings_s"][k] for r in rows) for k in TIMINGS},
            counters={k: sum(r["counters"][k] for r in rows) for k in COUNTERS},
            weighting=dict(success_rate="every valid completed case equally",
                           task_weighted_success_rate="every task with a completed case equally"))
    return summary


def paired(records, method_a, method_b):
    """Compare two methods on the cases both completed validly (same CaseKey)."""
    by = {}
    for r in records:
        if r["method"] in (method_a, method_b):
            key = case_key(r["case"])
            slot = by.setdefault(key, {})
            if r["method"] in slot:
                raise ValueError(f"{r['method']} has two records for {key}")
            slot[r["method"]] = r
    table = Counter()
    excluded = Counter()
    for key, pair in by.items():
        if len(pair) < 2:
            excluded["missing_record"] += 1
            continue
        a, b = pair[method_a], pair[method_b]
        if a["status"] not in COMPLETED or b["status"] not in COMPLETED:
            excluded[f"{a['status']}|{b['status']}"] += 1
            continue
        table[("both" if a["official_success"] and b["official_success"] else
               "only_" + method_a if a["official_success"] else
               "only_" + method_b if b["official_success"] else "neither")] += 1
    pairs = sum(table.values())
    return dict(methods=[method_a, method_b], paired_cases=pairs,
                outcomes={k: table[k] for k in ("both", f"only_{method_a}",
                                                f"only_{method_b}", "neither")},
                success_rate={m: (table["both"] + table[f"only_{m}"]) / pairs if pairs else None
                              for m in (method_a, method_b)},
                excluded=dict(excluded))


def compare_ledgers(first, second):
    """Differences between two runs of the same cases; an empty list means reproduced."""
    a = {(r["method"], case_key(r["case"])): r for r in first}
    b = {(r["method"], case_key(r["case"])): r for r in second}
    differences = [dict(key=list(k), field="presence") for k in sorted(set(a) ^ set(b))]
    for key in sorted(set(a) & set(b)):
        for field in OUTCOME_FIELDS:
            if a[key][field] != b[key][field]:
                differences.append(dict(key=[key[0], *key[1]], field=field,
                                        first=a[key][field], second=b[key][field]))
    return differences


def finite(value):
    """JSON-safe copy: infinities and NaN become None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value
