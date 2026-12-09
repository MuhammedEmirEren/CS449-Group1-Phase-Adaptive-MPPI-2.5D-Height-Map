"""Run disjoint Gemini selector pilots, review their metrics, then freeze one measured configuration."""

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import asdict, replace

from gemini_evaluation_campaign import EXPERIMENT, FROZEN, MODEL_SOURCES, REPO, SOURCE, GeminiCampaign
from selective_evaluation_campaign import read_json, save, scoring_sources, sha
from phase_mppi.evaluation.gemini_analysis import comparison
from phase_mppi.evaluation.gemini_decision import DEV_CONFIG, METHOD, READINESS, SelectorFailure, load_selector, query
from phase_mppi.evaluation.ledger import COMPLETED, VariantManifest, case_key, read_jsonl
from phase_mppi.evaluation.selective_method import SELECTIVE_METHOD

ROOT = REPO / "outputs/benchmarks/gemini-development"
CASES = REPO / "configs/evaluation/gemini-development-cases.json"
LARGE = REPO / "data/manifests/variants/shift-15-20cm"


def validate_cases(cases):
    final = {case_key(c) for g in ("gemini-small", "gemini-large") for c in GeminiCampaign(g).cases}
    small = VariantManifest("data/manifests/variants/20261116T224228Z")
    with (LARGE / "screening.csv").open() as stream:
        valid = {(int(r["task"]), int(r["init"]), r["variant"]) for r in csv.DictReader(stream)
                 if r["status"] == "valid" and r["repeat_reset_hash_equal"] == "True" and r["selected"] == "False"}
    keys = [case_key(c) for group in cases.values() for c in group]
    if len(set(keys)) != len(keys) or final.intersection(keys):
        raise ValueError("Development cases must be unique and outside both final benchmarks")
    for c in cases["small"]:
        if small.row(c)["status"] != "valid":
            raise ValueError(f"Invalid development case: {c}")
    for c in cases["large"]:
        if c["seed"] != 0 or (c["task_id"], c["init_state_idx"], c["variant_id"]) not in valid:
            raise ValueError(f"No repeat-verified large-shift screening record: {c}")


def pilots():
    """Representation (compact JSON vs phase-specific text), query policy (entry only vs entry,
    periodic and handoff) and threshold; the model and question wording stay fixed."""
    base, _ = load_selector()
    entry_only = dict(interval_steps=0, query_at_handoff=False)
    return {"compact": replace(base, measurements="compact", representation="json", **entry_only),
            "phase-entry": replace(base, **entry_only),
            **{f"phase-{t:.1f}": replace(base, threshold=t) for t in (.3, .5, .7)}}


def ensure_json(path, content):
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"Inputs changed; do not mix experiments in {path.parent}")
    else:
        save(path, content)


def prepare_screen(cases):
    """A completed broad screen may have errors outside the selected pilot cases."""
    screen = ROOT / "large-screen"
    if not screen.exists():
        result = subprocess.run([sys.executable, str(REPO / "scripts/build_variant_manifest.py"), "--tasks",
            *map(str, sorted({c["task_id"] for c in cases})), "--inits", "0", "--shifts-m",
            *sorted({c["variant_id"].split("/")[1][1:] for c in cases}),
            "--no-rgb", "--no-figures", "--output", str(screen)], cwd=REPO)
        if result.returncode and not (result.returncode == 1 and (screen / "summary.json").is_file()
                and read_json(screen / "summary.json")["status_counts"].get("error", 0) > 0):
            result.check_returncode()
    # Checks the completed manifest hash even on resume. Never skip a selected error.
    manifest = VariantManifest(screen)
    for c in cases:
        r = manifest.row(c)
        if not r or r["status"] != "valid" or r["checks"].get("repeat_reset_hash_equal") is not True:
            raise ValueError(f"New development manifest did not verify {c}")
    protocol = read_json(REPO / "configs/evaluation/shift-15-20cm.json")
    protocol["parameters"]["variant_manifest"]["value"] = str(screen.relative_to(REPO))
    ensure_json(ROOT / "large-protocol.json", protocol)


def score(name, cases, configs, workers=8):
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("Set GEMINI_API_KEY before running a development pilot")
    work = ROOT / name
    # One unscored call with synthetic measurements. Reusing finished groups needs no call.
    if not all((work / group / "summary.json").is_file() for group in ("small", "large")):
        try:
            query(configs[name], dict(phase="MOVE_ABOVE", phase_step=0, near_handoff=False, xy_error_m=.08,
                z_above_target_m=.01, progress_window_gain_m=.02, remaining_reference_steps=20))
        except SelectorFailure as error:
            raise ValueError(f"Gemini preflight failed ({error}); no trial started. Check the key, model and quota.") from None
    ensure_json(ROOT / "pilot-runtime.json", dict(rollout_workers=workers))
    for group in ("small", "large"):
        ensure_json(work / f"{group}-cases.json", cases[group])
    ensure_json(work / "selector.json", asdict(configs[name]))
    prepare_screen(cases["large"])
    for group in ("small", "large"):
        out = work / group
        if (out / "summary.json").exists():
            continue
        subprocess.run([sys.executable, str(REPO / "scripts/evaluate_cases.py"), "--case-list", str(work / f"{group}-cases.json"),
            "--methods", SELECTIVE_METHOD, METHOD, "--gate-config", str(READINESS), "--gemini-config", str(work / "selector.json"),
            "--mppi-config", str(SOURCE / "configs/remaining-k32-h5.json"), "--rollout-workers", str(workers), "--camera-free-worker",
            "--no-rgb", "--traces", "--profile-mppi", "--output", str(out),
            *(["--config", str(ROOT / "large-protocol.json")] if group == "large" else [])], cwd=REPO, check=True)
    report, _ = evidence(name, cases)
    save(work / "comparison.json", report)
    return report


def evidence(name, cases):
    work = ROOT / name
    selector, digest = load_selector(work / "selector.json")
    sources = {p: sha(REPO / p) for p in (*scoring_sources(), *MODEL_SOURCES)}
    versions, rows = set(), []
    for group in ("small", "large"):
        directory = work / group
        run = read_json(directory / "run.json")
        expected_workers = read_json(ROOT / "pilot-runtime.json")["rollout_workers"]
        if any(run["methods"][m]["rollout_workers"] != expected_workers for m in (METHOD, SELECTIVE_METHOD)):
            raise ValueError("Development rollout worker counts differ; not a paired runtime comparison")
        current = read_jsonl(directory / "ledger.jsonl")
        expected = {(case_key(c), m) for c in cases[group] for m in (METHOD, SELECTIVE_METHOD)}
        gemini = [r["gemini"] for r in current if r["method"] == METHOD]
        if not any(g["queries"] > g["fallbacks"] for g in gemini):
            raise ValueError(f"No successful Gemini decision on the {group} development scenes")
        if (read_json(directory / "summary.json")["ledger_sha256"] != sha(directory / "ledger.jsonl")
                or len(current) != len(expected) or {(case_key(r["case"]), r["method"]) for r in current} != expected
                or any(r["status"] not in COMPLETED for r in current)
                or run["methods"][METHOD]["selector_sha256"] != digest
                or any(run["runtime"]["source_sha256"].get(p) != h for p, h in sources.items())):
            raise ValueError(f"Cannot freeze: incomplete or inconsistent {group} development trials")
        for row in current:
            if row["method"] == METHOD:
                versions.update(row["gemini"]["model_versions"])
        rows.extend(current)
    report = comparison(rows)
    if report["reset_hash_mismatches"]:
        raise ValueError("Investigate development reset mismatches before freezing")
    return report, (selector, versions, sources)


def freeze(name, cases, note):
    if not note or not note.strip():
        raise ValueError("Record why the development results justify this selection (--note)")
    reports = {}
    for candidate in pilots():
        report, _ = evidence(candidate, cases)
        reports[candidate] = report["all_cases"]
    _, (selector, versions, sources) = evidence(name, cases)
    if versions != {selector.model}:
        raise ValueError("Cannot freeze: selected trials must have successful replies from the configured model")
    if EXPERIMENT.exists():
        raise ValueError("A Gemini archive already exists; never overwrite a frozen experiment")
    EXPERIMENT.mkdir(parents=True, exist_ok=False)
    save(FROZEN, asdict(selector))
    save(EXPERIMENT / "development.json", dict(selected=name, rationale=note, cases=cases, pilot_metrics=reports,
        pilot_selectors={n: read_json(ROOT / n / "selector.json") for n in reports},
        runtime=read_json(ROOT / "pilot-runtime.json"), source_sha256=sources, selector_sha256=sha(FROZEN)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run", choices=pilots())
    modes.add_argument("--freeze", choices=pilots())
    parser.add_argument("--note")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=None,
                        help="development only; first run pins the worker count for all pilots (default: 8)")
    args = parser.parse_args()
    cases = read_json(CASES)
    validate_cases(cases)
    if args.run:
        runtime = ROOT / "pilot-runtime.json"
        workers = args.workers or (read_json(runtime)["rollout_workers"] if runtime.is_file() else 8)
        print(json.dumps(score(args.run, cases, pilots(), workers)["all_cases"], indent=2))
    elif args.freeze:
        freeze(args.freeze, cases, args.note)
    else:
        print(json.dumps(dict(disjoint_cases=cases, pilots=list(pilots()), config=str(DEV_CONFIG)), indent=2))