"""Pair Colab and local LIBERO run directories offline, with manifest and ledger checks."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from phase_mppi.evaluation.ledger import (  # noqa: E402
    COMPLETED, VariantManifest, case_key, evaluation_cases, load_evaluation_config, paired, read_jsonl, summarize,
    write_csv, write_jsonl,
)


def video_examples(records, limit=2):
    """Choose matched examples for illustration after counting all outcomes."""
    by_case = {}
    for row in records:
        by_case.setdefault(case_key(row["case"]), {})[row["method"]] = row
    matches = []
    for key, methods in by_case.items():
        proposed = methods.get("phase_adaptive_mppi", {})
        fresh = methods.get("fresh_vla", {})
        replay = methods.get("nominal_replay", {})
        if (proposed.get("status") == "success" and fresh.get("status") == "failure"
                and replay.get("status") in COMPLETED):
            matches.append((replay["status"] != "failure", key, methods))
    return [dict(case=methods["fresh_vla"]["case"],
                 outcomes={name: row["status"] for name, row in methods.items()})
            for _, _, methods in sorted(matches)[:limit]]


def combine(run_dirs, config, manifest, *, allow_provisional=False, allow_parallel_worker_changes=False,
            matched_cases=None, mppi_config_by_case=None, mppi_reruns=None):
    """Keep all outcomes; refuse duplicates, partial shards, and incompatible runs."""
    merged, methods, inputs = {}, {}, []
    mppi_settings = {}
    replaced = set()
    protocol = ("nominal_run_id", "episode_cap", "reset_match_tolerance")
    if mppi_reruns and mppi_config_by_case is None:
        raise ValueError("Replacing MPPI results requires the original configuration plan")
    sources = [(Path(directory), None) for directory in run_dirs]
    sources.extend((Path(directory), digest) for directory, digest in (mppi_reruns or {}).items())
    for directory, rerun_digest in sources:
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        ledger_path = directory / "ledger.jsonl"
        digest = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
        if not summary.get("finished_utc") or summary.get("ledger_sha256", digest) != digest:
            raise ValueError(f"{directory}: run incomplete or ledger checksum differs")
        if run["manifest"] != manifest.identity() or any(
                run["config"].get(key) != getattr(config, key) for key in protocol):
            raise ValueError(f"{directory}: different frozen manifest or evaluation protocol")
        selection = run["selection"]
        cases = evaluation_cases(manifest, config, selection)
        expected = {(name, case_key(case)) for name in run["methods"] for case in cases}
        if rerun_digest is not None and "phase_adaptive_mppi" not in run["methods"]:
            raise ValueError(f"{directory}: rerun must contain MPPI results")
        if (not expected or len(cases) != selection["cases"]
                or selection.get("case_keys", [case.to_dict() for case in cases]) !=
                [case.to_dict() for case in cases]):
            raise ValueError(f"{directory}: invalid or empty run selection")
        workers = settings = None
        for name, identity in run["methods"].items():
            if (allow_parallel_worker_changes and name == "phase_adaptive_mppi"
                    and identity.get("backend") == "mujoco" and identity.get("camera_free_worker") is True
                    and identity.get("rollout_workers") in (4, 8)):
                # Candidate chunks use the same snapshots, RNG, and output order.
                # The execution setting remains part of the shard's timing provenance.
                workers = identity["rollout_workers"]
                identity = {key: value for key, value in identity.items() if key != "rollout_workers"}
            if mppi_config_by_case is not None and name == "phase_adaptive_mppi":
                settings = {key: identity[key] for key in ("samples", "horizon", "controller_config_sha256")}
                digest = settings["controller_config_sha256"]
                for case in cases:
                    key = case_key(case)
                    expected_digest = rerun_digest if rerun_digest is not None else mppi_config_by_case.get(key)
                    if expected_digest != digest:
                        raise ValueError(f"{directory}: MPPI settings differ from the case plan")
                    mppi_settings[key] = settings
                identity = {key: value for key, value in identity.items() if key not in settings}
            if name in methods and methods[name] != identity:
                raise ValueError(f"{directory}: method {name} changed between shards")
            methods[name] = identity
        accepted = set()
        for row in read_jsonl(ledger_path):
            key = (row["method"], case_key(row["case"]))
            case = row["case"]
            if allow_provisional and (case["task_id"], case["init_state_idx"], case["seed"]) != (5, 2, 0):
                raise ValueError(f"{directory}: provisional comparison is reserved for Task 5 init 2 seed 0")
            if key in accepted or (rerun_digest is None and key in merged):
                raise ValueError(f"{directory}: duplicate method/case {key}")
            if key not in expected:
                raise ValueError(f"{directory}: unexpected method/case {key}")
            frozen = manifest.rows[key[1]]
            if (row["episode_cap"] != config.episode_cap or row["manifest_status"] != frozen["status"]
                    or row["manifest_reset_hash"] != frozen.get("reset_hash")):
                raise ValueError(f"{directory}: ledger row does not match the protocol: {key}")
            if row["status"] in COMPLETED:
                if (frozen["status"] != "valid" or row["reset_match"] not in ("hash", "poses")
                        or not row["reset_hash"] or (row["reset_match"] == "hash"
                            and row["reset_hash"] != frozen.get("reset_hash"))):
                    raise ValueError(f"{directory}: completed trial lacks a matched reset: {key}")
                if ((row["method_case"] or {}).get("validation_status") == "provisional"
                        and not allow_provisional):
                    raise ValueError(f"{directory}: provisional trial belongs in a separate development run")
            if rerun_digest is None:
                merged[key] = row
            elif key not in merged:
                raise ValueError(f"{directory}: rerun lacks an original result for {key}")
            elif row["method"] == "phase_adaptive_mppi":
                if key in replaced or row["status"] not in COMPLETED:
                    raise ValueError(f"{directory}: duplicate or incomplete MPPI rerun for {key}")
                merged[key] = row
                replaced.add(key)
            accepted.add(key)
        if accepted != expected:
            raise ValueError(f"{directory}: missing {len(expected - accepted)} trial rows; use complete shards")
        inputs.append(dict(directory=str(directory), ledger_sha256=digest,
                           checksum_recorded="ledger_sha256" in summary, runtime=run["runtime"],
                           selection=selection))
        if workers is not None:
            inputs[-1]["rollout_workers"] = workers
        if settings is not None:
            inputs[-1]["mppi_settings"] = settings
        if rerun_digest is not None:
            inputs[-1]["replaces"] = "phase_adaptive_mppi"
    if len(methods) < 2:
        raise ValueError("a comparison needs at least two different methods")
    if matched_cases is not None:
        expected = {(method, case_key(case)) for method in methods for case in matched_cases}
        if not expected or expected - merged.keys():
            raise ValueError("Each method must cover the selected matched cases.")
        merged = {key: merged[key] for key in expected}
    rows = [merged[key] for key in sorted(merged)]
    method_pairs = list(itertools.combinations(sorted(methods), 2))

    def pairs_for(selected):
        return [paired(selected, a, b) for a, b in method_pairs]

    def grouped(key):
        groups = {}
        for row in rows:
            groups.setdefault(key(row), []).append(row)
        return {label: pairs_for(groups[label]) for label in sorted(groups)}

    report = dict(schema_version=1, manifest=manifest.identity(),
                  method_identities=methods, inputs=inputs, methods=summarize(rows),
                  paired=pairs_for(rows), paired_by_task=grouped(lambda r: f"task{r['case']['task_id']:02d}"),
                  paired_by_shift=grouped(lambda r: "nominal" if r["variant_id"] == "nominal"
                                          else f"{abs(r['shift_m']):.2f}"),
                  timing_note="Wall times are machine-specific; do not treat Colab versus local as a speed comparison.")
    if len({item["rollout_workers"] for item in inputs if "rollout_workers" in item}) > 1:
        report["timing_note"] += " Local shard timings also depend on the recorded rollout worker count."
    if mppi_settings:
        cohorts = {}
        for row in rows:
            key = case_key(row["case"])
            settings = mppi_settings[key]
            group = cohorts.setdefault(settings["controller_config_sha256"], (settings, []))
            group[1].append(row)
        report["mppi_configurations"] = [dict(settings=settings, methods=summarize(subset), paired=pairs_for(subset))
                                         for settings, subset in cohorts.values()]
        if len(cohorts) > 1:
            report["configuration_note"] = "Pooled counts describe a mixed-budget run. Use the configuration cohorts for settings-specific comparisons."
    return rows, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed run directories (shards may be separate)")
    parser.add_argument("--config", type=Path, help="same protocol used by evaluate_cases.py")
    parser.add_argument("--frozen-cases", type=Path,
                        help="require every method to cover this exported case list")
    parser.add_argument("--output", required=True, type=Path, help="new comparison directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output directory exists: {args.output}")
    try:
        config = load_evaluation_config(args.config)
        rows, report = combine(args.runs, config, VariantManifest(config.variant_manifest))
        if args.frozen_cases:
            frozen = json.loads(args.frozen_cases.read_text(encoding="utf-8"))
            if frozen["manifest"] != report["manifest"]:
                raise ValueError("frozen case list belongs to a different manifest")
            expected = {case_key(case) for case in frozen["cases"]}
            for method in report["methods"]:
                actual = {case_key(row["case"]) for row in rows if row["method"] == method}
                if actual != expected:
                    raise ValueError(f"{method}: {len(expected - actual)} missing and "
                                     f"{len(actual - expected)} extra frozen cases")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "ledger.jsonl", rows)
    write_csv(args.output / "ledger.csv", rows)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
    (args.output / "examples.json").write_text(json.dumps(video_examples(rows), indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps(report["paired"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
