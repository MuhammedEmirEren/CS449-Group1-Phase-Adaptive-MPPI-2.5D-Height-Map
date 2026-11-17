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
    COMPLETED, VariantManifest, case_key, load_evaluation_config, paired, read_jsonl, summarize,
    write_csv, write_jsonl,
)


def combine(run_dirs, config, manifest):
    """Keep all outcomes; refuse duplicates, partial shards, and incompatible runs."""
    merged, methods, inputs = {}, {}, []
    protocol = ("nominal_run_id", "episode_cap", "reset_match_tolerance")
    for directory in map(Path, run_dirs):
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
        variants = selection["variants"]
        if len(variants) == 1 and variants[0] in ("all", "valid", "nominal"):
            variants = variants[0]
        cases = manifest.cases(tasks=set(selection["tasks"]), inits=set(selection["inits"]),
                               seed=selection["seed"], variants=variants)
        expected = {(name, case_key(case)) for name in run["methods"] for case in cases}
        if not expected or len(cases) != selection["cases"]:
            raise ValueError(f"{directory}: invalid or empty run selection")
        for name, identity in run["methods"].items():
            if name in methods and methods[name] != identity:
                raise ValueError(f"{directory}: method {name} changed between shards")
            methods[name] = identity
        accepted = set()
        for row in read_jsonl(ledger_path):
            key = (row["method"], case_key(row["case"]))
            if key in merged or key in accepted:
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
                if (row["method_case"] or {}).get("validation_status") == "provisional":
                    raise ValueError(f"{directory}: provisional trial belongs in a separate development run")
            merged[key] = row
            accepted.add(key)
        if accepted != expected:
            raise ValueError(f"{directory}: missing {len(expected - accepted)} trial rows; use complete shards")
        inputs.append(dict(directory=str(directory), ledger_sha256=digest,
                           checksum_recorded="ledger_sha256" in summary, runtime=run["runtime"],
                           selection=selection))
    if len(methods) < 2:
        raise ValueError("a comparison needs at least two different methods")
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
    return rows, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed run directories (shards may be separate)")
    parser.add_argument("--config", type=Path, help="same protocol used by evaluate_cases.py")
    parser.add_argument("--output", required=True, type=Path, help="new comparison directory")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"output directory exists: {args.output}")
    try:
        config = load_evaluation_config(args.config)
        rows, report = combine(args.runs, config, VariantManifest(config.variant_manifest))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    write_jsonl(args.output / "ledger.jsonl", rows)
    write_csv(args.output / "ledger.csv", rows)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                 encoding="utf-8")
    print(json.dumps(report["paired"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
