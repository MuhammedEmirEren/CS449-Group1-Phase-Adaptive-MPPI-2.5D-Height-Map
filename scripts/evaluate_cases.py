"""Paired benchmark on the frozen variant manifest: every method on the same cases.

Writes ledger.jsonl (one record per method x case), ledger.csv, summary.json (per
method per task/family/shift with denominators, every method pair on the cases both
completed, and the run identity) and optional agent-camera videos. With --compare,
checks that this run reproduced an earlier ledger and exits 1 if any outcome differs.
Needs LIBERO/robosuite/MuJoCo; fresh_vla also needs a policy (GPU), e.g. on Colab.

    python scripts/evaluate_cases.py --tasks 0 --output outputs/evaluation/task0
"""

import argparse
import importlib
import itertools
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

from phase_mppi.evaluation.ledger import (  # noqa: E402
    VariantManifest, check_record, compare_ledgers, finite, load_evaluation_config, paired,
    read_jsonl, summarize, write_csv,
)
from phase_mppi.evaluation.methods import FreshVLA, NominalReplay  # noqa: E402
from phase_mppi.evaluation.runner import (  # noqa: E402
    iter_evaluate, method_identities, runtime_identity,
)

SOURCES = ("src/phase_mppi/evaluation/ledger.py", "src/phase_mppi/evaluation/methods.py",
           "src/phase_mppi/evaluation/runner.py", "src/phase_mppi/environment/cases.py",
           "src/phase_mppi/environment/variants.py", "configs/evaluation/evaluation.json",
           "configs/environment/variants.json", "scripts/evaluate_cases.py")


def build_methods(names, config, args):
    methods = []
    for name in names:
        if name == "nominal_replay":
            methods.append(NominalReplay(config.nominal_run_id, allow_provisional=(
                args.allow_provisional or config.allow_provisional_references)))
        elif name == "fresh_vla":
            if not args.policy_factory:
                raise SystemExit("fresh_vla needs --policy-factory module:function")
            module, function = args.policy_factory.split(":")
            policy, identity = getattr(importlib.import_module(module), function)()
            methods.append(FreshVLA(policy, identity))
        else:
            raise SystemExit(f"unknown method {name!r}")
    return methods


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="evaluation config (default: configs/evaluation)")
    parser.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--inits", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", nargs="*", default=["all"],
                        help="'all', 'valid', 'nominal' or explicit variant IDs")
    parser.add_argument("--methods", nargs="+", default=["nominal_replay"],
                        choices=["nominal_replay", "fresh_vla"])
    parser.add_argument("--policy-factory",
                        help="module:function returning (policy, identity dict) for fresh_vla")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="let nominal replay use provisional (development-only) references")
    parser.add_argument("--videos", action="store_true", help="save agent-camera videos")
    parser.add_argument("--compare", type=Path, help="earlier ledger.jsonl this run must reproduce")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/evaluation" /
                        datetime.now().strftime("%Y%m%dT%H%M%S"))
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"output directory exists: {args.output}")
    config = load_evaluation_config(args.config)
    manifest = VariantManifest(config.variant_manifest)
    variants = args.variants[0] if (len(args.variants) == 1 and args.variants[0] in
                                    ("all", "valid", "nominal")) else args.variants
    cases = manifest.cases(tasks=set(args.tasks), inits=set(args.inits), seed=args.seed,
                           variants=variants)
    if not cases:
        raise SystemExit("no manifest case matches the selection")
    methods = build_methods(args.methods, config, args)
    args.output.mkdir(parents=True)
    identity = dict(config=config.to_dict(), manifest=manifest.identity(),
                    methods=method_identities(methods), runtime=runtime_identity(SOURCES),
                    selection=dict(tasks=args.tasks, inits=args.inits, seed=args.seed,
                                   variants=args.variants, cases=len(cases)),
                    started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (args.output / "run.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    records = []
    with (args.output / "ledger.jsonl").open("w", encoding="utf-8") as stream:
        for record in iter_evaluate(methods, cases, manifest, config=config,
                                    video_dir=args.output / "videos" if args.videos else None):
            records.append(record)
            stream.write(json.dumps(finite(check_record(record)), sort_keys=True) + "\n")
            stream.flush()
            print(f"{record['method']:>15} task{record['case']['task_id']} "
                  f"init{record['case']['init_state_idx']} {record['variant_id']:<28} "
                  f"{record['status']:<16} {record['reason'] or ''} steps={record['steps']}",
                  flush=True)
    records = read_jsonl(args.output / "ledger.jsonl")
    write_csv(args.output / "ledger.csv", records)
    summary = dict(methods=summarize(records),
                   paired=[paired(records, a, b) for a, b in
                           itertools.combinations([m.name for m in methods], 2)],
                   finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    failed = [r for r in records if r["status"] in ("setup_error", "runtime_error")]
    if args.compare:
        differences = compare_ledgers(read_jsonl(args.compare), records)
        summary["reproduction"] = dict(compared_with=str(args.compare),
                                       reproduced=not differences, differences=differences)
    (args.output / "summary.json").write_text(json.dumps(finite(summary), indent=2) + "\n",
                                              encoding="utf-8")
    for name, result in summary["methods"].items():
        print(name, json.dumps(result["pooled"]))
    if args.compare:
        print("reproduced" if summary["reproduction"]["reproduced"] else
              f"NOT reproduced: {len(summary['reproduction']['differences'])} differences")
    if failed:
        print(f"{len(failed)} setup/runtime errors; see ledger.jsonl")
    return 1 if failed or (args.compare and not summary["reproduction"]["reproduced"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
