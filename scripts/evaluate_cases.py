"""Paired benchmark on the frozen variant manifest: every method on the same cases.

Writes ledger.jsonl (one record per method x case), ledger.csv, summary.json (per
method per task/family/shift with denominators, every method pair on the cases both
completed, and the run identity) and optional agent-camera videos. With --compare,
checks that this run reproduced an earlier ledger and exits 1 if any outcome differs.
Needs LIBERO/robosuite/MuJoCo; fresh_vla also needs a policy (GPU), e.g. on Colab.

    python scripts/evaluate_cases.py --tasks 0 --output outputs/evaluation/task0
"""

import argparse
import hashlib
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
    VariantManifest, case_key, check_record, compare_ledgers, evaluation_cases, finite, load_evaluation_config, paired,
    read_jsonl, summarize, write_csv,
)
from phase_mppi.evaluation.methods import FreshVLA, NominalReplay  # noqa: E402
from phase_mppi.evaluation.runner import (  # noqa: E402
    iter_evaluate, method_identities, open_task_env, runtime_identity,
)
from phase_mppi.controllers.simulator import MAX_CPU_WORKERS, disable_candidate_cameras  # noqa: E402
from phase_mppi.evaluation.selective_method import SELECTIVE_METHOD  # noqa: E402
from phase_mppi.evaluation.gemini_decision import DEV_CONFIG, METHOD as GEMINI_METHOD  # noqa: E402

SOURCES = ("src/phase_mppi/evaluation/ledger.py", "src/phase_mppi/evaluation/methods.py",
           "src/phase_mppi/evaluation/runner.py", "src/phase_mppi/environment/cases.py",
           "src/phase_mppi/environment/variants.py", "configs/evaluation/evaluation.json",
           "configs/environment/variants.json", "scripts/evaluate_cases.py",
           "src/phase_mppi/evaluation/traces.py")
MPPI_SOURCES = tuple(str(p.relative_to(REPO).as_posix()) for pattern in (
    "src/phase_mppi/controllers/*.py", "src/phase_mppi/phases/*.py", "src/phase_mppi/heightmaps/*.py",
) for p in sorted(REPO.glob(pattern))) + ("src/phase_mppi/evaluation/mppi_method.py",
                                        "third_party/legacy_adapters/task0_trial/state.py")
ELAPSED_REFERENCE_METHOD = "phase_adaptive_mppi_elapsed_reference"
COST_ABLATION_METHODS = ("phase_adaptive_no_heightmap", "phase_adaptive_no_nominal_cost")
MPPI_METHODS = ("phase_adaptive_mppi", "full_space_mppi", SELECTIVE_METHOD, ELAPSED_REFERENCE_METHOD,
                *COST_ABLATION_METHODS, GEMINI_METHOD)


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
        elif name in MPPI_METHODS:
            from phase_mppi.evaluation.mppi_method import (
                COST_ABLATION_METHODS as ABLATIONS, ElapsedReferencePhaseAdaptiveMPPI, FullSpaceMPPI,
                PhaseAdaptiveMPPI,
            )
            from phase_mppi.evaluation.selective_method import SelectivePhaseAdaptiveMPPI

            cls, options = PhaseAdaptiveMPPI, {}
            if name == SELECTIVE_METHOD:
                cls, options = SelectivePhaseAdaptiveMPPI, {"gate_config_path": args.gate_config}
            elif name == GEMINI_METHOD:
                from phase_mppi.evaluation.gemini_method import GeminiDecisionMPPI

                cls, options = GeminiDecisionMPPI, {"selector_path": args.gemini_config or DEV_CONFIG}
            elif name == "full_space_mppi":
                cls = FullSpaceMPPI
            elif name == ELAPSED_REFERENCE_METHOD:
                cls = ElapsedReferencePhaseAdaptiveMPPI
            elif name in ABLATIONS:
                cls = ABLATIONS[name]
            else:
                options["record_planning_calls"] = SELECTIVE_METHOD in names
            methods.append(cls(config.nominal_run_id, config_path=args.mppi_config,
                allow_provisional=args.allow_provisional or config.allow_provisional_references,
                rollout_workers=args.rollout_workers, camera_free_worker=args.camera_free_worker,
                reuse_forward=args.reuse_forward, reuse_snapshot_decoding=args.reuse_snapshot_decoding,
                cache_table_layer=args.cache_table_layer,
                profile_timing=getattr(args, "profile_mppi", False), **options))
        else:
            raise SystemExit(f"unknown method {name!r}")
    return methods


def explicit_cases(path):
    if path.suffix == ".jsonl":
        # Published ledgers can contain several methods for the same case.
        rows = read_jsonl(path)
        return list({case_key(row["case"]): row["case"] for row in rows}.values())
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="evaluation config (default: configs/evaluation)")
    parser.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--inits", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variants", nargs="*", default=["all"],
                        help="'eligible' for verified, supported, valid shifts; 'all', 'valid', 'nominal' or IDs")
    parser.add_argument("--list-cases", action="store_true", help="print the exact case list and exit")
    parser.add_argument("--case-list", type=Path, help="exact cases from JSON or a JSONL ledger")
    parser.add_argument("--methods", nargs="+", default=["nominal_replay"],
                        choices=("nominal_replay", "fresh_vla", *MPPI_METHODS))
    parser.add_argument("--mppi-config", type=Path,
                        help="shared MPPI settings; full_space_mppi requires six positive noise scales")
    parser.add_argument("--gate-config", type=Path, help="separate selective MPPI detector settings")
    parser.add_argument("--gemini-config", type=Path, help="Gemini Decision 1 selector configuration")
    parser.add_argument("--profile-mppi", action="store_true",
                        help="record timing breakdowns for the selected MPPI methods")
    parser.add_argument("--rollout-workers", type=int, choices=range(1, MAX_CPU_WORKERS + 1),
                        default=1, help="private CPU simulators for MPPI rollouts")
    parser.add_argument("--camera-free-worker", action="store_true",
                        help="skip RGB rendering inside MPPI candidate simulators")
    parser.add_argument("--no-reuse-forward", dest="reuse_forward", action="store_false",
                        help="use both stock robosuite forward passes in MPPI candidates")
    parser.add_argument("--reuse-snapshot-decoding", action=argparse.BooleanOptionalAction,
                        default=False, help="reuse decoded arrays within each camera-free worker batch")
    parser.add_argument("--cache-table-layer", action=argparse.BooleanOptionalAction,
                        default=False, help="reuse the table raster when its exact geometry matches")
    parser.add_argument("--policy-factory",
                        help="module:function returning (policy, identity dict) for fresh_vla")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="let nominal replay use provisional (development-only) references")
    parser.add_argument("--videos", action="store_true", help="save agent-camera videos")
    parser.add_argument("--no-rgb", action="store_true",
                        help="disable live camera observations for state-only benchmark methods")
    parser.add_argument("--traces", action="store_true", help="save compact state/action NPZ traces")
    parser.add_argument("--compare", type=Path, help="earlier ledger.jsonl this run must reproduce")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/evaluation" /
                        datetime.now().strftime("%Y%m%dT%H%M%S"))
    args = parser.parse_args(argv)
    if args.gate_config and SELECTIVE_METHOD not in args.methods:
        parser.error("--gate-config requires selective_phase_adaptive_mppi")
    config = load_evaluation_config(args.config)
    manifest = VariantManifest(config.variant_manifest)
    selection = dict(tasks=args.tasks, inits=args.inits, seed=args.seed, variants=args.variants)
    if args.case_list:
        selection["explicit_cases"] = explicit_cases(args.case_list)
    cases = evaluation_cases(manifest, config, selection)
    case_keys = [case.to_dict() for case in cases]
    if args.list_cases:
        print(json.dumps(dict(manifest=manifest.identity(), selection=selection, cases=case_keys), indent=2))
        return 0
    if args.output.exists():
        raise SystemExit(f"output directory exists: {args.output}")
    if args.gemini_config and GEMINI_METHOD not in args.methods:
        parser.error("--gemini-config requires gemini_decision_1")
    if GEMINI_METHOD in args.methods and not os.environ.get("GEMINI_API_KEY"):
        parser.error("Set GEMINI_API_KEY in the evaluator environment before running Gemini Decision 1")
    if not cases:
        raise SystemExit("no manifest case matches the selection")
    if len(set(args.methods)) != len(args.methods):
        parser.error("each method may be selected only once")
    if "full_space_mppi" in args.methods and args.mppi_config is None:
        parser.error("full_space_mppi requires --mppi-config with six positive noise scales")
    ablations = [name for name in args.methods if name in COST_ABLATION_METHODS]
    if ablations and (len([name for name in args.methods if name in MPPI_METHODS]) > 1
                      or args.mppi_config is None):
        # The ablation config zeroes one cost weight; other MPPI methods must not share it.
        parser.error("run one cost ablation without other MPPI methods, using its own --mppi-config")
    if args.no_rgb and (args.videos or "fresh_vla" in args.methods):
        parser.error("--no-rgb requires state-only methods and no live videos")

    def open_state_only(task):
        env = open_task_env(task, config.nominal_run_id)
        try:
            # LeRobot creates the backend lazily. Initialize it before the scored reset.
            env._require_single_env()._ensure_env()
            disable_candidate_cameras(env)
        except Exception:
            env.close()
            raise
        return env

    try:
        methods = build_methods(args.methods, config, args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    sources = SOURCES + (MPPI_SOURCES if any(name in MPPI_METHODS for name in args.methods) else ())
    if SELECTIVE_METHOD in args.methods or GEMINI_METHOD in args.methods:
        sources += tuple(f"src/phase_mppi/evaluation/{file}.py" for file in (
            "adaptation_gate", "selective_method", "selective_analysis", "transition_readiness"))
    if GEMINI_METHOD in args.methods:
        sources += tuple(f"src/phase_mppi/evaluation/{name}.py" for name in ("gemini_method", "gemini_decision"))
    if "fresh_vla" in args.methods:
        sources += ("src/phase_mppi/vla/benchmark.py", "configs/vla/model.json",
                    "third_party/legacy_adapters/robometer_mppi/openvla/client.py",
                    "third_party/legacy_adapters/robometer_mppi/openvla/worker.py")
    identity = dict(config=config.to_dict(), manifest=manifest.identity(),
                    methods=method_identities(methods), runtime=runtime_identity(sources),
                    selection=dict(selection, cases=len(cases), case_keys=case_keys),
                    artifacts=dict(traces=bool(args.traces), videos=bool(args.videos), live_rgb=not args.no_rgb),
                    started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if args.profile_mppi:
        identity["artifacts"]["profile_mppi"] = True
    (args.output / "run.json").write_text(json.dumps(identity, indent=2) + "\n", encoding="utf-8")
    with (args.output / "ledger.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for record in iter_evaluate(methods, cases, manifest, config=config,
                                    open_env=open_state_only if args.no_rgb else None,
                                    video_dir=args.output / "videos" if args.videos else None,
                                    trace_dir=args.output / "traces" if args.traces else None):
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
                   finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   ledger_sha256=hashlib.sha256((args.output / "ledger.jsonl").read_bytes()).hexdigest())
    if {"phase_adaptive_mppi", SELECTIVE_METHOD} <= set(args.methods):
        from phase_mppi.evaluation.selective_analysis import summarize_selective

        summary["selective_comparison"] = summarize_selective(records)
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
