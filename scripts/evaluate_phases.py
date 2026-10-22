"""Audit phase integration; exit 2 for blocked strict acceptance, 1 for errors."""

import argparse
import json
from pathlib import Path

from phase_mppi.evaluation.phases import evaluate_offline, evaluate_online_preflight


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("offline", "online"), default="offline")
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    parser.add_argument("--case-manifest", type=Path)
    parser.add_argument("--config-dir", type=Path, default=Path("configs/phases"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--components", help="Explicit module:factory returning PhaseComponents")
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--strict-acceptance", action="store_true")
    args = parser.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    manifest = args.case_manifest or repo / "data/manifests/phases" / (
        "development_cases.json" if args.mode == "offline" else "task0_pilot.json")
    try:
        if args.mode == "offline":
            summary = evaluate_offline(repo, args.run_id, args.config_dir, manifest, args.output,
                components_factory=args.components, allow_provisional=args.allow_provisional)
        else:
            if args.components or args.allow_provisional:
                parser.error("online mode is a preflight until the validated runtime driver is integrated")
            summary = evaluate_online_preflight(repo, args.config_dir, manifest, args.output)
    except Exception as error:
        print(json.dumps(dict(error=f"{type(error).__name__}: {error}", acceptance_passed=False)))
        return 1
    print(json.dumps({k: summary[k] for k in ("mode", "requested_cases", "executed_cases",
                                              "error_cases", "acceptance_passed", "gates")}, indent=2))
    if summary["error_cases"] or any(s == "failed" for s in summary["gates"].values()):
        return 1
    return 2 if args.strict_acceptance and not summary["acceptance_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
