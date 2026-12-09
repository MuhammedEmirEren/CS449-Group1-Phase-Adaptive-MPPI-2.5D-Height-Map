"""Evaluate one phase-adaptive MPPI case with a single ablation."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluate_cases import MPPI_SOURCES, SOURCES
from evaluation_campaign import COLD_START_METHOD, ROLLOUT_WORKERS
from reference_free_mppi import ReferenceFreeMPPI
from phase_mppi.common.contracts import CaseKey
from phase_mppi.controllers.simulator import disable_candidate_cameras
from phase_mppi.evaluation.inspection import save_json
from phase_mppi.evaluation.ledger import (
    COMPLETED, VariantManifest, finite, load_evaluation_config, summarize, write_csv, write_jsonl,
)
from phase_mppi.evaluation.mppi_method import PhaseAdaptiveMPPI
from phase_mppi.evaluation.runner import iter_evaluate, method_identities, open_task_env, runtime_identity

SOURCE = "scripts/evaluate_phase_ablation_case.py"
PHASE_CONFIG_SOURCES = tuple(f"configs/phases/{name}.json" for name in (
    "schema", "integration", "fsm", "masks", "alignment",
))
REFERENCE_FREE_SOURCE = "scripts/reference_free_mppi.py"


class ColdStartMPPI(PhaseAdaptiveMPPI):
    name = COLD_START_METHOD

    def identity(self):
        return dict(super().identity(), warm_start=False)

    def _plan(self, state):
        self.controller._clear_warm_start()
        return super()._plan(state)

    def _emit_plan(self, report):
        if report.get("warm_start_used"):
            raise RuntimeError("Warm start was used in a cold-start trial.")
        super()._emit_plan(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    methods = {method.name: method for method in (ColdStartMPPI, ReferenceFreeMPPI)}
    parser.add_argument("method", choices=methods)
    parser.add_argument("case", type=json.loads)
    parser.add_argument("mppi_config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--allow-provisional", action="store_true")
    args = parser.parse_args()
    case = CaseKey(**args.case)
    config = load_evaluation_config()
    manifest = VariantManifest(config.variant_manifest)
    options = dict(config_path=args.mppi_config, allow_provisional=args.allow_provisional)
    sources = (*SOURCES, *MPPI_SOURCES, *PHASE_CONFIG_SOURCES, SOURCE)
    if args.method == COLD_START_METHOD:
        options.update(rollout_workers=ROLLOUT_WORKERS, camera_free_worker=True, profile_timing=True)
    else:
        sources += (REFERENCE_FREE_SOURCE,)
    method = methods[args.method](config.nominal_run_id, **options)

    def open_state_only(task):
        env = open_task_env(task, config.nominal_run_id)
        try:
            env._require_single_env()._ensure_env()
            disable_candidate_cameras(env)
        except Exception:
            env.close()
            raise
        return env

    args.output.mkdir(parents=True)
    save_json(args.output / "run.json", dict(
        config=config.to_dict(), manifest=manifest.identity(), methods=method_identities([method]),
        runtime=runtime_identity(sources),
        selection=dict(cases=1, case_keys=[args.case]),
        artifacts=dict(traces=True, videos=False, live_rgb=False, profile_mppi=True),
        started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    ))
    records = [finite(row) for row in iter_evaluate(
        [method], [case], manifest, config=config, open_env=open_state_only, trace_dir=args.output / "traces",
    )]
    ledger = args.output / "ledger.jsonl"
    write_jsonl(ledger, records)
    write_csv(args.output / "ledger.csv", records)
    save_json(args.output / "summary.json", dict(
        methods=summarize(records), paired=[],
        finished_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
    ))
    row, = records
    print(f"{case.slug} {case.variant_id}: {row['status']} · {row['steps']} steps")
    if row["error"]:
        print(row["error"])
    return int(row["status"] not in COMPLETED)


if __name__ == "__main__":
    raise SystemExit(main())
