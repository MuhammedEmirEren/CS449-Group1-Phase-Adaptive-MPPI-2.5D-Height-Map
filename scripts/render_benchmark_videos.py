"""Render and verify videos from completed benchmark traces."""

import argparse
import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.environment.cases import reset_case  # noqa: E402
from phase_mppi.evaluation.ledger import COMPLETED, case_key, read_jsonl  # noqa: E402
from phase_mppi.evaluation.runner import open_task_env  # noqa: E402
from phase_mppi.evaluation.traces import TrialTrace  # noqa: E402


def render(env, case, trace_path, destination, record, tolerance):
    import imageio.v2 as imageio

    destination.parent.mkdir(parents=True, exist_ok=True)
    pending = destination.with_suffix(".pending.mp4")
    try:
        with (np.load(trace_path, allow_pickle=False) as trace,
              imageio.get_writer(str(pending), fps=env.config.fps, macro_block_size=None) as video):
            actions = trace["actions"]
            success = trace["official_success"]
            if (len(actions) != record["steps"] or len(success) != len(actions) + 1
                    or bool(success[-1]) != record["official_success"]):
                raise ValueError(f"Trace does not match ledger outcome: {trace_path}")
            obs, world, _ = reset_case(env, case)
            replay = TrialTrace(env, world, obs)
            expected = {key: trace[key] for key in replay.states[0]}
            for step in range(len(actions) + 1):
                if step:
                    action = actions[step - 1]
                    obs, _, _, _, info = env.step(action)
                    replay.add(env, obs, action, bool(info["is_success"]), None)
                for key, actual in replay.states[-1].items():
                    if not np.allclose(actual, expected[key][step], rtol=0, atol=tolerance):
                        raise ValueError(f"{trace_path.name}: replay differs at step {step} ({key})")
                video.append_data(env.agent_frame(obs))
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed per-task run directory with traces")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--vla-failures", type=Path,
                        help="failure case list from Colab, for rendering a local MPPI/replay run")
    selection.add_argument("--method", help="render a saved method for this run")
    args = parser.parse_args(argv)
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    ledger = args.run / "ledger.jsonl"
    if summary["ledger_sha256"] != hashlib.sha256(ledger.read_bytes()).hexdigest():
        parser.error("ledger checksum differs")
    rows = read_jsonl(ledger)
    if args.method:
        if args.method not in run["methods"]:
            parser.error("method was not recorded in this run")
        selected = [row for row in rows if row["status"] in COMPLETED and row["method"] == args.method]
    elif args.vla_failures:
        cases = json.loads(args.vla_failures.read_text(encoding="utf-8"))
        failures = {case_key(case) for case in cases}
    else:
        failures = {case_key(row["case"]) for row in rows
                    if row["method"] == "fresh_vla" and row["status"] == "failure"}

    if not args.method:
        selected = [row for row in rows if row["status"] in COMPLETED and case_key(row["case"]) in failures]
    config = run["config"]
    errors = []
    for task in sorted({row["case"]["task_id"] for row in selected}):
        with closing(open_task_env(task, config["nominal_run_id"])) as env:
            for row in (item for item in selected if item["case"]["task_id"] == task):
                case = CaseKey(**row["case"])
                stem = f"{case.slug}_{case.variant_id.replace('/', '_')}"
                output = args.run / "videos" / row["method"] / f"{stem}.mp4"
                if output.is_file():
                    continue
                trace = args.run / "traces" / row["method"] / f"{stem}.npz"
                try:
                    render(env, case, trace, output, row, config["reset_match_tolerance"])
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    errors.append(dict(case=row["case"], method=row["method"], error=str(error)))
                    print(f"{output}: {error}", file=sys.stderr, flush=True)
                else:
                    print(f"Verified {output}", flush=True)
    (args.run / "video_errors.json").write_text(json.dumps(errors, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"{len(selected)} completed trials selected for video.", flush=True)
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
