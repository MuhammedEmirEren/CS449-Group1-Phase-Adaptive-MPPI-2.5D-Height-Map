"""Annotate recorded episodes with the live FSM core; write per-case artifacts and a ledger.

Exit 0: every requested case has an honest outcome row (failures/unsupported included).
Exit 1: an unexpected error (corrupt LFS file, malformed episode, code error) in any case.
Strict reference selection is the default; --allow-provisional is an explicit
development option recorded in every artifact. Raw data under data/ is never written.
"""

import argparse
import csv
import json
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.phases.alignment import AlignmentPolicy  # noqa: E402
from phase_mppi.phases.annotation import (  # noqa: E402
    annotate_episode, reference_segment_identity, write_case_artifacts, write_frame_sheet,
)
from phase_mppi.phases.configuration import load_configuration, read_config  # noqa: E402
from phase_mppi.phases.contracts import content_hash  # noqa: E402
from phase_mppi.phases.masks import MaskPolicy  # noqa: E402
from phase_mppi.vla.dataset import file_hash, read_json  # noqa: E402


def git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, text=True, capture_output=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def code_identity():
    files = sorted([*REPO.glob("src/phase_mppi/phases/*.py"), Path(__file__)])
    return dict(code_revision=git("rev-parse", "HEAD"),
                worktree_dirty=bool(git("status", "--porcelain", "--", "src", "scripts",
                                        "configs")),
                implementation_hash=content_hash({p.relative_to(REPO).as_posix(): file_hash(p)
                                                  for p in files}))


def selected_cases(run_id, include_diagnostics, allow_provisional):
    index = read_config(REPO / "data/manifests" / run_id / "reference_index.json")
    rows = []
    for entry in index["references"]:
        case = CaseKey(**entry["case"])
        status = entry["validation_status"]
        if status == "verified":
            mode = "verified"
        elif status == "provisional" and allow_provisional:
            mode = "provisional"
        else:
            mode = "diagnostic"
        if mode == "diagnostic" and not include_diagnostics:
            rows.append((case, entry, None))
            continue
        rows.append((case, entry, mode))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    parser.add_argument("--config-dir", type=Path, default=REPO / "configs/phases")
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory, e.g. outputs/phases/offline/<analysis-id>")
    parser.add_argument("--analysis-id", help="Defaults to the output directory name")
    parser.add_argument("--include-diagnostics", action="store_true",
                        help="Also annotate unavailable/unauthorized references as diagnostics")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="Development only: treat registered provisional references as such")
    parser.add_argument("--frames", action="store_true",
                        help="Write agent/wrist frame sheets at computed event indices")
    parser.add_argument("--reviews", type=Path,
                        help="JSON list of manual review records keyed by case")
    parser.add_argument("--no-timeline", action="store_true")
    args = parser.parse_args(argv)

    output = args.output.resolve()
    if output.is_relative_to((REPO / "data").resolve()) or output.exists():
        parser.error("--output must be a new directory outside data/")
    analysis_id = args.analysis_id or output.name
    config = load_configuration(args.config_dir)
    if config.missing:
        parser.error(f"missing phase configs: {list(config.missing)}")
    policies = [MaskPolicy.from_config(config.components["masks"], mode)
                for mode in ("reduced", "full_space")]
    alignment_policy = AlignmentPolicy.from_config(config.components["alignment"])
    reviews = {}
    if args.reviews:
        for review in read_json(args.reviews)["reviews"]:
            reviews[content_hash(CaseKey(**review["case"]))] = review
    identity = code_identity()
    run_root = output / args.run_id
    run_root.mkdir(parents=True)
    rows, annotations = [], []
    for case, entry, mode in selected_cases(args.run_id, args.include_diagnostics,
                                            args.allow_provisional):
        row = dict(case=case.to_dict(), registered_status=entry["validation_status"],
                   annotation_reference_status=mode, analysis_id=analysis_id,
                   allow_provisional=args.allow_provisional, config_sha256=config.sha256,
                   **identity, outcome=None, error=None)
        rows.append(row)
        if mode is None:
            row["outcome"] = "skipped_not_requested:use --include-diagnostics"
            continue
        episode = REPO / entry["episode_path"]
        try:
            metadata = read_json(episode / "metadata.json")
            replay = read_json(episode / "replay.json") if (episode / "replay.json").is_file() \
                else None
            row.update(original_success=bool(metadata["success"]),
                       original_status=metadata.get("status"),
                       original_replay_passed=None if replay is None else replay.get("passed"),
                       trajectory_sha256=metadata["trajectory_sha256"])
            provenance = dict(analysis_id=analysis_id, run_id=args.run_id,
                              config_sha256=config.sha256,
                              registered_reference_status=entry["validation_status"],
                              original_replay_passed=row["original_replay_passed"], **identity)
            annotation = annotate_episode(episode, reference_status=mode,
                                          allow_provisional=args.allow_provisional,
                                          mask_policies=policies, provenance=provenance,
                                          alignment_policy=alignment_policy)
            review = reviews.get(content_hash(case))
            if review is not None and review.get("trajectory_sha256") != metadata[
                    "trajectory_sha256"]:
                raise ValueError("manual review belongs to a different trajectory")
            case_dir = run_root / case.slug
            artifacts = write_case_artifacts(annotation, case_dir, review=review,
                                             timeline=not args.no_timeline)
            if args.frames:
                write_frame_sheet(episode, annotation, case_dir / "frames.png")
                artifacts["frames.png"] = dict(path="frames.png",
                                               sha256=file_hash(case_dir / "frames.png"))
            annotations.append(annotation)
            row.update(annotation.summary(), outcome="annotated",
                       review_status=(review or {}).get("review_status", "not_reviewed"),
                       reviewer=(review or {}).get("reviewer"),
                       artifacts={k: dict(v, path=f"{args.run_id}/{case.slug}/{v['path']}")
                                  for k, v in artifacts.items()})
        except Exception as error:  # Retained as a visible error row; process exits 1.
            row.update(outcome="error", error=f"{type(error).__name__}: {error}",
                       traceback=traceback.format_exc(limit=4))
    segments = [a.reference_segments.to_dict() for a in annotations
                if a.reference_segments is not None]
    (output / "reference_segments.json").write_text(json.dumps(dict(
        schema_version=1, run_id=args.run_id, analysis_id=analysis_id,
        allow_provisional=args.allow_provisional, identity=reference_segment_identity(annotations),
        references=segments), indent=2) + "\n", encoding="utf-8", newline="\n")
    errors = [r for r in rows if r["outcome"] == "error"]
    summary = dict(
        schema_version=1, analysis_id=analysis_id, run_id=args.run_id, **identity,
        config_sha256=config.sha256, allow_provisional=args.allow_provisional,
        include_diagnostics=args.include_diagnostics, requested_cases=len(rows),
        outcomes=dict(Counter(r["outcome"].split(":")[0] for r in rows)),
        annotation_reference_status=dict(Counter(str(r["annotation_reference_status"])
                                                 for r in rows)),
        original_successes=sum(r.get("original_success") is True for r in rows),
        reference_segments=len(segments),
        key_event_counts={name: dict(Counter(r["key_events"][name] for r in rows
                                             if r.get("key_events")))
                          for name in ("grasp_confirmed", "support_cleared", "transport_arrival",
                                       "placement", "release", "native_success")},
        illegal_transitions=sum(r.get("illegal_transitions") or 0 for r in rows),
        errors=[dict(case=r["case"], error=r["error"]) for r in errors],
        scope="Offline labels from the live FSM core on recorded traces; not online or MPPI "
              "evidence. Manual review status is per case.")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8",
                                         newline="\n")
    with (output / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    fields = ["task_id", "init_state_idx", "seed", "registered_status",
              "annotation_reference_status", "original_success", "outcome", "final_phase",
              "final_status", "observed_events", "missing_events", "unobserved_after_success",
              "illegal_transitions", "review_status", "error"]
    with (output / "cases.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (row["case"][k] if k in row["case"] else
                                 ";".join(row[k]) if isinstance(row.get(k), list)
                                 else row.get(k)) for k in fields})
    print(json.dumps({k: summary[k] for k in ("analysis_id", "requested_cases", "outcomes",
                                              "original_successes", "reference_segments",
                                              "key_event_counts", "illegal_transitions")},
                     indent=2))
    for error in errors:
        print(f"ERROR {error['case']}: {error['error']}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
