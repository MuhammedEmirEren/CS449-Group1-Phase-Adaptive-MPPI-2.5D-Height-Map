"""Generate and validate every controlled scene variant; write the case manifest.

For each task/init/seed: the nominal case plus every configured family x axis x shift.
Each case is applied to a fresh fixed reset, validated physically and semantically,
and (when valid) reset again to confirm the reset hash repeats. Unsupported families
and invalid placements stay in the manifest with their reasons; nothing is dropped.
Needs LIBERO/robosuite/MuJoCo (no VLA, no GPU). Exit 1 when a case errors.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.environment.cases import (  # noqa: E402
    apply_variant, nominal_baseline, validate_variant,
)
from phase_mppi.environment.variants import (  # noqa: E402
    NOMINAL, VariantSpec, enumerate_specs, load_variant_config,
)

STATUS_COLORS = dict(valid="#2e7d32", invalid="#c62828", unsupported="#757575", error="#000000")


def finite(value):
    """JSON-safe copy: infinities and NaN become None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    if isinstance(value, np.generic):
        return finite(value.item())
    return value


def open_env(task_id, run_config):
    from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig

    pilot = run_config["pilot"]
    return LiberoEnvironment(LiberoTaskConfig(
        suite="libero_spatial", task_id=task_id, fps=pilot["fps"],
        image_height=pilot["image_size"], image_width=pilot["image_size"])).open()


def runtime_identity():
    from importlib.metadata import version

    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src", "configs"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    sources = ("src/phase_mppi/environment/variants.py", "src/phase_mppi/environment/cases.py",
               "src/phase_mppi/environment/nominal.py", "configs/environment/variants.json",
               "scripts/build_variant_manifest.py")
    return dict(platform=platform.platform(), python=platform.python_version(),
                packages={p: version(p) for p in ("mujoco", "robosuite", "hf-libero", "lerobot",
                                                  "numpy")},
                code_revision=revision, code_dirty=dirty,
                source_sha256={p: hashlib.sha256((REPO / p).read_bytes()).hexdigest()
                               for p in sources})


def contact_sheet(frames, title, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = 5
    rows = math.ceil(len(frames) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.4, rows * 2.6), dpi=80)
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (label, status, frame) in zip(np.ravel(axes), frames):
        ax.imshow(frame)
        ax.set_title(f"{label}\n{status}", fontsize=7, color=STATUS_COLORS[status])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def identity_row(case):
    spec = VariantSpec.parse(case.variant_id)
    return dict(case=case.to_dict(), variant_id=case.variant_id,
                family=spec.family if spec else NOMINAL, axis=spec.axis if spec else None)


def run_case(env, case, config, baseline, repeat, *, capture_frame=True):
    started = time.perf_counter()
    obs, report = apply_variant(env, case, config)
    frame = env.agent_frame(obs).copy() if capture_frame else None
    validation = validate_variant(env, report, config, baseline=baseline)
    row = dict(identity_row(case),
               requested_shift_m=list(report.requested_shift_m), status=validation["status"],
               reasons=validation["reasons"], moved=list(report.moved),
               realized_shift_m={k: list(v) for k, v in report.realized_shift_m.items()},
               max_realization_error_m=report.max_realization_error_m,
               reset_hash=report.reset_hash,
               object_poses_wxyz={k: list(v) for k, v in report.object_poses_wxyz.items()},
               checks=validation["checks"])
    if repeat and validation["valid"]:
        _, again = apply_variant(env, case, config)
        row["checks"]["repeat_reset_hash_equal"] = again.reset_hash == report.reset_hash
        row["checks"]["repeat_object_pose_error"] = max(
            float(np.max(np.abs(np.subtract(again.object_poses_wxyz[k], v))))
            for k, v in report.object_poses_wxyz.items())
        if not row["checks"]["repeat_reset_hash_equal"]:
            row.update(status="error", reasons=["reset_not_repeatable"])
    row["seconds"] = round(time.perf_counter() - started, 2)
    return row, frame


def summarize(rows, config, args, identity):
    by_status = Counter(r["status"] for r in rows)
    table = {}
    for r in rows:
        key = f"task{r['case']['task_id']:02d}"
        table.setdefault(key, {}).setdefault(r["family"], Counter())[r["status"]] += 1
    reasons = Counter(reason for r in rows for reason in r["reasons"])
    return finite(dict(
        cases=len(rows), status_counts=dict(by_status),
        valid_by_task_family={t: {f: dict(c) for f, c in fam.items()} for t, fam in table.items()},
        reason_counts=dict(reasons.most_common()),
        tasks=args.tasks, inits=args.inits, seed=args.seed,
        variant_config=config.to_dict(), variant_config_sha256=config.config_sha256,
        runtime=identity, created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z",
                        help="nominal run whose run_config sets image size and fps")
    parser.add_argument("--shifts-m", type=float, nargs="+",
                        help="screen different shifts with the existing validation thresholds")
    parser.add_argument("--output", type=Path,
                        default=REPO / "outputs/variants" / datetime.now().strftime("%Y%m%dT%H%M%S"))
    parser.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--inits", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-repeat", action="store_true", help="skip the repeat-reset check")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-rgb", action="store_true", help="screen using state observations only")
    args = parser.parse_args(argv)
    if args.no_rgb and not args.no_figures:
        parser.error("--no-rgb requires --no-figures")
    if args.output.exists():
        raise SystemExit(f"output directory exists: {args.output}")
    (args.output / "figures").mkdir(parents=True)
    run_config = json.loads((REPO / "data/nominal" / args.run_id / "run_config.json")
                            .read_text(encoding="utf-8"))
    config, identity = load_variant_config(), runtime_identity()
    specs = enumerate_specs(config) if args.shifts_m is None else [
        VariantSpec(family, axis, shift)
        for family in config.families for axis in config.axes for shift in args.shifts_m
    ]
    rows = []
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for task in args.tasks:
            env = open_env(task, run_config)
            try:
                if args.no_rgb:
                    from phase_mppi.controllers.simulator import disable_candidate_cameras

                    env.reset(seed=args.seed)
                    disable_candidate_cameras(env)
                for init in args.inits:
                    nominal = CaseKey(task, init, args.seed)
                    baseline = nominal_baseline(env, nominal, config)
                    frames = []
                    for variant_id in [NOMINAL] + [s.variant_id for s in specs]:
                        case = CaseKey(task, init, args.seed, variant_id)
                        try:
                            row, frame = run_case(env, case, config, baseline, not args.no_repeat,
                                                  capture_frame=not args.no_figures)
                        except Exception as error:  # recorded per case; the run continues
                            row = dict(identity_row(case), status="error", reasons=["exception"],
                                       error=f"{type(error).__name__}: {error}",
                                       traceback=traceback.format_exc(limit=5))
                            frame = None
                        row["baseline"] = baseline if variant_id == NOMINAL else None
                        rows.append(row)
                        stream.write(json.dumps(finite(row), sort_keys=True) + "\n")
                        stream.flush()
                        if frame is not None:
                            frames.append((variant_id, row["status"], frame))
                    counts = Counter(r["status"] for r in rows[-len(specs) - 1:])
                    print(f"task {task} init {init}: {dict(counts)}", flush=True)
                    if not args.no_figures:
                        contact_sheet(frames, f"{nominal.slug}: variants after placement",
                                      args.output / "figures" / f"{nominal.slug}.png")
            finally:
                env.close()
    summary = summarize(rows, config, args, identity)
    summary["screened_shifts_m"] = list(dict.fromkeys(spec.shift_m for spec in specs))
    summary["live_rgb"] = not args.no_rgb
    summary["manifest_sha256"] = hashlib.sha256(
        (args.output / "manifest.jsonl").read_bytes()).hexdigest()
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps(dict(status_counts=summary["status_counts"],
                          reason_counts=summary["reason_counts"]), indent=2))
    return 1 if summary["status_counts"].get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
