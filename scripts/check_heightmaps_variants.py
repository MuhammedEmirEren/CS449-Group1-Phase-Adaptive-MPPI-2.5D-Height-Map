"""Check 2.5D maps on the physics-settled shifted scenes of the frozen variant manifest.

For every valid variant: build the map after ``reset_case`` and compare it with the
nominal map of the same task/init. Moved objects' footprints must follow the realized
shift; unmoved objects' footprints must stay; refreshing the nominal map must detect
every moved layer and equal a fresh build; the projected map must land on the bowl and
plate in the live camera image; map-predicted bowl support contacts are compared with
MuJoCo's contacts. A sample of variants (one per family per task, init 0 by default)
also replays the recorded nominal actions with a map refresh every step and counts
stale cells. Needs LIBERO/robosuite/MuJoCo (no VLA, no GPU). Exit 1 on an error or a
failed check.
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters"),
                str(REPO / "scripts")]
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

from check_heightmaps_live import Video, map_error, overlay_figure  # noqa: E402
from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.environment.cases import reset_case  # noqa: E402
from phase_mppi.evaluation.ledger import VariantManifest, load_evaluation_config  # noqa: E402
from phase_mppi.evaluation.runner import open_task_env  # noqa: E402
from phase_mppi.heightmaps import build_map, refresh_map, scene_from_sim, task_from_sim  # noqa: E402
from phase_mppi.heightmaps.diagnostics import object_points, overlay_contrast  # noqa: E402

CELL_M = 0.005              # map resolution: a footprint centroid moves in whole cells
FOOTPRINT_TOLERANCE_M = 0.005
CONTACT_TOLERANCE_M = 0.005  # as in the offline contact agreement
FIGURE_FAMILIES = ("object_only/x+0.05", "goal_only/y-0.05", "coordinated_layout/x-0.10")


def centroids(height_map):
    return {name: height_map.footprint_centroid(name) for name in height_map.layer_names
            if name != "table"}


def clipped(height_map, name):
    layer = np.isfinite(height_map.layers[height_map.layer_index(name)])
    return bool(layer[[0, -1]].any() or layer[:, [0, -1]].any())


def footprints(nominal, variant, row):
    """Moved layers must follow the realized XY shift; the rest must stay."""
    before, after = centroids(nominal), centroids(variant)
    moved, still = [], []
    for name in before:
        if before[name] is None or after.get(name) is None:
            (moved if name in row["moved"] else still).append(dict(layer=name,
                                                                   status="outside_grid"))
            continue
        shift = np.subtract(after[name], before[name])
        if name in row["moved"]:
            expected = np.asarray(row["realized_shift_m"][name][:2])
            moved.append(dict(layer=name, status="clipped_at_edge" if clipped(variant, name)
                              else "measured", measured_xy_m=shift.tolist(),
                              error_m=float(np.linalg.norm(shift - expected))))
        else:
            still.append(dict(layer=name, status="measured",
                              drift_m=float(np.linalg.norm(shift))))
    return moved, still


def support_contacts(height_map, scene, bowl, world_contacts):
    """Map clearance of the bowl's lowest corners per layer vs MuJoCo contact pairs."""
    points = object_points(scene, bowl)
    touching = {b if a == bowl else a for a, b, _ in world_contacts if bowl in (a, b)}
    rows = {}
    for name in height_map.layer_names:
        if name == bowl:
            continue
        z, *_rest, inside = height_map.query_height(points[:, :2], include=(name,))
        ok = inside & np.isfinite(z)
        clearance = float(np.min(points[ok, 2] - z[ok])) if ok.any() else float("inf")
        predicted, actual = clearance <= CONTACT_TOLERANCE_M, name in touching
        rows[name] = dict(key=("tp" if actual else "fp") if predicted else ("fn" if actual else "tn"),
                          clearance_m=clearance if np.isfinite(clearance) else None)
    return rows


def replay(env, case, task, actions, video):
    """Execute the recorded nominal actions on the shifted scene, refreshing every step."""
    obs, world, _ = reset_case(env, case)
    live = build_map(world.scene, task)
    rebuilds, stale_steps, max_stale, success, steps = 0, 0, 0, False, 0
    for t, action in enumerate(actions, start=1):
        obs, _, terminated, truncated, info = env.step(action.copy())
        scene = scene_from_sim(env, case, t)
        live, report = refresh_map(live, scene, task)
        fresh = build_map(scene, task)
        stale = int(np.sum(fresh.valid & (np.abs(fresh.height - live.height) > 1e-6)))
        rebuilds += report["rebuilt"]
        stale_steps += stale > 0
        max_stale = max(max_stale, stale)
        success |= bool(info["is_success"])
        steps = t
        if video is not None:
            video.add(live, env.agent_frame(obs), obs["robot_state"]["eef"]["pos"],
                      f"{case.slug} {case.variant_id} step {t}"
                      + (" | map rebuilt" if report["rebuilt"] else "")
                      + (" | SUCCESS" if success else ""))
        if terminated or truncated or success:
            break
    return dict(steps=steps, map_rebuilds=rebuilds, stale_refresh_steps=stale_steps,
                max_stale_cells=max_stale, official_success=success)


def check_init(env, task, manifest, task_id, init, seed, args, replay_ids):
    nominal_case = CaseKey(task_id, init, seed)
    obs, world, _ = reset_case(env, nominal_case)
    nominal = build_map(world.scene, task)
    camera = world.scene.cameras["agentview"]
    nominal_overlay = overlay_contrast(nominal, env.agent_frame(obs), camera)
    actions = np.load(REPO / "data/nominal" / args.run_id / f"{nominal_case.slug}/trajectory.npz",
                      allow_pickle=False)["actions"]
    rows = []
    for case in manifest.cases(tasks={task_id}, inits={init}, seed=seed, variants="valid"):
        if case.variant_id == "nominal":
            continue
        row = manifest.row(case)
        started = time.perf_counter()
        out = dict(case=case.to_dict(), variant_id=case.variant_id, moved=row["moved"])
        try:
            obs, world, report = reset_case(env, case)
            if report.reset_hash != row["reset_hash"]:
                raise RuntimeError("reset differs from the manifest")
            variant = build_map(world.scene, task)
            moved, still = footprints(nominal, variant, row)
            refreshed, refresh = refresh_map(nominal, world.scene, task)
            changed = nominal.changed_layers(world.scene)
            frame = env.agent_frame(obs)
            out.update(
                moved_footprints=moved, unmoved_footprints=still,
                refresh=dict(rebuilt=refresh["rebuilt"], reason=refresh["reason"],
                             detects_moved=sorted(set(row["moved"]) - set(changed)) == [],
                             map_error_vs_fresh_m=map_error(refreshed, variant),
                             changed_layers=sorted(changed)),
                overlay=overlay_contrast(variant, frame, camera),
                nominal_overlay=nominal_overlay,
                contacts=support_contacts(variant, world.scene, task.bowl, world.contacts))
            if case.variant_id in replay_ids:
                video = Video(variant) if args.videos else None
                out["replay"] = replay(env, case, task, actions, video)
                if video is not None:
                    video.save(args.output / "videos" /
                               f"{case.slug}_{case.variant_id.replace('/', '_')}.mp4", 20)
            if init == args.inits[0] and case.variant_id in FIGURE_FAMILIES:
                overlay_figure(variant, frame, camera, f"{case.slug} {case.variant_id}",
                               args.output / "figures" /
                               f"{case.slug}_{case.variant_id.replace('/', '_')}.png")
            out["failures"] = failures(out)
            out["status"] = "failed" if out["failures"] else "ok"
        except Exception as error:  # recorded per case; the run continues
            out.update(status="error", error=f"{type(error).__name__}: {error}",
                       traceback=traceback.format_exc(limit=5))
        out["seconds"] = round(time.perf_counter() - started, 2)
        rows.append(out)
    return rows


def failures(row):
    found = []
    for m in row["moved_footprints"]:
        if m["status"] == "measured" and m["error_m"] > FOOTPRINT_TOLERANCE_M:
            found.append(f"{m['layer']} footprint off by {m['error_m']:.4f} m")
        if m["status"] == "outside_grid":
            found.append(f"{m['layer']} left the grid")
    for s in row["unmoved_footprints"]:
        if s["status"] == "measured" and s["drift_m"] > FOOTPRINT_TOLERANCE_M:
            found.append(f"unmoved {s['layer']} footprint drifted {s['drift_m']:.4f} m")
    if not row["refresh"]["rebuilt"] or not row["refresh"]["detects_moved"]:
        found.append("refresh missed a moved layer")
    if row["refresh"]["map_error_vs_fresh_m"] != 0.0:
        found.append("refreshed map differs from a fresh build")
    if not row["overlay"]["difference"] > 0:
        found.append("projected map does not land on bowl/plate")
    if row.get("replay", {}).get("max_stale_cells", 0):
        found.append("stale cells after refresh during replay")
    return found


def summarize(rows, args):
    done = [r for r in rows if r["status"] != "error"]
    moved = [m for r in done for m in r["moved_footprints"]]
    measured = [m["error_m"] for m in moved if m["status"] == "measured"]
    drift = [s["drift_m"] for r in done for s in r["unmoved_footprints"]
             if s["status"] == "measured"]
    contacts = Counter()
    for r in done:
        for layer, c in r["contacts"].items():
            group = "table" if layer == "table" else "other"
            contacts[(group, c["key"])] += 1
    replays = [r["replay"] for r in done if "replay" in r]
    overlay = [r["overlay"]["difference"] for r in done]
    return dict(
        cases=len(rows), status_counts=dict(Counter(r["status"] for r in rows)),
        failures=[f"{r['case']} {r['variant_id']}: {f}" for r in rows for f in r.get("failures", [])],
        errors=[f"{r['case']} {r['variant_id']}: {r['error']}" for r in rows if r["status"] == "error"],
        moved_footprints=dict(count=len(moved), measured=len(measured),
                              status_counts=dict(Counter(m["status"] for m in moved)),
                              max_error_m=max(measured, default=None),
                              mean_error_m=float(np.mean(measured)) if measured else None),
        unmoved_footprints=dict(count=len(drift), max_drift_m=max(drift, default=None),
                                nonzero=sum(d > 0 for d in drift)),
        refresh=dict(rebuilt=sum(r["refresh"]["rebuilt"] for r in done),
                     detected_all_moved=sum(r["refresh"]["detects_moved"] for r in done),
                     equal_to_fresh=sum(r["refresh"]["map_error_vs_fresh_m"] == 0 for r in done)),
        overlay_difference=dict(min=min(overlay, default=None), max=max(overlay, default=None)),
        bowl_support_contacts={f"{g}_{k}": n for (g, k), n in sorted(contacts.items())},
        replay=dict(cases=len(replays), steps=sum(r["steps"] for r in replays),
                    map_rebuilds=sum(r["map_rebuilds"] for r in replays),
                    stale_refresh_steps=sum(r["stale_refresh_steps"] for r in replays),
                    official_successes=sum(r["official_success"] for r in replays)),
        tolerances=dict(footprint_m=FOOTPRINT_TOLERANCE_M, contact_m=CONTACT_TOLERANCE_M,
                        cell_m=CELL_M),
        manifest=args.manifest_name, platform=sys.platform, tasks=args.tasks, inits=args.inits)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    parser.add_argument("--tasks", type=int, nargs="*", default=list(range(10)))
    parser.add_argument("--inits", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replay-init", type=int, default=0,
                        help="init whose first valid variant per family is replayed")
    parser.add_argument("--videos", action="store_true", help="save replay videos")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/heightmaps_variants")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"output directory exists: {args.output}")
    for folder in ("figures", "videos"):
        (args.output / folder).mkdir(parents=True)
    manifest = VariantManifest(load_evaluation_config().variant_manifest)
    args.manifest_name = manifest.name
    rows = []
    for task_id in args.tasks:
        env = open_task_env(task_id, args.run_id)
        try:
            reset_case(env, CaseKey(task_id, args.inits[0], args.seed))   # builds the backend
            task = task_from_sim(env, task_id, env.task_description)
            replay_ids = set()
            for family in ("object_only", "goal_only", "coordinated_layout"):
                ids = [c.variant_id for c in manifest.cases(
                    tasks={task_id}, inits={args.replay_init}, seed=args.seed, variants="valid")
                    if c.variant_id.startswith(family + "/")]
                replay_ids.update(ids[:1])
            for init in args.inits:
                new = check_init(env, task, manifest, task_id, init, args.seed, args,
                                 replay_ids if init == args.replay_init else set())
                rows += new
                print(f"task {task_id} init {init}: "
                      f"{dict(Counter(r['status'] for r in new))}", flush=True)
        finally:
            env.close()
    with (args.output / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = summarize(rows, args)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=2))
    print(f"{len(summary['failures'])} failed checks, {len(summary['errors'])} errors")
    return 1 if summary["failures"] or summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
