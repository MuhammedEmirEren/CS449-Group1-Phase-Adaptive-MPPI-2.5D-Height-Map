"""Check 2.5D maps against a live LIBERO simulator; write JSON evidence, PNGs and videos.

Per episode: restore the recorded initial snapshot, compare the live map with the map
built from the recorded archive, replay the recorded actions while refreshing the live
map every step, and translate the bowl and plate inside the live simulator to confirm
the map footprints follow. Needs LIBERO/robosuite/MuJoCo (no VLA, no GPU).
Exit 1 when a case errors or a check fails.
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]
if sys.platform == "darwin":
    os.environ.setdefault("MUJOCO_GL", "cgl")

from phase_mppi.environment.nominal import read_state, reset_fixed, scene_roles  # noqa: E402
from phase_mppi.heightmaps import (  # noqa: E402
    ArchiveScenes, build_map, refresh_map, scene_from_sim, task_from_sim,
)
from phase_mppi.heightmaps.diagnostics import (  # noqa: E402
    layer_surface_points, overlay_contrast, project_to_image,
)
from phase_mppi.vla.recording import restore_snapshot  # noqa: E402

MAP_TOLERANCE_M = 1e-6      # live and archived maps of the same recorded state
SHIFT_TOLERANCE_M = 0.005   # one cell, as in the offline shift check
SHIFTS_M = ((0.05, 0.0), (-0.05, 0.0), (0.0, 0.05), (0.0, -0.05), (0.10, 0.0), (0.0, 0.10))


def open_env(task_id, run_config):
    from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig

    pilot = run_config["pilot"]
    return LiberoEnvironment(LiberoTaskConfig(
        suite="libero_spatial", task_id=task_id, fps=pilot["fps"],
        image_height=pilot["image_size"], image_width=pilot["image_size"])).open()


def map_error(live, reference):
    """Largest height difference on valid cells; inf when layers, grid or validity differ."""
    if (live.layer_names != reference.layer_names or live.shape != reference.shape
            or not np.array_equal(live.valid, reference.valid)):
        return float("inf")
    return float(np.max(np.abs(live.height - reference.height)[reference.valid]))


def restore_initial(env, scenes):
    case = scenes.case
    reset_fixed(env, case.init_state_idx, case.seed)
    return restore_snapshot(env, scenes.path / "initial_snapshot.npz")


class Video:
    """Live agentview frame beside the live height map, EE trail and refresh status."""

    def __init__(self, height_map):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.fig, (self.cam, self.map) = plt.subplots(1, 2, figsize=(11, 5), dpi=80)
        rise = np.where(height_map.valid, height_map.height - height_map.table_z, np.nan)
        self.frame = self.cam.imshow(np.zeros((8, 8, 3), np.uint8))
        self.cam.axis("off")
        self.image = self.map.imshow(rise.T, origin="lower", extent=height_map.extent,
                                     cmap="viridis", vmin=0.0, vmax=0.3)
        self.fig.colorbar(self.image, ax=self.map, label="height above table (m)")
        self.trail, = self.map.plot([], [], "-", color="w", lw=1)
        self.ee, = self.map.plot([], [], "o", color="r", ms=6)
        self.map.set(xlabel="world x (m)", ylabel="world y (m)")
        self.xy, self.frames = [], []

    def add(self, height_map, frame, ee_xyz, title):
        self.frame.set_data(frame)
        self.image.set_data(np.where(height_map.valid, height_map.height - height_map.table_z,
                                     np.nan).T)
        self.xy.append(ee_xyz[:2])
        trail = np.asarray(self.xy)
        self.trail.set_data(trail[:, 0], trail[:, 1])
        self.ee.set_data([ee_xyz[0]], [ee_xyz[1]])
        self.map.set_title(title, fontsize=9)
        self.fig.canvas.draw()
        self.frames.append(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())

    def save(self, path, fps):
        import imageio.v2 as imageio

        imageio.mimsave(path, self.frames, fps=fps, macro_block_size=1)
        self.plt.close(self.fig)


def overlay_figure(height_map, frame, camera, title, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6), dpi=80)
    ax.imshow(frame)
    palette = plt.cm.tab20(np.linspace(0, 1, 20))
    for k, name in enumerate(height_map.layer_names[1:], start=1):
        points = layer_surface_points(height_map, name)
        if len(points):
            u, v, front = project_to_image(points[::2], camera, frame.shape[1], frame.shape[0])
            ax.plot(u[front] - .5, v[front] - .5, ".", ms=1, color=palette[k % 20])
    ax.set(xlim=(0, frame.shape[1]), ylim=(frame.shape[0], 0), title=title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def geom_error(live, recorded):
    """Largest position difference of geoms that belong to map layers (robot excluded)."""
    layers, _ = live.layer_geoms()
    ids = sorted({i for members in layers.values() for i in members})
    return float(np.max(np.linalg.norm(np.asarray(live.geom_xpos)[ids]
                                       - np.asarray(recorded.geom_xpos)[ids], axis=1)))


def replay(env, scenes, task, live_map, video):
    """Step the recorded actions; refresh the live map and compare it with the archive.

    Map errors are only scored on steps whose live geometry equals the recorded geometry:
    elsewhere a sub-millimetre pose difference can flip a whole cell. Cells where the
    refreshed map differs from a fresh build are counted separately (refresh tolerance).
    """
    trace = np.load(scenes.path / "trajectory.npz", allow_pickle=False)
    roles = scene_roles(env)
    errors, geom_errors, ee_errors, stale = [], [], [], []
    rebuilds, success, steps = 0, False, 0
    for t, action in enumerate(trace["actions"], start=1):
        obs, _, terminated, truncated, info = env.step(action.copy())
        scene = scene_from_sim(env, scenes.case, t)
        live_map, report = refresh_map(live_map, scene, task)
        rebuilds += report["rebuilt"]
        fresh = build_map(scene, task)
        geom_errors.append(geom_error(scene, scenes.at(t)))
        if geom_errors[-1] <= MAP_TOLERANCE_M:
            errors.append(map_error(fresh, build_map(scenes.at(t), scenes.task)))
        stale.append(int(np.sum(fresh.valid & (np.abs(fresh.height - live_map.height)
                                               > MAP_TOLERANCE_M))))
        ee = read_state(env, obs, roles)["ee_xyz"]
        ee_errors.append(float(np.linalg.norm(ee - trace["ee_xyz"][t])))
        success |= bool(info["is_success"])
        steps = t
        if video is not None:
            video.add(live_map, env.agent_frame(obs), ee,
                      f"{scenes.case.slug} step {t}"
                      + (" | map rebuilt" if report["rebuilt"] else "")
                      + (" | SUCCESS" if success else ""))
        if terminated or truncated:
            break
    return dict(steps=steps, recorded_steps=int(len(trace["actions"])), map_rebuilds=rebuilds,
                compared_steps=len(errors), max_map_error_m=max(errors, default=None),
                max_geom_error_m=max(geom_errors), max_ee_error_m=max(ee_errors),
                stale_refresh_steps=sum(n > 0 for n in stale), max_stale_cells=max(stale),
                official_success=success, recorded_success=bool(scenes.metadata.get("success")))


def free_qpos_address(sim, body):
    model = sim.model
    joint = model.body_jntadr[model.body_name2id(body)]
    if joint < 0 or model.jnt_type[joint] != 0:   # 0: mjJNT_FREE
        return None
    return int(model.jnt_qposadr[joint])


def live_shifts(env, scenes, task):
    """Translate bowl and plate free joints in the live simulator; no physics step is taken."""
    sim = env._get_robosuite_environment().sim
    roles = scene_roles(env)
    results = []
    for role in ("bowl", "plate"):
        name = roles[role]
        address = free_qpos_address(sim, roles["bodies"][name])
        if address is None:
            results.append(dict(object=name, status="no_free_joint"))
            continue
        for dx, dy in SHIFTS_M:
            restore_initial(env, scenes)
            before = build_map(scene_from_sim(env, scenes.case), task)
            sim.data.qpos[address:address + 2] += (dx, dy)
            sim.forward()
            after = build_map(scene_from_sim(env, scenes.case), task)
            row = dict(object=name, requested_xy_m=[dx, dy])
            c0, c1 = before.footprint_centroid(name), after.footprint_centroid(name)
            new = np.isfinite(after.layers[after.layer_index(name)])
            if c0 is None or c1 is None:
                row.update(status="outside_grid")
            else:
                moved = np.subtract(c1, c0)
                clipped = (new[[0, -1]].any() or new[:, [0, -1]].any()
                           or bool(after.provenance["outside_grid"]))
                row.update(status="clipped_at_edge" if clipped else "measured",
                           measured_xy_m=moved.tolist(),
                           error_m=float(np.linalg.norm(moved - (dx, dy))))
            results.append(row)
    restore_initial(env, scenes)
    return results


def check_case(slug, root, run_config, output, record_video):
    scenes = ArchiveScenes(root / slug)
    task_id = scenes.case.task_id
    env = open_env(task_id, run_config)
    try:
        obs = restore_initial(env, scenes)
        task = task_from_sim(env, task_id, env.task_description)
        live = build_map(scene_from_sim(env, scenes.case, 0), task)
        reference = build_map(scenes.at(0), scenes.task)
        frame = env.agent_frame(obs)
        recorded = np.load(scenes.path / "trajectory.npz", allow_pickle=False)["agent_frames"][0]
        camera = scene_from_sim(env, scenes.case, 0).cameras["agentview"]
        overlay_figure(live, frame, camera, f"{slug}: live map tops on live agentview",
                       output / "figures" / f"{slug}_live_overlay.png")
        row = dict(case=slug, roles_match=task.__dict__ == scenes.task.__dict__,
                   initial_geom_error_m=geom_error(scene_from_sim(env, scenes.case, 0),
                                                   scenes.at(0)),
                   initial_map_error_m=map_error(live, reference),
                   live_frame_equals_recorded=bool(np.array_equal(frame, recorded)),
                   overlay=overlay_contrast(live, frame, camera))
        video = Video(live) if record_video else None
        row["replay"] = replay(env, scenes, task, live, video)
        if video is not None:
            video.save(output / "videos" / f"{slug}_live.mp4", run_config["pilot"]["fps"])
        shifts = live_shifts(env, scenes, task)
        measured = [s for s in shifts if s["status"] == "measured"]
        row["shift"] = dict(checks=shifts, measured=len(measured),
                            max_error_m=max((s["error_m"] for s in measured), default=None))
    finally:
        env.close()
    failures = []
    if not row["roles_match"]:
        failures.append("live task roles differ from the recorded task")
    if (row["initial_geom_error_m"] <= MAP_TOLERANCE_M
            and row["initial_map_error_m"] > MAP_TOLERANCE_M):
        failures.append(f"initial map error {row['initial_map_error_m']:.2e} m")
    if (row["replay"]["max_map_error_m"] or 0.0) > MAP_TOLERANCE_M:
        failures.append(f"replay map error {row['replay']['max_map_error_m']:.2e} m")
    if row["replay"]["official_success"] != row["replay"]["recorded_success"]:
        failures.append("replay success differs from the recording")
    if (row["shift"]["max_error_m"] or 0.0) > SHIFT_TOLERANCE_M:
        failures.append(f"shift error {row['shift']['max_error_m']:.4f} m")
    return row, failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/heightmaps_live")
    parser.add_argument("--cases", nargs="*", default=[   # task 5 inits 0/1 are failures
        "task00_init000_seed0", "task03_init000_seed0", "task04_init000_seed0",
        "task05_init002_seed0", "task07_init000_seed0", "task09_init000_seed0"])
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    root = REPO / "data/nominal" / args.run_id
    run_config = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    for folder in ("figures", "videos"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for slug in args.cases:
        started = time.perf_counter()
        try:
            row, case_failures = check_case(slug, root, run_config, args.output,
                                            not args.no_video)
            row["status"] = "failed" if case_failures else "ok"
            failures += [f"{slug}: {f}" for f in case_failures]
        except Exception as error:  # recorded per case; the run continues
            row = dict(case=slug, status="error", error=f"{type(error).__name__}: {error}",
                       traceback=traceback.format_exc(limit=5))
            failures.append(f"{slug}: {row['error']}")
        row["seconds"] = round(time.perf_counter() - started, 2)
        rows.append(row)
        print(f"{slug}: {row['status']} ({row['seconds']} s)", flush=True)
    with (args.output / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = dict(run_id=args.run_id, cases=len(rows), platform=sys.platform,
                   errors=sum(r["status"] == "error" for r in rows), failures=failures,
                   map_tolerance_m=MAP_TOLERANCE_M, shift_tolerance_m=SHIFT_TOLERANCE_M)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
