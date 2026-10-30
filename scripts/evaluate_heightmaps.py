"""Audit 2.5D maps/clearance on recorded episodes; write JSON evidence and PNG figures.

Per episode: map summary, MuJoCo contact agreement, nominal-trace clearance by live FSM
phase, rigid +x/+y shift tracking and ordered costs for raised/lowered candidate paths.
Exit 1 when a case errors or a hard check (shift tracking, ordering) fails.
"""

import argparse
import json
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from phase_mppi.heightmaps import (  # noqa: E402
    ArchiveScenes, build_map, clearance_context, clearance_features, refresh_map,
)
from phase_mppi.heightmaps.diagnostics import (  # noqa: E402
    contact_agreement, layer_surface_points, overlay_contrast, project_to_image, shift_check,
)
from phase_mppi.phases.fsm import advance  # noqa: E402
from phase_mppi.phases.guards import load_profile  # noqa: E402
from phase_mppi.phases.observations import RecordedObservations  # noqa: E402

SHIFT_TOLERANCE_M = 0.005    # one cell: a cell-max raster snaps each box edge outward
ORDER_OFFSETS_M = (0.15, 0.10, 0.05, 0.02, 0.0, -0.03)   # above tallest obstacle on path


def nominal_phases(path, task_id):
    observations = RecordedObservations(path)
    profile = load_profile(task_id, allow_provisional=True)
    memory, decisions = None, []
    for index in range(len(observations)):
        decision = advance(observations.at(index), memory, profile)
        memory = decision.next_memory
        decisions.append(decision)
    return observations.trace.arrays, decisions


def nominal_clearance(scenes, arrays, decisions):
    height_map = build_map(scenes.at(0), scenes.task)
    rows, rebuilds = defaultdict(list), 0
    for index, decision in enumerate(decisions):
        height_map, report = refresh_map(height_map, scenes.at(index), scenes.task)
        rebuilds += report["rebuilt"]
        rollout = dict(ee_xyz=arrays["ee_xyz"][index][None, None],
                       ee_quat_xyzw=arrays["ee_quat_xyzw"][index],
                       gripper_qpos=arrays["gripper_qpos"][index])
        rows[decision.phase].append(clearance_features(rollout, decision, height_map).candidate(0))
    phases = {}
    for phase, items in rows.items():
        violating = [c for c in items if c["max_violation_m"] > 0]
        phases[phase] = dict(
            states=len(items), violating_states=len(violating),
            max_forbidden_violation_m=max(c["terms"]["forbidden"] ** .5 for c in items),
            max_intended_penetration_m=max(c["terms"]["intended_penetration"] ** .5
                                           for c in items),
            min_clearance_m=min(c["min_clearance_m"] for c in items),
            violated_objects=dict(Counter(c["worst_object"] for c in violating)),
            undercut_states=sum(c["undercut_points"] > 0 for c in items),
            out_of_bounds_states=sum(c["out_of_bounds_points"] > 0 for c in items),
            planning_allowed_states=sum(bool(d.planning_allowed) for d in decisions
                                        if d.phase == phase))
    return dict(map_rebuilds=rebuilds, phases=phases)


def ordering_check(scenes, arrays, decisions):
    """Fly the nominal 8-step XY path at fixed heights above its tallest forbidden obstacle.

    Uses the last planning state of each phase, nearest the manipulation. Lower paths
    must never cost less, the highest must be free and the lowest must collide.
    """
    results = []
    for phase in ("MOVE_ABOVE", "TRANSPORT"):
        planning = [i for i, d in enumerate(decisions) if d.phase == phase and d.planning_allowed]
        if not planning:
            results.append(dict(phase=phase, status="phase_not_observed"))
            continue
        index = planning[-1]
        start = max(0, index - 7)
        height_map = build_map(scenes.at(index), scenes.task)
        context = clearance_context(decisions[index], height_map)
        exclude = set(context.gripper_contacts) | set(context.carried_contacts)
        exclude |= {context.held_name} if context.held_name else set()
        path = arrays["ee_xyz"][start:index + 1]
        top = np.nanmax(height_map.query_height(path[:, :2], exclude=exclude)[0])
        offsets = np.asarray(ORDER_OFFSETS_M)
        xyz = np.repeat(path[None], len(offsets), axis=0)
        xyz[..., 2] = top + offsets[:, None]
        rollout = dict(ee_xyz=xyz, ee_quat_xyzw=arrays["ee_quat_xyzw"][index],
                       gripper_qpos=arrays["gripper_qpos"][index])
        features = clearance_features(rollout, decisions[index], height_map)
        costs = features.cost.tolist()
        results.append(dict(phase=phase, state_index=index, obstacle_top_z=float(top),
                            offsets_m=list(offsets),
                            costs_m2=costs, worst_objects=features.worst_object.tolist(),
                            monotone=bool(np.all(np.diff(costs) >= -1e-12)),
                            highest_is_free=costs[0] == 0.0, lowest_collides=costs[-1] > 0,
                            status="measured"))
    return results


def figure(scenes, arrays, decisions, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    scene = scenes.at(0)
    m = build_map(scene, scenes.task)
    x0, x1, y0, y1 = m.extent
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    rise = np.where(m.valid, m.height - m.table_z, np.nan)
    ax = axes[0, 0]
    image = ax.imshow(rise.T, origin="lower", extent=m.extent, cmap="viridis")
    fig.colorbar(image, ax=ax, label="height above table (m)")
    xs, ys = m.cell_centers()
    for k, name in enumerate(m.layer_names[1:], start=1):
        top = np.isfinite(m.layers[k]).astype(float)
        if top.any():
            ax.contour(xs, ys, top.T, levels=[0.5], colors="w", linewidths=.6)
            cx, cy = m.footprint_centroid(name) or (np.nan, np.nan)
            role = [r for r, n in m.roles.items() if n == name]
            ax.text(cx, cy, (name.split("_")[-2] if "_" in name else name)
                    + (f"\n[{role[0]}]" if role else ""), color="w", fontsize=7, ha="center")
    over = np.argwhere(m.overhang.any(axis=0))
    ax.scatter(xs[over[:, 0]], ys[over[:, 1]], s=1, c="r", marker=".", label="2.5D undercut")
    phases = sorted({d.phase for d in decisions}, key=[d.phase for d in decisions].index)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for p_index, phase in enumerate(phases):
        idx = [i for i, d in enumerate(decisions) if d.phase == phase]
        ax.plot(arrays["ee_xyz"][idx, 0], arrays["ee_xyz"][idx, 1], ".", ms=4,
                color=colors[p_index % 10], label=phase)
    ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel="world x (m)", ylabel="world y (m)",
           title=f"{scenes.case.slug}: height map, EE trace by FSM phase")
    ax.legend(fontsize=6, loc="lower left", markerscale=2)

    ax = axes[0, 1]
    frame = np.load(scenes.path / "trajectory.npz", allow_pickle=False)["agent_frames"][0]
    ax.imshow(frame)
    camera = scene.cameras["agentview"]
    palette = plt.cm.tab20(np.linspace(0, 1, 20))
    for k, name in enumerate(m.layer_names[1:], start=1):
        points = layer_surface_points(m, name)
        if len(points):
            u, v, front = project_to_image(points[::2], camera, frame.shape[1], frame.shape[0])
            ax.plot(u[front] - .5, v[front] - .5, ".", ms=1, color=palette[k % 20])
    contrast = overlay_contrast(m, frame, camera)
    ax.set(xlim=(0, frame.shape[1]), ylim=(frame.shape[0], 0),
           title=f"map tops projected on recorded agentview (plate-bowl {contrast['difference']:.0f})")
    ax.axis("off")

    stride = 2
    gx, gy = np.meshgrid(xs[::stride], ys[::stride], indexing="ij")
    for ax, phase in ((axes[1, 0], "MOVE_ABOVE"), (axes[1, 1], "TRANSPORT")):
        index = next((i for i, d in enumerate(decisions) if d.phase == phase), None)
        if index is None:
            ax.text(.5, .5, f"{phase} not reached by the live FSM", ha="center",
                    transform=ax.transAxes)
            ax.axis("off")
            continue
        state_map = build_map(scenes.at(index), scenes.task)
        z = arrays["ee_xyz"][index, 2] if phase == "TRANSPORT" else m.table_z + 0.10
        xyz = np.stack([gx, gy, np.full(gx.shape, z)], axis=-1)[..., None, :]
        rollout = dict(ee_xyz=xyz, ee_quat_xyzw=arrays["ee_quat_xyzw"][index],
                       gripper_qpos=arrays["gripper_qpos"][index])
        features = clearance_features(rollout, decisions[index], state_map)
        cost = np.sqrt(np.minimum(features.cost, 0.0025))
        cmap = ListedColormap(plt.cm.magma(np.linspace(0, 1, 256)))
        image = ax.imshow(cost.T, origin="lower", extent=m.extent, cmap=cmap)
        fig.colorbar(image, ax=ax, label="sqrt(clearance cost) (m), clipped at 0.05")
        held = decisions[index].held_object is not None
        ax.set(xlabel="world x (m)", ylabel="world y (m)",
               title=f"{phase} cost, EE at z={z:.3f} m" + (" (carrying bowl)" if held else ""))
    fig.tight_layout()
    fig.savefig(output, dpi=72)
    plt.close(fig)
    return contrast


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="20261019T210917210892Z")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/heightmaps")
    parser.add_argument("--cases", nargs="*", help="Episode slugs; default all recorded")
    parser.add_argument("--figure-tasks", default="0,3,4,5,7,9")
    args = parser.parse_args(argv)
    root = REPO / "data/nominal" / args.run_id
    slugs = args.cases or sorted(p.name for p in root.glob("task*_init*_seed*") if p.is_dir())
    figure_tasks = {int(t) for t in args.figure_tasks.split(",") if t}
    (args.output / "figures").mkdir(parents=True, exist_ok=True)
    rows, failures = [], []
    for slug in slugs:
        started = time.perf_counter()
        row = dict(case=slug)
        try:
            scenes = ArchiveScenes(root / slug)
            row.update(task=scenes.task.__dict__, success=scenes.metadata.get("success"),
                       map=build_map(scenes.at(0), scenes.task).summary())
            row["contacts"] = contact_agreement(scenes)
            arrays, decisions = nominal_phases(root / slug, scenes.case.task_id)
            row["fsm_phases"] = dict(Counter(d.phase for d in decisions))
            row["nominal_clearance"] = nominal_clearance(scenes, arrays, decisions)
            row["ordering"] = ordering_check(scenes, arrays, decisions)
            if scenes.case.init_state_idx == 0:
                shifts = shift_check(scenes.at(0), scenes.task)
                measured = [s for s in shifts if s["status"] == "measured"]
                row["shift"] = dict(checks=len(shifts), measured=len(measured),
                                    max_error_m=max(s["error_m"] for s in measured),
                                    clipped=[s for s in shifts if s["status"] != "measured"])
                if row["shift"]["max_error_m"] > SHIFT_TOLERANCE_M:
                    failures.append(f"{slug}: shift error {row['shift']['max_error_m']:.4f} m")
                if scenes.case.task_id in figure_tasks:
                    row["overlay"] = figure(scenes, arrays, decisions,
                                            args.output / "figures" / f"{slug}.png")
            for check in row["ordering"]:
                if check["status"] == "measured" and not (check["monotone"]
                                                          and check["lowest_collides"]):
                    failures.append(f"{slug}: {check['phase']} candidate costs not ordered")
            row["status"] = "ok"
        except Exception as error:  # recorded per case; the run continues
            row.update(status="error", error=f"{type(error).__name__}: {error}",
                       traceback=traceback.format_exc(limit=3))
            failures.append(f"{slug}: {row['error']}")
        row["seconds"] = round(time.perf_counter() - started, 2)
        rows.append(row)
        print(f"{slug}: {row['status']} ({row['seconds']} s)", flush=True)
    with (args.output / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    summary = dict(run_id=args.run_id, cases=len(rows),
                   errors=sum(r["status"] == "error" for r in rows), failures=failures,
                   shift_tolerance_m=SHIFT_TOLERANCE_M, ordering_offsets_m=ORDER_OFFSETS_M)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
