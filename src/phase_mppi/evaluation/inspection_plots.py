"""Render selected-case diagnostics with physical units and recorded phase boundaries."""

import json

import numpy as np

PHASE_COLORS = dict(MOVE_ABOVE="#008275", APPROACH="#336bd5", GRASP="#9250ae", LIFT="#05769c",
                    TRANSPORT="#bd681e", PLACE="#b62e58", RELEASE="#506128", RETREAT="#777787")
METHOD_COLORS = dict(replay="#79589d", mppi="#007d69", selective="#007d69")
METHOD_LABELS = dict(replay="Nominal VLA replay", mppi="MPPI", selective="Selective MPPI")


def _trace(path):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in ("ee_xyz", "bowl_pose_wxyz", "plate_pose_wxyz", "time_s")}


def _save(fig, filename, plt):
    fig.savefig(filename, dpi=135, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_map(fig, ax, height_map, title, tracks, trace, phases=(), span=None):
    surface = np.ma.masked_where(~height_map.valid | ~np.isfinite(height_map.height), height_map.height)
    image = ax.imshow(surface.T, origin="lower", extent=height_map.extent,
                      interpolation="nearest", cmap="cividis")
    for name, data in tracks.items():
        if data is not None and (name == "replay" or not phases):
            xy = data["ee_xyz"][:, :2]
            ax.plot(*xy.T, color="#e6c1ff" if name == "replay" else "#abf7ef",
                    linestyle="--" if name == "replay" else "-", alpha=.9,
                    label="VLA replay EE" if name == "replay" else "MPPI EE")
    if trace is not None:
        index = 0 if title.startswith("Start") else len(trace["ee_xyz"])-1
        if span is not None:
            index = span["first"] - 1
        for role, marker, color in (("bowl", "o", "#ffffff"), ("plate", "s", "#ffb259")):
            ax.scatter(*trace[f"{role}_pose_wxyz"][index, :2], marker=marker, c=color,
                       edgecolors="#1a3232", s=48, label=role)
        for stage in phases:
            if span is not None and stage is not span:
                continue
            xy = trace["ee_xyz"][stage["first"]-1:stage["last"]+1, :2]
            ax.plot(*xy.T, color=PHASE_COLORS.get(stage["phase"], "#46cfc2"), linewidth=2.6,
                    label=stage["phase"].replace("_", " ").title())
        if span is not None:
            xy = trace["ee_xyz"][span["first"]-1:span["last"]+1, :2]
            ax.scatter(*xy[0], marker="x", color="#f4ffff", s=38, label="Phase start")
            ax.scatter(*xy[-1], marker=">", color="#ffdf8f", s=46, label="Phase end")
    ax.set(title=title, xlabel="World X (m)", ylabel="World Y (m)")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        distinct = dict(zip(labels, handles))
        ax.legend(distinct.values(), distinct.keys(), loc="upper left", bbox_to_anchor=(1.03, 1),
                  fontsize=8, frameon=False)
    fig.colorbar(image, ax=ax, shrink=.72, pad=.03, location="left", label="Occupied top Z (m)")


def render_plots(directory, maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tracks = {name: _trace(directory / name / "trace.npz") for name in maps}
    timelines = {name: json.loads((directory / name / "timeline.json").read_text(encoding="utf-8"))
                 for name in maps}
    plots = {}
    if not tracks:
        return plots
    for name, views in maps.items():
        output = directory / name
        for key, height_map in views.items():
            height_map.save(output / key)
        trace = tracks[name]
        phases = timelines[name]["phases"] if name != "replay" else []
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")
        for key, ax in zip(("start", "final"), axes):
            _plot_map(fig, ax, views[key], "Start of selected scene" if key == "start" else "Final scene",
                      {"replay": tracks.get("replay"), name: trace}, trace, phases)
        _save(fig, output / "height-maps.png", plt)
        plots[f"{name}_map"] = f"{name}/height-maps.png"
        for phase in phases:
            key = f"phase-{phase['first']:03d}"
            if key not in views:
                continue
            fig, ax = plt.subplots(figsize=(9.5, 5.4), layout="constrained")
            _plot_map(fig, ax, views[key], f"{phase['phase'].replace('_', ' ').title()} · step {phase['first']}",
                      {}, trace, phases, phase)
            _save(fig, output / f"{key}.png", plt)

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for name, trace in tracks.items():
        if trace is None:
            continue
        seconds = trace["time_s"] - trace["time_s"][0]
        for i, ax in enumerate(axes):
            ax.plot(seconds, trace["ee_xyz"][:, i], color=METHOD_COLORS[name],
                    label=METHOD_LABELS[name])
            ax.set_ylabel(f"{'XYZ'[i]} (m)")
            ax.grid(alpha=.25)
    planned_method = "mppi" if tracks.get("mppi") is not None else "selective"
    if tracks.get(planned_method) is not None:
        times = tracks[planned_method]["time_s"] - tracks[planned_method]["time_s"][0]
        for phase in timelines[planned_method]["phases"]:
            for ax in axes:
                ax.axvspan(times[phase["first"]-1], times[phase["last"]],
                           color=PHASE_COLORS.get(phase["phase"], "#61796e"), alpha=.12)
    axes[0].legend(frameon=False)
    axes[-1].set_xlabel("Elapsed simulation time (s)")
    fig.suptitle("End-effector trajectory")
    _save(fig, directory / "trajectory.png", plt)
    plots["trajectory"] = "trajectory.png"

    planned = [step for step in timelines.get(planned_method, {}).get("steps", ()) if step["plan"]]
    if planned:
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True, layout="constrained")
        steps = [s["step"] for s in planned]
        for i, (key, label) in enumerate((("correction", "Action correction (norm)"),
                                          ("valid_candidates", "Valid candidates"),
                                          ("effective_sample_size", "Effective sample size"))):
            values = [s["plan"].get(key) for s in planned]
            if key == "correction":
                values = [np.linalg.norm(x) if x is not None else np.nan for x in values]
            axes[i].plot(steps, values, color="#007d69")
            axes[i].set_ylabel(label)
            axes[i].grid(alpha=.25)
        axes[-1].set_xlabel("Executed step")
        _save(fig, directory / "planning.png", plt)
        plots["planning"] = "planning.png"
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
        for ax, series in zip(axes, (
                (("grasp_xy_error_m", "Grasp XY error"), ("grasp_height_error_m", "Grasp height error")),
                (("plate_gap_m", "Bowl bottom to plate"), ("placement_xy_error_m", "Placement XY error")))):
            for key, label in series:
                values = [s["plan"]["guard_metrics"].get(key, np.nan) for s in planned]
                ax.plot(steps, values, label=label)
            ax.set_ylabel("Distance (m)")
            ax.grid(alpha=.25)
            ax.legend(frameon=False)
        axes[-1].set_xlabel("Executed step")
        _save(fig, directory / "geometry.png", plt)
        plots["geometry"] = "geometry.png"
    return plots
