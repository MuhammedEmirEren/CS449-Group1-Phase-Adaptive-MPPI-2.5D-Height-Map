"""Make the website's simulator figures from saved archives (read-only).

Writes PNG figures to ``website/assets/figures/``:

* ``variations.png``: the original Task 3 scene and its three 10 cm shift families
* ``heightmap.png``: a saved reset height map, projected into the agentview camera and
  shown top-down in the same orientation as that camera
* ``phases.png``: one archived frame per manipulation phase of a successful episode

Object positions come from the saved traces; the camera comes from the nominal scene
archive (Git LFS). Requires numpy, matplotlib, Pillow and ffmpeg on PATH.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from phase_mppi.heightmaps.diagnostics import project_to_image  # noqa: E402

EVAL = REPO / "data" / "evaluation"
NOMINAL = REPO / "data" / "nominal" / "20261019T210917210892Z"
OUT = REPO / "website" / "assets" / "figures"
SMALL_VIDEOS = EVAL / "gemini-decision-1" / "shift-5-10cm" / "cases"
SMALL_TRACES = EVAL / "libero-spatial-108" / "traces" / "nominal_replay"
TEAL, ORANGE, INK = (35, 103, 95), (192, 132, 67), (32, 36, 40)
SCALE = 3


def camera(task, init=0):
    folder = NOMINAL / f"task{task:02d}_init{init:03d}_seed0"
    info = json.loads((folder / "scene_geometry.json").read_text(encoding="utf-8"))
    states, static = np.load(folder / "scene_states.npz"), np.load(folder / "scene_geometry.npz")
    i = info["camera_names"].index("agentview")
    return dict(pos=states["cam_xpos"][0, i], xmat=states["cam_xmat"][0, i], fovy_deg=float(static["cam_fovy"][i]))


def frame(video, index=0):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "frame.png"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{index})",
                        "-vframes", "1", str(target)], check=True)
        return Image.open(target).convert("RGB").copy()


def small_video(stem):
    return SMALL_VIDEOS / stem / "videos" / "gemini_decision_1" / f"{stem}.mp4"


def state0(stem, trace_dir=SMALL_TRACES):
    with np.load(trace_dir / f"{stem}.npz") as z:
        return z["bowl_pose_wxyz"][0, :3], z["plate_pose_wxyz"][0, :3]


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def to_px(points, cam, size=256):
    u, v, _ = project_to_image(np.atleast_2d(points), cam, size, size)
    return np.column_stack([u, v]) * SCALE


def arrow(draw, start, end, color, width=6):
    start, end = np.asarray(start, float), np.asarray(end, float)
    draw.line([tuple(start), tuple(end)], fill=color, width=width)
    direction = (end - start) / (np.linalg.norm(end - start) + 1e-9)
    normal = np.array([-direction[1], direction[0]])
    head = [tuple(end), tuple(end - 22 * direction + 11 * normal), tuple(end - 22 * direction - 11 * normal)]
    draw.polygon(head, fill=color)


def ring(draw, center, color, radius=24):
    x, y = center
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], outline=color, width=4)


def variations():
    """Original scene and the three families for Task 3, Init 0, +10 cm along world x."""
    task, shift = 3, "x+0.10"
    cam = camera(task)
    stems = {family: f"task03_init000_seed0_{family}_{shift}"
             for family in ("object_only", "goal_only", "coordinated_layout")}
    bowl_original = state0(stems["goal_only"])[0]   # goal-only leaves the bowl in place
    plate_original = state0(stems["object_only"])[1]  # object-only leaves the plate in place
    panels = [("Original scene", Image.open(NOMINAL / "task03_init000_seed0" / "agent.png")
               if (NOMINAL / "task03_init000_seed0" / "agent.png").exists()
               else frame(NOMINAL / "task03_init000_seed0" / "agent.mp4"), [])]
    titles = {"object_only": "Object-only shift", "goal_only": "Goal-only shift",
              "coordinated_layout": "Coordinated-layout shift"}
    for family, stem in stems.items():
        bowl, plate = state0(stem)
        moves = []
        if np.linalg.norm(bowl - bowl_original) > 0.01:
            moves.append((bowl_original, bowl, TEAL))
        if np.linalg.norm(plate - plate_original) > 0.01:
            moves.append((plate_original, plate, ORANGE))
        panels.append((titles[family], frame(small_video(stem)), moves))
    size, pad, head = 256 * SCALE, 24, 70
    canvas = Image.new("RGB", (len(panels) * size + (len(panels) + 1) * pad, size + head + pad), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (title, image, moves) in enumerate(panels):
        x0 = pad + i * (size + pad)
        tile = image.resize((size, size), Image.LANCZOS)
        tile_draw = ImageDraw.Draw(tile)
        for old, new, color in moves:
            a, b = to_px(old, cam)[0], to_px(new, cam)[0]
            ring(tile_draw, a, color)
            arrow(tile_draw, a, b, color)
        canvas.paste(tile, (x0, head))
        draw.text((x0, 18), title, fill=INK, font=font(34))
    canvas.save(OUT / "variations.png", optimize=True)
    return dict(task=task, shift=shift, stems=stems)


def heightmap():
    """Saved reset map for Task 3 object-only +5 cm: camera overlay and camera-aligned top view."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    stem = "task03_init000_seed0_object_only_x+0.05"
    base = EVAL / "libero-spatial-108" / "heightmaps" / stem
    meta = json.loads(Path(f"{base}.json").read_text(encoding="utf-8"))
    with np.load(f"{base}.npz") as z:
        height, layers, valid = z["height"], z["layers"], z["valid"]
    res, (x0, y0), table = meta["resolution_m"], meta["origin_xy"], meta["table_z"]
    nx, ny = height.shape
    xs, ys = x0 + (np.arange(nx) + .5) * res, y0 + (np.arange(ny) + .5) * res
    above = np.where(valid, np.clip(height - table, 0, None), np.nan) * 100  # cm
    cmap = LinearSegmentedColormap.from_list("height", ["#F7F8F7", "#B9D3CE", "#4E8C83", "#23675F", "#16403B"])
    vmax = float(np.nanmax(above))

    fig, (ax_cam, ax_map) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=150,
                                         gridspec_kw=dict(width_ratios=[1, 1.08]))
    cam = camera(3)
    image = np.asarray(frame(small_video(stem)))
    ax_cam.imshow(image)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    occupied = valid & (above > 0.3)
    pts = np.column_stack([gx[occupied], gy[occupied], height[occupied]])
    u, v, front = project_to_image(pts, cam, image.shape[1], image.shape[0])
    order = np.argsort(pts[:, 2])
    ax_cam.scatter(u[order], v[order], c=above[occupied][order], cmap=cmap, vmin=0, vmax=vmax, s=1.2, alpha=.55,
                   linewidths=0)
    ax_cam.set_xlim(0, image.shape[1])
    ax_cam.set_ylim(image.shape[0], 0)
    ax_cam.set_title("Map tops projected into the evaluation camera", fontsize=11, loc="left")
    ax_cam.axis("off")

    # Camera-aligned top view: the agentview camera looks along -x, so +x points down the
    # image and +y points to the left (checked by projecting the world axes).
    origin, plus_x, plus_y = to_px([[0, 0, table], [0.1, 0, table], [0, 0.1, table]], cam) / SCALE
    assert plus_x[1] > origin[1] and plus_y[0] < origin[0], "agentview orientation changed"
    view = above[:, ::-1]
    extent = [ys[-1] + res / 2, ys[0] - res / 2, xs[-1] + res / 2, xs[0] - res / 2]
    im = ax_map.imshow(view, cmap=cmap, vmin=0, vmax=vmax, extent=extent, interpolation="nearest")
    names = meta["layers"]
    roles = {v: k for k, v in meta["roles"].items()}
    for idx, name in enumerate(names):
        if name == "table" or name not in roles:
            continue
        top = layers[idx]
        mask = np.isfinite(top) & (top > table + 0.002)
        if not mask.any():
            continue
        i, j = np.nonzero(mask)
        cx, cy = xs[i].mean(), ys[j].mean()
        if roles[name] == "bowl":  # the bowl sits on its support; label it just behind
            cx -= 0.07
        ax_map.annotate(roles[name], (cy, cx), color="#202428", fontsize=10, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#E2E5E3", alpha=.9))
    ax_map.set_xlabel("world y (m), increasing to the left as in the camera view")
    ax_map.set_ylabel("world x (m), increasing toward the camera")
    ax_map.set_title("Same map from above, in camera orientation", fontsize=11, loc="left")
    cbar = fig.colorbar(im, ax=ax_map, fraction=.04, pad=.02)
    cbar.set_label("height above table (cm)")
    for ax in (ax_map,):
        for spine in ax.spines.values():
            spine.set_color("#E2E5E3")
        ax.tick_params(colors="#626970", labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "heightmap.png", facecolor="white")
    plt.close(fig)
    return dict(stem=stem, resolution_m=res, shape=[nx, ny], max_height_cm=round(vmax, 1))


def phases():
    """One frame from the middle of each phase of a successful archived episode."""
    stem = "task07_init000_seed0_goal_only_x+0.05"
    trace = SMALL_VIDEOS / stem / "traces" / "gemini_decision_1" / f"{stem}.npz"
    with np.load(trace) as z:
        labels = [str(p) for p in z["action_phase"]]
    order = ["MOVE_ABOVE", "APPROACH", "GRASP", "LIFT", "TRANSPORT", "PLACE", "RELEASE"]
    frames = []
    for name in order:
        steps = [i for i, p in enumerate(labels) if p == name]
        if steps:
            frames.append((name, steps[len(steps) // 2] + 1))
    size, pad, head = 256 * 2, 16, 56
    canvas = Image.new("RGB", (len(frames) * size + (len(frames) + 1) * pad, size + head), "white")
    draw = ImageDraw.Draw(canvas)
    video = small_video(stem)
    for i, (name, index) in enumerate(frames):
        x0 = pad + i * (size + pad)
        canvas.paste(frame(video, index).resize((size, size), Image.LANCZOS), (x0, head))
        draw.text((x0, 12), name.replace("_", " ").title(), fill=INK, font=font(30))
    canvas.save(OUT / "phases.png", optimize=True)
    return dict(stem=stem, frames=frames)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    record = dict(variations=variations(), heightmap=heightmap(), phases=phases())
    (OUT / "figures.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
    print(json.dumps(record, indent=1, default=str))


if __name__ == "__main__":
    main()
