"""Evidence that maps agree with the simulator: camera overlays, contacts and shifts."""

import gzip
import json

import numpy as np

from phase_mppi.heightmaps.heightmap import BOX, HeightMap, build_map, refresh_map
from phase_mppi.heightmaps.scene import ArchiveScenes, SceneGeometry
from phase_mppi.vla.dataset import file_hash

_CORNERS = np.array(np.meshgrid([-1., 1.], [-1., 1.], [-1., 1.])).reshape(3, -1).T


def project_to_image(points, camera, width, height):
    """Project world points into recorded policy-input pixels (continuous coordinates).

    MuJoCo cameras look along -z with +y up. A raw render is vertically flipped and the
    inherited 180-degree input rotation then leaves a horizontal mirror relative to a
    pinhole projection, so u is mirrored. Verified on agentview frames of all ten tasks
    (see ``overlay_contrast``); other camera conventions are not supported here.
    Returns (u, v, in_front).
    """
    points = np.asarray(points, dtype=float)
    rotation = np.asarray(camera["xmat"], dtype=float).reshape(3, 3)
    local = (points - np.asarray(camera["pos"], dtype=float)) @ rotation
    depth = -local[..., 2]
    focal = 0.5 * height / np.tan(np.deg2rad(camera["fovy_deg"]) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = width - (width / 2 + focal * local[..., 0] / depth)
        v = height / 2 - focal * local[..., 1] / depth
    return u, v, depth > 0


def layer_surface_points(height_map: HeightMap, name, min_height_m=0.001):
    """World XYZ of a layer's top surface at occupied cell centres."""
    top = height_map.layers[height_map.layer_index(name)]
    mask = np.isfinite(top) & (top > height_map.table_z + min_height_m)
    xs, ys = height_map.cell_centers()
    i, j = np.nonzero(mask)
    return np.column_stack([xs[i], ys[j], top[i, j]])


def overlay_contrast(height_map, image, camera, transform=None):
    """Plate-minus-bowl mean image intensity under the projected map layers.

    The black target bowl is dark and the plate bright, so a correct world-to-image
    mapping gives a large positive value; a wrong mirror, Z sign or frame mixes them.
    ``transform`` optionally alters (u, v) to score an alternative convention.
    """
    h, w = image.shape[:2]
    gray = np.asarray(image, dtype=float).mean(axis=-1)
    means = {}
    for role in ("bowl", "plate"):
        u, v, front = project_to_image(layer_surface_points(height_map, height_map.roles[role]),
                                       camera, w, h)
        if transform is not None:
            u, v = transform(u, v, w, h)
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        ok = front & (iu >= 0) & (iu < w) & (iv >= 0) & (iv < h)
        means[role] = float(gray[iv[ok], iu[ok]].mean()) if ok.any() else float("nan")
    return dict(bowl_mean=means["bowl"], plate_mean=means["plate"],
                difference=means["plate"] - means["bowl"])


def object_points(scene: SceneGeometry, name):
    """World corner points of every box geom in a layer."""
    layers, _ = scene.layer_geoms()
    pieces = []
    for g in layers[name]:
        if int(scene.geom_type[g]) != BOX:
            raise ValueError("contact diagnostics expect box collision geometry")
        pieces.append((_CORNERS * scene.geom_size[g]) @ scene.geom_xmat[g].T + scene.geom_xpos[g])
    return np.vstack(pieces)


def load_contacts(scenes: ArchiveScenes):
    path = scenes.path / "contacts.jsonl.gz"
    if file_hash(path) != scenes.metadata["artifact_sha256"]["contacts.jsonl.gz"]:
        raise ValueError("contact sidecar checksum mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [row["state_index"] for row in rows] != list(range(len(scenes))):
        raise ValueError("contact rows are not aligned with scene states")
    return rows


def contact_agreement(scenes: ArchiveScenes, tolerance_m=0.005, stride=1):
    """Compare map-predicted bowl support contacts with recorded MuJoCo contacts.

    For each state and each other layer, the bowl's lowest clearance against that
    layer's top surface is computed. A predicted contact is clearance <= tolerance;
    the truth is any recorded geom contact between the two layers. Side contacts are
    invisible to a top-down map and appear as misses by construction.
    """
    contacts = load_contacts(scenes)
    bowl = scenes.task.bowl
    scene = scenes.at(0)
    height_map = build_map(scene, scenes.task)
    layers, _ = scene.layer_geoms()
    owner = {g: name for name, ids in layers.items() for g in ids}
    counts = {name: dict(tp=0, fp=0, fn=0, tn=0) for name in height_map.layer_names
              if name != bowl}
    worst_penetration = {name: 0.0 for name in counts}
    examples = []
    for index in range(0, len(scenes), stride):
        scene = scenes.at(index)
        height_map, _ = refresh_map(height_map, scene, scenes.task)
        points = object_points(scene, bowl)
        touching = set()
        for c in contacts[index]["contacts"]:
            a, b = owner.get(c["geom1"]), owner.get(c["geom2"])
            if bowl in (a, b) and a != b:
                touching.add(b if a == bowl else a)
        for name in counts:
            z, *_rest, inside = height_map.query_height(points[:, :2], include=(name,))
            ok = inside & np.isfinite(z)
            clearance = float(np.min(points[ok, 2] - z[ok])) if ok.any() else np.inf
            predicted, actual = clearance <= tolerance_m, name in touching
            key = ("tp" if actual else "fp") if predicted else ("fn" if actual else "tn")
            counts[name][key] += 1
            if actual:
                worst_penetration[name] = min(worst_penetration[name], clearance)
            if predicted != actual and len(examples) < 20:
                examples.append(dict(state_index=index, layer=name, predicted=predicted,
                                     recorded_contact=actual, clearance_m=clearance))
    return dict(case=scenes.case.to_dict(), bowl=bowl, tolerance_m=tolerance_m,
                states=len(range(0, len(scenes), stride)), counts=counts,
                min_clearance_when_touching_m=worst_penetration, disagreements=examples)


def shift_check(scene: SceneGeometry, task, height_map=None, shifts_m=(0.033, 0.05, 0.10)):
    """Translate each movable object in +x/+y and confirm its map footprint follows.

    Returns per-object measured centroid displacement and error against the requested
    shift. Objects whose shifted footprint leaves the grid are reported, not hidden.
    """
    height_map = height_map or build_map(scene, task)
    results = []
    for name in height_map.layer_names:
        if name == "table":
            continue
        before = height_map.footprint_centroid(name)
        for distance in shifts_m:
            for axis, unit in (("x", (1., 0., 0.)), ("y", (0., 1., 0.))):
                offset = distance * np.asarray(unit)
                shifted = build_map(scene.translate_object(name, offset), task, height_map.config)
                after = shifted.footprint_centroid(name)
                new = np.isfinite(shifted.layers[shifted.layer_index(name)])
                row = dict(layer=name, axis=axis, requested_m=distance)
                if before is None or after is None:
                    row.update(status="outside_grid")
                else:
                    moved = np.subtract(after, before)
                    clipped = (new[[0, -1]].any() or new[:, [0, -1]].any()
                               or bool(height_map.provenance["outside_grid"])
                               or bool(shifted.provenance["outside_grid"]))
                    row.update(status="clipped_at_edge" if clipped else "measured",
                               measured_xy_m=moved.tolist(),
                               error_m=float(np.linalg.norm(moved - offset[:2])))
                results.append(row)
    return results
