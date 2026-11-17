# Height-map and clearance contract, version 1

Implemented in `src/phase_mppi/heightmaps/` (work package 4). Portable: imports
NumPy only; `scene_from_sim` imports LIBERO/robosuite lazily. Configuration lives in
[`configs/heightmaps/heightmap.json`](../../configs/heightmaps/README.md).
Validation evidence: [acceptance record](../reports/heightmaps/acceptance.md).

## API

```python
from phase_mppi.heightmaps import (ArchiveScenes, scene_from_sim, task_from_sim,
                                   build_map, refresh_map, clearance_features)

scenes = ArchiveScenes(episode_dir)               # recorded, checksummed scene archive
scene, task = scenes.at(t), scenes.task           # or scene_from_sim(env), task_from_sim(env, id)
hmap = build_map(scene, task)                     # SceneGeometry, TaskSpec -> HeightMap
hmap, report = refresh_map(hmap, new_scene)       # rebuild unless no obstacle pose changed
features = clearance_features(rollout, phase_decision, hmap)
features.cost            # (K,) m^2, lower is better; step 5 applies its own weight
features.candidate(k)    # JSON diagnostics for one candidate
```

`SceneGeometry` is the read-only geometry projection of step 2's WorldState (`WorldState.scene`):
current world collision geom types/sizes/poses plus body/object naming. `TaskSpec`
resolves bowl, plate and initial support from the task's own BDDL goal and initial
predicates (no task-ID branches). Support is `table` for tabletop tasks.

## Map

| Field | Meaning |
| --- | --- |
| `origin_xy`, `resolution_m`, `shape` | Lower-left corner of cell (0, 0); 5 mm cells; `layers[l, i, j]` covers `[x0+i*r, x0+(i+1)*r) x [y0+j*r, ...)` |
| `frame`, `table_z` | `world`, metres; table top Z from its collision box (0.900 m in all recorded scenes) |
| `layer_names`, `layers` | Per-object top height (absolute Z, `-inf` where absent); `table` first, then scene objects |
| `height`, `label` | Composite maximum and the layer index that defines it |
| `valid` | Cell lies on the table support; other cells are out of bounds |
| `overhang` | Per-layer 2.5D undercut flags (see limitations) |
| `roles`, `fidelity` | bowl/plate/support layer names; `tabletop` or `cavity_fallback_required` (task 4) |
| `source`, `provenance`, `config` | Scene identity/state index, approximation counts, effective config and hash |

Every collision geom becomes part of its object's layer. Robot links and the floor
plane are excluded; an unknown colliding body becomes a conservative
`unassigned:<body>` layer. Boxes, the only object primitive in the Spatial scenes
(174 per scene), are rasterized exactly: the vertical line through each sample is
intersected with the oriented box, so rotations and tilts use their true projected
extent. Each cell keeps the maximum of a 3x3 sample grid; boxes thinner than the
sample spacing keep their centre cell. Spheres/capsules/cylinders/ellipsoids use
conservative bounding boxes; meshes/height fields are rejected rather than guessed.

Build guards raise `ValueError`: table not horizontal or Z inverted, nonfinite poses,
a layer more than `max_object_height_m` above the table, a missing role layer, or a
config built for a different task. Building takes about 50 ms.

## Queries

`query_height(xy, exclude=(), include=None, mode="cell")` returns `(z, label, i, j,
inside)`. `cell` returns the conservative cell maximum; `bilinear` interpolates cell
centres for plots. Outside the grid or on unsupported cells `inside` is False and
`z` is NaN; the clearance features then apply the out-of-bounds policy (`penalty`:
fixed 0.05 m violation; `reject`: infinite cost).

## Clearance features

Rollout input: `ee_xyz` `(..., H, 3)` plus optional `ee_quat_xyzw` (`(..., H, 4)` or
`(4,)`) and measured `gripper_qpos` (`(..., H, 2)` or `(2,)`). For each footprint point:

```
forbidden violation = max(0, H_forbidden(x, y) + margin_phase - z)
intended violation  = max(0, H_contact(x, y) - max_penetration - z)
step cost           = max_points(forbidden)^2 + max_points(intended)^2 + out_of_bounds^2
candidate cost      = sum over horizon steps          [m^2, lower is better]
```

Footprints, sampled no coarser than the 5 mm map cells:

- **Gripper**: bottom faces of both finger boxes and the hand, in the EE frame
  (measured from the recorded collision geometry; EE +z points down). The finger
  inner faces follow `gripper_qpos` when supplied, otherwise the recorded open width.
  Without orientation a rotation-invariant disk of the open finger half-span is used.
- **Carried object** (when the phase decision holds one): its collision points
  through the FSM's `T_ee_bowl`, plus its base polygon filled at map resolution, so a
  narrow obstacle cannot pass between box corners. Orientation is then required.
  The portable `HeldObject` footprint polygon and lower-surface point are also accepted.

Phase semantics come from `configs/heightmaps/heightmap.json` (`phase_profiles`) plus
the FSM's own intended pairs: a (layer, finger) pair permits gripper contact, a
(held, layer) pair permits carried contact. The held bowl is never a static obstacle.

| Phase | Margin | Gripper may touch | Carried bowl may touch |
| --- | --- | --- | --- |
| MOVE_ABOVE | 0.03 m | - | - |
| APPROACH / GRASP | 0.01 / 0.005 m | bowl (0.05 m) | - |
| LIFT | 0.01 m | - | support (0.005 m) |
| TRANSPORT | 0.03 m | - | - |
| PLACE | 0.01 m | - | plate (0.005 m) |
| RELEASE | 0.005 m | bowl (0.05 m) | plate (0.005 m) |
| RETREAT | 0.02 m | bowl (0.05 m) | - |

Intended contacts are removed from the forbidden surface but bounded by their
penetration tolerance. For the carried object, a forbidden surface lying under a
contact surface in the same cell (the table under the plate) is skipped: it cannot
be reached without penetrating the contact. Fingers keep the table forbidden even
under the bowl. The 0.05 m finger-bowl tolerance reflects a real 2.5D limit: a cell
containing the rim wall stores the rim top, and nominal grasps place the fingers up
to 0.044 m below it, so this term only bounds gross penetration.

Per-candidate diagnostics: `cost`, `weighted_cost` (profile weight), per-step costs,
term sums (`forbidden`, `intended_penetration`, `out_of_bounds`), `max_violation`,
signed `min_clearance` (z minus forbidden height, margin excluded), worst step,
point, cell and object, out-of-bounds and undercut point counts, and
`requires_exact_check`. Step 5 owns normalization and the weighted total with goal,
smoothness and nominal-deviation terms; MPPI needs no gradients.

## Refresh

`refresh_map` compares every obstacle layer's geom membership, positions and
orientations with the map source, exactly. Robot motion alone never rebuilds. Any
change at all (the carried bowl, a pushed object, settling jitter, a new variant)
triggers a full rebuild from the current scene, so the result always equals
`build_map(scene, task)`: the map depends on the current state only, never on how it
was reached, and the old bowl location is never kept as a phantom obstacle. A
different case/variant always rebuilds. Rebuild after every reset/variation.

There is deliberately no tolerance. A former 0.1 mm threshold, accumulated since the
last rebuild, left 1-7 cells stale by up to 62 mm (one-cell edge shifts) in tasks 4
and 5, and for 80 steps when an object stopped below the threshold. In simulation,
resting objects jitter by about 1e-9 m per step, so in practice the map is rebuilt
once per real control step (about 50 ms), not per MPPI candidate.

## Limitations

- One height per cell: free space under overhangs, cabinet lips and inside drawers
  reads as solid. Such cells are flagged in `overhang` (free gap of at least 2 cm
  below occupied geometry, measured on a 5 mm vertical occupancy grid); a footprint
  point below the top surface of a flagged forbidden cell sets `requires_exact_check`.
- **Task 4** (bowl in the top drawer) is `cavity_fallback_required`: every candidate
  has `requires_exact_check`, and costs are conservative. Step 5 must use exact
  MuJoCo collision checks or a constrained fallback there. The live FSM currently
  marks task 4 unsupported as well.
- Robot links other than the gripper footprint, and self-collision, are not modelled.
  A zero clearance cost is not proof of a collision-free robot.
- Side contacts are invisible to a top-down map (see contact agreement).
- Privileged simulator geometry, not perception.

## Camera convention (overlays)

Recorded policy frames (`rotate_images_180=True`) equal a pinhole projection of the
MuJoCo camera mirrored horizontally: `u = W - (W/2 + f x_c / -z_c)`,
`v = H/2 - f y_c / -z_c`, `f = H / (2 tan(fovy/2))`. Verified for all ten tasks by
the plate-versus-bowl intensity check and visual overlays.
