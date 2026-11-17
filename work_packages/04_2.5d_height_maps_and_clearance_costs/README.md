# 04 - 2.5D height maps and clearance costs

**Owners:** Serdar, Yiğit. **Status:** map builder, refresh, clearance features and offline
validation implemented; live-simulator maps checked on six recorded cases and on all
436 valid physics-settled variants of the step-2 manifest (macOS).
See [the contract](../../docs/architecture/heightmaps.md) and
[the validation record](../../docs/reports/heightmaps/acceptance.md).
Read [package D](../../docs/sources/04_2.5d_height_maps_and_clearance_costs.pdf).

## Implement here

`src/phase_mppi/heightmaps/` owns collision-geometry extraction, rasterization,
refresh and clearance features. Grid bounds/resolution and phase margins belong
in `configs/heightmaps/`. Export plots to `outputs/figures/` with scene overlays.

## Map representation and algorithm

1. Read current world-frame collision geoms, poses, rotations and mesh vertices
   from the installed simulator. Resolve table, bowl, plate, ramekin, boxes,
   stove and cabinet roles through step 2's registry.
2. Start with a 0.005-0.010 m XY grid. Save lower-left origin, resolution,
   dimensions, world frame, table Z, validity mask and geom/object provenance.
3. Rasterize occupied height: `H[i,j] = max z` over relevant geometry in the cell.
   Mesh bounding boxes are conservative approximations; rotated boxes need actual
   projected extents. Validate primitive/mesh assumptions rather than treating
   every geom as an axis-aligned box.
4. Separate robot, target and carried bowl from static obstacles. Rebuild after
   reset/variation and update after scene motion; do not leave the old bowl as
   a phantom obstacle. Preserve per-object layers so intended contacts can be
   handled without deleting all collision penalties.
5. Define interpolation and out-of-bounds behavior explicitly. Invalid/outside
   queries should reject a candidate or return a documented conservative penalty.

## Clearance feature

For a lower surface point at `(x,y,z_low)`:

`violation = max(0, H(x,y) + margin - z_low)`

`clearance_cost = violation**2` (metres squared before normalization).

Inflate XY obstacles by gripper/bowl footprint or query several footprint points.
After grasp, the bowl's lowest surface can be below the EE. EE-point clearance
alone can therefore approve a collision. During GRASP allow intended bowl
contact, and during PLACE allow intended plate contact while retaining checks
against other objects and excessive penetration.

`build_map(WorldState, TaskSpec) -> HeightMap`;
`clearance_features(rollout, PhaseOutput, HeightMap) -> per-step/per-candidate features`.
Return minimum clearance, maximum violation and affected geom/cell in addition
to a scalar penalty. Step 5 owns total weighted cost and logs these components.

## Validation and limitations

Test empty free space, increasing penetration, shifted obstacles, rotated meshes,
map edges, missing/NaN cells, target-contact exceptions and carried-object height.
Overlay task-0 traces and at least tasks 3/4/5/7/9 on the actual scene geometry.
Compare selected predicted violations against true MuJoCo contacts.

A single height per XY cannot represent free space under overhangs or inside a
drawer, and cannot check the full arm or self-collision. Task 4 requires exact
geometry checks/constrained fallback; a clear height query is not proof of a
collision-free robot. State any conservative rasterization errors in the report.

## Acceptance gate

- [x] Grid and simulator overlays agree in world coordinates and Z sign (recorded
      agentview frames, all ten tasks; live agentview for tasks 0/3/4/5/7/9).
- [x] Static, moved and carried-object layers update correctly (recorded traces;
      synthetic and live +5/+10 cm shifts, live replays, 436 settled step-2 variants).
- [x] Safe/colliding candidate paths receive sensible ordered costs.
- [x] Contact exceptions are object/phase specific; boundary/NaN behavior is tested.
- [x] Batch queries work for step 5, with task-4 limitations documented.

## Presentation questions

**Why 2.5D?** It retains obstacle height in a compact XY grid, which is convenient
for tabletop clearance costs and fast batch queries.

**Why not a binary occupancy map?** A height map distinguishes going above an
obstacle from intersecting it, which matters during lift and transport.

**Does MPPI need differentiable costs?** No. It samples trajectories and evaluates
their costs; gradients are unnecessary for this controller.

**Where is perception?** The initial map comes from privileged simulator
geometry. Sensor-derived maps are a future extension, not a current claim.

