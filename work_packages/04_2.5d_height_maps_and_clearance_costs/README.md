# 4. 2.5D height maps and clearance costs

The map builder reads collision geometry from saved scenes or the live simulator and projects it onto a world-frame XY grid. Each cell records the highest occupied point. Per-object layers identify what moved, allow the controller to refresh the affected geometry, and let clearance queries handle intended contacts with specific surfaces.

For each point on the gripper or carried bowl's footprint, the controller compares its lower surface height with the occupied height plus a phase-dependent margin. Positive violations contribute a squared clearance cost. The same query can allow intended bowl contact during grasp and plate contact during placement while retaining costs for other obstacles.

The team checked the map against saved scene and camera data from all 30 nominal episodes, ran live map and replay checks on six recorded cases, and tested the settled geometry of all 436 valid variants in the original screen. Diagnostics cover footprint shifts, refresh consistency, contact agreement, clipping at grid edges, and clearance ordering.

Each cell stores one top height, so the map cannot represent cavities and free space under overhangs. This is why the drawer task is unsupported in the controller benchmark. The current implementation uses simulator geometry, and its clearance score covers the gripper and payload footprint.

[Height-map contract](../../docs/architecture/heightmaps.md) · [Validation record](../../docs/reports/heightmaps/acceptance.md) · [Original work-package specification](../../docs/sources/04_2.5d_height_maps_and_clearance_costs.pdf)
