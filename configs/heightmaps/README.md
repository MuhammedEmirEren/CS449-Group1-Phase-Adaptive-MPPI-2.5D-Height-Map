# Height-map and clearance configuration

[`heightmap.json`](heightmap.json) defines the world-frame grid with 5 mm cells and 3 × 3 supersampling. It also sets height and undercut guards, query and boundary behavior, gripper geometry in the end-effector frame, and footprint sample spacing.

Each phase has contact margins, a clearance weight, and limits on intended penetration for specific object roles. Distances are in metres, and squared clearance violations are in square metres before normalization. The Task 4 override marks the drawer as requiring a cavity-aware fallback. Saved maps carry the configuration hash for reproducibility. [Height-map contract](../../docs/architecture/heightmaps.md)
