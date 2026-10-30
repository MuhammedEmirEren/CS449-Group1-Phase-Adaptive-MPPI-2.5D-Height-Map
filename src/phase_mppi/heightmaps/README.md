# Height maps

Implemented (work package 4). `scene.py` reads world collision geometry from a recorded
scene archive (`ArchiveScenes`) or a live simulator (`scene_from_sim`, lazy import) and
resolves bowl/plate/support roles from the task predicates. `heightmap.py` rasterizes
per-object 2.5D layers with validity and undercut flags (`build_map`, `refresh_map`).
`clearance.py` scores batched MPPI rollouts with gripper and carried-object footprints
and phase-specific margins/intended contacts (`clearance_features`). `diagnostics.py`
provides camera overlays, MuJoCo contact agreement and shift tracking. `config.py`
validates `configs/heightmaps/heightmap.json`. See
[the contract](../../../docs/architecture/heightmaps.md).
