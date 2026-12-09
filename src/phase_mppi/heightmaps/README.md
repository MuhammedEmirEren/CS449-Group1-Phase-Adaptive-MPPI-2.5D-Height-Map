# 2.5D height maps

[`scene.py`](scene.py) reads recorded or live collision geometry and resolves task roles such as the bowl, plate, and support. [`heightmap.py`](heightmap.py) rasterizes per-object layers on a world-frame grid and refreshes moved geometry.

[`clearance.py`](clearance.py) evaluates batches of candidate trajectories against the map. It samples the gripper and carried-object footprints and uses phase-specific margins and intended contact rules. [`diagnostics.py`](diagnostics.py) produces camera overlays and checks map alignment, shift tracking, and agreement with selected MuJoCo contacts. [`config.py`](config.py) validates the grid and clearance settings.

[Map and clearance contract](../../../docs/architecture/heightmaps.md) · [Validation report](../../../docs/reports/heightmaps/acceptance.md)
