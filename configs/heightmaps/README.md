# Map and clearance configuration

`heightmap.json` uses the same parameter envelope as the phase configs: every
parameter has exactly value, unit, rationale and evidence. It sets the world grid
(table bounds, 5 mm cells, 3x3 supersampling), height/undercut guards, query mode,
out-of-bounds policy, measured gripper geometry in the EE frame, footprint spacing
(must not exceed the cell size) and per-phase margins, weights and intended
contacts (role -> maximum penetration in metres). Task 4 overrides `fidelity` to
`cavity_fallback_required`. `load_config(task_id)` merges and validates;
the file hash is saved with every map. Margins are unvalidated defaults pending
online calibration; distances are metres and costs are m^2 before step-5 weights.
