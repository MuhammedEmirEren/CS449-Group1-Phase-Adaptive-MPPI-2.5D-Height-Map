# Phase configuration

`integration.json` freezes the initial phase over a planning horizon and protects
nominal rotation/gripper coordinates. It supplies no manipulation thresholds.
`schema.json` documents the version-1 component envelope; `load_configuration`
and `validate_component_config` implement dependency-free semantic validation.

Component files:

- `fsm.json` (live FSM core): hysteresis, min_dwell_s, timeout_s, max_retries,
  grasp_confirm_steps and loss_confirm_steps, plus geometric guard parameters.
- `masks.json` (`phases/masks.py`): `phase_coordinates` (reduced phase-adaptive
  profile) and `full_space_coordinates` (comparator: XYZ in every manipulation
  phase) for every Phase enum, as named coordinates.
- `alignment.json` (`phases/alignment.py`): cursor_policy=phase_monotonic,
  horizon_end_policy=truncate, progress_features keyed by phase,
  max_cursor_advance_steps and min_entry_distance_m.

Each file has exactly schema_version, kind, controller, parameters,
task_overrides and provenance. Controller semantics are OSC_POSE, relative=true,
world frame, gripper_convention=+1_close_-1_open. A parameter has exactly value,
unit, rationale and a nonempty evidence identifier list. Provenance records the
calibration case-manifest SHA-256 and code revision. These identifiers must point
to real calibration evidence; syntactic validation does not certify that evidence.

Durations use seconds; contact confirmation/retry counts are nonnegative
integers with positive confirmation windows. A hysteresis value maps each guard
name to finite distinct enter/exit thresholds and its unit; direction belongs
to the documented guard. Task overrides use explicit string IDs 0-9 and the
same parameter records. Every effective profile is validated after merging.
The retry parameter uses unit `count`; contact confirmation parameters use
`steps`. Boolean values are not accepted as numeric counts or durations.

Version 1 permits perturbations of named translations only; rotation and
gripper remain nominal. Every phase must have a mask entry, including explicit
empty entries for nonplanning phases. This is a contract, not a validated mask
selection. Mask and alignment values are design defaults marked
`unvalidated_default` in their evidence; they are hypotheses until the MPPI
comparison and online shifted-scene checks exist.
