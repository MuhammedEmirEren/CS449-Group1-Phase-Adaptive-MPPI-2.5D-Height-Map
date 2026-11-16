# Case reset and scene-variant contract, version 1

Implemented in `src/phase_mppi/environment/` (work package 2). `variants.py` is portable
(NumPy only); `cases.py` needs the LIBERO/robosuite runtime and imports it lazily.
Configuration: [`configs/environment/variants.json`](../../configs/environment/README.md).
Frozen cases: [`data/manifests/variants/`](../../data/manifests/variants/README.md).

## API

```python
from phase_mppi.common.contracts import CaseKey
from phase_mppi.environment.cases import reset_case, apply_variant, validate_variant

case = CaseKey(task_id=0, init_state_idx=0, seed=0, variant_id="coordinated_layout/y-0.05")
obs, world, report = reset_case(env, case)   # observation, read-only WorldState, VariantReport
validation = validate_variant(env, report)   # dict(status, valid, reasons, checks); restores start
```

Every method starts a case with `reset_case`. It raises for an unsupported variant;
`apply_variant` instead returns the report with `status="unsupported"` and its reason.

## Variant IDs and families

`variant_id` is `nominal` or `<family>/<axis><signed shift>`, e.g. `object_only/x+0.05`.
Shifts are world-axis translations in metres: a positive shift is a positive world
coordinate, independent of the camera view. Generated shifts are +-0.05/+-0.10 m in X
and in Y (24 per init state). Combined XY shifts are not generated.

| Family | Moved together |
| --- | --- |
| `object_only` | The target bowl with its movable support stack (cookie box in task 3, ramekin in task 5) |
| `goal_only` | The plate (with anything resting on it) |
| `coordinated_layout` | Every movable object resting on the table, with everything stacked on it |

Groups come from the task's own BDDL initial predicates (`on`/`in`), never from task
IDs. The cabinet and the stove are fixtures without a free joint and never move;
objects resting on them stay. A family whose target rests on a fixture (tasks 4/7/9
for `object_only` and `coordinated_layout`) is `unsupported`, not invalid.

## How a case starts

1. Fixed reset: `reset_fixed(init_state_idx, seed)`. The LeRobot wrapper itself runs
   10 LIBERO no-op steps after loading the init state so objects settle.
2. Variant: add the shift to the free-joint position of every object in the group,
   zero their velocities, `sim.forward()`, then run the same 10 no-op steps again so
   a shifted scene settles exactly as a nominal one does.
3. Measure each moved object's realized displacement and hash the full snapshot.

`reset_hash` is the SHA-256 content hash of the full physics/controller/sensor/RNG
snapshot (the same fingerprint the MPPI rollout adapter compares). It identifies a
start within one runtime; rendering and floating point can differ across machines,
so the manifest also stores every object's pose for a tolerance comparison elsewhere.

## Validity checks

`validate_variant` runs on the state `apply_variant` produced and restores it exactly
afterwards (the reset hash is checked). Reasons are machine-readable:

| Reason | Check |
| --- | --- |
| `placement_unstable` | A moved object's realized displacement after settling differs from the request by more than 5 mm |
| `off_table` | A moved object's collision corner is within 2 cm of the table edge |
| `penetration` | A contact involving a moved object is deeper than 2 mm |
| `new_contact` | A moved object touches something it did not touch in the nominal reset |
| `relation_<kind>_lost` / `_ambiguous` | The target bowl no longer satisfies its language relation, or no longer uniquely |
| `out_of_reach` | Bowl or plate farther than 0.90 m horizontally from the robot base (a filter, not IK) |
| `starts_successful` / `succeeds_while_settling` | The official goal already holds |
| `settle_unstable` | In a private 1 s no-op trial settle, an object moves >5 mm or tilts >5 deg more than in the nominal trial settle |
| `support_lost` | A LIBERO `on`/`in`/`open` initial predicate that held in the nominal reset no longer holds after the trial settle |

Language relations come from the target bowl's initial table region: `between_A_B`
(projection inside the middle 60% of segment AB and within 5 cm of it), `next_to_X`
(within 20 cm of X), `table_center` (within 8 cm of the centre region). The other
black bowl must satisfy the relation at least 3 cm worse, so the instruction still
names one bowl. Bowls on an object or fixture keep their relation through LIBERO's
own predicates. Thresholds are project choices recorded with rationale in the config.

The nominal reset is validated with the same checks and is expected to be valid.
Task 5's bowl rocks on the ramekin rim even nominally, which is why stability is
measured relative to the nominal trial settle. LIBERO's own `on(bowl, ramekin)`
predicate is false in the nominal task-5 reset (its 3 cm centre rule), so it is not
used as a support check there.

## WorldState

Frozen, read-only copy of one instant: case, reset hash, time, controller spec, EE
pose (XYZW), joint and gripper positions, every object pose (XYZ + WXYZ), bowl/plate
roles, official success, grasp flag, contacts between map layers/robot/floor with
their signed distance, and the `SceneGeometry` that `build_map` consumes. It is not a
handle on the simulator. Converting it into the phase provider's observation type is
the online driver's job.

## Limitations

- Fixtures cannot move, so tasks 4/7/9 only have `goal_only` variants.
- Thresholds are unvalidated project defaults except where the config cites a
  measurement. Changing one changes the manifest; regenerate and refreeze it.
- Validity is a property of the start state. It does not establish that a variant is
  solvable by the robot.
