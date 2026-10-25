# Height maps and clearance: validation record

Recorded 2026-10-25 on branch `heightmaps-clearance` (base `9026b01`), Python 3.12.14,
NumPy 2.x, against the Git LFS collection `20261019T210917210892Z`. All checks are
offline on recorded simulator state. No live simulator, shifted variant or MPPI
run was executed, so this record supports the map/cost interface, not task success.

Reproduce: `python scripts/evaluate_heightmaps.py --output <new-dir>`, which writes
`summary.json`, `cases.jsonl` (one row per episode) and `figures/`, then
`python -m pytest tests/test_heightmaps.py tests/test_heightmaps_recorded.py`.

## Observed results

| Check | Result | Scope |
| --- | --- | --- |
| Episodes processed | 30/30, 0 errors, 0 hard-check failures | All recorded tasks 0-9, inits 0-2 (28 native successes) |
| Map build | 200 x 240 cells at 5 mm, table Z 0.900 m, 174 exact boxes per scene, max rise 0.279 m | ~50 ms per build |
| Camera overlay | Map tops land on the recorded objects for tasks 0/3/4/5/7/9 (figures); plate-minus-bowl intensity 44-72 for all ten tasks | Mirrored-u convention; other conventions fail on some tasks |
| Shift tracking | 420/420 rigid +x/+y shifts of 3.3/5/10 cm: footprint centroid error <= 3.0 mm | Synthetic translations of the recorded geometry; tolerance one cell |
| Candidate ordering | 49/49 measured cases monotone; highest path free, lowest colliding | 8-step nominal XY path at +15...-3 cm about the tallest obstacle; MOVE_ABOVE and TRANSPORT |
| Carried-object refresh | Bowl layer rebuilt as it moves; old location empty | Robot-only motion never rebuilds |
| Tests | 48 new height-map tests pass (24 synthetic, 24 recorded) | Full suite: 224 passed; 1 pre-existing notebook-staleness failure on `main` |

### MuJoCo contact agreement (bowl support contacts, all states, 30 episodes)

A predicted contact means the bowl's lowest point is within 5 mm of a layer's top.

| Bowl against | TP | FP | FN | TN | Note |
| --- | --- | --- | --- | --- | --- |
| Table (tabletop tasks) | 434 | 3 | 0 | 1,598 | FP at sub-millimetre separations |
| Elevated support: cookie box (3), stove (7), cabinet top (9) | 451 | 25 | 0 | 453 | Deepest touching clearance -6.6 mm (stove) |
| Cabinet drawer (task 4) | 173 | 15 | 0 | 178 | Clearance -50 mm: bowl is under the cabinet top (undercut) |
| Ramekin (task 5) | 240 | 34 | 154 | 312 | Bowl rests on the rim by its outer wall: a side contact |
| Plate | 37 | 41 | 0 | 3,398 | FP while hovering just above the plate |
| Other objects | 1 | 6 | 40 | 15,298 | 39 FN: task-0 bowl touching the ramekin side |

Every miss is a side contact or an undercut, which a single top height per cell cannot
represent by construction. No support contact from above was missed.

### Nominal trajectories under live FSM phases (all 30 episodes)

Each recorded state is scored as a one-step rollout with the measured EE pose and
finger opening, using the FSM's actual phase, held object and intended pairs.

| Phase | States | With violation | Max forbidden violation | Main objects |
| --- | --- | --- | --- | --- |
| MOVE_ABOVE | 890 | 22 | 25.7 mm | target bowl |
| APPROACH | 197 | 0 | 0 | - |
| GRASP | 558 | 159 | 13.4 mm | ramekin, table, stove, plate (within the 5 mm margin of nearby surfaces) |
| LIFT | 109 | 10 | 8.4 mm | ramekin (task 5 support) |
| TRANSPORT | 586 | 36 | 36.7 mm | plate |
| PLACE | 143 | 6 | 8.0 mm | plate |
| RELEASE | 26 | 1 | 0.1 mm | plate |
| START / RECOVER / DONE | 967 | 572 | 65 mm | non-planning phases (task 4 never leaves START) |

Interpretation, not a map defect:

- The nominal policy descends onto the bowl and the plate while the live FSM still
  reports MOVE_ABOVE / TRANSPORT (APPROACH often lasts one state). Step 3 owners may
  want earlier APPROACH/PLACE transitions; with the current labels, MPPI will
  correctly be discouraged from that early descent.
- GRASP violations are the fingertips coming within the 5 mm margin of the table or a
  neighbouring object. They are small (<= 13.4 mm, cost <= 1.8e-4 m^2).
- In RECOVER/DONE the bowl is no longer reported as held while it is still in the
  gripper, so it reads as an obstacle. These phases do not plan.
- Finger-to-bowl penetration needed up to 44 mm below the per-cell rim maximum,
  which set the 50 mm finger/bowl tolerance (see limitations).

## Calibration decisions made from this data

- The gripper footprint uses measured collision bounds in the EE frame; the finger
  inner faces equal `gripper_qpos` within 0.2 mm. Using the measured opening rather
  than the open width removed nearly all false MOVE_ABOVE/table hits.
- Footprint samples are at most 5 mm apart (one cell); the thinnest obstacle parts are
  4.4 mm (stove) and 7.5 mm (ramekin). The carried bowl's base is filled at that
  spacing after a synthetic test showed corner-only points could straddle a post.
- Under the carried bowl, a forbidden surface below an intended-contact surface (the
  table under the plate) is skipped; fingers keep the table forbidden under the bowl.

## Not yet validated

- Live simulator maps (`scene_from_sim`) and real step-2 shifted variants: the code
  mirrors the recording archive's field access but has not run against LIBERO here.
- Margins and weights are unvalidated defaults until MPPI runs online.
- Task 4 needs exact collision checks or a constrained fallback (every candidate is
  flagged `requires_exact_check`). The FSM also marks it unsupported.
- Full-arm and self-collision are outside the 2.5D model.
