# Scene variants: validation record

Recorded 2026-11-17 on branch `scene-variations` in a live LIBERO simulator on macOS
arm64 (Python 3.12.14, MuJoCo 3.8.1, robosuite 1.4.0, hf-libero 0.1.4), no VLA. This
record supports the case reset and the frozen variant manifest, not any controller
result. Manifest: [20261116T224228Z](../../../data/manifests/variants/20261116T224228Z/README.md).

Reproduce: `python scripts/build_variant_manifest.py --output <new-dir>` (about 17
minutes), then `python -m pytest tests/test_variants.py tests/test_cases_live.py`.

## Observed results

| Check | Result |
| --- | --- |
| Tasks load, render, reset; official success readable | 10/10 tasks, 30/30 init states; no case raised |
| Nominal cases | 30/30 valid |
| Repeat reset | 466/466 valid cases reproduce their reset hash and every object pose exactly from a fresh fixed reset |
| Process and history independence | Same reset hash in a new process and after an earlier episode closed the gripper (live test) |
| Restore after validation | Every validated case restored to its exact reset hash |
| Valid placements | Realized displacement within 3.7 mm of the request; unmoved objects within 2.2 mm of nominal; deepest moved-object contact 0.05 mm |

Valid variants per task and family (out of 24 per family; tasks 4/7/9 have their
target bowl on a fixture, so `object_only` and `coordinated_layout` are unsupported):

| Task | Target | object_only | goal_only | coordinated_layout |
| --- | --- | --- | --- | --- |
| 0 | between plate and ramekin | 4 | 16 | 24 |
| 1 | next to ramekin | 15 | 21 | 21 |
| 2 | table centre | 11 | 12 | 12 |
| 3 | on cookie box | 21 | 21 | 24 |
| 4 | in top drawer | unsupported | 21 | unsupported |
| 5 | on ramekin | 24 | 20 | 24 |
| 6 | next to cookie box | 13 | 21 | 19 |
| 7 | on stove | unsupported | 21 | unsupported |
| 8 | next to plate | 13 | 13 | 24 |
| 9 | on wooden cabinet | unsupported | 21 | unsupported |

436 of 720 variants are valid: 255 of the +-5 cm and 181 of the +-10 cm shifts.
Reasons among the 140 invalid variants (a case can have several): placement
unstable 79, bystander displaced 73, new contact 56, penetration 49, settle unstable
44, relation lost 59 (table centre 22, between 19, next to 18), off table 20, out of
reach 18, support lost 8. No variant started successful.

Typical causes, confirmed on the contact sheets in `figures/` (init 0):

- `object_only` in task 0 pushes the bowl into the plate or the ramekin (X) or out
  of the space between them (Y +-10 cm).
- `goal_only/y-0.10` drops the plate onto the cookie box in most tasks; physics then
  ejects it, sometimes off the table, and it knocks other objects aside.
- Task 2's "table centre" survives +-5 cm shifts but not +-10 cm (8 cm limit).
- In task 3, bowl and cookie box moved +10 cm in Y hit the plate; the bowl falls
  off the box (`support_lost`).
- Task 8 init 2 `goal_only/y+0.10`: the plate shoves the target bowl 2.4 cm without
  any other symptom. Only `bystander_displaced` rejects it.

## Decisions made from this data

- Shifted cases settle with the same 10 LIBERO no-op steps the LeRobot wrapper runs
  after every reset, and their realized displacement is measured after that. They
  start 10 control steps (0.5 s) after the nominal case of their init state.
- Every reset first clears robosuite's smoothed gripper command and seeds Python's
  RNG with the case seed. Without this the reset hash differed between processes and
  after an earlier episode, and the fingers started up to 3 mm apart. The nominal
  recordings opened a fresh environment per episode, so they were not affected.
- Unmoved movable objects are compared with the nominal scene after the same extra
  settle (5 mm limit). The rocking task-5 bowl moves 1.6 mm over those steps.
- Stability is measured relative to the nominal trial settle. Task 5's bowl rocks on
  the ramekin rim even nominally (2.4 mm and 10.5 deg in 1 s).
- LIBERO's `on(bowl, ramekin)` is false in the nominal task-5 reset (its 3 cm centre
  rule), so only predicates true in the nominal reset are required to survive.
- Fixtures have no free joint. Moving them would need model edits that the MPPI
  worker environment would also have to reproduce, so they stay fixed.

## Review

An independent review of the first manifest (`20261116T220024Z`, commit `5409b09`)
found non-reproducible reset hashes, the missing bystander check, a builder crash
and exit-code gaps for error rows, a failing `VariantReport.to_dict`, an unrestored
environment when a check raised, and an inaccurate claim that variants and nominal
cases start at the same time. All are fixed and covered by tests; this manifest
replaces the first one.

## Not yet validated

- Thresholds are project defaults (see the config); none was tuned on controller
  outcomes. The relation limits encode our reading of the instructions.
- Validity does not mean solvable: no controller or VLA has run on these variants.
- Only macOS was used. Another machine must compare object poses, not hashes.
- The paired evaluator and its ledger (package 2, part B) are not implemented.
