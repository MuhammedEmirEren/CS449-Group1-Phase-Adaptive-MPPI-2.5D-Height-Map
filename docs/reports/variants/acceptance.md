# Scene variants: validation record

Recorded 2026-11-17 on branch `scene-variations` (base `154cb625`) in a live LIBERO
simulator on macOS arm64 (Python 3.12.14, MuJoCo 3.8.1, robosuite 1.4.0, hf-libero
0.1.4), no VLA. This record supports the case reset and the frozen variant manifest,
not any controller result. Manifest:
[20261116T220024Z](../../../data/manifests/variants/20261116T220024Z/README.md).

Reproduce: `python scripts/build_variant_manifest.py --output <new-dir>` (about 17
minutes), then `python -m pytest tests/test_variants.py tests/test_cases_live.py`.

## Observed results

| Check | Result |
| --- | --- |
| Tasks load, render, reset; official success readable | 10/10 tasks, 30/30 init states; no case raised |
| Nominal cases | 30/30 valid under the same checks |
| Repeat reset | 467/467 valid cases reproduce their reset hash and every object pose exactly from a fresh fixed reset |
| Restore after validation | Every validated case restored to its exact reset hash |
| Valid placements | Realized displacement within 3.7 mm of the request; deepest moved-object contact 0.05 mm |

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
| 8 | next to plate | 13 | 14 | 24 |
| 9 | on wooden cabinet | unsupported | 21 | unsupported |

437 of 720 variants are valid: 255 of the +-5 cm and 182 of the +-10 cm shifts.
Reasons among the 139 invalid variants (a case can have several): placement
unstable 79, new contact 56, penetration 49, settle unstable 44, relation lost 59
(table centre 22, between 19, next to 18), off table 20, out of reach 18, support
lost 8. No variant started successful.

Typical causes, confirmed on the contact sheets in `figures/` (init 0):

- `object_only` in task 0 pushes the bowl into the plate or the ramekin (X) or out
  of the space between them (Y +-10 cm).
- `goal_only/y-0.10` drops the plate onto the cookie box in most tasks; physics then
  ejects it, sometimes off the table. These are caught as `placement_unstable`.
- Task 2's "table centre" survives +-5 cm shifts but not +-10 cm (8 cm limit).
- In task 3, bowl and cookie box moved +10 cm in Y hit the plate; the bowl falls
  off the box (`support_lost`).

## Decisions made from this data

- Shifted cases settle with the same 10 LIBERO no-op steps the LeRobot wrapper
  already runs after every nominal reset, so variants and nominal cases start alike.
  Their realized displacement is measured after that settle.
- Stability is measured relative to the nominal trial settle. Task 5's bowl rocks on
  the ramekin rim even in the nominal reset (2.4 mm and 10.5 deg in 1 s), which an
  absolute threshold rejected.
- LIBERO's `on(bowl, ramekin)` is false in the nominal task-5 reset (its 3 cm centre
  rule), so only predicates true in the nominal reset are required to survive.
- Fixtures have no free joint. Moving them would need model edits that the MPPI
  worker environment would also have to reproduce, so they stay fixed.

## Not yet validated

- Thresholds are project defaults (see the config); none was tuned on controller
  outcomes. The relation limits encode our reading of the instructions.
- Validity does not mean solvable: no controller or VLA has run on these variants.
- Only macOS was used. Reset hashes are runtime-specific; Colab must compare poses.
- The paired evaluator and its ledger (package 2, part B) are not implemented.
