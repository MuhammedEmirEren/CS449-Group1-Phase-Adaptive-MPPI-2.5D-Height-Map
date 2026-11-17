# Height maps and clearance: validation record

Recorded 2026-10-25 on branch `heightmaps-clearance` (base `9026b01`), Python 3.12.14,
NumPy 2.x, against the Git LFS collection `20261019T210917210892Z`. The checks below
are offline on recorded simulator state; a live-simulator check was added on
2026-10-26 (see [Live simulator check](#live-simulator-check)) and the step-2 shifted
variants on 2026-11-17 (see [Shifted variants](#shifted-variants-settled-by-physics)).
No MPPI run was executed, so this record supports the map/cost interface, not task
success.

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
| Carried-object refresh | Bowl layer rebuilt as it moves; old location empty; refreshed map equals a fresh build | Robot-only motion never rebuilds; exact pose comparison (see calibration) |
| Tests | 51 height-map tests pass (25 synthetic, 26 recorded) | Full suite: 227 passed; 1 pre-existing notebook-staleness failure on `main` |

`cases.jsonl` was regenerated on 2026-10-26 after the exact refresh. Every table in
this record is unchanged; only map rebuild counts and sub-micrometre clearance values
differ, and `summary.json` is identical.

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

## Live simulator check

Recorded 2026-10-26 on macOS (arm64), Python 3.12.14, robosuite 1.4.0, MuJoCo 3.8.1,
hf-libero 0.1.4, no VLA. Reproduce: `python scripts/check_heightmaps_live.py` (writes
`outputs/heightmaps_live/`: JSON, live overlays and side-by-side replay videos).

| Case | Live vs archived map at reset | Replay | Map error over replay | Stale cells | Live shifts |
| --- | --- | --- | --- | --- | --- |
| task 0 init 0 | 6e-14 m | 78 steps, success | <= 6e-9 m | 0 | 12/12, error < 1e-16 m |
| task 3 init 0 | 1e-13 m | 83 steps, success | <= 5e-9 m | 0 | 12/12 |
| task 4 init 0 | 4e-11 m | 118 steps, success | <= 2e-8 m | 0 | 12/12 |
| task 5 init 2 | not comparable (see note) | 97 steps, success | <= 1e-7 m | 0 | 12/12 |
| task 7 init 0 | 3e-13 m | 113 steps, success | <= 4e-8 m | 0 | 12/12 |
| task 9 init 0 | 3e-13 m | 111 steps, success | <= 3e-8 m | 0 | 12/12 |

- The restored live frame equals the recorded agentview frame in every case, and the
  plate-minus-bowl overlay contrast is 44-72, as offline.
- Replay map error compares a fresh live build with a build of the archived state at
  every step; robot EE paths agree within 1e-9 m. Stale cells count cells where the
  refreshed map differs from a fresh build. Before the exact refresh (below) they
  were nonzero in tasks 4 (2 steps, up to 309 cells) and 5 (6 steps, up to 366 cells).
- Live shifts translate the bowl and plate free joints by +-5 cm in X/Y and +10 cm in
  X and Y, then call `sim.forward()` without a physics step: they confirm the live map
  follows the simulator, not that the shifted scene is stable.
- Task 5 init 2's archived initial bowl geometry differs from its restored snapshot by
  0.38 mm (the known initial-pose inconsistency of this provisional case), which flips
  edge cells; from step 1 on the live and archived maps agree. Task 5 inits 0/1 are
  recorded failures without replay and are not used.

## Shifted variants, settled by physics

Recorded 2026-11-17 on macOS (arm64), same runtime, on every valid variant of the frozen
manifest [20261116T224228Z](../../../data/manifests/variants/20261116T224228Z/README.md)
(436 cases, all ten tasks, inits 0-2). Each case starts with `reset_case`, so objects
were shifted through their free joints and then settled for 10 physics steps.
Reproduce: `python scripts/check_heightmaps_variants.py --videos --output <new-dir>`
(about 25 minutes). Evidence: [variants/summary.json](variants/summary.json),
[variants/cases.jsonl](variants/cases.jsonl), [variants/figures](variants/figures).

| Check | Result |
| --- | --- |
| Cases | 436/436 passed, 0 errors; every reset equals its manifest reset hash |
| Moved footprints follow the realized shift | 1,030 moved layers, all inside the grid; centroid error max 4.2 mm, mean 0.2 mm (one cell is 5 mm) |
| Unmoved footprints stay | 2,022 layers; 36 moved at all, max 4.3 mm (the task-5 bowl rocking on the ramekin) |
| Refresh from the nominal map | Rebuilt in 436/436 cases, every moved layer detected, result equal to a fresh build in 436/436 |
| Map lands on the objects in the live camera | Plate-minus-bowl contrast 31-88 on every case (their nominal scenes 42-80) |
| Bowl support contacts vs MuJoCo | Table 239 TP / 197 TN; elevated supports and other objects 197 TP, 1 FP, 14 FN, 2,404 TN |
| Replay with a refresh every step | 24 variants (first valid per family, init 0), 2,976 steps: map rebuilt every step, 0 stale cells |

- The 14 missed contacts are task 0 init 2: the bowl leans on the ramekin's side,
  9 mm below its top. The nominal scene has the same side contact; a 2.5D map cannot
  represent it (see the offline table above).
- The false contact is task 8 init 2 `object_only/x-0.05`: a bowl corner reaches
  0.6 mm below the top of the neighbouring bowl's footprint without touching it.
  The map errs on the conservative side.
- The lowest overlay contrast (31, task 8 init 1 `object_only/x+0.10`) is still
  clearly positive: the map stays on the dark bowl and the bright plate.
- Replays execute the recorded nominal actions on the shifted scene. The robot
  pushes and lifts objects, and 5 of the 24 replays even succeed; the refreshed map
  equalled a fresh build at every one of those steps.

## Calibration decisions made from this data

- The gripper footprint uses measured collision bounds in the EE frame; the finger
  inner faces equal `gripper_qpos` within 0.2 mm. Using the measured opening rather
  than the open width removed nearly all false MOVE_ABOVE/table hits.
- Footprint samples are at most 5 mm apart (one cell); the thinnest obstacle parts are
  4.4 mm (stove) and 7.5 mm (ramekin). The carried bowl's base is filled at that
  spacing after a synthetic test showed corner-only points could straddle a post.
- Under the carried bowl, a forbidden surface below an intended-contact surface (the
  table under the plate) is skipped; fingers keep the table forbidden under the bowl.
- `refresh_map` compares layer poses exactly instead of with a 0.1 mm accumulated
  tolerance. Across all 3,476 recorded states the tolerance left a cached map that
  differed from a fresh build in 4 states of tasks 4/5 (1-7 cells, 28-62 mm one-cell
  edge shifts) and in 80 consecutive task-5 states (1 cell, 1.3 mm). Stale values were
  within the 0.8 mm rasterization bound sideways, so collision safety was not at risk,
  but the map depended on history, breaking reproducibility and the planned 1e-7 MPPI
  isolation checks. Resting objects jitter every step, so maps are now rebuilt about
  once per control step (~50 ms), not per candidate.

## Not yet validated

- Live maps, including the 436 shifted variants, were checked on macOS only; the
  Colab/Linux runtime has not run the live scripts.
- Margins and weights are unvalidated defaults until MPPI runs online.
- Task 4 needs exact collision checks or a constrained fallback (every candidate is
  flagged `requires_exact_check`). The FSM also marks it unsupported.
- Full-arm and self-collision are outside the 2.5D model.
