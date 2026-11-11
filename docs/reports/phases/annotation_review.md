# Phase annotation, alignment and masks: review record

Owner: Sude (work package 03, 40%). Implementation and the first-pass frame
review were AI-assisted (Claude). Sude then watched the labelled review videos
(`scripts/make_review_video.py`) for all 16 reviewed cases: 15 confirmed and one
corrected (task 5 init 1). Each record in
[annotation_reviews.json](annotation_reviews.json) carries the reviewer, status
and owner notes. The other 14 cases are `not_reviewed`.

This record covers offline evidence only. It does not prove the online task-0
nominal/+5 cm gate, MPPI improvement or physical grasp accuracy.

## Results at a glance

Code `a15adc3` (implementation unchanged since `4bc7c09`), config SHA-256 `451eec53...`, implementation hash `ef6850a0...`,
clean worktree. Exact identities: [strict_summary.json](annotation/strict_summary.json),
[provisional_summary.json](annotation/provisional_summary.json).

| Check | Result |
| --- | --- |
| Episodes with an annotation outcome | 30/30, 0 errors, both strict and `--allow-provisional` runs |
| Original successes / strict references | 28/30 / 26 (unchanged; never rewritten) |
| Reference segment tables | 26 strict, 27 with explicit provisional opt-in (task 5 init 2) |
| Illegal FSM transitions in labels | 0 |
| Grasp confirmed by the FSM | 22 episodes in the strict run (24 with the provisional profile) |
| FSM/video disagreements found | 5 (task 3/2, 6/1, 7/0, 5/1, 5/2), confirmed by Sude, reported to Ata |
| Episodes with owner video review | 16 (15 confirmed, 1 corrected); 14 not reviewed |
| Self-alignment: cursor equals the true action index | 99.4-100% of states per phase (reference-profile mapping) |
| Full test suite | All pass except `test_notebook`, which fails identically on `main` (Windows CRLF checkout) |
| Ruff (src, scripts, tests) | Passed |

Reproduce from the repository root (local core environment + Git LFS data):

```powershell
.venv\Scripts\python scripts/annotate_phases.py --include-diagnostics --frames `
  --reviews docs/reports/phases/annotation_reviews.json --output outputs/phases/offline/strict
.venv\Scripts\python scripts/annotate_phases.py --include-diagnostics --allow-provisional --frames `
  --reviews docs/reports/phases/annotation_reviews.json --output outputs/phases/offline/provisional
.venv\Scripts\python scripts/check_phase_alignment.py --output outputs/phases/alignment_check/self_alignment.json
.venv\Scripts\python -m pytest tests/test_phase_annotation.py tests/test_phase_alignment.py tests/test_phase_masks.py
```

Per-case artifacts (`labels.npz`, `events.jsonl`, `segments.json`, `review.json`,
`timeline.png`, `frames.png`) stay under `outputs/` (git-ignored); only summaries,
ledgers, the strict reference-segment table and four figures are kept here.

### All 30 cases

`obs` observed once, `cut` legitimately cut off by native success (RELEASE/RETREAT
only), `MISS` missing, `n/e` not evaluated because the core stopped first
(unsupported or provisional profile), `amb` ambiguous. Task 5 rows come from the
explicit provisional run; in the strict run all three are `n/e`
(`provisional_profile_requires_opt_in`). Task 7/0 shows `cut` for placement, but
its RECOVER entry (false loss, disagreement B) is in the recovery column.

| Task/init | Registered | Orig. success | Phases (strict) | Grasp | Clear | Arrive | Place | Release | Recovery | Review |
|---|---|---|---|---|---|---|---|---|---|---|
| 0/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 0/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 0/2 | unavailable | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 1/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 1/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 1/2 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > DONE | obs | obs | obs | cut | cut | - | — |
| 2/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 2/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 2/2 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 3/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 3/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 3/2 | verified | True | MOVE > APPR > GRASP > DONE | MISS | MISS | MISS | cut | cut | - | Sude |
| 4/0 | verified | True | START > DONE | n/e | n/e | n/e | n/e | n/e | - | Sude |
| 4/1 | verified | True | START > DONE | n/e | n/e | n/e | n/e | n/e | - | — |
| 4/2 | verified | True | START > DONE | n/e | n/e | n/e | n/e | n/e | - | — |
| 5/0 (prov. run) | unavailable | False | MOVE > APPR > GRASP > RECOV | MISS | n/e | n/e | n/e | n/e | obs | Sude |
| 5/1 (prov. run) | unavailable | False | MOVE > APPR > GRASP > LIFT > RECOV | obs | MISS | n/e | n/e | n/e | obs | Sude (corrected) |
| 5/2 (prov. run) | provisional | True | MOVE > APPR > GRASP > LIFT > RECOV > DONE | obs | MISS | n/e | n/e | n/e | obs | Sude |
| 6/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 6/1 | verified | True | MOVE > APPR > GRASP > RECOV > DONE | MISS | MISS | MISS | cut | cut | obs | Sude |
| 6/2 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 7/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > RECOV > DONE | obs | obs | obs | cut | cut | obs | Sude |
| 7/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 7/2 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 8/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 8/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > DONE | obs | obs | obs | cut | cut | - | — |
| 8/2 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |
| 9/0 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | Sude |
| 9/1 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > DONE | obs | obs | obs | cut | cut | - | — |
| 9/2 | verified | True | MOVE > APPR > GRASP > LIFT > TRANS > PLACE > REL > DONE | obs | obs | obs | obs | cut | - | — |

### Coverage by task

| Task | Requirement | Evidence |
| --- | --- | --- |
| 0/1/6/8 | Relational bowl, live plate | Reviewed 0/0, 1/0, 6/0, 8/0: the target bowl moves, distractors stay. Roles come from the BDDL goal, not an array slot. 0/2 is diagnostic only. |
| 2 | Table-centre semantics | 2/0 reviewed: the centre bowl moves, the second bowl does not. Shift validity is step-2 work. |
| 3/5/7/9 | Elevated support | Grasp/lift from the cookie box (3/0), stove (7/1) and cabinet top (9/0) agree with video. 3/2 and 7/0 are disagreements. Task 5 is provisional only. |
| 4 | Drawer | The FSM returns `fallback_required: drawer_extraction_unvalidated` from the first state; all events `n/e`. Video shows the VLA lifting the bowl from the open drawer. A defined output, not validated drawer support. |
| 5 | Ramekin, provisional | init 0: the VLA grasps the ramekin (0.18 m lift) while the bowl slides 0.12 m; the FSM never confirms a grasp (correct negative). init 1: bowl lifted 0.108 m, FSM LIFT, then a false `possession_lost` at s86 while still held (disagreement E); the real drop is at s156-157 (Sude). init 2: provisional reference, disagreement C. |

No all-ten strict coverage is claimed: task 4 has no manipulation segments and
task 5 has only a provisional development reference.


## What was built

| Deliverable | File | Tests |
| --- | --- | --- |
| Episode-to-phase annotation using the live FSM core | `src/phase_mppi/phases/annotation.py` | `tests/test_phase_annotation.py` |
| Reproducible all-case CLI and ledger | `scripts/annotate_phases.py` | real-data run below |
| Event segments, progress, bounded cursor, horizon truncation | `src/phase_mppi/phases/alignment.py`, `configs/phases/alignment.json` | `tests/test_phase_alignment.py` |
| Name-resolved reduced/full-space masks and safe perturbation | `src/phase_mppi/phases/masks.py`, `configs/phases/masks.json` | `tests/test_phase_masks.py` |
| Synthetic scripted episodes (closed loop through the real FSM) | `tests/fixtures/phases/sude/scripted_episodes.py` | used by annotation tests |

Annotation calls `phases.fsm.advance` with `guards.load_profile` exactly as the
live core does. No guard threshold is duplicated in another rule engine. The FSM
decides; annotation records and classifies what it decided.

### Conventions

- T actions, T+1 states/video frames. State/frame `t` precedes action `t`.
  `state_phase[T+1]`; `action_phase[T] = state_phase[:-1]`. Terminal state `T`
  is labelled (usually `DONE`) but owns no action.
- Action segments are half-open `[a_start, a_stop)` within `[0, T]`. State
  events use explicit state indices. The two conventions are never mixed.
- An event at state `s` has `frame_range [s-1, s]`: the guard became true
  between those two observations.
- Every artifact carries CaseKey, trajectory/artifact SHA-256, original
  success/replay flags, reference status, FSM profile hash, config hash, code
  revision and analysis ID. Original data and flags are never modified.

### Event outcomes

`observed` (exactly one occurrence), `ambiguous` (repeated, e.g. after a
recovery), `missing` (with a reason such as `no_grasp_confirmed`) and
`unobserved_terminated_by_native_success`. The last one is not a failure:
LIBERO terminates the recording at official success, often while the bowl is
being placed, so RELEASE/RETREAT are legitimately unobserved. A missed grasp is
`missing`, never `unobserved`.

### Alignment

- The reference is chosen by exact suite/task/init/seed through the registered
  loader; no other initialization is borrowed. Without a permitted reference,
  planning is disabled with an explicit reason; labelling still proceeds.
- The live FSM phase selects the reference segment (first contiguous run of that
  phase in the annotated reference; later runs are listed as ambiguities).
- Progress: `1 - |EE - live target| / |EE - live target at phase entry|` on the
  phase's axes (MOVE_ABOVE/TRANSPORT XY, LIFT/RETREAT Z, APPROACH/PLACE XYZ).
  The target is the FSM's live bowl/plate-relative target, so a shifted bowl
  changes progress; nominal absolute XYZ is never used. GRASP/RELEASE are
  stationary and use real steps since entry.
- Progress to cursor: offline, each reference segment stores its own monotone
  progress profile (future reference states are allowed there). Online, the
  cursor is the last reference action whose progress does not exceed the live
  progress. On the 26 strict references this reproduces the true action index in
  99.4-100% of states (linear mapping: median lag 2-5 actions), with a lead of at
  most 2 actions inside a phase. See [self_alignment.json](annotation/self_alignment.json).
- Cursor: monotonic within one phase entry, at most `max_cursor_advance_steps`
  (3) per real update, never outside the segment. A geometric phase keeps one
  action available because it ends by an FSM event; stationary phases truncate to
  zero horizon (nonplanning `reference_horizon_exhausted`). No padding.
- Repeated identical state input does not advance. A RECOVER phase is
  nonplanning, so the facade drops alignment memory; re-entering MOVE_ABOVE
  starts a fresh entry at the segment start (`phase_entered`).

### Masks

`candidate = reference + mask * noise`, applied to a copy. Only active
coordinates are noised and clipped to the actual controller bounds; inactive
coordinates are bit-for-bit the reference. Zero noise or an all-zero mask
returns the reference. Indices are resolved by semantic name; missing,
duplicate or unknown names, rotation/gripper masks, nonfinite noise, wrong
shapes and out-of-bound references raise errors.

| Phase | reduced | full_space |
| --- | --- | --- |
| MOVE_ABOVE | dx, dy | dx, dy, dz |
| APPROACH | dx, dy, dz | dx, dy, dz |
| GRASP | none | dx, dy, dz |
| LIFT | dz | dx, dy, dz |
| TRANSPORT | dx, dy | dx, dy, dz |
| PLACE | dx, dy, dz | dx, dy, dz |
| RELEASE | none | dx, dy, dz |
| RETREAT | none | dx, dy, dz |
| START / PRE_EXTRACT / RECOVER / DONE | none (nonplanning) | none (nonplanning) |

Both profiles keep nominal rotation and gripper (version-1 contract; team
decision 2026-11-10). A 6-D full-space comparator needs a reviewed contract
change in `service.py`, `configuration.py` and `controllers/mppi.py`.

### Worked seven-action example

Reference action (normalized OSC_POSE inputs, not centimetres):
`[dx, dy, dz, drot_x, drot_y, drot_z, gripper] = [0.20, -0.10, -0.30, 0.05, -0.02, 0.10, 1.0]`.
Noise `[0.05, -0.08, 0.04, 0.3, 0.3, 0.3, -2.0]`.

| Phase | Mask | Candidate |
| --- | --- | --- |
| MOVE_ABOVE | `[1,1,0,0,0,0,0]` | `[0.25, -0.18, -0.30, 0.05, -0.02, 0.10, 1.0]` |
| LIFT | `[0,0,1,0,0,0,0]` | `[0.20, -0.10, -0.26, 0.05, -0.02, 0.10, 1.0]` |
| GRASP | all zero | reference unchanged, including the close command |

The wrong form `mask * (reference + noise)` in MOVE_ABOVE would give
`[0.25, -0.18, 0, 0, 0, 0, 0]`: it erases the descent, the wrist rotation and the
close command. `mask * reference` erases them too.

## Disagreements for Ata (guard traces + frames)

Thresholds were not changed; these are inputs for the FSM owner.

**A. Native grasp flag vetoes a visible grasp (task 3 init 2, task 6 init 1).**
Both finger contacts are True from s51 (3/2) and s60 (6/1), the bowl rises to
0.10 m / 0.14 m above its support and is placed on the plate, but LIBERO's
`grasped` flag is False in every state. `grasp_evidence` returns False whenever
the native flag is False, so the FSM stays in GRASP (3/2) or stalls into RECOVER
(6/1) until native success. Figure: [task03_init002_native_veto.png](annotation/figures/task03_init002_native_veto.png).

**B. False possession loss during placement (task 7 init 0).** At s91 all finger
contacts and the native flag drop for one frame, and the held drift reaches
0.019 m (> `relative_translation_m` 0.015). Loss is confirmed at s93, but both
cameras show the bowl still between the fingers through s93; the episode succeeds
at s113. Figure: [task07_init000_false_loss.png](annotation/figures/task07_init000_false_loss.png).

**C. Flickering native flag after lift (task 5 init 2, provisional).** The flag
alternates True/False from s42 while the bowl is still held (slightly tilted).
`possession_lost` is confirmed, then `recovery_not_safe`; native success later.
Uncertain: the tilt may be real in-hand slip.

**E. Early false loss, real drop missed (task 5 init 1; found by Sude).** At s86
both finger contacts and the native flag are True and the bowl is held, but held
drift reaches 0.0177 m with 0.30 rad of in-hand rotation, so `possession_lost` is
confirmed. The real drop happens at s156-157: contacts and flag become False and
the bowl falls from 1.05 m to 0.91 m. The core is already in RECOVER, so this
drop is not logged as its own event. B, C and E share one pattern: a bowl that
tilts in the hand exceeds the translation-drift threshold although it is still held.

**D. Grasp confirmation lags lift onset.** LIFT segments are 1-7 actions
(median 3) because the bowl is often already partly raised when co-motion is
confirmed (e.g. 3/0 s59-61).

Failure timeline example: [task05_init001_timeline_failure.png](annotation/figures/task05_init001_timeline_failure.png).
Normal timeline: [task00_init000_timeline.png](annotation/figures/task00_init000_timeline.png).

## Handoff to MPPI (step 5)

- Reference segment medians (actions): MOVE_ABOVE 14, APPROACH 27, GRASP 16,
  LIFT 3, TRANSPORT 16, PLACE 16, RELEASE 2. With `horizon: 12`, LIFT planning is
  truncated to about 3 steps and RELEASE to about 2, so a Z-only LIFT correction
  has very little horizon. Table: [reference_segments_strict.json](annotation/reference_segments_strict.json).
- The cursor stops at the phase boundary; `usable_horizon` is the real remaining
  length. GRASP/RELEASE exhaust to zero (nonplanning) if the FSM has not changed
  phase yet; the driver must handle `reference_horizon_exhausted`.
- Masks: `MaskPolicy.from_config(config.components["masks"], mode)` with mode
  `reduced` or `full_space`. Both keep rotation/gripper exactly nominal, so
  `candidate[..., inactive] == reference[..., inactive]` holds bit for bit.
- Alignment component: `PhaseAligner(AlignmentPolicy.from_config(...), segments)`
  with `ReferenceSegments.from_dict(...)` per reference. Segments must carry the
  same `progress_policy` as the live policy, or the linear fallback is used
  (visible in `next_memory["mapping"]`).

## Alignment failure case

Task 3 init 2 is a strict, replay-verified reference, but the FSM never left GRASP
in it (disagreement A). Its segment table has only MOVE_ABOVE, APPROACH and GRASP.
A live task-3 init-2 episode that reaches LIFT therefore gets
`reference_phase_missing:LIFT`, and the facade disables planning with
`reference_segment_unavailable`. The failure is visible and is not filled with
another initialization's segment. The same holds for all three task-4 references
(START only).

## Handoff to Emir (integration)

- The adapter that turns the live core's `PhaseObservation`/`PhaseDecision` into
  the contract types (`providers:build_components`) is not written here, by team
  decision. `MaskPolicy` and `PhaseAligner` already have the `PhaseComponents`
  signatures `mask(observation, decision)` and `align(observation, decision, ref, memory)`.
- Ata's decision can be `running` with `planning_allowed=False` (e.g. possession
  unknown). The contract has no field for that; the adapter must map it to a
  nonplanning status rather than a zero mask, or MPPI would execute the nominal.
- `tests/test_phase_configuration.py` was updated: the repository now has
  masks.json/alignment.json, and the missing-config path is tested in a temp dir.
- The facade discards alignment memory on nonplanning steps, so after RECOVER a
  phase restarts at its segment start (tested).

## Limitations

- Offline labels and video review are not online evidence: the task-0
  nominal/+5 cm gate, MPPI behaviour and any improvement remain untested.
- Mask and progress choices are design defaults; only self-alignment on recorded
  references was measured. Alignment in shifted scenes is untested.
- Single seed, three initializations; no generalization claim.
- Owner video review covered 16/30 cases; 14 are `not_reviewed`.


## Presentation answers

- **Why is masking the nominal action wrong?** The mask selects which
  coordinates may be *changed*. Multiplying the action by it deletes the
  coordinates the VLA still needs (Z, rotation, gripper), so the robot would stop
  closing or descending.
- **Why are normalized actions not centimetres?** OSC_POSE inputs in [-1, 1] are
  scaled by the controller (output_max 0.05 m translation per step here) and act
  relative to the current pose through an impedance controller; the realized
  motion depends on dynamics and contact.
- **How does event alignment handle a slower episode?** The segment comes from
  the FSM phase, and the cursor from geometric progress, so a slower episode just
  holds the cursor longer inside the same segment; it does not drift into the next
  phase because nominal time passed.
- **Why must a nearest-pose match not skip grasp?** Before and after GRASP the EE
  is at nearly the same pose. A global nearest-pose search could jump to the lift
  actions without the close command. Searching only inside the live phase's
  segment prevents that.
- **Why freeze the phase over the planning horizon?** Advancing the live FSM on
  imagined candidates would leak state between rollouts and treat the two MPPI
  variants differently. Rollout-specific phases need isolated contexts later.
- **Why is no-grasp not a valid transport segment?** Transport requires a held
  bowl. Without confirmed possession the FSM never enters TRANSPORT, the
  annotation keeps the failure, and no reference segment is fabricated.
- **Why does reduced dimension not guarantee better control?** A mask can
  exclude the correction a shifted scene needs (e.g. LIFT allows only Z). Fewer
  dimensions reduce sampling variance, but this is a hypothesis to be measured.
