# 03 - Manipulation FSM and phase action masks

**Owners:** Sude, Ata, Emir. **Status:** portable integration implemented; live providers pending.
Read [package C](../../docs/sources/03_manipulation_fsm_and_phase_action_masks.pdf).

The [integration guide](../../docs/setup/phase_integration.md) describes the
implemented contracts, composition service and audit CLI. The
[validation record](../../docs/reports/phases/acceptance.md) retains all 30 cases
and documents the remaining semantic/video/runtime gates; no live phase success
is claimed by the interface implementation.

## Implement here

`src/phase_mppi/phases/` owns phase states, transition guards, recovery, action
masks and nominal-reference alignment. Thresholds/dwell times live in
`configs/phases/`. Inspect cached nominal traces from step 1 before choosing them.

## States, guards and targets

| Phase | Guard for progress | Initial perturbation choice |
| --- | --- | --- |
| MOVE_ABOVE | EE aligned above current bowl with support clearance | XY |
| APPROACH | EE reaches a calibrated grasp pose relative to live bowl | XYZ |
| GRASP | Sustained bilateral contact and bowl/EE motion consistency | Keep nominal gripper/rotation |
| LIFT | Bowl clears its actual support and remains held | Z |
| TRANSPORT | Held bowl aligns with current plate at safe height | XY |
| PLACE | Bowl descends to plate-relative placement geometry | XYZ |
| RELEASE/RETREAT | Separation and/or official completion, then safe retreat | Nominal release first |

These are starting design choices, not validated universal masks. Construct masks
from the actual action metadata; the inherited seven-action OSC_POSE stack is
checked at runtime. Closing a gripper is a command; verified grasp is a state.

1. Define entry/exit hysteresis, minimum dwell, contact confirmation and timeout.
   Track explicit failure/recovery reasons; reset every episode.
2. Detect nominal grasp/lift/place events offline, compare labels with videos and
   expose reference segments per phase. Align by events/progress rather than `t`
   because shifted episodes can take longer.
3. Recompute current targets from live bowl/plate/support geometry. Use nominal
   relative offsets as priors, not stale nominal absolute coordinates.
4. Track held-object offset/footprint; clear it on slip/drop. Test failed grasp,
   loss after lift, out-of-order states, NaNs and stalled progress.
5. Add elevated supports for tasks 3/5/7/9; task 4 needs a PRE_EXTRACT phase or
   explicit conservative fallback. Unsupported behavior must be visible.

## Critical masking rule

`candidate[t] = reference[t] + mask[t] * noise[t]`.

The mask controls **perturbations**, not the nominal action. Multiplying the entire
action by a mask would erase necessary nominal rotation, Z or gripper motion.
Decide and log phase transitions during a planning horizon: first freeze the live
phase over the short horizon; later consider rollout-specific phases only if
tested consistently in both MPPI variants.

## Handoff

`FSM.update(WorldState, previous, NominalRef) -> PhaseOutput` contains phase name,
world target pose, D-dimensional mask, reference segment/cursor, progress, held
object information, transition reason and status. Step 4 uses intended-contact
and held-object data; step 5 uses masks/targets; step 2 records failure phase.
Save transition JSONL, phase-labelled traces and a timeline with video indices.

## Acceptance gate

- [ ] Offline labels checked on each available successful task trace; missing traces explicit.
- [ ] Online task 0 nominal/+5 cm reacts to geometry and contact, not recorded timestamps.
- [ ] Hysteresis/dwell prevent oscillation; reset and negative cases are tested.
- [ ] Every phase returns a finite correctly shaped mask, target and reason.
- [ ] Elevated/drawer tasks have validated handling or an explicit unsupported status.

## Presentation questions

**Why an FSM?** Different manipulation stages need different freedoms; simulator
truth supplies an inspectable first implementation without training a classifier.

**Why hysteresis?** Near a threshold, noisy contact/pose readings could otherwise
switch phases repeatedly. Different entry/exit conditions stabilize decisions.

**Does reducing dimensions guarantee improvement?** No. A poor mask can exclude
the recovery motion needed after a shift. Report mask-related failures.

**What if the bowl slips?** Possession must be rechecked; return to a recovery
phase or terminate with a reason instead of transporting an imaginary held object.

