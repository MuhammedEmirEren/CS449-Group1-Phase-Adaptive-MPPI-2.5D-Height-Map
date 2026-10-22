# Phase integration contract, version 1

The portable types and configuration validation are implemented in
`src/phase_mppi/phases/`. They import no simulator, model or GPU library.
Live transition guards, observation extraction, event alignment and mask selection
are supplied separately. Contract validation does not prove those algorithms work.

## Data boundary

`PhaseObservation` is a read-only projection of the environment's WorldState,
not another environment API. All sequences are copied to immutable tuples and
JSON-like mappings are copied and frozen. It contains CaseKey/reset identity,
state index/time, controller specification, EE and named object poses, resolved
bowl/plate roles, native success, optional gripper/grasp/contact evidence and
optional support geometry. Missing contact/support evidence is unknown, not a
positive grasp or clearance result.

Positions are world metres. EE/target `Pose` uses XYZW; archived object poses
use XYZ/WXYZ. `Pose.from_wxyz` performs the explicit reorder. A held-object
transform uses frame `ee`; a planning target must use frame `world`.
Held footprints and lower-surface points are expressed in the EE frame and need
the live EE transform before world-grid queries. `geometry_source` identifies
the approximation. Contact distances are available; contact forces are not.

`ControllerSpec` requires the seven unique named OSC_POSE coordinates and actual
input/output bounds/frequency. Code resolves names, including permutations,
rather than relying on integer indices. Actions remain normalized controller
inputs. Gripper conversion is +1 close / -1 open and is applied only once.

## Component interfaces

`PhaseComponents` declares pure callables:

```python
advance(observation, decision_memory) -> PhaseDecision
align(observation, decision, nominal_reference, alignment_memory) -> AlignmentResult
mask(observation, decision) -> seven_coordinate_mask
observe(trajectory, state_index) -> PhaseObservation  # Offline runner only.
```

The implementation name/version are mandatory. A factory receives the validated
configuration bundle. No built-in placeholder claims to implement manipulation.
Component memory must be finite JSON-like data; arrays, objects and hidden live
simulator handles do not belong in the portable context.

`PhaseDecision` carries phase/status/reason, a live target, verified held-object
geometry, bounded named intended-contact pairs, measured guards and next decision
memory. Status values are running, complete, failed, unsupported, invalid_input
and fallback_required. The phase enum includes the manipulation stages plus
START, RECOVER, DONE and conditional PRE_EXTRACT. A defined enum does not imply
validated drawer handling.

`AlignmentResult` uses half-open action intervals `[start, stop)`, an absolute
cursor, progress in [0,1] and actual usable horizon. `cursor == stop` requires
zero horizon. End padding must not repeat a nonzero action indefinitely.
States/video frames are indexed 0..T and precede actions 0..T-1.

`NominalReference.from_registered` wraps the existing strict/provisional loader
result. An active reference must match suite/task/init/seed; a varied live scene
can use that exact initialization's nominal reference. It cannot borrow another
initialization. A provisional source is never benchmark eligible. Runtime
rollout-isolation validation remains a separate prerequisite for MPPI.

`PhaseOutput` groups observation, decision, alignment, mask, reference status,
planning permission/reason, timings and next context. Consumers use these typed
fields without task-name branches. Native success stays in the observation;
DONE/complete labels do not rewrite it. Nonplanning results are explicit and
must never be executed merely because a mask is zero.

## Configuration

[The configuration guide](../../configs/phases/README.md) defines a common
versioned envelope for fsm.json, masks.json and alignment.json. Every parameter
requires units, rationale and evidence identifiers. Task overrides are validated
after merging with base parameters. The policy/config/schema file hashes are
combined into a reproducible configuration identity, including missing files.
Missing component files are reported; uncalibrated thresholds are not invented.

Invalid portable data/configuration raises ValueError at the boundary. Operational
unsupported/fallback/failed decisions are status records. The integration runner
must record unexpected errors separately from these expected statuses.
