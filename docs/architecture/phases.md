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
the approximation. Optional `collision_points_local_m` retains the full object-local
collision geometry; clearance transforms it with `ee_to_object` instead of flattening
it at one EE-local Z. Contact distances are available; contact forces are not.

`providers.project_observation` preserves the enriched core's support/contact
projection under `support_geometry.phase_core` (schema version 1): control period,
source support name and height, plate height, bowl-local collision points, resolved
finger names/contact flags, contact pairs, support/plate contacts, geometry/source
identity, reference status, variant validity and original action metadata. Shared
poses, case/reset/time, gripper observations and native flags remain authoritative.
Signed Contact records are included only when measured distances are available.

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
observe(episode_path, state_index) -> PhaseObservation  # Offline runner only.
```

The implementation name/version are mandatory. A factory receives the validated
configuration bundle and an explicit `allow_provisional=False` keyword.
`providers.build_components` supplies the real implementations and accepts `mode`
(`reduced` or `full_space`) and validated `reference_sources` for live use.
The episode path lets the observer load hashed geometry/contact sidecars once.
Component memory must be finite JSON-like data; arrays, objects and hidden live
simulator handles do not belong in the portable context.

`PhaseDecision` carries phase/status/reason, a live target, verified held-object
geometry, bounded named intended-contact pairs, measured guards, an explicit
`planning_allowed` veto and next decision memory. The veto defaults to true for
existing components; the core adapter always copies the core's actual permission.
Status values are running, complete, failed, unsupported, invalid_input
and fallback_required. The phase enum includes the manipulation stages plus
START, RECOVER, DONE and conditional PRE_EXTRACT. A defined enum does not imply
validated drawer handling.

`AlignmentResult` uses half-open action intervals `[start, stop)`, an absolute
cursor, progress in [0,1] and actual usable horizon. `cursor == stop` requires
zero horizon. End padding must not repeat a nonzero action indefinitely.
The final action is offered at most once per phase entry. The next distinct
observation exhausts that segment, including one-action and geometric segments;
duplicate calls do not consume another opportunity. Exhaustion stays nonplanning
until a real phase event, recovery or episode reset. It neither completes the FSM
phase nor forces geometric progress to 1. Without execution telemetry, the adapter
conservatively counts the offered opportunity rather than claiming execution.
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

## Composition service

`FSM(components, config_hash, allow_provisional=False)` implements the public
facade. Call `update(observation, previous_output, nominal_reference)` and retain
the returned output. Pass `FSM.reset()` (None) at every reset. The service has
no hidden episode counters; decision/alignment memory is in `next_context`.
It supplies phase in decision memory automatically. Component memory cannot
contradict the selected phase.

The service composes advance, align and mask, validates their boundaries, and
records separate durations. It does not choose geometric guards or implement a
second transition graph. A higher-level WorldState must first be projected to
PhaseObservation by the environment component. The optional observe callback
provides the corresponding offline adapter.

Repeated identical state input returns the same previous output without calling
components again. A changed observation at the same index, backward index/time,
or changed episode/reset/config/reference is rejected. A new episode must reset
explicitly. Reference controller order, bounds, scale and frequency must match.

Running held phases require named carried geometry. Native success stops
planning, and a complete decision requires native success. DONE/failed reports a
terminal failure without fabricating success. The live evaluator enables
`reference_hold` for translation phases whose cached segment has ended or is absent.
This requires a valid case reference, live phase planning permission and a
gripper command consistent with the phase.
The recorded horizon stays zero, and MPPI uses a neutral prior for its
configured planning horizon. The FSM evaluates each phase guard on live
observations and governs continuation. The external driver handles any
fallback.

A running core decision may temporarily forbid planning during possession
uncertainty. The facade returns a zero usable horizon and mask while retaining
the same-phase cursor/memory. The evaluator can advance the observation clock
with zero arm motion and the last gripper command during grasp, possession or
release confirmation. The FSM owns the confirmation window and terminal decision.
When a RELEASE segment ends with placement still valid, the evaluator can open
the gripper with zero arm motion and check for native LIBERO success.
GRASP can close in the grasp region and use the configured verification lift
after fingertip contact. RETREAT can move upward while the gripper is open.
Recovery, a phase change or reset clears alignment
normally. The adapter serializes all core memory, including trusted held-pose
history, so decoding cannot create a new grasp anchor.

Active masks are checked by semantic name and always preserve the gripper.
The phase-adaptive mode also preserves rotation. The six-axis comparator uses
`build_components(mode="full_arm")` with `FSM(..., full_arm=True)` so all six
arm coordinates can vary when the same guards permit planning. Same-phase
reference segments cannot change or move the cursor
backward. The actual reference horizon stops at its phase boundary. The service
does not modify cached actions or apply noise: downstream candidate construction
uses `reference + mask * noise`. Freeze this live output over the initial short
planning horizon. Candidate simulation must not call the live service with its
mutable episode context.

`benchmark_eligible` describes only the source reference's strict status. It does
not certify native success, phase correctness, candidate isolation or a benchmark.
Integration tests include synthetic boundary cases and the real provider's
recorded task-0 path. Recorded composition does not satisfy the online shifted-scene gate.
