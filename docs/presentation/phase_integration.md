# Understanding phase integration

The integration layer connects independent manipulation components and checks
their shared assumptions. It does not decide when a bowl is grasped or which
spatial guard should advance a phase. Those physical decisions need the live
providers and their evidence. The current implementation supplies the shared
types, the composition service, and the machinery to expose missing evidence.

## One update, step by step

Think of an update as one row in the robot's observation history. At state t,
the robot has not yet executed action t. The environment supplies a read-only
observation with named bowl/plate poses, the EE pose, time, gripper/contact
evidence and native success. Its CaseKey/reset hash says exactly which episode
this is. The integration boundary checks units, quaternion conventions, finite
values and controller semantics before a component can use them.

The decision component returns the current phase, a live target, grasp/carrying
information, its measured guards and a reason. The alignment component finds
the appropriate part of the stored nominal reference. The mask component names
which action coordinates may receive noise. The facade checks that these
answers agree and returns one PhaseOutput to the later map/controller consumers.

```mermaid
flowchart LR
    W[Read-only observation] --> D[Phase decision]
    D --> A[Reference alignment]
    A --> M[Perturbation mask]
    M --> V[Validated PhaseOutput]
    V --> C[Map and controller consumers]
```

An output can legitimately say planning is not allowed. Missing references,
unsupported profiles, exhausted reference horizons and native completion are
different reasons. A zero mask alone is never permission to execute an action.

## Why store memory explicitly?

The current phase, dwell/contact history and alignment cursor belong to one
episode. The next context travels with the returned output; the facade has no
hidden episode counters. Passing the previous output continues that episode.
Passing None resets it. A different case, reset, config or reference with stale
context is rejected instead of carrying a previous grasp into a new scene.

Reading the same state twice must not count as two contact observations. The
facade recognizes an identical state and returns the previous output unchanged.
Backward time/index or different data at the same index is an error. Candidate
rollouts must not advance the live context; initially freeze the live phase/mask
over the short planning horizon.

## Why are frames and action names so explicit?

Object quaternions are archived as WXYZ; the EE and target use XYZW. Treating one
as the other can rotate a target incorrectly without producing a NaN. The Pose
boundary makes the conversion explicit. Likewise, a held bowl's transform and
footprint are EE-relative; the later map needs the live EE transform to place
that geometry in the world.

World position is measured in metres. An OSC_POSE action such as dx=0.1 is a
normalized controller input, not a request to move 10 cm. Bounds/scales/order
come from the controller metadata. The mask looks up dz or gripper by name,
so it cannot silently use the wrong index when metadata order changes.

## A worked perturbation example

For illustration, use the recorded coordinate order
`[dx,dy,dz,drot_x,drot_y,drot_z,gripper]`:

```text
reference = [0.1, 0.2, 0.3, 0.1, -0.1, 0.2, 1.0]
mask      = [0,   0,   1,   0,    0,   0,   0  ]
noise     = [0.2, 0.2, 0.2, 0.2,  0.2, 0.2, 0.2]
candidate = [0.1, 0.2, 0.5, 0.1, -0.1, 0.2, 1.0]
```

Only the Z perturbation is added. The nominal X/Y, rotation and gripper survive.
Multiplying the entire reference by the mask would erase those commands. This
arithmetic is tested using a synthetic generic consumer; it is not an MPPI run.
The service validates masks but does not choose noise, optimize or execute actions.

## What does reference alignment protect?

A shifted episode can approach more slowly than the original. A global time
index could reach a nominal lifting action before the live grasp is established.
The alignment component must use phase events/progress. The integration layer
checks the returned phase segment/cursor: it cannot move backward or switch to
another segment while remaining in the same phase, and the horizon cannot cross
the segment end. It reports the actual available length rather than padding by
repeating a final nonzero action.

A target still comes from current bowl/plate/support geometry. In a valid shift
of +0.05 m world X, a bowl-relative grasp target should move with that bowl's
transform. This is the required behavior, not a measured online result here.
The driver/geometry validation and target implementation must demonstrate it.

## Why separate unknown, blocked and failed?

The recorded collection contains 30 attempts and 28 original successes. Only
26 pass strict replay; task 5 init 2 is separately provisional. Two original
failures were never replayed. They should read "replay not run", not "replay
failed" or "missing-data error". A default strict loader must not promote the
provisional success just to obtain ten-task coverage.

The runner similarly distinguishes corrupt input/component exceptions from
missing implementations or unperformed review. Every requested case remains in
the ledger. A diagnostic exit code 0 means the report was produced; strict
acceptance returns 2 while gates are blocked. It cannot turn an absent online
experiment into an apparent pass.

## What can be shown now?

The current evidence supports immutable/finite contracts, safe composition,
episode/reset/reference checks, mask-coordinate preservation, bounded alignment,
T/T+1 artifact export on synthetic traces, and all-30-case real-data accounting.
The original 470 files still match their hashes. See
[the validation record](../reports/phases/acceptance.md).

It does not yet support a real phase timeline, a video-reviewed failed grasp,
an online +5 cm response, a validated drawer strategy or an MPPI improvement.
Those presentation items remain pending until the providers/runtime generate
the corresponding case/frame/config-bound evidence. A close command is still
not proof of a held bowl, and interface tests do not supply that missing physics.
