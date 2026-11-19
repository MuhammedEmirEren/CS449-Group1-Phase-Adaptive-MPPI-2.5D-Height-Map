# Presentation preparation

Start with each numbered work-package README's questions, then use the sequence
below. Distinguish a method hypothesis, implemented code and measured evidence.

For a step-by-step explanation of the implemented contracts, context, reference
policy, masks and audit statuses, read [understanding phase integration](phase_integration.md).

## Demonstration video

The 4:45 presentation opens with both VLA baselines on a shifted scene. It
explains phase-adaptive MPPI, shows the Task 3 and Task 9 demonstrations, and
compares one matched failure-to-success example from each of the nine covered
tasks in three groups. It closes with the benchmark, runtime, drawer limitation,
and side-by-side gripper and bowl trajectories on measured height maps.
[Video](media/cs449-phase-adaptive-mppi-conference.mp4) · [English captions](media/cs449-phase-adaptive-mppi-conference.vtt)

The [evaluation section](evaluation_results.md) records the final combined
108-case results, runtime, and limitations for the report and presentation.

## Explain the project in a minute

A frozen VLA provides a successful nominal manipulation trajectory. When object
or goal geometry shifts, a controller adapts it online. A finite-state machine
identifies the manipulation stage, and MPPI samples changes only in dimensions
relevant to that stage. A world-frame 2.5D height map supplies clearance costs.
The hypothesis is that this can recover shifted tasks with fewer rollouts or
less planning time than full continuous-arm MPPI. We will test it against fresh
VLA and full MPPI on matched valid LIBERO-Spatial cases.

## Whiteboard exercise

Draw the cached trajectory and a shifted plate. Explain why transport changes XY,
why lift needs Z, and why GRASP retains nominal gripper timing initially. Write
`u = u_ref + mask * noise`, the squared clearance violation and softmin weights.
Then point to the feedback arrow: only one chosen action executes before the next
observation, phase update and planning step.

## Likely follow-up questions

| Question | Answer and evidence to show |
| --- | --- |
| What is new? | The tested combination of phase-restricted adaptation and explicit 2.5D costs; not a new VLA or a claim to invent MPPI |
| Is it learning? | Frozen pretrained OFT, hand-designed FSM and manually tuned costs |
| What does nominal mean? | Original scene, exact task/init state/seed, officially successful recorded episode |
| Does a recorded success prove baseline reliability? | No; show all attempt outcomes and the denominator |
| Does replay failure prove VLA failure? | No; show fresh-policy results on shifted images separately |
| Are map/phase inputs available on a real robot? | Current prototype uses privileged simulator geometry/contact; real sensing is future work |
| Why less sampling? | Fewer irrelevant dimensions is a hypothesis; show matched-K and matched-time success curves |
| How do we know rollouts are independent? | Full snapshot/controller/cache/RNG checks, candidate-order invariance and unchanged live state |
| Why 2.5D, and where does it fail? | Efficient height clearance; cannot model cavities, undercuts or full-arm self-collision |
| What about the drawer task? | Explicit exact-geometry/fallback handling or declared unsupported status |
| How are costs selected? | Document units/normalization and tune manually on development cases, then freeze for held-out evaluation |
| Why does the old code mention RoboMeter? | A small adapter namespace is retained for compatibility; this method uses no reward model |

## Evidence checklist for a final presentation

- Proposal motivation, architecture and five ownership boundaries.
- Frozen code/model/environment record; task-0 reset, gripper and replay reports.
- Nominal and shifted paired videos with exact case keys.
- Phase timeline and map/world-trace overlay, including a diagnosed failure.
- Per-task/shift results with valid/invalid counts and missing-cache coverage.
- Success vs rollout count and planning wall time; actual simulated steps/backend.
- Limitations and scope: simulator truth, manual weights, 2.5D fidelity, cache dependence.

During initialization, show the design and notebook as prepared work. Add a result
only after its actual run artifacts exist. A future unsupported task is a valid
limitation to report; it must not disappear from the suite table.

