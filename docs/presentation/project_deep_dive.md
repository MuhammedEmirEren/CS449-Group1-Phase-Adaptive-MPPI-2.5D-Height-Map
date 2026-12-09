# Phase-Adaptive MPPI with 2.5D Height-Map Costs

**CS449 · Group 1 · Project and presentation study guide**

## Contents

1. [The problem and the three methods](#1-the-problem-and-the-three-methods)
2. [Nominal VLA recording and data](#2-nominal-vla-recording-and-data)
3. [Shifted scenes and reproducible resets](#3-shifted-scenes-and-reproducible-resets)
4. [How the phaser works](#4-how-the-phaser-works)
5. [How we build a 2.5D height map](#5-how-we-build-a-25d-height-map)
6. [How geometric clearance becomes a cost](#6-how-geometric-clearance-becomes-a-cost)
7. [Ordinary MPPI and our phase-adaptive version](#7-ordinary-mppi-and-our-phase-adaptive-version)
8. [How the project scores and chooses actions](#8-how-the-project-scores-and-chooses-actions)
9. [Runtime, CPU rollouts, and the inspector](#9-runtime-cpu-rollouts-and-the-inspector)
10. [Experiments and what the results support](#10-experiments-and-what-the-results-support)
11. [Presentation questions and code map](#11-presentation-questions-and-code-map)

## 1. The problem and the three methods

Imagine a Panda robot that has already completed an instruction to pick up a black bowl and put it on a plate. We saved everything it did. We now move the plate 10 cm to the left while leaving the bowl and its support in place. The recorded pickup is still relevant. At the end of transport, though, the old actions steer the bowl above the **old** plate position. A small change in the scene invalidates one part of a sequence that was otherwise useful.

The project asks whether we can reuse that successful demonstration as a starting point and adjust it from the simulator's current state. We use LIBERO-Spatial because the tasks describe similar bowls by spatial context, such as the bowl between the plate and the ramekin or the bowl on top of the cabinet. A geometric shift must preserve the meaning of the instruction, even when the motion needed to complete it changes. LIBERO supplies the environment and native success predicate. The shifting protocol and controller are project work. [LIBERO paper](https://papers.nips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html) · [Project scene protocol](../architecture/variants.md)

| Method | What supplies the next action? | How it can respond to a shift |
| --- | --- | --- |
| **Nominal VLA replay** | The next executable action from the original VLA recording | The simulator reacts to the new scene while the action list plays open-loop. |
| **Fresh OpenVLA-OFT** | The frozen VLA predicts a new chunk from the shifted scene's images, robot proprioception, and language instruction. | It can change its behavior when it sees new observations at chunk boundaries. |
| **Phase-adaptive MPPI** | The cached actions supply a prior. An explicit phase, live geometry, and simulated candidate corrections determine the next command. | It adapts on each real control step that permits planning. |

**The proposed solution is phase-adaptive MPPI.** In the single-case inspector, **VLA replay → MPPI** runs the replay baseline and the proposed method as two separate rollouts of the same case. The arrow indicates their display and execution order. Each method resets to the case start. **Phase-adaptive MPPI** runs the proposed method alone. In the benchmark, **fresh OFT** is a third, distinct method that runs the model in Colab. [Inspector guide](../setup/inspect_case.md) · [Paired evaluator](../../src/phase_mppi/evaluation/runner.py)

```mermaid
flowchart LR
    VLA[OpenVLA-OFT in the nominal scene] --> Ref[Verified trajectory and phase segments]
    Start[Frozen shifted scene] --> World[Current simulator state]
    World --> Phase[Live phase and target]
    Ref --> Align[Reference cursor and window]
    Phase --> Align
    World --> Map[2.5D layers and occupied heights]
    Align --> MPPI[Sample and score action corrections]
    Phase --> MPPI
    Map --> MPPI
    MPPI --> Step[Execute one action in the live simulator]
    Step --> World
    Step --> Ledger[Trace and native success]
```

The VLA contributes a task-conditioned demonstration. The phase system decides what the robot is doing now. The map turns current collision geometry into cheap height queries. MuJoCo predicts the effect of candidate actions. MPPI uses those predictions to choose a command. Each component answers a different question. For example, finding a low clearance cost cannot tell the FSM that the bowl is in the gripper, and passing the grasp guard cannot tell MPPI which direction is best for avoiding an obstacle.

### How the work grew from the earlier experiments

The earlier Robometer experiment gave us a Task 0 prototype, a way to isolate candidate rollouts, and a working OFT process and simulator setup. We reused minimal adapters for LIBERO, simulator snapshots, and the OFT client and worker. The imported modules retain a historical namespace. The project added suite-level data collection, language-preserving scenes, explicit phase and map interfaces, a matched evaluator, and an inspector. The optimizer uses geometric and control costs computed in this repository. [Earlier experiments and adapter provenance](../sources/legacy_review.md)

## 2. Nominal VLA recording and data

**Nominal** means the original, unshifted LIBERO scene for a specific task, initialization index, and seed. `task09_init000_seed0` identifies a particular starting instance of Task 9. Task 9 at Init 1 can put the same objects in a different arrangement. The cached actions that worked for Init 0 would be a different reference from a cached run of Init 1. In the evaluator we identify a shifted case by suite, task, init, seed, and variant ID. The reference comes from the same suite, task, init, and seed with `variant_id = nominal`. [Case and state contracts](../architecture/contracts.md) · [Reference loader](../../src/phase_mppi/vla/references.py)

### What the model sees and returns

The frozen OpenVLA-OFT Spatial checkpoint receives the agent camera, wrist camera, robot proprioception, and the task instruction. The configured worker uses the model's Spatial normalization key and predicts a chunk of eight seven-coordinate actions. The nominal recorder executes those commands one at a time, checks the real observation after each action, and asks for a new chunk when the current one runs out. If LIBERO reports success halfway through a chunk, only the already executed prefix belongs in the replay action list. The full predicted chunk is still useful for auditing. The same chunk protocol is used by the fresh baseline on shifted scenes. The project uses the released model for inference. [OFT paper](https://arxiv.org/abs/2502.19645) · [Pinned checkpoint](../../configs/vla/model.json) · [Nominal recorder](../../src/phase_mppi/vla/recording.py) · [Fresh baseline](../../src/phase_mppi/evaluation/methods.py)

The executable action has three translation commands, three rotation commands, and a gripper command. The configured controller is relative `OSC_POSE`. A value such as `dx=0.10` is an input on the controller's scale. A **scene shift** of `+0.10 m` is 10 cm in world X. That difference matters whenever a target error in metres becomes an action proposal. The controller metadata records the input and output bounds used by that conversion. For executable gripper commands, positive means close and negative means open. The saved raw model action and executable action can differ because the adapter handles the model-to-LIBERO conventions. [Recorded data](../architecture/recorded_data.md) · [Action conventions](../architecture/contracts.md)

### Why the dataset is more than video

For `T` actions there are `T+1` states. `state[t] → action[t] → state[t+1]`. If you want to know why the robot decided to close at step 42, use the observation immediately before that action. If you want to know whether the fingers actually contacted the bowl, look at subsequent observations. The same convention applies to frames, geometry, phases, and snapshots. The initial state exists even if zero actions execute. [Recorded format](../architecture/recorded_data.md)

| Saved data | What it lets us do later |
| --- | --- |
| Raw and executable actions, full policy chunks, chunk index and inference timing | Reproduce nominal control and diagnose model output or action conversion. |
| End-effector pose, joints, finger positions, object poses, native success, and clock | Align motion to the correct phase, plot trajectories, and reconstruct progress. |
| Agent and wrist images and synchronized videos | Reproduce policy inputs where supported and inspect the physical behavior. |
| Collision geometry, per-state world poses, contact pairs and signed distances | Rebuild a height map offline, identify support, and examine grasp/release evidence. |
| Runtime snapshots including controller and sensor state plus RNG | Reset or restore an exact start in a compatible simulation runtime. |
| Instructions, role labels, configured model/runtime, hashes, and replay reports | Match a reference to a case and distinguish verified, provisional, and missing data. |

This is why we could record nominal episodes first without building height maps in Colab. The map for a saved frame can be rebuilt from saved collision geometry and world poses. The map used by MPPI should reflect the **actual shifted scene and its current state**, which the local simulator provides. Replaying the original actions is one way of producing a new trace, and an MPPI-adapted run generally produces a different trace. Both can be drawn over the same reset map for a fair visual comparison when they share the same scene. [Archived and live height-map inputs](../architecture/heightmaps.md)

### Original success, replay verification, and Task 5

The collection requested 30 episodes across all ten Spatial tasks, three initializations per task and seed zero. OpenVLA-OFT succeeded originally in 28 of them. A separate replay check promoted 26 references across nine tasks after replay and recorded consistency checks. The attempt ledger retains the other episodes, including ordinary failures. **Original success** answers whether the policy completed that recorded run. **Verified reference** answers whether the available recording reproduced under the replay protocol. [Nominal dataset registry](../../data/manifests/20261019T210917210892Z/README.md) · [Reference index](../../data/manifests/20261019T210917210892Z/reference_index.json)

Task 5 uses **Init 2, seed 0** when the evaluation explicitly permits the provisional reference. The bowl sits on the ramekin rim, and the demonstrated extraction is sensitive to how the bowl is held. The recorded success is useful for development, with provisional quality carried into the final ledger. For nominal and **goal-only** Task 5 cases, the driver can preserve the demonstrated pickup through the pickup phases because moving the plate leaves the initial bowl-and-support arrangement in place. That is an explicit Task 5 behavior and is different from the general fixes for arbitrary phases. The controller's remaining phases still adapt to the shifted plate when their live guards allow it. [Task 5 reference record](../../data/manifests/20261019T210917210892Z/task05_init002_seed0_provisional.json) · [Driver's pickup rule](../../src/phase_mppi/evaluation/mppi_method.py)

## 3. Shifted scenes and reproducible resets

### What a variant changes

| Family | What moves | What the comparison probes |
| --- | --- | --- |
| `object_only` | Target bowl and its movable support stack, when applicable | Can the robot adapt its reach and extraction to the target's new location? |
| `goal_only` | Goal plate | Can it transport and place at a new destination while pickup remains comparable? |
| `coordinated_layout` | Movable table-supported objects together | Can the robot adapt to a scene whose relative movable layout stays similar while the world positions change? |

The axes are world X and Y. **Goal only · X −10 cm** shifts the plate by `(-0.10, 0, 0)` metres before settling. The sign is independent of how a camera view is rotated. A family only moves objects its definition can move. A stove or cabinet with no free joint stays fixed. This is why object and coordinated shifts are unsupported for some fixture-supported target bowls while a plate-only shift can still be a useful experiment on a supported manipulation task. [Family configuration](../../configs/environment/variants.json) · [Scene layout and support resolution](../../src/phase_mppi/environment/variants.py)

### Validity checks protect the question we are asking

Suppose the instruction says “pick up the bowl between the plate and the ramekin.” Moving only the plate can destroy that relation, even if the new plate position looks tidy. Moving a plate into a cookie box can cause the solver to push a bystander out of the way. A bowl can slide off its support after the shift, or a moved plate can already satisfy the goal. Counting any of these as normal policy failures would measure a changed task or broken starting condition.

The screen applies and settles each candidate and compares it with the correctly settled nominal state. It checks requested versus realized displacement, whether bystanders moved, table edge and reach bounds, new contacts and penetration, language relations and target uniqueness, required support predicates, initial success, and stability during an additional settled interval. The task's BDDL (Behavior Domain Definition Language) supplies named objects, regions, and initial and goal predicates. The project combines those definitions with the actual resulting poses. The reach limit is a geometric filter. A valid pose can still be hard for the controller to reach. An unsupported family describes an unavailable operation, such as shifting a fixed fixture. An invalid case describes a shift we could apply whose resulting scene failed validation. An error is recorded separately. [Scene implementation](../../src/phase_mppi/environment/cases.py) · [Variant validation results](../reports/variants/acceptance.md)

### What a matched start actually means

Each method gets a fresh fixed reset with the same frozen identity and shift. The validator repeats valid resets and compares their hashes in the same runtime. Matching includes simulator state beyond object coordinates, such as controller state and the gripper's smoothed command. Resetting those matters because the previous trial may have ended with the fingers closed. A candidate rollout inside a control step has an even stricter requirement. It starts from the complete **current** live snapshot after all actions executed so far. Across different benchmark machines, the evaluator can allow a recorded object-pose match at the protocol's tight tolerance when byte-level reset hashes differ. That cross-runtime benchmark check is separate from the private-rollout isolation check. [Reset implementation](../../src/phase_mppi/environment/cases.py) · [Evaluator reset matching](../../src/phase_mppi/evaluation/runner.py)

The original sweep requested 720 shifted scenes across the 30 starts. It found 436 valid shifts, 140 invalid shifts, and 144 unsupported shifts. The final 108-case experiment has additional reference, task, and selection rules, so 436 and 108 describe different stages of the protocol. The 15–20 cm follow-up also freezes its own cases and output folder. [Original screening](../reports/variants/acceptance.md) · [Larger-shift screening](../../data/manifests/variants/shift-15-20cm/README.md)

## 4. How the phaser works

The **phaser** combines a finite-state machine (FSM), a reference aligner, and an action mask provider. The FSM answers **what is the robot doing now?** and **what physical evidence would let it advance?** The aligner answers **which recorded actions match the current phase and progress?** The mask answers **which coordinates may MPPI perturb?** The combined `PhaseOutput` carries the live observation, decision, target pose, reference window, mask, and explanation for whether planning is permitted. The real driver updates it once per real state. A hypothetical candidate never confirms a real grasp or moves the real cursor. [Integration service](../../src/phase_mppi/phases/service.py) · [Live providers](../../src/phase_mppi/phases/providers.py)

### A. Observe the real simulator state

The live adapter reads the end-effector position and orientation, measured finger openings, gripper command, target bowl, plate and support geometry, contact evidence, time, and native success. The profile supplies tolerances and a grasp pose expressed in the bowl's coordinates. Current simulator truth lets us ask for the intended bowl and its contacts directly. The FSM does not classify video frames with an image model. A hardware version would need object identification, pose estimates, and contact or possession sensing that reproduce these inputs. [Live observations](../../src/phase_mppi/phases/observations.py) · [Guard metrics](../../src/phase_mppi/phases/guards.py)

The FSM remembers which phase it entered, how long it has been there, which guards have held, where a potential grasp was first measured, and whether the held object is moving consistently with the gripper. Observation and phase memory carry the case and reset identity. Seeing the same observation twice leaves the result unchanged. That prevents a repeated read from making one contact look like a sustained grasp. The next real observation must advance in order and have the expected control period. [FSM implementation](../../src/phase_mppi/phases/fsm.py)

### B. Decide the next phase from physical evidence

| Phase | Physical job | Evidence used to move on | Perturbed coordinates |
| --- | --- | --- | --- |
| `START` | Check that the case and task profile can be used. | Role and reach checks permit `MOVE_ABOVE`. | None |
| `MOVE_ABOVE` | Bring the tool toward the grasp location while it is above the bowl. | Live XY entry band or the descent handoff, with acceptable height and minimum dwell. | `dx`, `dy` |
| `APPROACH` | Center on the live grasp pose and get to its height. | The live XY and Z grasp bands hold long enough. | `dx`, `dy`, `dz` |
| `GRASP` | Close the fingers and verify that the target moves with the tool. | Grasp evidence and co-motion during a small lift confirm possession. | None |
| `LIFT` | Raise the bowl clear of its support. | The bowl bottom clears the live support while possession is confirmed. | `dz` |
| `TRANSPORT` | Carry the bowl toward the shifted plate. | Live placement alignment or descent handoff permits `PLACE`, with possession and acceptable penetration. | `dx`, `dy` |
| `PLACE` | Center the held bowl over the live plate and lower it. | The bowl is inside the release XY band, at the correct placement height, and within penetration limits. | `dx`, `dy`, `dz` |
| `RELEASE` | Open and confirm that the bowl is supported by the plate. | Open command, fingers clear of the bowl, and sustained bowl–plate evidence when native success has yet to fire. | None |
| `RETREAT` | Move the open gripper away if the episode is still running. | The tool reaches the retreat height. A retreat alone does not satisfy the task. | None |
| `DONE` | Stop and record the episode outcome. | Native LIBERO success decides the official result. | None |

`RECOVER` is a limited FSM state that can allow a restart only when the bowl is safely supported and reachable, with possession known to be lost. `PRE_EXTRACT` represents the drawer case for which extraction remains unvalidated. Native success can end the episode before every expected phase is observed. A successful trace may end at `RELEASE` or before a logged `RETREAT`. [FSM and transitions](../../src/phase_mppi/phases/fsm.py) · [Mask configuration](../../configs/phases/masks.json)

**The bowl can look gripped before `GRASP` is confirmed.** A closing command tells us the intention, and two contacts tell us what touches. The test that best distinguishes a pickup from fingers pinching a bowl against a support is whether a small upward motion moves the bowl with the end effector. The FSM uses contact or grasp evidence, time and observed co-motion before capturing the held transform. Later it compares relative bowl motion with the trusted held state. Brief loss can be pending while it gathers evidence, and confirmed loss can move it to recovery or end the attempt. This explains why a video frame alone cannot settle the question. [Grasp evidence and motion verification](../../src/phase_mppi/phases/fsm.py) · [Guard definitions](../../src/phase_mppi/phases/guards.py)

**Hysteresis and dwell prevent flickering.** As a simple example, the common XY entry band is 2.5 cm and the exit band is 4 cm. With hysteresis, a target already considered aligned can move slightly outside the entry band without immediately becoming unaligned. `MOVE_ABOVE` has its own entry setting, and support and task overrides affect effective bands and target geometry. A minimum dwell rejects a fleeting measurement, a stall measures time without enough progress, and a phase timeout bounds total time in that phase. During centering, progress is judged against lateral alignment. When descent becomes the active goal, the progress baseline is refreshed. [Thresholds and task profiles](../../configs/phases/fsm.json) · [Progress and timeouts](../../src/phase_mppi/phases/fsm.py)

### C. Compute targets in the live scene

The grasp target is a profile offset in the **bowl's** frame. Adding it in world coordinates without rotating it would grab the wrong part of a rotated rim. The position calculation can be read as `live_bowl_position + live_bowl_rotation × grasp_offset`. `MOVE_ABOVE` adds vertical clearance. After the grasp, `LIFT` aims for a bowl-bottom clearance above the support. `TRANSPORT` aims over the plate. `PLACE` targets the plate surface and the configured placement gap. [Target implementation](../../src/phase_mppi/phases/targets.py)

The center of the gripper and center of the bowl are usually different. Imagine a gripper holding a bowl 4 cm from the rim. Moving the gripper center to the plate center would still leave the bowl offset by roughly 4 cm in that direction. At confirmation we record the transform `T_ee_bowl`, which describes the bowl relative to the end effector. Given a desired bowl pose we solve `T_world_ee_target = T_world_bowl_target × inverse(T_ee_bowl)`. This is why **bowl-to-plate XY error** is often more informative than gripper-to-plate XY error during placement. We use the bowl's lowest collision points rather than its center to reason about vertical clearance. [Held geometry and target transforms](../../src/phase_mppi/phases/targets.py)

### D. Align the nominal sequence to live progress

The original trajectory was labeled offline using its recorded states and manipulation events. The resulting reference has action index ranges such as `[start, stop)` for each phase, meaning `start` is included and `stop` is excluded. Online, a real phase change selects a segment. Within it, the aligner estimates progress using distance to the live target on relevant axes. `MOVE_ABOVE` and `TRANSPORT` use XY, `LIFT` and `RETREAT` use Z, and `APPROACH` and `PLACE` use XYZ. `GRASP` and `RELEASE` use phase-local elapsed steps for their short action sequences. [Annotation code](../../src/phase_mppi/phases/annotation.py) · [Alignment configuration](../../configs/phases/alignment.json)

For example, suppose the XY target was 20 cm away when `TRANSPORT` started and is now 8 cm away. A simple distance-ratio feature gives `1 − 8/20 = 0.60`. The aligner can compare that value with the reference segment's own progress profile to find the part of the demonstration at roughly that progress. The cursor advances monotonically within the segment, with a bounded forward stride to prevent wild jumps. The reference prefix ends at the segment boundary. A live grasp can take longer than the nominal grasp, and the live `GRASP → LIFT` guard still needs evidence. Reading the last `GRASP` action does not advance the FSM by itself. [Reference alignment](../../src/phase_mppi/phases/alignment.py)

### E. Mask only the correction

`LIFT` provides a simple whiteboard example. In controller order `[dx, dy, dz, drx, dry, drz, gripper]`, the nominal action can be `[0.1, 0.2, 0.3, 0.1, -0.1, 0.2, 1]`. Give it a `dz` noise sample of `+0.2` and the candidate becomes `[0.1, 0.2, 0.5, 0.1, -0.1, 0.2, 1]` before any clipping. X/Y, rotation, and the closed gripper command still come from the phase prior. Applying the mask to the full action would erase all of those values. The mask controls which differences MPPI can search, so a zero entry can still have a nonzero executed command on that axis. [Mask implementation](../../src/phase_mppi/phases/masks.py) · [MPPI candidate generation](../../src/phase_mppi/controllers/mppi.py)

The `GRASP` and `RELEASE` masks have **zero sampled perturbations**. A valid reference can still supply close and open commands, and the driver has explicit guard-gated actions for finishing a phase after the recorded actions run out. This includes preserving the grasp and, with the right contact evidence, making a small upward confirmation move. Sampling gripper values as ordinary Gaussian noise would mix command semantics with a motion objective. It could inject a release while the bowl is still supposed to be held. The design preserves the nominal orientation strategy and intentionally limits the disturbances this version can handle. [Phase masks](../../configs/phases/masks.json) · [Guarded completion actions](../../src/phase_mppi/evaluation/mppi_method.py)

### Why we made the phase and timing changes

| Failure seen during development | What was happening | Implementation decision |
| --- | --- | --- |
| `MOVE_ABOVE`, `LIFT`, or `TRANSPORT` ran out of recorded actions before its guard passed. | The live state and nominal clock were progressing at different rates. | Continue eligible motion phases from a neutral action prior with a compatible gripper command and replan using the same mask and live goal. Keep measured guards, stall detection, and the episode cap. |
| `APPROACH` descended while the gripper was far from the rim. | A candidate could make progress in Z while accumulating lateral error. | Center in XY first when outside the live band, restrict the search to nonnegative vertical displacement during centering, and add a running XY cost. Once aligned, descend with small lateral corrections. |
| A recorded close or open would happen before a live phase was ready. | Offline phase segmentation can include the first command associated with the next contact event. | Keep the motion-phase gripper command compatible with the live phase. Let the real grasp or release checks govern the handoff. |
| A shifted plate was missed during `TRANSPORT` or `PLACE`. | Cached transport aimed at the old plate, or the bowl was laterally offset while descending. | Use a live XY transport prior in the benchmark and plan placement around the held bowl over the live plate. Preserve height during centering and allow descent when aligned. |

The continuation does not loop the last nonzero motion command. If a five-action horizon has two usable actions left, an eligible motion phase can use those two followed by three neutral relative-arm actions with a compatible gripper command. The optimizer may still sample changes on the allowed axes. If the recorded segment is exhausted, it can plan from this padded prior while the phase is eligible. The inspector can show zero recorded actions with a nonzero planned window. `reference_exhausted`, `phase_stalled`, `possession_loss_pending`, and `all_candidates_invalid` describe different mechanisms. [Reference continuation and live priors](../setup/mppi.md) · [Method driver](../../src/phase_mppi/evaluation/mppi_method.py)

## 5. How we build a 2.5D height map

Think of a top-down grid laid over the table. A 2D occupancy grid tells us whether a cell is occupied. A **2.5D height map** adds one scalar Z height to each horizontal XY cell. A cell over the bare tabletop might report `0.900 m`, while a cell on a cabinet may report `1.16 m`. A full 3D occupancy grid could describe several occupied and free intervals above the same XY coordinate. The main height map keeps the highest occupied surface, so it is fast to query and can be conservative about space underneath. [Height-map contract](../architecture/heightmaps.md)

![Task 9 nominal height-map diagnostic generated from LIBERO collision geometry](../reports/heightmaps/figures/task09_init000_seed0.png)

### Step by step from MuJoCo

1. **Read collision geometry.** Pull the primitives, sizes, object labels, and world transforms from the live simulator. For offline use the same type of scene can come from saved geometry and recorded world poses. The map uses simulator geometry rather than estimating height from RGB, depth, segmentation, or a neural network in this project.
2. **Set the map frame.** The horizontal table collision box determines bounds and table top Z. The default resolution is 5 mm. A `1.00 m × 1.20 m` table produces `200 × 240` XY cells. If the origin is `(x0, y0)`, use `i = floor((x − x0)/0.005)` and `j = floor((y − y0)/0.005)` for a cell lookup. The array uses X index first. A visualization may transpose the array or change image origin deliberately to display world axes correctly.
3. **Rasterize each object layer.** For an oriented box, cast a vertical line through the sample XY location and intersect it with the rotated box. Record the highest hit Z. The default builder samples a `3 × 3` subgrid per cell and keeps the maximum. It preserves a center cell for particularly thin projected boxes. Spatial object collision geometry uses boxes. Other supported primitives have conservative approximations, while unsupported geometry such as a mesh is surfaced instead of silently treated as empty.
4. **Take the composite maximum.** Store a table layer and individual object layers, with `−∞` where a layer has no surface. The visible composite `height[i,j]` is their maximum and `label[i,j]` identifies the top layer. The builder also keeps valid support cells and flags relevant overhangs. Robot links and floor geometry are excluded from this obstacle raster. The gripper and held bowl are the footprints later tested against it.
5. **Refresh against live geometry before planning.** For a planning call, rebuild or reuse the map based on case identity and obstacle geometry signatures. Object motion invalidates old layers. With the optional exact table cache, the table raster can be reused independently while changed objects and overhang information are handled as usual. Tiny physical movement can trigger a refresh. Every candidate in that one planning call sees the same map. [Height-map source](../../src/phase_mppi/heightmaps/heightmap.py) · [Scene extraction](../../src/phase_mppi/heightmaps/scene.py) · [Config](../../configs/heightmaps/heightmap.json)

Why keep layers if we already saved the maximum? In `PLACE`, suppose one cell has a table top at `0.900 m`, a plate top at `0.915 m`, and a forbidding fixture at `0.950 m`. The carried bowl can intentionally touch the plate, but the fixture still matters. With a single combined array, deleting the top height for a permitted contact could accidentally erase a different obstacle. Layer identities let each footprint construct the surfaces relevant to its contact rules. The composite color plot is an effective overview, while the planner makes layer-aware queries. [Layer-aware queries and contact policy](../architecture/heightmaps.md)

A current map is different from the background used in the presentation. When we draw two trajectories over the **same reset map**, we can compare where they moved relative to a common starting layout. That plot is an overlay of recorded world points. Online planning uses refreshed scene geometry as actual objects move. If the bowl is grasped, its held footprint is transformed with the tool and its static layer is excluded from the obstacle query, so the object does not collide with its own previous footprint. [Map refresh and carried-object handling](../architecture/heightmaps.md) · [Published overlay data](../../data/evaluation/libero-spatial-108/README.md)

## 6. How geometric clearance becomes a cost

After a candidate action is simulated, we know gripper XYZ, orientation, and finger joint positions for the predicted step. A single end-effector point can clear an obstacle while one of its fingers hits the obstacle. We sample the lower faces of the gripper's fingers and hand, then transform those points from the end-effector frame into the world. For a carried bowl, use the held transform and its underside footprint. The base polygon is filled with samples so thin obstacles are less likely to slip between corners. This makes a wider physical shape count in scoring. [Footprint implementation](../../src/phase_mppi/heightmaps/clearance.py)

For each world point `(x, y, z)`, the map returns the top relevant height under its XY position. For a forbidden surface, compute the positive shortfall from the **surface plus a phase margin**. For an intended contact, compute the positive shortfall below the **contact surface minus its tolerance**. Squaring makes large violations count disproportionately.

```text
forbidden shortfall = max(0, forbidden height + margin − point z)
intended shortfall  = max(0, contact height − allowed depth − point z)
step penalty       = worst forbidden shortfall²
                   + worst intended shortfall²
                   + out-of-bounds term
```

**Toy example.** A footprint point is at `z = 0.935 m` above a forbidden object with top `0.920 m`. During `TRANSPORT` the configured margin is `0.030 m`, so the desired point height there is `0.950 m`. The shortfall is `0.015 m` and the squared penalty is `0.000225 m²`. Move that same point to `0.955 m` and its forbidden penalty is zero. In a one-step example, dividing by the controller's clearance scale squared, `(0.01 m)²`, makes `0.000225 m²` a dimensionless cost of `2.25` before the scalar weights. This is an array lookup and arithmetic on simulated positions. It is independent of the simulator's reward value. [Clearance features](../../src/phase_mppi/heightmaps/clearance.py) · [Normalization in MPPI](../../src/phase_mppi/controllers/costs.py)

### Contact rules are part of task completion

| Phase | Intended contact example | Why the rule is needed |
| --- | --- | --- |
| `APPROACH` / `GRASP` | Gripper can come beside the target bowl's rim. | The point may be below the height of a cell containing the rim top and still be beside the real rim. |
| `LIFT` | Carried bowl can start at the source support. | The bowl begins in physical contact and should be able to lift away. |
| `TRANSPORT` | Keep a wider forbidden margin as the bowl travels. | The gripper and bowl pass objects such as the stove and fixtures. |
| `PLACE` / `RELEASE` | Held bowl can come to the plate surface within a bounded tolerance. | A cost that always repels the bowl from the plate would fight the task. |

The configured phase profiles and the live intended contact pairs determine which surfaces can be touched. For the carried bowl, a forbidden table surface underneath an intended plate surface in the same cell can be ignored because the plate already separates that point from the table. Fingers still treat the table as forbidden. The 5 cm gripper-to-bowl height allowance represents a coarse rim-column ambiguity in the map. It does not prescribe 5 cm of physical penetration into the bowl. The real simulator still produces contacts, and the FSM observes evidence from them. [Contact profiles and tolerances](../../configs/heightmaps/heightmap.json) · [Clearance contract](../architecture/heightmaps.md)

### What the map can tell us about a drawer

Draw a vertical line through the top of a cabinet and the inside of an open drawer. The map stores the upper hit. That number cannot tell you how far you may go sideways underneath the upper surface or which arm links could pass the drawer lip. The builder identifies undercuts and can require an exact check. The native rollout wrapper does not supply the extra exact-collision certification needed to accept such candidates. Task 4 also has an unsupported FSM profile for extraction. A low scalar cost only means the candidate scored well under the modeled terms. Side contacts, whole-arm geometry, and self-collision are outside this footprint approximation. [Task 4 fidelity](../architecture/heightmaps.md) · [Candidate validity](../../src/phase_mppi/controllers/costs.py)

## 7. Ordinary MPPI and our phase-adaptive version

### Ordinary MPC in one minute

In model predictive control, the controller knows the robot's current state and has a model that predicts what an action will do. It plans a short sequence, executes the first action, and observes where it actually ended up. Then it solves the problem again from that measured state. This is a **receding horizon**. If a plan says “move left five times” and the first action moves the bowl more than expected, the next plan can use that evidence and make a different choice. The horizon is a window of predicted future control actions. The episode limit is how many real actions the trial may execute. [Williams et al., ICRA 2017](https://homes.cs.washington.edu/~bboots/files/InformationTheoreticMPC.pdf)

### What MPPI adds

**Model Predictive Path Integral control** is a sampling-based approach to that short-horizon optimization. Take a center sequence of `H` actions, generate `K` perturbed sequences, predict their state trajectories, and score each one. Turn their scores into exponential weights and use the weighted perturbations to update the sequence. That update supplies the first command. “Path” means one predicted trajectory induced by one sequence, rather than a line drawn on the map. A nonlinear simulator and a piecewise clearance cost fit this approach because we can evaluate candidates using forward predictions and costs without differentiating the map or the contacts. [Williams et al., ICRA 2017](https://homes.cs.washington.edu/~bboots/files/InformationTheoreticMPC.pdf)

Four knobs are easy to mix up.

| Knob | What it controls | Practical effect |
| --- | --- | --- |
| `K` | Number of candidate sequences per planning decision | More draws explore more alternatives and spend more simulation work. It may help when the desired moves were rarely sampled. |
| `H` | Number of future control actions in each candidate | A longer sequence can see consequences farther ahead, at higher cost. The usable reference tail and terminal predictions can shorten the effective window. |
| `temperature` or `λ` | How sharply costs change the weights | Low temperature concentrates the update on the cheapest predictions. High temperature averages more of the alternatives and can soften a correction. |
| `noise_std` | How far sampled commands spread around the proposal on each active axis | Low noise searches locally. Large noise explores farther but may clip or generate costly motion. Noise is in controller input units. |

`K=32, H=5` allows up to `160` predicted control steps per full planning call, compared with `384` at `K=48, H=8`. At the 20 Hz simulator control rate, a five-action horizon spans up to 0.25 seconds of **simulated** motion. The wall time can be much longer. A phase with a zero action mask can execute its valid reference command without sampling. A terminated candidate can use fewer simulated steps, and the initial isolation preflight adds its own predictions. [Controller diagnostics and tuning](../setup/mppi.md)

### What is phase-adaptive here?

The sampling and weighted update remain MPPI. The project chooses the proposal structure and the cost using the current manipulation phase. It combines five changes to the planning problem.

1. **Cached VLA prior.** Start from the relevant part of the demonstration, including the manipulation strategy and commands that should be preserved.
2. **Live phase.** Recompute which physical job is underway and locate its target from the shifted bowl, support, or plate.
3. **Phase-specific search subspace.** During lift, sample only Z corrections. During transport, sample only XY corrections. Keep the reference or phase-compatible commands in inactive coordinates.
4. **Phase-aware scoring and proposals.** Select axis-specific goal errors and noise scales, apply geometric clearance and contact rules, and center toward the live target when a raw cached command is poorly positioned.
5. **Receding feedback.** Execute one action, observe the resulting simulator state, and let the phase or map change for the next decision.

At `H=5`, `LIFT` samples five real-valued Z offsets per sequence. A translation-only full-space search samples 15 offsets over the same window. A hypothetical all-coordinate seven-action search would span 35 coordinates over that window and would need its own treatment of rotation and gripper commands. A smaller search can concentrate a fixed budget on relevant moves. The tradeoff is that a needed motion outside the active subspace cannot be discovered by increasing `K`. For example, if a lift is physically blocked and needs a sideways extraction, Z-only perturbations cannot search for that lateral maneuver. [Phase masks](../../configs/phases/masks.json) · [MPPI implementation](../../src/phase_mppi/controllers/mppi.py)

### Ordinary MPPI, the project’s full-space comparator, and MPPI-only

| Term | Meaning in this project |
| --- | --- |
| **Ordinary MPPI** | The general sampling-and-weighting algorithm. The user chooses its prior, dynamics, costs, and which controls are optimized. |
| **Full-space MPPI comparator** | The repository defines a translation-only `full_space` mask in the phase package. All three translations can be active across the manipulation phases covered by the comparator, including phases where the proposed mask is empty. The contract preserves rotation and gripper commands. The current published online benchmark uses the reduced controller and does not report results for this comparator. |
| **MPPI-only** | A separate experiment that would need a defined proposal without the cached VLA demonstration and a way to supply targets and manipulation states. The three-method result table contains no such run. |
| **Fresh OFT online** | Model inference at chunk boundaries on the shifted scene. It is the published fresh-VLA baseline and does not use the MPPI loop. |

For a clean ablation of the mask, keep the same frozen case, reference, target rules, costs, simulator, episode cap, and budget. Vary only which translations may receive perturbations, and document how GRASP and RELEASE are handled. Compare success at matched `K` and `H`, and optionally at matched planning time. The published results measure the whole proposed method against the two VLA baselines. They cannot isolate the benefit of the mask or demonstrate lower sample requirements than full-space MPPI by themselves. [Comparator mask](../../src/phase_mppi/phases/masks.py) · [The actual evaluator method list](../../scripts/evaluate_cases.py)

## 8. How the project scores and chooses actions

### One real step, from start to finish

1. The evaluator reads the current real observation and updates the phaser. The phase output supplies target, mask, reference segment, and permission to plan.
2. The driver builds or refreshes the height map for the current geometry. The phase, mask, intended contacts, held transform, target, and map are fixed for the hypothetical pool in this planning call.
3. The planner takes up to `H` actions from the current reference window and pads eligible motion phases with a neutral arm prior when needed. A previous compatible solution can supply a **warm start**. It shifts the unused correction forward by one action. A phase change, alignment jump, or incompatible centering mode clears it.
4. Candidate 0 is the phase prior. Candidate 1, when available, is the warm proposal. Other candidates add Gaussian noise around the proposal on active translations. Clip the sampled commands to executable limits, then preserve all inactive channels of the phase prior.
5. Predict each candidate from the same live snapshot in a private MuJoCo worker. Build its cost from the predicted end-effector and finger trajectory, the live target, footprint clearance, and how the actions change. Remove invalid candidates from the weighted update.
6. Apply the weighted correction and clip executable bounds. Return one action to the driver. The real environment steps once, the result is logged, and the next state starts a new decision. [Planner source](../../src/phase_mppi/controllers/mppi.py) · [Live integration](../../src/phase_mppi/evaluation/mppi_method.py)

The driver also has a path for phases where running the sampler is unnecessary. In `GRASP`, a valid close command and the subsequent real contact evidence matter. In `RELEASE`, an open command can finish the operation once the bowl is low enough and centered over the plate. A zero mask gives zero sampled corrections. Planning permission still comes from the phase and verified reference path. [Grasp, release, and observation-hold actions](../../src/phase_mppi/evaluation/mppi_method.py)

### The four terms of candidate cost

| Term | What it measures | Why it is there |
| --- | --- | --- |
| **Goal** | Squared error between the candidate's last executed predicted EE point and the target on the configured world axes, divided by the squared goal scale. `APPROACH` and `PLACE` also accumulate lateral target error over the actual predicted steps. | Drives progress and discourages wandering sideways while descending. During out-of-band placement centering, the vertical target stays at the current height. |
| **Clearance** | Mean footprint penalty over actual executed predicted steps, divided by the squared clearance scale and multiplied by the map's phase weight. | Makes obstacles and phase contact rules affect the selected command. |
| **Smoothness** | Mean squared change between consecutive executable translation commands after scaling by each controller input half-range. The first change uses the previous executed command when supplied. | Discourages jerky steps or alternating a large positive correction with a large negative correction. |
| **Nominal deviation** | Mean squared action-space difference from the effective phase prior, scaled by input half-ranges. | Preserves the useful demonstrated motion when multiple alternatives have similar goal and clearance costs. |

Motion is simulated at every candidate step. Goal and clearance are computed from the predicted positions and geometry. Smoothness and nominal deviation are computed from the candidate commands. The total is the four dimensionless terms multiplied by their manually chosen weights and added together. Predicted early termination uses actual rollout length for those averages. An environment's native success flag is used to score the **real trial**, and simulator termination can bound a prediction. The simulator's numerical reward is not the candidate cost and no reward model supplies it. [Cost source](../../src/phase_mppi/controllers/costs.py) · [Real-trial runner](../../src/phase_mppi/evaluation/runner.py)

**How to read the goal weight.** The benchmark's fast configuration uses `w_goal = 5`, `w_clearance = 1`, and `w_smooth = w_nominal = 0.01`, with scales of 5 cm for goal and 1 cm for clearance. Suppose a hypothetical candidate has a 3 cm terminal error on one selected axis. Its terminal goal term is `(0.03/0.05)² = 0.36`, so the weighted goal contributes `1.8`. The one-step geometric shortfall example above contributed `2.25` to clearance. Even with a smaller scalar multiplier, clearance can be larger because the underlying normalized terms have different magnitudes. Read the actual cost breakdown before deciding which weight dominates a particular phase. The repository's `core.json` and benchmark run settings are different presets. Always name the preset when quoting a weight, noise schedule, or planning budget. [Core defaults](../../configs/mppi/core.json) · [Benchmark K32/H5 settings](../../data/evaluation/libero-spatial-108/configs/remaining-k32-h5.json)

### Turning costs into an action

For each candidate, let the proposal offset `r` be the warm proposal minus the phase prior and let `e` be the actual candidate minus the warm proposal on sampled coordinates. The code adds a Gaussian importance correction proportional to `λ × Σ(r × e / σ²)`. This term accounts for sampling around the warm proposal while keeping the nominal prior as the reference distribution. It vanishes when their centers agree. The separate nominal-deviation cost is an explicit design weight. Bounds, deterministic anchor candidates, and hand-designed phase rules make the update a practical projected implementation. [Weighted update and estimator details](../setup/mppi.md) · [MPPI paper](https://homes.cs.washington.edu/~bboots/files/InformationTheoreticMPC.pdf)

For finite corrected scores, divide each raw weight by their sum. Subtracting the lowest finite score inside the exponential keeps computation well scaled while preserving the normalized result.

```text
weight_raw[k] = exp(−(score[k] − minimum_finite_score) / temperature)
weight[k]     = weight_raw[k] / sum(weight_raw)
updated       = proposal + sum(weight[k] × (candidate[k] − proposal))
```

For example, corrected scores of `[1, 2, 4]` at temperature `1` produce normalized weights of about `[0.705, 0.259, 0.035]`. If the three candidates' first-action X corrections relative to the proposal are `[+0.10, +0.25, −0.20]`, the update is about `+0.128` controller units on X. The cheapest candidate contributes the most, but the selected action can be a weighted blend. That blend is not separately certified collision-free. We execute one real action and reobserve the state. [Softmin and weighted correction](../../src/phase_mppi/controllers/mppi.py)

**Effective sample size** is `1 / Σ(weight²)`. Equal weights over 32 finite candidates give 32. One candidate dominating gives a value near 1. This helps distinguish a healthy spread from a planner operating on effectively one sample. If the inspector shows `32 / 32` valid but the effective sample size is very low, consider the score distribution and temperature. If it shows `0 / 32`, check nonfinite predictions, failed rollouts, invalid geometric queries, and exact-check requirements first. The controller reports a fallback when no finite weight remains. The current evaluation driver stops that attempt with the reported reason instead of silently executing the fallback command. [MPPI diagnostics](../../src/phase_mppi/controllers/mppi.py) · [Driver fallback behavior](../../src/phase_mppi/evaluation/mppi_method.py)

## 9. Runtime, CPU rollouts, and the inspector

### What runs on the GPU and what runs on the CPU

Colab uses a GPU for the OpenVLA-OFT model during nominal collection and the fresh baseline. The simulator and the persistent CUDA policy worker live in separate Python environments. This is why the fixed benchmark notebook can use a Python 3.12 parent for LIBERO and a separate OFT interpreter with its own dependencies. The policy process receives observations and returns executable action chunks. The evaluator keeps trial identity, success, traces, and logs in the simulator process. Model setup and dependency versions are part of reproducibility. [Colab setup](../setup/colab.md) · [Dependency provenance](../setup/dependencies.md)

Local nominal replay and phase-adaptive MPPI use the saved actions and the pinned CPU simulator. The native MPPI worker simulates a full set of candidate actions in private LIBERO/MuJoCo environments. Height queries, candidate construction, cost arithmetic, and weighting use NumPy on CPU. This is why reinstalling the VLA runtime or checking the camera option cannot by itself accelerate the main MPPI physics cost. [Native simulator adapter](../../src/phase_mppi/controllers/simulator.py) · [Local benchmark setup](../setup/benchmark_runs.md)

### How parallel candidates stay comparable

Imagine candidate A knocks the bowl off the table. If candidate B starts where A ended, its high cost says nothing about B's quality from the real start. Each worker must restore the **same full snapshot for every candidate**, even for candidates assigned to the same worker process. It has to restore more than joint positions. Controller goals, gripper action, sensor cache and timing, and host RNG matter. Parallel workers partition candidates, preserve candidate order on return, and never step the real environment. An isolation preflight compares candidate results in two orders and checks that live state and RNG remain unchanged. [Rollout isolation and worker code](../../src/phase_mppi/controllers/simulator.py) · [Preflight guide](../setup/mppi.md)

At 32 candidates and eight workers, an even split gives four candidates per worker. The same logical candidates are still scored. Worker overhead, snapshot copying and IPC, shared CPU resources, the slowest chunk, and serial parts of the decision limit speedup. More workers can improve throughput when physics dominates and cores are available. Changing worker count is different from changing `K`, which changes the number of search draws. Changing `H` changes how far each draw looks. [Parallel rollout implementation](../../src/phase_mppi/controllers/simulator.py)

### What we did to make planning and recording cheaper

| Change | Work it avoids | What to measure |
| --- | --- | --- |
| Camera-free candidate workers | Rendering images for imagined futures whose scores only need physics and geometry. | Planning time, actual simulated steps, and equivalent actions/trajectory on an agreed test. |
| State-only local batch runs | Retaining live RGB during replay and MPPI when the batch only needs states and actions. | End-to-end runtime and reset agreement with the RGB path. |
| Deferred video or trace replay | Camera capture during planning and bulk rendering of every episode. The saved executed actions can be replayed later for a selected clip. | Planning time and rendering time separately. The video renderer checks state and outcome agreement against the trace. |
| Parallel CPU workers | Serial execution of independent candidate batches. | Wall time on the same runtime and hardware, plus candidate counts and step counts. |
| Reuse of the recent OSC forward pass on the pinned supported runtime | A redundant forward computation inside a private candidate step. Stock stepping remains available for comparison and other builds. | Rollout agreement, closed-loop output, and actual speed on the supported environment. |
| Optional snapshot-decoding and table-layer caches | Repeated decoding within camera-free worker batches and rebuilding exact unchanged table geometry. | Agreement with uncached snapshots and maps, and separate timing for the part each cache touches. |

The cache flags are opt-in experiments. Reusing the table layer still allows the other layers to reflect live movement. Rendering after planning moves visual work out of the planning path, so total time to receive a video may include a second simulator pass. In the published 5–10 cm batch, planning accounted for **92.4%** of summed MPPI episode time. A large improvement in a smaller stage may be hard to see in total runtime. Inspect reset, FSM, map, planning, simulation, and rendering times separately. [Performance switches](../setup/mppi.md) · [Trace renderer](../../scripts/render_benchmark_videos.py) · [Benchmark timing](evaluation_results.md)

### How to use the inspector to diagnose a failure

Pick the task, init, seed, and variant in **Trajectory**. Select Phase-adaptive MPPI by itself or the separate replay and MPPI comparison. You can change `K`, `H`, worker count, and advanced tuning in this inspection mode. Treat a fixed benchmark as a separate run with an explicitly recorded configuration. The inspector displays phase timeline, current action mask, reference cursor and usable window, candidate validity, guard measurements, per-step actions and costs, rendered video, and the trajectory on the current map or saved map background. Use the selected step to connect these views. [Inspector controls and outputs](../setup/inspect_case.md)

| What you see | Where to look first |
| --- | --- |
| `MOVE_ABOVE` takes many steps | Check gripper XY error against the approach-entry band. Inspect the XY prior, candidate corrections, and whether the arm is moving toward the live offset grasp pose. |
| `APPROACH` lowers beside the bowl | Compare XY error and Z error at the selected step. Check whether it was still in centering mode, what the active mask allowed, and whether low-cost candidates were mostly trading XY for Z. |
| `GRASP` has no sampled candidates | This is expected with the zero mask. Inspect the close command, both finger contacts and the bowl's upward co-motion after the command. |
| `LIFT` says `possession_loss_pending` | Check contacts, confirmation interval and the change in the bowl-to-EE transform. If the bowl fell, extra upward samples are unlikely to put it back between the fingers. |
| `PLACE` stalls while the bowl looks close | Read bowl-to-plate XY, bottom-to-plate gap and penetration separately. Also inspect clearance and whether the prior is still centering rather than descending. |
| All samples are invalid | Trace candidate failure, invalid map queries, or exact checks before loosening numeric thresholds. Find the detail at the last good step and note the scene and phase. |
| Steps exceed nominal length | Look for neutral-prior continuation or an explicit phase completion action. More live steps can be useful when the physical task takes longer after a shift. Compare success, total time, and failure reason together. |

Increasing the sample size helps when suitable actions exist inside the search space and the current pool misses them. It cannot fix a target in the wrong coordinate frame, a missing grasp signal, a saturated command in an inactive dimension, or the drawer's geometry limitation. Episode-level `phase_stalled`, per-step candidate invalidity, and benchmark setup errors each point to a different layer of the pipeline. [Planner diagnostics](../setup/mppi.md) · [Trial statuses](../architecture/evaluation.md)

## 10. Experiments and what the results support

### How we set up the comparison

Every compared method starts in the same frozen case and uses the same native LIBERO success predicate. The evaluator logs case identity, manifest and reset match, policy or controller settings, timing, step and rollout counts, status, and end reason. Completed cases get compact traces with exact executed actions, poses, and success flags. Invalid scenes, unsupported cases, skipped references, runtime errors, and normal completed failures have different labels. The local batch checkpoints completed case results. Colab saves one completed shard per task, with restartable outputs and failure clips. [Benchmark workflow](../setup/benchmark_runs.md) · [Ledger schema](../../src/phase_mppi/evaluation/ledger.py)

The source of truth is the **per-trial ledger**, not a video selection. The matched score uses common completed cases for the three methods. Videos can show why a case succeeded or failed, and a reel can focus on informative failure-to-success examples, but the rate must still count all cases in its stated denominator. This is also why a benchmark score cannot be computed from the percentage of clips that happen to be saved. [Published results and coverage](evaluation_results.md) · [Published trial data](../../data/evaluation/libero-spatial-108/README.md)

### What we verified before comparing policies

| Check | What the evidence establishes |
| --- | --- |
| Replay the nominal recordings | The reference registry distinguishes 26 verified references from diagnostic and provisional recordings. |
| Annotate all 30 recorded episodes and review selected clips | Phase labels and transitions can be inspected on observed trajectories, including failed grasps. This supports the phase logic and exposes ambiguities before online experiments. |
| Rebuild maps on all 436 valid original shifts | The shifted footprints followed the measured displacement. Moved-layer centroid error was at most 4.2 mm, below one 5 mm grid cell. |
| Compare refreshed maps against fresh builds across 2,976 replay steps | The refreshed map matched the fresh raster in the reviewed sweep. This is evidence for refresh correctness even though side contact remains difficult for 2.5D. |
| Replay identical candidate sets in different orders | On the checked runtime, state restoration prevents one imagined trajectory from leaking into the next. This is a simulator isolation check. |

These checks answer component questions. End-to-end effectiveness still comes from native success on matched shifted trials. [Phase annotation evidence](../reports/phases/annotation/strict_summary.json) · [Height-map validation](../reports/heightmaps/acceptance.md) · [MPPI validation](../reports/mppi/acceptance.md)

### Published 5–10 cm development comparison

| Method | Successful out of 108 | Success rate |
| --- | ---: | ---: |
| Nominal VLA replay | 9 | 8.3% |
| Fresh OpenVLA-OFT | 78 | 72.2% |
| Phase-adaptive MPPI | 106 | 98.1% |

On the same scenes, both fresh OFT and MPPI succeeded on 77 cases. MPPI alone succeeded on 29, fresh OFT alone succeeded on one, and both failed on one. The paired difference is **28 net additional successes**, or approximately **25.9 percentage points** on this selected set. Both MPPI failures were in the provisional Task 5 cohort. A shared task case can produce a useful contrast either way, so the one fresh-only success is part of the result. [Published comparison and paired counts](evaluation_results.md)

The final denominator includes 98 Init 0 cases and 10 Task 5 cases at Init 2. Thirteen previously planned cases with fresh OFT success were deferred to reduce the local runtime, so the headline result describes the **matched selected 108**, not the entire candidate universe. We tuned Task 7 after inspecting its original 0/7 run and used the `K=32, H=5` rerun at 7/7 in the final count. The archive retains the original results, and local cases use several recorded planning budgets. This makes the small-shift comparison a development result. It supports improvement on those evaluated scenes, while a fixed-settings prospective run is needed to measure generalization and a matched full-space experiment is needed to isolate the sample-efficiency claim. [Protocol, reruns, and limitations](evaluation_results.md) · [Audit and controller configurations](../../data/evaluation/libero-spatial-108/README.md)

Local MPPI took a median of 329 seconds per episode on the Intel Core i9-14900HX with eight workers in that benchmark. That includes real controller work and is far longer than the simulated motion shown in a short video. Colab fresh OFT and local MPPI ran on different hardware and used different computation, so the timings do not establish a controlled speed advantage for either method. [Published runtime](evaluation_results.md)

### Worked real example from the ledger

Consider **Task 9 · Init 0 · Seed 0 · Goal only X −10 cm**. The bowl starts on the cabinet and the plate is shifted. All three methods faced that same scene. The table below reads the end-of-episode bowl-to-plate XY distance from the saved trajectories. XY distance helps explain the geometry. Native success still supplies the outcome.

| Method | Executed actions | Final bowl-to-plate XY distance | Recorded result |
| --- | ---: | ---: | --- |
| Nominal replay | 111 | 11.61 cm | Failure after consuming the reference |
| Fresh OpenVLA-OFT | 320 | 9.86 cm | Failure at the episode cap |
| Phase-adaptive MPPI | 125 | 0.48 cm | Native success |

The MPPI trace begins with 23 `MOVE_ABOVE` steps, approaches in steps 24–39, grasps in 40–54, lifts in 55–57, transports in 58–76, places in 77–124, and succeeds in `RELEASE` at step 125. Step numbers are one-based executed actions. This result makes the feedback loop concrete. While the bowl is on the cabinet, the live grasp target is still tied to the bowl. Once the bowl is held, the destination comes from the **shifted plate** and the end-effector target is adjusted for the grip offset. `PLACE` can keep trying lateral centering and descent after the nominal `PLACE` timing has diverged. The trace shows what happened and the final ledger shows how it was scored. [Evaluation data and traces](../../data/evaluation/libero-spatial-108/README.md) · [Task 9 map metadata](../../data/evaluation/libero-spatial-108/heightmaps/task09_init000_seed0_goal_only_x-0.10.json) · [Project video](media/cs449-phase-adaptive-mppi-conference.mp4)

### The 15–20 cm follow-up

We screened 384 placements and froze **five stable variants for each of nine tasks**, or **45 cases**. Larger shifts sometimes make the instruction ambiguous, push a bowl off its support, or relocate a plate into another object. The selection used validity and repeatable reset evidence before policy runs. We screened 15 and 20 cm first, then used some intermediate distances where the endpoints produced too few valid variants. Task 2 has four selected Init 0 cases and one replay-verified Init 1 case, **Goal only X +15 cm**. Task 5 uses its provisional Init 2 reference. Task 4's drawer profile is outside this batch. Every selected start was checked with both RGB and state-only reset paths in the local simulator. [Frozen case list and screening](../../data/manifests/variants/shift-15-20cm/README.md)

The notebook `07_fresh_vla_large_shifts.ipynb` runs fresh OpenVLA-OFT on that list in Colab. It saves the per-task ledgers, traces, failure list and videos under Drive's `CS449/benchmarks/shift-15-20cm/`. The local **15–20 cm evaluation** tab uses the same frozen case list and runs nominal replay and MPPI with **K=32, H=5 and eight CPU workers**. Saved data from this campaign belongs in `outputs/benchmarks/shift-15-20cm/`. Scene validation establishes stable starts and matched input eligibility. The published 108-case numbers above are the earlier 5–10 cm results. Use the larger-shift campaign's completed ledgers when reporting the follow-up. [Large-shift notebook](../../notebooks/07_fresh_vla_large_shifts.ipynb) · [Local workflow](../setup/benchmark_runs.md#1520-cm-evaluation)

## 11. Presentation questions and code map

### A concise explanation you can say aloud

> We take a successful OpenVLA-OFT trajectory from a nominal LIBERO-Spatial scene. When the scene changes, our finite-state machine tracks the manipulation phase from live geometry and contact evidence. A phase aligner finds the relevant part of the demonstration, and an action mask lets MPPI search useful translations for that phase. We predict candidate trajectories in MuJoCo and score them with a live 2.5D height map and goal, smoothness, and reference costs. We execute one action and repeat. We compare this against replaying the same nominal actions and querying fresh OpenVLA-OFT on the shifted scene.

### Questions worth practicing

| Question | Short answer |
| --- | --- |
| Why not just replay the VLA? | A recorded transport may aim at the old plate, even if the recorded pickup is still good. Live targets and feedback let us adapt that part. |
| Why compare fresh OFT as well? | Replay measures brittleness of cached commands. Fresh inference tests how the frozen model itself adapts to new observations. |
| How does the FSM know when to lift? | It confirms evidence for the target bowl and verifies upward co-motion before trusting possession. |
| Is the gripper perturbed in `GRASP`? | Closing is executed from the reference or a guard-gated completion action. The sampled mask is empty, so the optimizer does not add gripper noise. |
| Is 2.5D input RGB or depth? | We currently extract collision geometry and world poses from MuJoCo. The camera streams are used by the VLA and for visualization. |
| Is there one height map per sampled trajectory? | One current map is shared within a planning call. Candidate footprints move in the prediction and are scored against that map. |
| What does the map penalize? | It queries the occupied height under gripper or carried-bowl footprint points, then squares deficits relative to phase margins and permitted contact depth. |
| Where is the numerical reward used? | The project scores candidates with explicit costs. Native LIBERO success is the real-trial criterion. |
| Why keep a goal and a nominal term? | The goal brings the motion toward current geometry. The nominal term prefers demonstrated commands among candidates with otherwise similar behavior. |
| Why only execute the first action? | New state measurements can change the target, phase, map, and action prior. Replanning uses the resulting real state. |
| Why does a displayed planning horizon not always equal H? | Phase boundaries, tail padding permissions, and early predicted termination change how many recorded or simulated steps the decision can use. |
| Why does a larger K sometimes fail anyway? | It explores the current distribution more densely. The right motion might be masked out, the target might be wrong, or the current grasp might already be lost. |
| What does the 98.1% mean? | 106 native successes among 108 matched selected 5–10 cm cases, with a tuned Task 7 rerun and a provisional Task 5 cohort. |
| Did the result prove that adaptive masks beat full-space MPPI? | The published comparison measures the combined method against two VLA baselines. A matched online full-space comparison would test the mask claim directly. |
| What is the largest limitation for hardware? | The current simulator supplies precise object identity, collision geometry, poses, contacts, and restorable dynamics. A robot would need estimates and a predictive model that provide comparable information. |

### Read the code in execution order

1. Start with the [nominal recorder](../../src/phase_mppi/vla/recording.py) and [reference loader](../../src/phase_mppi/vla/references.py) to see what a VLA episode contributes later.
2. Follow the [scene variant application and reset](../../src/phase_mppi/environment/cases.py) into the [paired evaluator](../../src/phase_mppi/evaluation/runner.py). This boundary connects case identity to actual physics and native success.
3. Read the [live MPPI driver](../../src/phase_mppi/evaluation/mppi_method.py). It is the shortest route to seeing how the phase, reference, map, and controller fit together.
4. Follow [FSM decisions](../../src/phase_mppi/phases/fsm.py), [targets](../../src/phase_mppi/phases/targets.py), [alignment](../../src/phase_mppi/phases/alignment.py), and [masks](../../configs/phases/masks.json) when asking why a particular real step changed phases or allowed a correction.
5. Read [height-map rasterization](../../src/phase_mppi/heightmaps/heightmap.py) and [footprint clearance](../../src/phase_mppi/heightmaps/clearance.py) when asking where a candidate's height cost came from.
6. Finish with [MPPI](../../src/phase_mppi/controllers/mppi.py), [costs](../../src/phase_mppi/controllers/costs.py), and [native rollout workers](../../src/phase_mppi/controllers/simulator.py). This is where sampled action sequences become the single executable command.
7. Connect the [inspector](../../scripts/inspect_case.py), [local benchmark campaign](../../scripts/evaluation_campaign.py), and [paired comparison](../../scripts/compare_benchmark_runs.py) to the [published ledger](../../data/evaluation/libero-spatial-108/README.md). Look up the exact task, init, seed, and variant whenever you need to defend a result.
