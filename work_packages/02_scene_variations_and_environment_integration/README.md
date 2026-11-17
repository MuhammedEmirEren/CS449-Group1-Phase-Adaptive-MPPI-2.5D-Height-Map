# 02 - Scene variations and environment integration

**Owners:** Yiğit, Serdar. **Status:** `reset_case`, variant families, physical/semantic
validation and the frozen variant manifest are implemented ([contract](../../docs/architecture/variants.md)).
The paired evaluator, its ledger and CLI are implemented ([contract](../../docs/architecture/evaluation.md))
and have run nominal replay on every manifest case; fresh VLA needs the GPU policy and
MPPI methods need the live phase provider before they can run through it.
Read [package B](../../docs/sources/02_scene_variations_and_environment_integration.pdf).

## Implement here

Use `src/phase_mppi/environment/` for registry, world-state extraction, case reset,
variant application/validation and rollout isolation. Use
`src/phase_mppi/evaluation/` for the common runner, ledger and summary tables.
Settings belong in `configs/environment/` and `configs/evaluation/`;
frozen case lists belong in `data/manifests/`.

## Implementation sequence

1. Resolve tasks from installed LIBERO BDDL and native fixed initial states.
   Preserve instruction, task-specific success predicate and named geometry roles.
2. Extend the nominal reset wrapper into `reset_case(case)`. Set the exact init
   index before every reset; seed alone does not select a fixed state. Save actual
   poses and a reset hash, not just a requested seed.
3. Define distinct `object_only`, `goal_only`, and `coordinated_layout` families.
   Generate requested ±0.05/±0.10 m shifts along world X/Y; combined XY is optional.
   A positive shift means a positive world coordinate, independent of video view.
4. Apply shifts to a fresh reset, call simulator forward/update, and measure the
   realized displacement. Avoid reusing a state already altered by a previous case.
5. Validate table bounds, collision footprints, support stability, language
   relations, reachable region, no starting success and no penetrations. A reach
   envelope is a filter, not a complete IK or solvability proof.
6. Freeze the valid/invalid case manifest before comparing methods. Invalid setup
   is not controller failure; unsupported cases remain counted separately.
7. Implement one evaluator for fresh VLA, nominal replay, reduced MPPI and full
   continuous-arm MPPI. Match init state, seed, variant, cap and official success.

## Task-specific checks

| Tasks | Required check |
| --- | --- |
| 0, 1, 6, 8 | Preserve between/next-to relation and uniqueness; prevent bowl/plate overlap |
| 2 | Translating a center-designated bowl may invalidate the instruction |
| 3, 5, 7, 9 | Preserve elevated support/contact; move a support group when necessary |
| 4 | Drawer bounds, cavity, access and cabinet collisions; reject unsupported shifts |

Never mark the whole nominal/shift Cartesian product feasible in advance. The
documented task list is checked against the installed suite order before execution.

## APIs and connections

`list_tasks() -> TaskSpec[]`, `reset_case(case) -> WorldState`,
`apply_variant(spec) -> VariantReport`, `validate_variant(report) -> validity/reasons`,
`evaluate(method, cases) -> result ledger`. See [contracts](../../docs/architecture/contracts.md).

Step 1 supplies fresh inference and traces; step 3/4 read current world state;
step 5 needs a private rollout state. Snapshot restore must recover controller
goals, gripper internals, observation caches/sensor clocks, model transforms,
free bodies, velocities, RNG and task bookkeeping, as well as MuJoCo state.
Verify repeated action sequences and candidate-order invariance leave the live
episode unchanged. The step-1 replay tolerance does not establish this property.

## Metrics and acceptance gate

Validation evidence: [variant record](../../docs/reports/variants/acceptance.md),
[evaluation record](../../docs/reports/evaluation/acceptance.md).

Record success/failure on valid completed trials, invalid/skipped/setup errors,
valid denominator, steps, phase of failure, inference/map/FSM/planning/simulation
time, requested K/H, actual candidates and simulated steps. Aggregate per task,
family, shift and pooled cases; state whether pooled statistics weight every case
or every task equally. Runtime errors must not silently become policy failures.

- [x] All ten tasks load/render/reset and native success is readable.
- [x] Valid variants preserve geometry and task semantics, with rejection reasons.
- [x] One task-0 paired CLI run is reproducible from its frozen manifest (run with nominal
  replay; VLA and MPPI rows still need their runtimes).
- [x] Candidate rollouts pass strict state-isolation and order tests.
- [x] Methods share one ledger schema and report their actual denominator.

## Presentation questions

**Why pair initial states?** Differences then more directly reflect the controller,
with less confounding from easier starts.

**Why not translate every bowl?** Language and support are part of the task.
Moving a bowl out of a drawer changes the problem, not merely its spatial position.

**What makes a shift controlled?** Its family, world-axis request, realized
displacement, reset state and validity decision are saved and reused.

**Is the previous failure screen a benchmark?** It adaptively searches for hard
cases; use it for discovery, then freeze new held-out cases for evaluation.

