# Implementation roadmap

The five numbered folders follow the five supplied PDFs. Each README defines the
work, concrete handoffs, acceptance checks and presentation questions. Owners are
copied from the proposal; they are not an assignment of new work by this repository.

## Dependency order

```mermaid
flowchart LR
  A[1: frozen VLA and nominal cache] --> C[3: phases and nominal alignment]
  B[2: cases and reproducible environment] --> A
  B --> D[4: height maps and clearance]
  A --> E[5: MPPI]
  C --> E
  D --> E
  E --> F[2: paired evaluation]
```

Start with the minimum environment/reset slice of step 2, then finish task-0
recording/replay in step 1. Steps 3 and 4 can then be implemented independently
against the shared trace/state contracts. Integrate step 5 incrementally, and use
step 2's evaluator for every method. This is an integration order, not five
independent programs with incompatible action conventions.

## Milestones and evidence

| Gate | Evidence required | Current status |
| --- | --- | --- |
| G0: repository | Sources, provenance, component plans | Prepared |
| G1: runtime | Colab import/CUDA report, installed versions and source revisions | First Colab run imported; actual runtime manifests saved |
| G2: task-0 nominal | Official success, complete trace/video, repeated-reset and replay report | Init 0/1 strictly verified; init 2 remains unverified |
| G3: suite coverage | IDs 0-9 smoke tests, coverage/missing-demo ledger | All ten tasks recorded; nine have strict references, task 5 init 2 provisional |
| G4: cases | Frozen feasible nominal and ±5/±10 cm manifests with invalid reasons | Planned |
| G5: geometry and FSM | Offline phase checks, live shifted targets, map overlays | Planned |
| G6: task-0 integration | One valid shifted end-to-end MPPI run; state isolation verified | Planned |
| G7: benchmark | Paired VLA/replay/reduced/full results and denominators | Planned |

Do not advance by assuming an unchecked gate passed. Failed nominal attempts
remain baseline observations; a successful nominal cache is a conditional input
to adaptation, not a replacement denominator for VLA baseline success.

