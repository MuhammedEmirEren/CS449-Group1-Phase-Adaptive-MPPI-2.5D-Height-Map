# Phase integration: validation record

Recorded 2026-10-22 against code revision
`371d113`. Exact source/configuration/runtime hashes and worktree state are
retained in the machine-readable summaries. The portable contract, configuration validation, composition
service and reporting infrastructure are implemented. The complete manipulation
FSM work package has **not** passed acceptance: its live providers, calibrated
component configs, semantic guard tests, video review and real online pilot are
still required.

## Observed results

| Check | Result | Scope |
| --- | --- | --- |
| Existing and new Python tests | 108 passed | Includes synthetic contract/composition/export cases; no simulator run |
| Ruff | Passed | src, scripts and tests |
| Collection notebook bundle | Current and compiles | Executed notebook outputs and frozen collection sources preserved |
| Original recording integrity | 470/470 files, 1,837,500,532 bytes, SHA-256 matches | No raw file was changed |
| Offline case ledger | 30 rows, zero unexpected audit errors | Phase execution blocked by missing components |
| Original native successes | 28/30 | Original collection outcome, not phase/controller performance |
| Strict references | 26 over nine tasks | Exact task/init/seed selection preserved |
| Provisional development case | Task 5 init 2 seed 0 | Explicit opt-in; not a strict benchmark reference |
| Online pilot | Two requests retained, zero executions | No realized shift, native outcome or validated variant claimed |

The local audit environment was Python 3.12.14 and NumPy 2.5.4. This is the
portable Windows environment, not a validation of the separately recorded
LIBERO/robosuite/MuJoCo or OFT runtime compatibility.

The two original task-5 failures legitimately have no replay report: the recorder
replays successful episodes only. Their ledger values are null for replay_passed
and explicit not_run_original_failure. Missing replay evidence on a successful
or permitted reference remains an error. Task-0 init-2 and task-5 init-2 retain
their original failed strict-replay results; neither is relabelled as verified.

## Reproduction and retained evidence

Use [the integration guide](../../setup/phase_integration.md) from a checkout with
the original Git LFS data and the local core environment. Outputs must use fresh
directories. `validation_runs.json` records exact commands and observed exit
codes; it binds the original local outputs and the retained LF-normalized copies
by SHA-256. Small machine-readable records are retained alongside this document:

- `strict_summary.json`, `strict_cases.jsonl`, `strict_cases.csv`: strict policy,
  all 30 requested cases, 26 source references available.
- `development_summary.json`: explicit provisional opt-in, 27 source references
  available across ten tasks. No provider was loaded or phase executed.
- `pilot_preflight.json`, `pilot_cases.jsonl`: task-0 nominal/+0.05 m world-X
  requests and their explicit blocked status.
- `validation_runs.json`: code identity, test outcomes, commands, exit codes and
  artifact checksums. Large/future derived arrays/videos remain under outputs/.

The strict offline audit and online preflight exited 2 because required gates
are blocked. The diagnostic development audit exited 0 because the report was
produced without unexpected errors. All three have acceptance_passed=false.
Diagnostic process success must not be presented as package acceptance.

## Case selection and task support

`data/manifests/phases/development_cases.json` freezes nine strict init-0 cases
for threshold development, 17 other strict cases for consistency checking, one
provisional development case and three diagnostic cases. No phase thresholds
have been tuned here. The single-seed split is not an independent benchmark.

| Task IDs | Semantic requirement | Live phase validation |
| --- | --- | --- |
| 0/1/6/8 | Correct relational bowl and live plate target | Pending real observations/guards and video review |
| 2 | Table-center semantics and valid shifts | Pending step-2 semantic validation |
| 3/5/7/9 | Actual elevated support height, possession and carried footprint | Pending target/support/grasp implementation |
| 4 | Drawer access/extraction or explicit conservative fallback | No validated extraction profile; unsupported must remain visible |
| 0, online pilot | Nominal and valid +5 cm world-axis shift | Requests only; driver and validity evidence missing |

The integration tests exercise defined unsupported outputs for all ten IDs.
That establishes safe interface behavior, not physical support or task success.
No recorded case is removed because a reference or runtime component is missing.

## Requirement traceability

| Work-package requirement | Integration deliverable/evidence | Remaining dependency |
| --- | --- | --- |
| PhaseOutput with targets, masks, progress, reasons/status | phases/contracts.py, service.py; test_phase_contracts.py, test_phase_integration.py | Real semantic providers |
| Current named objects, contact/grasp evidence and units | Immutable PhaseObservation, ControllerSpec, Pose and Contact contracts | Read-only WorldState/recorded adapter and live geometry |
| Held footprint and intended-contact handoff | HeldObject and IntendedContact with explicit frames and bounds | Verified possession/loss and geometry approximation |
| Preserve nominal rotation/gripper; mask perturbations only | Semantic-name mask validation and generic candidate-consumer test | Calibrated phase mask selector; later MPPI engine |
| Event/progress reference alignment | Bounded AlignmentResult, monotonic cursor/segment checks and end truncation | Event detection and geometric progress implementation |
| Hysteresis/dwell/timeouts/recovery | Config schema and effective-profile validation | Live guards and their negative/semantic tests |
| T/T+1 and synchronized event logs | Runner exports; synthetic all-case adapter/export tests | Actual labels, timelines and video judgment |
| Failed/no-grasp/unsupported cases retained | Complete frozen ledger; original-failure/no-replay regression tests | Real phase failure classification |
| Task-0 nominal/+5 cm online response | Frozen request manifest and explicit blocked preflight | Validated variants, compatible simulator and observation driver |
| Reproducible identity and official success | Source/config/reset/trajectory identity; native success is never synthesized | Actual runtime identity and result evidence |

Paths in the table are under `src/phase_mppi/` and `tests/`. Requirements originate
in the versioned work-package brief and shared architecture contracts.

## Remaining gates

The missing component configs are fsm.json, masks.json and alignment.json under
configs/phases/. They need real calibration/evidence, not invented defaults.
An explicit PhaseComponents factory must connect the observation adapter,
decision core, alignment and mask implementations before the offline runner can
produce phase results. The contracts and callback signatures are frozen in
[the API reference](../../architecture/phases.md).

Semantic negative tests still need the actual guards: empty close, distractor
contact, drop after lift, noisy threshold crossings, dwell, timeout/stall,
bounded recovery and reset. Current synthetic tests verify that malformed
integration outputs cannot reach consumers; they do not establish grasp accuracy.

Manual reviews must identify actual agent/wrist frame indices, event boundaries,
reviewers, disagreements and dispositions. A normal timeline, failed-grasp/drop
timeline and online target-shift comparison cannot be reported until those
artifacts exist. Unknown event/illegal-transition counts therefore remain null.

The online driver must use the compatible step-2 reset/variant validator, record
realized displacement/reset/runtime identity, and preserve native success.
The requested object-only +X shift may violate the between relation and must
then remain invalid; an alternative axis/family is a new labelled request.
An observation-only replay is not an adaptive MPPI controller.

Height-map construction, candidate-rollout isolation, MPPI optimization and
speedup/success comparisons remain outside this implementation. A clear height
query cannot certify drawer/full-arm collision safety. No learning, fine-tuning,
IOC or reward-model result is introduced by the integration code.
