# Phase integration and acceptance checks

The portable contracts, configuration validator, composition facade and audit
runner are implemented. `phase_mppi.phases.providers:build_components` connects
the live core, recorded observation adapter, alignment and masks. Real-data
evaluation uses these implementations. See [the API contract](../architecture/phases.md).

## Audit the recorded collection

After the [local core environment](../../README.md#local-core-environment) and
Git LFS data download, run from the repository root:

```powershell
.venv\Scripts\python scripts/evaluate_phases.py --mode offline `
  --output outputs/phases/collection_audit
```

The output directory must not exist. Use a new analysis directory for each run;
the program refuses to write inside data/ or Git storage. On Linux/macOS replace
the Python path with `.venv/bin/python` and PowerShell backticks with shell line
continuations, or put each command on one line.

The audit checks every raw file's SHA-256 and size against the original inventory,
verifies the frozen case list/reference-index identity, and retains all 30 cases.
The index/selection identities use canonical JSON content hashes so Windows/Linux
line endings do not change the frozen selection; raw recordings use exact bytes.
Without an explicit `--components` factory, this command audits collection evidence
without executing phases. It records original success/replay and reference status.

Exit status 0 means a diagnostic report was produced without unexpected errors.
It does not mean the work-package acceptance gates passed. To require them:

```powershell
.venv\Scripts\python scripts/evaluate_phases.py --mode offline `
  --output outputs/phases/strict_audit --strict-acceptance
```

Exit 2 means required gates are blocked; exit 1 means malformed input, missing or
corrupt data, component exceptions, or a failed gate. `acceptance_passed` is always
explicit in summary.json. Semantic guard tests, manual video review and live
nominal/+5 cm validation are not inferred automatically from offline computation.
They remain blocked until their actual evidence is integrated and reviewed.

## Plug in real phase implementations

Provide calibrated fsm.json, masks.json and alignment.json conforming to
[the configuration envelope](../../configs/phases/README.md). A component factory
receives `PhaseConfiguration` and returns `PhaseComponents(advance, align, mask,
name, version, observe)` and accepts the explicit `allow_provisional` keyword.
Observe maps an episode directory and state index to PhaseObservation. The included
provider validates sidecars once and computes current reference segments in memory:

```powershell
.venv\Scripts\python scripts/evaluate_phases.py --mode offline `
  --components phase_mppi.phases.providers:build_components `
  --output outputs/phases/component_check
```

Factories are loaded only when explicitly named. The factory is called afresh
for every episode. The facade's context is reset between cases; no episode's
counters, held state or cursor can leak into the next.

For live use, call `build_components(config, reference_sources=...)` with validated
nominal `RecordedObservations` and project each enriched live core observation with
`project_observation`. This projection requires actual support geometry and resolved
contacts; it does not supply a simulator driver or validate a scene variation.

All recorded episodes are diagnostic inputs. Strict references are resolved by
the existing registered-reference loader. Add `--allow-provisional` only for an
explicit development analysis; task 5 init 2 remains non-benchmark-eligible.
Missing/unavailable references do not prevent diagnostic observation, but they
disable planning. No alternative initialization is substituted.

The runner validates observation case/reset/index, native success, controller,
grasp flag, poses and time against the saved trace. It cannot certify the
physical correctness of the provider's support geometry or grasp classifier.
It records component errors as error rows rather than silently skipping cases.

## Artifacts and review

Every analysis has summary.json, cases.jsonl and cases.csv. Each case retains
source/reset/config/code identity, native outcome, reference eligibility,
execution/support/review status, failure reasons, timings and artifact links.
Original failures may have no replay report because the recorder replays only
successful episodes. They retain null original_replay_passed with explicit
not_run_original_failure status. A missing replay on a successful/permitted
reference remains an error; it is not silently treated as an ordinary failure.
Coverage counts are separated into verified, provisional and unavailable sources.
Unknown events, semantic illegal-transition counts and unperformed video review
remain unknown; no zero counts or reviewers are fabricated.

When providers execute, each episode additionally has states.jsonl, events.jsonl
and labels.npz. State labels/masks have T+1 entries; action labels/masks have T
and equal the first T state entries. Cursors refer to absolute actions in
half-open phase segments; -1 denotes unavailable. The NPZ has numeric/fixed-width
string arrays and a provenance JSON scalar, so it loads with allow_pickle=False.
All artifacts bind source trajectory, configuration, code and reference policy.
Timelines and manual event/video judgments are supplied by the annotation review,
not invented by this runner.

Synthetic providers exist only in tests. Those tests exercise complete artifact
export, failure retention, mask preservation and reference policy, including
all 30 synthetic cases. They are integration evidence, not robotic performance.

## Online pilot boundary

```powershell
.venv\Scripts\python scripts/evaluate_phases.py --mode online `
  --case-manifest data/manifests/phases/task0_pilot.json `
  --output outputs/phases/task0_preflight --strict-acceptance
```

Online mode currently validates requests and writes a blocked preflight report.
It performs no simulator reset, teleport, step, replay or VLA call. The two
requests are task 0 init 0 seed 0, nominal and object-only +0.05 m world X.
Their realized shifts/reset hashes/validity remain null or not validated.
If +X breaks the instruction's between relation, it must be marked invalid;
another axis/family is a separately recorded request.

Actual execution requires the compatible step-2 reset/variant validator and
driver, plus the real phase providers. The driver must preserve native success,
report reset/runtime/controller identity and actual displacement, and expose
live observations. Cached-action replay is an observation-only pilot, not a
controller adapting actions. Its failure after a valid shift is distinct from
an invalid variant. This online driver is a remaining integration dependency.
