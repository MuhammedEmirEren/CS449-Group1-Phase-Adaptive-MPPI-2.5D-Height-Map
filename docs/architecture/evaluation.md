# Paired evaluation contract, version 1

Implemented in `src/phase_mppi/evaluation/` (work package 2). `ledger.py` is portable
(no simulator imports); `methods.py` holds the method interface and the methods that
exist today; `runner.py` runs trials in the live LIBERO simulator. Configuration:
[`configs/evaluation/evaluation.json`](../../configs/evaluation/README.md). CLI:
`scripts/evaluate_cases.py`. Cases: the frozen
[variant manifest](../../data/manifests/variants/README.md).

## API

```python
from phase_mppi.evaluation.ledger import VariantManifest, load_evaluation_config, summarize, paired
from phase_mppi.evaluation.methods import NominalReplay, FreshVLA
from phase_mppi.evaluation.runner import evaluate

config = load_evaluation_config()
manifest = VariantManifest(config.variant_manifest)       # checks manifest.jsonl's SHA-256
cases = manifest.cases(tasks={0})                          # 75 CaseKeys, manifest order
ledger = evaluate([NominalReplay(config.nominal_run_id)], cases, manifest, config=config)
summary, pairs = summarize(ledger), paired(ledger, "nominal_replay", "fresh_vla")
```

`evaluate` opens one environment per task and runs every method on every case, so all
methods see the same `(task, init state, seed, variant)`, cap, camera setup and
success check. It refuses to run when the variant configuration differs from the
one that froze the manifest.

## One trial

1. Manifest row: `invalid` -> `invalid_case`, `unsupported` -> `unsupported_case`,
   missing or `error` -> `setup_error`, each with the manifest's reasons. Nothing runs.
2. `method.prepare(case)`: may raise `MethodSkip(reason)` -> `skipped` (for example
   nominal replay without a verified reference). Its return value is stored as
   `method_case` (reference hash, validation status, ...).
3. `reset_case` (history-free reset plus variant). The reset must reproduce the
   manifest: equal reset hash (`reset_match="hash"`), or on another machine every
   object pose within `1e-7` (`"poses"`). Otherwise `setup_error/reset_mismatch`.
   A start that already satisfies the task is `setup_error/starts_successful`.
4. `method.start(...)`, then until the episode cap (320 actions): `method.act(env, obs)`
   returns a `Decision`; the runner executes its action with `env.step`. The trial
   ends on official success, on a terminated/truncated episode, when the method
   stops (`Decision(None, reason)`) or at the cap. After every step the wrapper's
   `is_success` must equal LIBERO's own `_check_success()`.
5. An exception from the method or the simulator is `runtime_error` with the
   traceback, never `failure`. `method.finish()` always runs.

## Methods

A method only chooses actions; it never resets or steps the live environment.

| Method | Status | What it does |
| --- | --- | --- |
| `nominal_replay` | Implemented, runs locally | Executes the recorded nominal actions of the same task/init/seed open loop. Only strictly replay-verified references (26 of 30); `unavailable` and, by default, `provisional` references are `skipped`. On a shifted scene it is the "ignore the shift" baseline |
| `fresh_vla` | Implemented, needs the OFT policy (GPU, Colab) | Queries `policy.predict_action_chunk` every 8 actions, as the nominal collector does. Tested locally with the recorded chunks standing in for the model |
| `phase_adaptive_mppi` | Implemented, runs locally | Uses the phase-specific arm mask, current height map and private simulator rollouts. Reports K/H, candidates, simulated control steps and planning/map/FSM time |
| `full_space_mppi` | Implemented, runs locally | Uses the same driver and counters with six continuous arm coordinates available during planning. Both methods keep the gripper on the shared schedule |

The candidate-rollout adapter passes the strict isolation tests on a shifted scene
(`tests/test_evaluation_live.py`): preflight, order-reversed candidates equal to
`1e-7`, live state hash unchanged, and the predicted end-effector path equal to the
path the live environment then really executes.

## Ledger record (schema 1)

One JSON object per method x case (`ledger.jsonl`; flat copy in `ledger.csv`):

| Field | Meaning |
| --- | --- |
| `method`, `case`, `variant_id`, `family`, `axis`, `shift_m` | Who ran on what |
| `status` | `success`, `failure` (valid completed trials), `invalid_case`, `unsupported_case`, `skipped`, `setup_error`, `runtime_error` |
| `reason` | Required unless `success`: manifest reasons, skip reason, `episode_cap`, `reference_exhausted`, `exception`, ... |
| `official_success` | LIBERO's flag for completed trials; `null` otherwise |
| `steps`, `episode_cap`, `end_reason` | Executed actions; `success`, `episode_cap`, `terminated`, `truncated` or `method_stopped` |
| `failure_phase` | Last phase the method reported (MPPI); `null` for success or phase-free methods |
| `manifest_status`, `manifest_reset_hash`, `reset_hash`, `reset_match` | Start-state identity |
| `final_state_hash` | Snapshot hash after the trial: reproducing a ledger compares it |
| `method_case`, `planning` | Per-case method inputs; requested K/H |
| `timings_s` | `reset`, `inference`, `fsm`, `map`, `planning`, `simulation`, `total` seconds |
| `counters` | `candidates`, `simulated_steps`, `fallbacks`, `violations` |
| `error` | Exception text and traceback for errors and skips |

`check_record` rejects records that would corrupt a denominator: a completed trial
whose status disagrees with official success, a non-completed case with a success
value or without a reason, steps beyond the cap.

## Summaries and pairing

`summarize(ledger)`, per method: pooled, per task, per family and per shift magnitude
(`nominal`, `0.05`, `0.10`), each with status counts, `valid_completed`, `successes`,
`success_rate` and mean steps; reasons for every non-completed case; timing and
counter totals. Only valid completed trials enter a denominator. The pooled
`success_rate` weights every completed case equally; `task_weighted_success_rate`
averages per-task rates over the tasks with at least one completed case.

`paired(ledger, a, b)` compares two methods only on the cases both completed:
both succeed / only A / only B / neither, with both success rates on that common set
and the excluded cases counted by status pair.

`compare_ledgers(first, second)` lists every case whose status, reason, success,
steps, end reason, reset hash or final state hash differs. An empty list means the
run was reproduced; the CLI's `--compare` exits 1 otherwise.

## CLI output

`scripts/evaluate_cases.py --output <new-dir>` writes `run.json` (configuration,
manifest SHA-256, method identities, platform, packages, git revision and source
hashes), `ledger.jsonl`, `ledger.csv`, `summary.json` (summaries, every method pair,
reproduction result and ledger checksum), optionally `--traces` for compact
per-trial trajectories and `--videos` for agent-camera MP4s.
It exits 1 on a setup/runtime error or a failed reproduction.

[Benchmark runs](../setup/benchmark_runs.md) explains how to save each Colab/local
shard and use `scripts/compare_benchmark_runs.py` to pair them offline.

## Limitations

- The original evaluator report covers nominal replay. A full-sweep fresh VLA
  versus MPPI comparison still requires both campaign runs.
- Reset hashes are platform-specific; another machine falls back to the pose check.
