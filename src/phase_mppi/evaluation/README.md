# Paired evaluation

`ledger.py` (portable): evaluation config, the frozen variant manifest, the ledger
record schema, per-method summaries with denominators, method pairing and ledger
comparison. `methods.py`: the method interface (`prepare/start/act/finish`,
`Decision`, `MethodSkip`) with `NominalReplay` and `FreshVLA`. `runner.py` (live):
`run_trial` and `evaluate`, which reset every case from the manifest, check the
start state, step the environment and record one ledger row per method x case.
MPPI methods plug in through the same interface once a live phase provider exists.
See [the contract](../../../docs/architecture/evaluation.md).

`phases.py` is the separate phase-component evaluation (package 3).
