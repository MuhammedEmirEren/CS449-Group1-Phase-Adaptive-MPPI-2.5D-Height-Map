# Evaluation configuration

`evaluation.json` fixes the frozen variant manifest, the nominal run whose references
nominal replay uses, the common episode cap (320 actions), the reset-match tolerance
(`1e-7`) and whether provisional references may be replayed (no). Each value has its
unit, rationale and evidence. It is loaded by
`phase_mppi.evaluation.ledger.load_evaluation_config`; `run.json` of every evaluation
records its SHA-256. Invalid and unsupported cases are never counted as failures.
See [the contract](../../docs/architecture/evaluation.md).
