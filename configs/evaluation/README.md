# Evaluation configuration

[`evaluation.json`](evaluation.json) connects the primary evaluator to a frozen scene manifest and the nominal reference collection. It defines the 320-action cap, the `1e-7` reset-match tolerance, and the default strict reference policy. The evaluator saves the configuration hash in the run record.

[`shift-15-20cm.json`](shift-15-20cm.json) points to the large-shift manifest. [`full-space-hard-cases.json`](full-space-hard-cases.json) lists the 45 difficult cases selected from the 5–10 cm benchmark. The selective smoke and holdout JSON files define case sets for the readiness experiments.

The ledger records invalid inputs, unsupported cases, and completed trials separately. Scored outcomes use LIBERO's native success condition. [Evaluation contract](../../docs/architecture/evaluation.md) · [Benchmark workflow](../../docs/setup/benchmark_runs.md)
