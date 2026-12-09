# Paired evaluation and inspection

The evaluator starts each method from the same frozen LIBERO case. It records the native task outcome, stop reason, and available timing and trajectory data in a shared trial ledger.

| Module | Role |
| --- | --- |
| [`runner.py`](runner.py) | Reset matching, episode execution, and trial status |
| [`methods.py`](methods.py) | Method interface, nominal replay, and fresh OpenVLA-OFT |
| [`mppi_method.py`](mppi_method.py) | Live phase, reference, map, and MPPI driver |
| [`selective_method.py`](selective_method.py) | Reference replay with a gate that can request online adaptation |
| [`ledger.py`](ledger.py) | Frozen case loading, per-method denominators, pairing, and comparison |
| [`traces.py`](traces.py) and [`inspection.py`](inspection.py) | Recorded trajectory data and single-case inspection |
| [`phases.py`](phases.py) | Phase-component validation on saved episodes |

[Evaluation contract](../../../docs/architecture/evaluation.md) · [Benchmark workflow](../../../docs/setup/benchmark_runs.md) · [Local inspector](../../../docs/setup/inspect_case.md)
