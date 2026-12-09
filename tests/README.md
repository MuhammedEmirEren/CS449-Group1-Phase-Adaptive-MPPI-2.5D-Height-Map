# Test suite

Run `python -m pytest` from the repository root after installing the [local core environment](../README.md#local-core-environment).

| Checks | Requirements |
| --- | --- |
| Portable recording, dataset validation, phase guards and masks, MPPI sampling and costs, ledgers, and notebook packaging | Core Python environment |
| Recorded-scene map validation in [`test_heightmaps_recorded.py`](test_heightmaps_recorded.py) | Nominal archives fetched with Git LFS |
| Fixed reset and trial isolation in [`test_cases_live.py`](test_cases_live.py) and [`test_evaluation_live.py`](test_evaluation_live.py) | Compatible LIBERO runtime |

Tests with unavailable optional runtimes or artifacts can skip. Reported task-success results come from the archived native evaluation runs. [Validation records](../docs/reports/) · [Benchmark workflow](../docs/setup/benchmark_runs.md)
