# MPPI controller

The controller samples corrections around an aligned nominal action sequence and scores the resulting candidate motions. A phase mask controls which coordinates can change. The caller executes the returned action, collects a new observation, and updates the phase and map before planning again.

| Module | Role |
| --- | --- |
| [`mppi.py`](mppi.py) | Bounded sampling, cost-weighted proposal updates, warm starts, and fallback actions |
| [`costs.py`](costs.py) | Target progress, footprint clearance, smoothness, and nominal action deviation |
| [`config.py`](config.py) | Planner configuration and phase-specific overrides |
| [`rollouts.py`](rollouts.py) | Batched candidate prediction and length contracts |
| [`simulator.py`](simulator.py) | Private LIBERO rollouts and state-isolation preflight |
| [`snapshot_decoding.py`](snapshot_decoding.py) and [`forward_reuse.py`](forward_reuse.py) | Simulator snapshot decoding and forward-pass reuse support |

The [evaluation driver](../evaluation/mppi_method.py) supplies the live phase, reference, and geometry. It also connects the six-axis comparator. The recorded-map diagnostic uses a kinematic predictor, and the benchmark uses native simulator rollouts.

[Runtime walkthrough](../../../docs/setup/mppi.md) · [Validation record](../../../docs/reports/mppi/acceptance.md)
