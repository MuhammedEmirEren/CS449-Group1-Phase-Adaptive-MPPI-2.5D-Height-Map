# Shared data contracts

[`contracts.py`](contracts.py) defines the case identity and validates fields shared by recorders, cache readers, and the evaluator. A case key contains the suite, task ID, initialization index, seed, and variant ID. The same key identifies run outputs and lets the reference loader select the corresponding nominal episode.

See [shared interfaces](../../../docs/architecture/contracts.md) for units, action coordinates, and the convention that action `t` advances state `t` to state `t + 1`.
