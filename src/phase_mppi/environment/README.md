# Environment integration

The nominal runtime resolves installed task IDs, validates seven-action relative OSC semantics, selects fixed init states, reads poses/contact and checks repeated resets. `variants.py` (portable) defines variant IDs, families, movable groups and language relations; `cases.py` implements `reset_case`, `apply_variant`, `validate_variant` and the read-only `WorldState` in the live simulator. See [the contract](../../../docs/architecture/variants.md). Candidate-rollout isolation lives in `controllers/simulator.py`; its strict live tests on a shifted scene are in `tests/test_evaluation_live.py`. The paired evaluator is in `evaluation/`.

archive.py additionally saves compiled scene geometry, per-state world transforms, contacts and complete runtime snapshots for the nominal collection.
