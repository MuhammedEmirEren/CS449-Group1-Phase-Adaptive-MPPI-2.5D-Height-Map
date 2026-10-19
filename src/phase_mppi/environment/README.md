# Environment integration

The nominal runtime resolves installed task IDs, validates seven-action relative OSC semantics, selects fixed init states, reads poses/contact and checks repeated resets. Future work: controlled variants, immutable WorldState, semantic/physical validation and strict candidate-rollout isolation. See work package 02.

archive.py additionally saves compiled scene geometry, per-state world transforms, contacts and complete runtime snapshots for the nominal collection.
