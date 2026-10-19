# Nominal recording and IO

The portable loader validates T actions/T+1 states and model-free NPZ/JSON caches. The Colab recorder uses the inherited persistent worker and complete snapshot extension, writes attempts and replay reports, and keeps failed runs. Future work: varied-scene run_vla entry point and coverage-based nominal selection. See work package 01.

Full-data defaults cover all ten Spatial task IDs with lossless cameras, complete predicted chunks and per-state scene/runtime archives; see docs/architecture/recorded_data.md for fields and coverage limits.

`dataset.py` imports and audits downloaded runs locally without a simulator/GPU.
`references.py` provides an MPPI reference wrapper and exact-case registry lookup.
Strict verified references are the default. A provisional reference requires a
case/trajectory/replay-bound authorization and is excluded from benchmark eligibility.
Neither module is embedded into the collection notebook's runtime.
