# Nominal recording and IO

The portable loader validates T actions/T+1 states and model-free NPZ/JSON caches. The Colab recorder uses the inherited persistent worker and complete snapshot extension, writes attempts and replay reports, and keeps failed runs. Future work: varied-scene run_vla entry point and coverage-based nominal selection. See work package 01.

Full-data defaults cover all ten Spatial task IDs with lossless cameras, complete predicted chunks and per-state scene/runtime archives; see docs/architecture/recorded_data.md for fields and coverage limits.
