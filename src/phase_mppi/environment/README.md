# LIBERO environment and scene variants

[`nominal.py`](nominal.py) resolves the installed task, checks the relative seven-coordinate controller interface, and resets to the selected initialization. [`variants.py`](variants.py) defines shift families and their semantics. [`cases.py`](cases.py) applies a shift, settles the scene, checks validity, and exposes the resulting world state.

[`archive.py`](archive.py) records compiled collision geometry, per-state world transforms, contacts, and full simulator snapshots. The [paired evaluator](../evaluation/README.md) uses fixed resets, and the [controller simulator](../controllers/simulator.py) isolates hypothetical candidate rollouts from the live episode.

[Scene variation and reset contract](../../../docs/architecture/variants.md) · [Recorded data format](../../../docs/architecture/recorded_data.md)
