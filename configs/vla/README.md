# OpenVLA-OFT configuration

[`model.json`](model.json) pins the frozen Spatial checkpoint and normalization key. [`source_revisions.json`](source_revisions.json) pins the public source checkouts used by Colab.

[`nominal.json`](nominal.json) sets the action cap, control rate, camera and scene recording options, and collection cases. The default collection covers all ten LIBERO-Spatial tasks, initializations 0, 1, and 2, with seed 0. The same frozen checkpoint powers the fresh-policy benchmarks.

[Colab setup](../../docs/setup/colab.md) · [Recorded dataset](../../docs/setup/nominal_dataset.md)
