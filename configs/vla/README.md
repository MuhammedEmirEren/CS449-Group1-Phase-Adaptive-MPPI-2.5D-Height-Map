# VLA configuration

model.json preserves the earlier exact Spatial checkpoint/normalization identity. nominal.json sets the pilot task/init/seed, cap, frequency and recording choices. source_revisions.json pins public source checkouts for fresh Colab setup; historical unrecorded branch SHAs are not reconstructed.

Current collection defaults select all ten task IDs, init indices 0/1/2 and seed 0, with lossless camera arrays and full scene data enabled. A task-0-only pilot is optional.
