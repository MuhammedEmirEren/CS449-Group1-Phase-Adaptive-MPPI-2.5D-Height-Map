# Fresh OpenVLA-OFT on 45 shifts of 15–20 cm

The [frozen plan](cases.json) covers nine LIBERO-Spatial tasks with five
variants each. This Colab L4 run scored **5/45** native successes
and saved all 45 state/action traces and **12/40** failure clips.
The export includes the videos available after the outcomes were saved.

The per-task directories under `fresh_vla/` preserve the original ledgers,
method and runtime metadata, traces, and available clips. Evaluator and video
logs remain in the `fresh_vla/` directory. [Checksums](checksums.json) include
the original ZIP digest and the hashes of each imported file.

Every fresh trial passed the configured manifest pose check. The [original
MPPI](../libero-spatial-45-large-shifts/summary.json) and [selective
MPPI](../libero-spatial-45-large-shifts-selective/summary.json) archives use the
same frozen case identities and manifest reset hashes. The 15–20 cm inspector
lists the three sets of outcomes together. Their wall times were measured in
separate environments.
