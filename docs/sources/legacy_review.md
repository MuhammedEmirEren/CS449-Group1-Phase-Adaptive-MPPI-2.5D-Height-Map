# Review of the pre-proposal experiment repository

Inspected on 2026-10-19:
`C:\CS490\Robometer-MPPI-Acceleration-Experiments`, HEAD
`22197ae095dba35b2186b370d2d463b953d64ccc` (2026-10-17).
The source checkout has unrelated uncommitted changes; it was left untouched.
Copied-file SHA-256 hashes, rather than HEAD alone, identify the reused code.

## Relevant experiments

| Source | Reusable idea | Limit of transfer |
| --- | --- | --- |
| `experiments/task0_heightmap_mppi/` | Isolated task-0 trial; phase masks, shifted targets, height geometry, replay/snapshot checks | Task-0 assumptions and prototype are not suite-wide support |
| `experiments/vla_variation_screen/` | Fresh-observation VLA, validity filtering, attempt ledger, paired confirmation | Adaptive search for hard cases is not an unbiased benchmark |
| `notebooks/task3_nominal_vs_shift5cm_raw_oft_diagnostic_colab.ipynb` | Known setup cells, two environments, Pillow/Protobuf/W&B compatibility | Do not copy private planning-executor dependency or RoboMeter setup |
| `configs/vla_post_training_source_cases.json` | Spatial checkpoint SHA and normalization key | Only the `openvla` section belongs in this project's config |
| `src/robometer_mppi/{libero,openvla}/` | Environment/image/action semantics and persistent official OFT worker | Retain exact conversion; no additional reward-model imports |

## Reused code

Five Python files are copied byte-for-byte into `third_party/legacy_adapters/`:
environment, repository snapshot, policy client, OFT worker and task0 snapshot
extension. Minimal namespace initializers are new because original initializers
eagerly import unrelated controllers/rollouts. A provenance file records this.
The retained historical `robometer_mppi` namespace is only an import-compatibility
name; no RoboMeter model, reward server or training pipeline is included.

The sensor-clock/cache extension matters: equal MuJoCo physics state did not by
itself guarantee equal EE observations in the older trial. The extension restores
observable sample/delay fields, observation caches and additional controller memory
without forcing another observation update. This still needs runtime checks on
the actual installed simulator.

The earlier trial distinguished tight initial-state matching from bounded replay
drift (3 mm per coordinate). Preserve that distinction. Do not relax candidate
isolation tolerance because replay passed at a looser geometric tolerance.

## Dependency evidence

The diagnostic notebook supplies LeRobot 0.6.1 in the Python 3.12+ Colab kernel,
and OFT in a Python 3.10 subprocess with Torch 2.8.0/cu128, NumPy 1.26.4,
custom Transformers, timm 0.9.10, tokenizers 0.19.1, TensorFlow 2.15.0,
Protobuf 3.20.3, tensorflow-metadata 1.14.0 and W&B 0.17.7.
See [dependency notes](../setup/dependencies.md) for source revisions and caveats.

## What is not evidence

Local analytic/fake tests, notebook repair scripts and saved prototype output do
not establish this project's LIBERO success or sample-efficiency gain. The old
README's Goal/Long/RoboMeter outcomes belong to a different objective. No numerical
result from them is imported as a new project measurement.

