# 2. Scene variations, simulator resets, and evaluation

This work package changes where the bowl, goal plate, or supported objects start while preserving the instruction. Each frozen case gives replay, fresh OpenVLA-OFT, and MPPI the same task, initialization, seed, and scene shift.

| Shift family | What moves |
| --- | --- |
| `object_only` | The target bowl and its movable support when the task permits it |
| `goal_only` | The destination plate |
| `coordinated_layout` | Movable objects in the tabletop layout |

The original screen applied signed 5 cm and 10 cm shifts along world X and Y. It let each placement settle, then checked realized displacement, support, contacts, table and reach bounds, bystander motion, language relations, and starting success. The screen recorded **436 valid, 140 invalid, and 144 unsupported** shifted cases. Each valid case reproduced its reset hash on a second reset. A later screen froze a separate set of 45 cases with 15–20 cm shifts. [Original manifest](../../data/manifests/variants/20261116T224228Z/README.md) · [Large-shift manifest](../../data/manifests/variants/shift-15-20cm/README.md)

The evaluator checks the starting state before each trial and records the native LIBERO outcome, stop reason, execution length, and available timing and trace data. Invalid scenes, unsupported cases, and setup errors have their own statuses. Candidate rollout isolation is checked separately because each rollout must reproduce the full current simulator and controller state.

[Scene-variation contract](../../docs/architecture/variants.md) · [Paired evaluation](../../docs/architecture/evaluation.md) · [Validation report](../../docs/reports/variants/acceptance.md) · [Original work-package specification](../../docs/sources/02_scene_variations_and_environment_integration.pdf)
