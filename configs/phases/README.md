# Phase and reference configuration

| File | Settings |
| --- | --- |
| [`fsm.json`](fsm.json) | Transition thresholds, hysteresis, dwell time, timeouts, retries, and grasp/loss confirmation |
| [`masks.json`](masks.json) | Named action coordinates enabled for each phase and the translation-space comparison profile |
| [`alignment.json`](alignment.json) | Progress features, monotonic reference cursor, and bounds on advancing the cursor |
| [`integration.json`](integration.json) | Phase behavior over the planning horizon and protected rotation and gripper channels |
| [`schema.json`](schema.json) | Versioned format for component parameters and overrides |

The loader validates units, parameter values, and effective task overrides. Controller actions use relative `OSC_POSE` in the world frame. Positive executable gripper commands close the fingers, and negative commands open them. Each configured parameter records its rationale and evidence identifier. [Phase contract](../../docs/architecture/phases.md) · [Phase validation](../../docs/reports/phases/acceptance.md)
