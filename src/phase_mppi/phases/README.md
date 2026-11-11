# Manipulation phase integration

`contracts.py` implements immutable, finite, named-frame observations, phase
decisions, reference alignment, held-object/contact records and outputs.
`configuration.py` validates versioned configs and their effective task overrides.
`service.py` provides `FSM.update` as a stateless composition/validation facade
over explicit PhaseComponents. Episode context is carried in the returned output.
See [the integration contract](../../../docs/architecture/phases.md).

`observations.py`, `guards.py`, `targets.py` and `fsm.py` are the live decision
core. `annotation.py` replays that core over recorded episodes and exports
labels/events/segments; `alignment.py` maps the live phase to a half-open
reference segment with a monotonic, bounded cursor; `masks.py` builds
name-resolved perturbation masks and applies `reference + mask * noise`.
The adapter that converts the live core's types into the portable PhaseOutput
(`providers:build_components`) is still pending. No online manipulation
success is claimed. See [the annotation review](../../../docs/reports/phases/annotation_review.md).
