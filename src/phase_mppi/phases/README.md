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
`providers.build_components` connects these implementations through the shared
facade. Its recorded observer takes an episode directory and state index;
`providers.project_observation` accepts an enriched live core observation.
The adapter preserves planning vetoes, complete JSON-like FSM memory and full
carried collision geometry. Reference segments are computed in memory with the
current FSM and configuration from an exact permitted nominal source.
No online manipulation success is claimed.
