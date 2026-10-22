# Manipulation phase integration

`contracts.py` implements immutable, finite, named-frame observations, phase
decisions, reference alignment, held-object/contact records and outputs.
`configuration.py` validates versioned configs and their effective task overrides.
See [the integration contract](../../../docs/architecture/phases.md).

The live observation adapter, transition guards, target calculations, event
alignment and mask selector remain separate required components. No calibrated
FSM or online manipulation success is claimed by these interfaces.
