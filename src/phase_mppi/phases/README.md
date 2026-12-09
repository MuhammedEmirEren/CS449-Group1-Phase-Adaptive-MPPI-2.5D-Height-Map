# Manipulation phases and reference alignment

The phase system tracks approach, grasp, lift, transport, placement, release, and recovery from recorded or live observations. Its output carries the phase, target, action mask, aligned reference window, held-object geometry, transition reason, and episode context.

- [Live phase logic](fsm.py) uses [observations](observations.py), [guards](guards.py), and [targets](targets.py) to respond to current object and gripper state.
- [Annotation](annotation.py) applies the phase logic to saved episodes to label events and reference segments.
- [Alignment](alignment.py) advances a bounded cursor within the relevant reference segment. [Masks](masks.py) select the coordinates MPPI can perturb.
- [Providers](providers.py) connect the live and recorded implementations to the [composition service](service.py). [Contracts](contracts.py) and [configuration validation](configuration.py) keep the data and task overrides consistent across them.

[Phase architecture](../../../docs/architecture/phases.md) · [Integration and audit guide](../../../docs/setup/phase_integration.md)
