# System architecture

The system records a successful OpenVLA-OFT trajectory in the original LIBERO scene and reuses it when the geometry changes. Each control step updates the manipulation phase and height map from the live scene. MPPI scores candidate corrections in isolated simulator rollouts, applies the first action, and repeats from the new observation.

| Interface | Documentation |
| --- | --- |
| Case identity, coordinate frames, actions, and time alignment | [Shared contracts](contracts.md) |
| Camera, policy, scene, contact, and snapshot records | [Recorded data](recorded_data.md) |
| Fixed resets, shift families, and validity checks | [Scene variants](variants.md) |
| Phase guards, live targets, reference alignment, and action masks | [Phase integration](phases.md) |
| World grid, object layers, and clearance features | [Height maps](heightmaps.md) |
| Method interface, matched resets, and trial ledger | [Paired evaluation](evaluation.md) |

See the [controller walkthrough](../setup/mppi.md) for the planning loop and [work packages](../../work_packages/README.md) for implementation and validation.
