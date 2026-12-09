# MPPI configuration

[`core.json`](core.json) defines the default sample count (64), horizon (12), temperature, translation noise, and normalized cost weights. Per-phase overrides can change the sample count, horizon, temperature, noise, and target axes. The action mask comes from the live phase decision.

The default goal and clearance scales are 5 cm and 1 cm. The scorer combines normalized goal and footprint clearance terms with action smoothness and deviation from the nominal reference. Reference continuation can pad the remaining horizon with neutral relative arm motion and a phase-compatible gripper command when the stored phase segment ends.

[`six-axis-k32-h5.json`](six-axis-k32-h5.json) records the 32-sample, five-step profile used for the matched rerun and full-space comparator. [`selective.json`](selective.json) and [`selective-readiness.json`](selective-readiness.json) configure the phase-level planning gate and readiness rules. Use the configuration attached to a saved trial to reproduce that trial's settings.

[MPPI runtime guide](../../docs/setup/mppi.md) · [Selective MPPI guide](../../docs/setup/selective_mppi.md)

## Cost ablations

The [no-height-map profile](ablation-no-heightmap-k32-h5.json) sets the clearance weight to zero and disables height-map construction. The [no-nominal-cost profile](ablation-no-nominal-cost-k32-h5.json) sets the reference-deviation weight to zero. Both use the matched 32-sample, five-step profile and validate the corresponding zero weight at runtime. [Cost ablation guide](../../docs/setup/cost_ablations.md)
