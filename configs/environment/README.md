# Environment and variation settings

`variants.json` holds the variant families, requested +-0.05/+-0.10 m world-axis shifts,
region-noun aliases and every validity threshold, each with its unit, rationale and
evidence. It is loaded by `phase_mppi.environment.variants.load_variant_config`.
Changing a value changes the manifest: regenerate it with
`scripts/build_variant_manifest.py` and freeze a new version under `data/manifests/variants/`.
Never encode invalid scene shifts as policy failures. See
[the contract](../../docs/architecture/variants.md).
