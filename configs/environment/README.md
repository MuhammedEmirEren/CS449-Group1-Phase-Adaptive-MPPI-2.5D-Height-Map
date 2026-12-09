# Scene variation configuration

[`variants.json`](variants.json) defines the three shift families, signed 5 cm and 10 cm world-axis offsets, language aliases, and validation thresholds. Each threshold records its unit, rationale, and supporting evidence. The environment loader validates the configuration before screening candidates.

Use [`build_variant_manifest.py`](../../scripts/build_variant_manifest.py) to record a new manifest when the configuration changes. Saved manifests preserve the realized shifts, validity decisions, and reset identities used by each benchmark. [Scene-variation contract](../../docs/architecture/variants.md)
