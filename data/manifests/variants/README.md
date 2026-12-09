# Frozen scene-variant manifests

The variant builder records the requested shift, realized object poses, reset hash, validation measurements, and status for each candidate. The evaluation uses the same frozen case identities for every method. Unsupported and invalid scene placements have their own status and reason.

| Manifest | Coverage |
| --- | --- |
| [5–10 cm screen](20261116T224228Z/README.md) | 30 nominal scenes and 720 shift requests. Of the shifted scenes, 436 were valid, 140 invalid, and 144 unsupported. |
| [15–20 cm benchmark](shift-15-20cm/README.md) | 45 frozen shifts selected after physical and language-relation screening. |

The 5–10 cm screen records fixed resets after restoring random state and gripper state and checks that objects outside the requested shift stay in place. These checks make the scene match independent of the previous episode in the same runtime.

[Scene-variant contract](../../../docs/architecture/variants.md) · [Validation record](../../../docs/reports/variants/acceptance.md)
