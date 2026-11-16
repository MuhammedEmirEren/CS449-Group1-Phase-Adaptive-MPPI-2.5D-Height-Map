# Frozen scene-variant manifests

Each directory freezes one complete run of `scripts/build_variant_manifest.py`: every
nominal case and every configured variant for the listed tasks/init states/seed, with
its status (`valid`, `invalid`, `unsupported`, `error`), machine-readable reasons,
requested and realized shifts, object poses after placement, reset hash and the
measured checks. Every method compares on the same frozen file; invalid and
unsupported cases are never counted as controller failures.

| Run | Cases | Valid | Invalid | Unsupported | Variant config |
| --- | --- | --- | --- | --- | --- |
| [20261116T220024Z](20261116T220024Z/README.md) | 750 (30 nominal + 720 variants) | 467 (30 nominal) | 139 | 144 | `44db998b...` |

See [the contract](../../../docs/architecture/variants.md) and
[the validation record](../../../docs/reports/variants/acceptance.md). A changed
threshold or code path needs a new run directory; never edit a frozen manifest.
