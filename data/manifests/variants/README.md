# Frozen scene-variant manifests

Each directory freezes one complete run of `scripts/build_variant_manifest.py`: every
nominal case and every configured variant for the listed tasks/init states/seed, with
its status (`valid`, `invalid`, `unsupported`, `error`), machine-readable reasons,
requested and realized shifts, object poses after placement, reset hash and the
measured checks. Every method compares on the same frozen file; invalid and
unsupported cases are never counted as controller failures.

| Run | Cases | Valid | Invalid | Unsupported | Variant config |
| --- | --- | --- | --- | --- | --- |
| [20261116T224228Z](20261116T224228Z/README.md) | 750 (30 nominal + 720 variants) | 466 (30 nominal) | 140 | 144 | `1915e7c5...` |

It replaces `20261116T220024Z` (commit `5409b09`, removed): that run's reset hashes
depended on the process's Python RNG and on earlier episodes' gripper commands, and
it lacked the check that unmoved objects stay put (task 8 init 2 `goal_only/y+0.10`
was wrongly valid). Object poses of all other cases are identical in both runs.

See [the contract](../../../docs/architecture/variants.md) and
[the validation record](../../../docs/reports/variants/acceptance.md). A changed
threshold or code path needs a new run directory; never edit a frozen manifest.
