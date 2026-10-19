# Data

Small reproducibility manifests live under `manifests/`. The complete first
collection is versioned under `nominal/20261019T210917210892Z/`: NPZ arrays,
compressed runtime snapshots and videos use Git LFS; small metadata files use
ordinary Git. Teammates run `git lfs pull` to get the extracted data, without a ZIP.
See [download and integrity checks](../docs/setup/nominal_dataset.md#get-the-data-as-a-teammate).

Other run directories remain ignored until deliberately audited and registered.
Preserve each imported run's bytes and keep reference decisions in its manifest.
