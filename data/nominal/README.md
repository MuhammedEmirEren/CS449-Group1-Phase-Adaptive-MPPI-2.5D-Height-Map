# Nominal trajectory cache

Keep failed attempts, successes, snapshots, videos and replay reports together.
`load_trajectory` reads all diagnostic traces; `load_nominal` accepts only complete
successful replay-verified nominal cases.

The first run is shared as extracted files through Git LFS. Run `git lfs install`
and `git lfs pull` from the repository root; no archive extraction is needed.
Follow [teammate setup](../../docs/setup/nominal_dataset.md#get-the-data-as-a-teammate)
and run `python scripts/verify_nominal_data.py` after installing the local package.
Other run directories are ignored until explicitly registered for sharing.

Imported run: `20261019T210917210892Z/` (30 episodes). Its tracked provenance,
file inventory and validation results are in
`data/manifests/20261019T210917210892Z/`. Keep the original cache immutable;
provisional reference selection is a separate explicit development-only decision.
