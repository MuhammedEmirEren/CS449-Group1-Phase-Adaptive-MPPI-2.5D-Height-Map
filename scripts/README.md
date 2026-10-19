# Development scripts

build_nominal_notebook.py builds/checks the self-contained Colab notebook. inspect_trajectory.py loads a downloaded cache without model/simulator imports. Later add benchmark/plot CLIs here as thin entry points over src/phase_mppi rather than duplicating algorithms.

`register_nominal_run.py --archive <zip>` safely extracts and audits all requested
episodes, then writes small Git manifests. Existing identical extracted files can
be reused; conflicting raw files or an existing manifest are never overwritten.
`check_mppi_reference.py` resolves one exact task/init/seed from the reference index,
with an explicit `--allow-provisional` opt-in for an authorized development case.
