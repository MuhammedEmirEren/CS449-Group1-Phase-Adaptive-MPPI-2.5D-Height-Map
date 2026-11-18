# Development scripts

Use [the trajectory inspector](../docs/setup/inspect_case.md) to run one local
LIBERO task and variant with annotated videos, phase diagnostics, and height maps.

`check_mppi_core.py` runs the phase-adaptive core against a real registered
reference and archived height map, with an explicitly kinematic predictor and
diagnostic phase fixture. It writes candidate terms/weights and separate backend
counts to a new directory under outputs/. It performs no native task experiment.
See [the controller guide](../docs/setup/mppi.md).

build_nominal_notebook.py builds/checks the self-contained Colab notebook. inspect_trajectory.py loads a downloaded cache without model/simulator imports. Later add benchmark/plot CLIs here as thin entry points over src/phase_mppi rather than duplicating algorithms.

`register_nominal_run.py --archive <zip>` safely extracts and audits all requested
episodes, then writes small Git manifests. Existing identical extracted files can
be reused; conflicting raw files or an existing manifest are never overwritten.
`check_mppi_reference.py` resolves one exact task/init/seed from the reference index,
with an explicit `--allow-provisional` opt-in for an authorized development case.

`verify_nominal_data.py [--run-id <run>]` checks all downloaded files against the
committed byte counts and SHA-256 inventory. Run it after `git lfs pull`; it exits
with status 1 for missing files, unresolved LFS pointers or changed bytes.

`evaluate_phases.py --mode offline --output <new-directory>` audits every frozen
case and optionally executes explicit phase components. `--strict-acceptance`
returns status 2 while required gates are blocked. `--mode online` currently
produces a request-validation preflight, not a simulator run. See
[phase integration](../docs/setup/phase_integration.md) for provider and report schemas.

`evaluate_heightmaps.py --output <directory>` builds maps for every recorded episode and
writes contact agreement, nominal clearance by live FSM phase, candidate-cost ordering,
shift tracking and overlay figures. It exits 1 on a case error or failed hard check.

`check_heightmaps_live.py [--cases <slug> ...] [--no-video]` repeats the map checks in a
live LIBERO simulator (no VLA/GPU): live versus archived maps, a replay of the recorded
actions with per-step refresh, and bowl/plate translations through their free joints.
Writes `outputs/heightmaps_live/` (JSON, overlay PNGs, side-by-side MP4s). On macOS,
`lerobot[libero]` skips LIBERO, so install `robosuite==1.4.0`, `bddl==1.0.1`,
`mujoco<3.9` and `hydra-core`, then `hf-libero==0.1.4 robomimic==0.2.0` with `--no-deps`
(their EGL probe does not build on macOS); the script sets `MUJOCO_GL=cgl`.

`check_heightmaps_variants.py [--tasks ...] [--inits ...] [--videos] --output <new-dir>` builds
maps on every valid physics-settled variant of the frozen manifest and compares them with the
nominal map: moved footprints follow the realized shift, unmoved ones stay, refresh detects
every moved layer and equals a fresh build, the map lands on bowl/plate in the live camera,
and bowl support contacts agree with MuJoCo. One variant per family and task also replays
the nominal actions with a refresh every step. Exits 1 on an error or failed check.

`build_variant_manifest.py [--tasks ...] [--inits ...] --output <new-dir>` applies and validates
the nominal case and every configured variant for each task/init in a live LIBERO simulator,
rechecks that valid cases reset to the same hash, and writes `manifest.jsonl`, `summary.json`
and per-init contact sheets. It exits 1 when a case raises. See
[the variant contract](../docs/architecture/variants.md).

`evaluate_cases.py [--tasks ...] [--inits ...] [--variants all|valid|nominal|<ids>]
[--methods nominal_replay fresh_vla] [--videos] [--compare <ledger.jsonl>] --output <new-dir>`
runs every method on the same frozen manifest cases in a live LIBERO simulator and
writes `run.json`, `ledger.jsonl`, `ledger.csv` and `summary.json`. `fresh_vla` needs
`--policy-factory module:function` returning `(policy, identity)`. It exits 1 on a
setup/runtime error or when `--compare` finds a difference. See
[the evaluation contract](../docs/architecture/evaluation.md).
