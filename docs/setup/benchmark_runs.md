# Colab VLA and local LIBERO benchmark runs

Run **fresh OpenVLA-OFT only in Colab**. Run **nominal replay and phase-adaptive
MPPI locally** in the same LIBERO suite. All three use the frozen variant manifest
and the same evaluator, which checks the start against the manifest and uses
native LIBERO success. Nominal replay is a separate baseline: it plays cached
actions open loop and requires no VLA model.

## 15–20 cm evaluation

The [frozen large-shift cases](../../data/manifests/variants/shift-15-20cm/cases.json)
cover nine tasks with five cases each. Task 5 uses its provisional Init 2
reference. Task 2 has one replay-verified Init 1 case. The other cases use
Init 0. The [screening audit](../../data/manifests/variants/shift-15-20cm/screening.csv)
records rejected placements and the selected cases. The screen checks scene
validity and reset repeatability before any policy runs.

1. Upload [the 15–20 cm notebook](../../notebooks/07_fresh_vla_large_shifts.ipynb)
   to Colab and select an A100-class GPU. Run the cells in order. Set
   `ONLY_TASKS = [7]` for a pilot, then set it back to `None` for the whole
   batch. Completed task shards are reused. The notebook saves every outcome,
   compact traces, and videos of fresh OFT failures under
   `MyDrive/CS449/benchmarks/shift-15-20cm/`.
2. Copy that `shift-15-20cm/` folder, including `cases.json` and `fresh_vla/`,
   into the local repository's `outputs/benchmarks/`. Download and extract
   the folder from Drive if you need to transfer it to a different machine.
3. Start the [local inspector](inspect_case.md) and open **15–20 cm evaluation**.
   Choose **Run evaluation**. It evaluates nominal replay and MPPI on each
   matched case and saves each case before moving on. Use **Pause after current
   case** to stop at a checkpoint. The local run uses fixed MPPI settings
   (`K=32`, `H=5`, eight CPU workers) for the entire batch.
4. Open a case to compare traces, phase timelines, and saved videos. You can
   render local traces on demand. Each tab group provides a comparison report,
   combined ledger, and matched examples after the local run finishes. The
   selected shifts are also available in the **Trajectory** tab for single runs.

## Six-axis MPPI timing on 5–10 cm shifts

Run from the checkout in Ubuntu with the pinned simulator. This pilot compares
phase-adaptive search with `full_space_mppi`, which can perturb all three arm
translations and all three rotations during planning. Both use the same phase
targets, gripper schedule, six-axis action costs, seed, 32 samples, five-step
horizon and eight CPU workers. The configuration inherits the published
K32/H5 translation scales and uses 0.25 for each rotation in normalized OSC
action units. Its three-value phase overrides apply to translation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash scripts/run_local_libero.sh scripts/evaluate_cases.py \
  --methods phase_adaptive_mppi full_space_mppi --mppi-config configs/mppi/six-axis-k32-h5.json \
  --tasks 0 --inits 0 --seed 0 --variants nominal coordinated_layout/y+0.05 coordinated_layout/y+0.10 \
  --rollout-workers 8 --camera-free-worker --no-rgb --output outputs/benchmarks/six-axis-pilot
```

Use a fresh output directory for each run. In `ledger.csv`, compare
`total_s`, `planning_s`, executed steps, candidates and simulated steps
alongside native success and the stop reason. Check the paired reset hashes
in `ledger.jsonl`. Match the two shifted cases by task, init, seed and
variant to the `fresh_vla` rows of the [published ledger](../../data/evaluation/libero-spatial-108/ledger.csv).
Its `total_s` and `inference_s` were measured on Colab.

To run the same fixed settings over the published 108 shifted cases, use
the following from the same shell. It selects the exact variants for each
task and init from the archived ledger and enables the provisional reference
only for Task 5, init 2.

```bash
python3 - <<'PY'
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

groups = defaultdict(set)
with Path("data/evaluation/libero-spatial-108/ledger.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["method"] == "fresh_vla":
            key = (row["task_id"], row["init_state_idx"], row["seed"])
            groups[key].add(row["variant_id"])
assert sum(map(len, groups.values())) == 108
for (task, init, seed), variants in sorted(groups.items()):
    output = f"outputs/benchmarks/six-axis-108/task{task}-init{init}-seed{seed}"
    provisional = ["--allow-provisional"] if (task, init, seed) == ("5", "2", "0") else []
    subprocess.run(["bash", "scripts/run_local_libero.sh", "scripts/evaluate_cases.py",
                    "--methods", "phase_adaptive_mppi", "full_space_mppi",
                    "--mppi-config", "configs/mppi/six-axis-k32-h5.json",
                    "--tasks", task, "--inits", init, "--seed", seed, "--variants", *sorted(variants),
                    "--rollout-workers", "8", "--camera-free-worker", "--no-rgb",
                    *provisional, "--output", output], check=True)
PY
```

## Init 0 campaign

Evaluate init 0 and seed 0 across all ten tasks. The shared `--variants eligible`
selection takes valid shifted scenes with a supported phase profile and a
replay-verified reference for that exact initialization. Run the list-only
command to review the selection before opening a simulator.

```powershell
.venv\Scripts\python scripts/evaluate_cases.py --inits 0 --seed 0 --variants eligible --list-cases
```

The current manifest yields 111 cases over eight tasks. Task 4's phase profile
is unsupported. Task 5's init 0 has no verified reference. For a Task 5
development run, use init 2 and explicitly enable its provisional recording in
the inspector. The last Colab notebook section evaluates 10 selected valid
shifts for Task 5, init 2, seed 0. It covers four Goal only, three Object only,
and three Coordinated layout cases, balanced between axes, signs, and
magnitudes. The full notebook runs 121 cases. Task 5's own case list, failure
list, and results go under `task05_init002_provisional_10/` for reporting
alongside the init-0 benchmark.

1. Open [the fresh VLA notebook](../../notebooks/06_fresh_vla_benchmark.ipynb)
   in Colab with an A100-class GPU. It bundles the exact source and frozen case
   list and downloads the runtime and model as needed. It saves each task's
   ledger and compact traces under `MyDrive/CS449/benchmarks/init0/fresh_vla/`.
2. Bring back the `fresh_vla/` directory, including `vla_failures.json`.
   This list contains only completed native VLA failures. The notebook renders
   those clips from the recorded actions and checks the replay against the trace.
3. Run local MPPI and nominal-action replay on **all** cases from the same list,
   with traces and the frozen MPPI settings. Use `--tasks N --inits 0 --seed 0
   --variants eligible --methods nominal_replay phase_adaptive_mppi --traces`
   and the campaign's MPPI configuration. Save one shard per task.
4. After each local task, pass its run folder and
   `--vla-failures <path-to-vla_failures.json>` to
   `scripts/render_benchmark_videos.py` using the local simulator launcher.
   It produces clips only for matching completed rows from the local ledger.
5. Compare the complete Colab and local shards using
   `scripts/compare_benchmark_runs.py --frozen-cases <path-to-cases.json>`
   with the run directories and a new `--output` directory. `examples.json`
   selects up to two scenes where MPPI succeeded and fresh VLA failed, with
   the nominal-replay outcome alongside. All cases remain in the score.

## One campaign, separate run folders

Use the same Git revision, `configs/evaluation/evaluation.json`, seed, task/init
selection and frozen manifest for both sides. Start with task 0/init 0, including
`nominal` and `coordinated_layout/y-0.05`. After the pilot, use `--variants all`
and split the full run by task (or by non-overlapping task/init groups). Keep
invalid, unsupported, skipped and failed rows. Start a new campaign when you
change the MPPI config or OFT checkpoint. Keep `--allow-provisional` experiments
separate from the main benchmark.

Save each shard directly in an output folder, for example:

```text
CS449/benchmarks/campaign-01/
  fresh_vla/task00/
  local/task00/
  comparison/
```

Keep `run.json`, `ledger.jsonl`, `ledger.csv`, and `summary.json` together. The
ledger is the source for comparison; the summary marks completion and includes
its SHA-256. If a run is interrupted, its partial ledger is useful for diagnosis.
Run a smaller complete shard in a fresh folder before comparing. Keep optional
`traces/` (`--traces`): compressed, non-pickle actions and state data (T actions,
T+1 states), with EE pose, finger joints, bowl/plate world poses, native success
and action phase. Quaternions are EE XYZW, object WXYZ. Use `--videos` only for
selected review runs. The original nominal Git LFS data remains unchanged.
Transfer the whole run folder through Drive; an archive is only for convenience.
Keep raw run folders and videos out of Git. Small final comparison summaries
and figures can be tracked when the campaign is complete.

## Colab: collect the fresh VLA baseline

Use the simulator parent and OFT child already prepared by the setup cells from
the nominal recording notebook. Skip the nominal **recording** loop. In the
Colab notebook, open the same project checkout with the nominal Git LFS files
available and run the following. Set `PROJECT_ROOT` to the actual checkout; the
setup notebook cells provide `OPENVLA_PYTHON` and `OPENVLA_OFT_DIR`.

```python
from pathlib import Path
from google.colab import drive
import os
import subprocess
import sys

drive.mount('/content/drive')
PROJECT_ROOT = Path('/content/CS449-Group1-Phase-Adaptive-MPPI-2.5D-Height-Map')
run_dir = Path('/content/drive/MyDrive/CS449/benchmarks/campaign-01/fresh_vla/task00')
env = dict(os.environ, CS449_OFT_PYTHON=str(OPENVLA_PYTHON),
           CS449_OFT_CHECKOUT=str(OPENVLA_OFT_DIR), MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
subprocess.run([sys.executable, 'scripts/evaluate_cases.py',
    '--tasks', '0', '--inits', '0', '--variants', 'nominal', 'coordinated_layout/y-0.05',
    '--methods', 'fresh_vla', '--policy-factory', 'phase_mppi.vla.benchmark:make_policy',
    '--traces', '--output', str(run_dir)], cwd=PROJECT_ROOT, env=env, check=True)
```

The factory uses the pinned Spatial checkpoint in `configs/vla/model.json`,
records the OFT source revision and uses the existing eight-action policy client.
The fresh model observes each actual scene, including shifted ones. Do not use
the previous recording's actions as the fresh-VLA baseline. Before a large run,
confirm the pilot produced completed trial rows and check any `reset_mismatch`
against the frozen manifest. A reset mismatch means the starts are incompatible;
it must not be counted as a model failure or fixed by weakening the tolerance.

## Local: run the simulator without VLA

For one case with annotated videos, phase plots and before-and-after maps, use
the [trajectory inspector](inspect_case.md).

Add `--rollout-workers 4 --camera-free-worker` to a local benchmark command
to evaluate MPPI candidate trajectories in parallel private CPU simulators.
Use the same MPPI config when timing serial and parallel runs. The run identity
records the selected worker count and candidate camera option.

From the repository folder in PowerShell (or omit the `wsl … --` prefix inside
Ubuntu):

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/evaluate_cases.py --tasks 0 --inits 0 --variants nominal coordinated_layout/y-0.05 --methods nominal_replay phase_adaptive_mppi --traces --output outputs/benchmarks/campaign-01/local/task00
```

The phase-adaptive method uses a private simulator for candidate predictions,
live geometry/contacts, the merged phase aligner, and the current height map.
It stops and records the cause when the reference is exhausted, the phase vetoes
planning, or all candidates are invalid. Unsupported drawer profiles and missing
strict references are explicitly skipped for MPPI. Keep tuning runs separate;
`--mppi-config` accepts a distinct config for a smoke or development campaign.

On Ubuntu Linux and Ubuntu under WSL, the launcher looks for the simulator at
`~/.local/share/cs449-sim/venv`. Its pinned packages are LeRobot 0.6.1, hf-libero 0.1.4, robosuite 1.4.0,
MuJoCo 3.8.1 and NumPy 2.2.6, with CPU Torch. No OpenVLA checkpoint is needed.
Install the [Ubuntu system packages](inspect_case.md#ubuntu-linux-and-wsl-runtime),
then run these commands inside Ubuntu. For native macOS, follow the
[Apple Silicon setup](inspect_case.md#apple-silicon-macos).

```bash
runtime="$HOME/.local/share/cs449-sim"
mkdir -p "$runtime"
python3 -m venv "$runtime/bootstrap"
"$runtime/bootstrap/bin/pip" install 'uv==0.9.18' 'cmake==3.31.10'
export PATH="$runtime/bootstrap/bin:$PATH"
export UV_CACHE_DIR="$runtime/cache" UV_PYTHON_INSTALL_DIR="$runtime/python"
uv python install 3.12
uv venv --python 3.12 "$runtime/venv"
uv pip install --python "$runtime/venv/bin/python" --torch-backend cpu \
  'lerobot[libero]==0.6.1' 'hf-libero==0.1.4' 'robosuite==1.4.0' 'mujoco==3.8.1' \
  'numpy==2.2.6' 'pytest>=8,<9' 'matplotlib>=3.8,<4' 'imageio[ffmpeg]>=2.34,<3'
uv pip check --python "$runtime/venv/bin/python"
```

The first simulator run downloads LIBERO scene assets. On an interactive first
import, accept LIBERO's default dataset path when prompted. Packages, assets and
the trial folders are separate from the Windows `.venv` and the Colab OFT child.

## Compare only after both sides finish

Copy the Colab folder into the campaign under `outputs/benchmarks/`, then run:

```powershell
.venv\Scripts\python scripts/compare_benchmark_runs.py outputs/benchmarks/campaign-01/fresh_vla/task00 outputs/benchmarks/campaign-01/local/task00 --output outputs/benchmarks/campaign-01/comparison
```

Pass all completed shard directories as arguments for a full-sweep report. The
comparison checks the manifest, selection, ledger checksum, matched reset for
completed trials, and duplicate keys. It keeps the union of cases and reports
missing/non-completed pairs, then scores only common, completed cases. The output
contains `comparison.json` (pooled, per task and per shift) plus JSONL/CSV ledgers.
Use paired outcome counts and
sample/step counts for cross-machine comparison; Colab versus local wall time is
not a controlled speed comparison.
