# Colab VLA and local LIBERO benchmark runs

Run **fresh OpenVLA-OFT only in Colab**. Run **nominal replay and phase-adaptive
MPPI locally** in the same LIBERO suite. All three use the frozen variant manifest
and the same evaluator, which checks the start against the manifest and uses
native LIBERO success. Nominal replay is a separate baseline: it plays cached
actions open loop and requires no VLA model.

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
