# Inspect one LIBERO case

The inspector runs cached VLA replay and phase-adaptive MPPI in a local LIBERO
simulator. You need a project checkout and the
[nominal dataset](../../README.md#download-the-recorded-dataset) for new runs.
The first live run downloads LIBERO scene assets. Use the commands for your
platform below, then open [http://127.0.0.1:8765](http://127.0.0.1:8765)
in your browser. Keep the launch terminal open.

## Windows with WSL 2

Run `wsl -l -v` in PowerShell to check your Ubuntu distribution name and WSL
version. If you need to install Ubuntu 22.04, run this in administrator
PowerShell, then restart if prompted and complete Ubuntu's first-time setup.
[Microsoft WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install)

```powershell
wsl --install -d Ubuntu-22.04
```

Open Ubuntu and complete the [Ubuntu simulator setup](#ubuntu-linux-and-wsl-runtime)
below. Then, from the project checkout in PowerShell, start the inspector.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/inspect_case.py --camera-free-worker
```

Use your own distribution name from `wsl -l -v` if it differs. If you cloned
into Ubuntu's home directory, run the Bash command below from that checkout.

## Ubuntu Linux and WSL runtime

From a terminal inside Ubuntu, install the system dependencies and follow the
[pinned Python simulator setup](benchmark_runs.md#local-run-the-simulator-without-vla).

```bash
sudo apt-get update
sudo apt-get install -y git git-lfs python3-venv build-essential libegl1-mesa-dev
```

Run the following from your checkout in Ubuntu.

```bash
bash scripts/run_local_libero.sh scripts/inspect_case.py --camera-free-worker
```

## Apple Silicon macOS

Use an arm64 Python 3.12. If you use Homebrew, install it with
`brew install python@3.12 git-lfs`. Run the following from your checkout.
LeRobot's LIBERO extra resolves the simulator automatically on Linux. On macOS,
install the simulator dependencies explicitly and skip the Linux EGL probes.
[LeRobot 0.6.1 dependency definitions](https://github.com/huggingface/lerobot/blob/v0.6.1/pyproject.toml#L249-L253)

```bash
python3.12 -m venv .venv-libero
.venv-libero/bin/python -m pip install --upgrade pip
.venv-libero/bin/python -m pip install -e ".[plots]" \
  "lerobot[libero]==0.6.1" "numpy==2.2.6" "mujoco==3.8.1" \
  "robosuite==1.4.0" "bddl==1.0.1" "hydra-core>=1.2,<1.4" \
  "wandb" "easydict" "thop" "cloudpickle>=2" "future>=0.18.2" \
  "h5py" "psutil" "tqdm" "termcolor" "tensorboard" "tensorboardX"
.venv-libero/bin/python -m pip install --no-deps "hf-libero==0.1.4" "robomimic==0.2.0"

unset PYOPENGL_PLATFORM
export MUJOCO_GL=cgl
.venv-libero/bin/python scripts/inspect_case.py --camera-free-worker
```

The [evaluator validation record](../reports/evaluation/acceptance.md) covers
live LIBERO replay on Apple Silicon. Start with a short nominal run to check
your local renderer and asset download.

### Intel Macs

The pinned LeRobot version requires PyTorch 2.7 or newer, whose official
macOS wheels target Apple Silicon. For live inspection on an Intel Mac, use
the Ubuntu steps in an x86-64 Linux VM with offscreen OpenGL support, or run on
a Linux machine and bring back the recorded output. To browse those recordings
on macOS, install the [portable Python environment](../../README.md#local-core-environment)
and launch with `.venv/bin/python scripts/inspect_case.py`.
[PyTorch platform support](https://github.com/pytorch/pytorch/blob/main/RELEASE.md#operating-systems)

## Native Windows review saved recordings

Native PowerShell can serve the UI and play completed recordings. New simulations
use the [WSL 2 setup](#windows-with-wsl-2) because the pinned LIBERO and
robosuite releases have native Windows install and rendering blockers.
[Upstream Windows issue](https://github.com/huggingface/lerobot/issues/4857)

With Python 3.10 or newer, set up the portable environment and launch the
viewer from the repository root in PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python scripts/inspect_case.py
```

Copy each completed, timestamped run folder from a teammate's
`outputs/inspection/` into your own `outputs/inspection/`, keeping its
`status.json`, subdirectories and media. Open the browser and choose the
recording under **Recent runs**. Use this path for viewing recordings and
run new cases through WSL.

## Run the 5–10 cm selective evaluation

Open **5–10 cm · Selective MPPI** to run the readiness-based selective controller
on the original 108 shifted cases. **Run evaluation** starts the remaining cases;
**Pause evaluation** finishes and saves the current case. Use **Continue evaluation**
to resume. Each case uses its archived MPPI configuration, initial state and seed,
including the original provisional Task 5 cases and tuned Task 7 settings.

The tab compares the new selective result with the saved nominal replay, fresh
OpenVLA-OFT and phase-adaptive MPPI results. Select a case to inspect its outcome,
runtime, phase sequence, selective activation details, trajectory trace and saved
video when available. Previous timings are historical measurements from a different
run and host; their difference does not isolate the effect of selective planning.

Completed results are stored in `data/evaluation/libero-spatial-108-selective/`.
On Windows, use a short checkout path such as `C:\src\robotics`. If Git reports
`Filename too long` in an existing checkout, use `git -c core.longpaths=true pull --ff-only`.
Keep that directory and the existing `data/evaluation/libero-spatial-108/` dataset
when sharing the checkout. Viewing saved results needs only the portable Python
environment above; it does not start a simulator or rerun a case. Starting new
trials requires the simulator environment, so Windows users launch the inspector
through WSL. Use the distribution name reported by `wsl -l -v`.

### Gemini Decision 1 (experimental)

Both shift tabs have an **Evaluation option** menu. **Gemini Decision 1** has its
own queue, checkpoints, verified replay videos, phase timeline and comparison
with the archived rule-based selector. Browsing requires no credentials. For
live calls, set `GEMINI_API_KEY` privately in the simulator process environment;
do not paste a key into the UI, a config, or a command committed to the repo.

**Model.** The selector calls Google's **`gemini-decision-1`** through the Gemini
**Decisions API** (`POST /v1beta/decisions`), not a text-generation model. Each
request sends a fixed context plus the phase measurements as input and asks two
fixed questions: a yes/no question, *is MPPI correction needed now?*, whose
calibrated probability (clamped to 0.01–0.99 by the API) is the **adaptation
score**, and a choice among six physical reasons (`replay_on_track`,
`replay_misses_target`, `progress_stalled`, `scene_changed`,
`unsafe_contact_or_clearance`, `handoff_misaligned`) that is the short
explanation. The API returns no free text and no model version, so the pinned
model ID is the version of record. Output tokens are not billed (input about
$0.10 per million tokens on the paid tier; check the current rate limits for
your key before the full runs).

**Decision rule.** While an eligible motion phase is on guarded replay, a score
**at or above** the threshold latches the existing MPPI planner until the next
live FSM phase. The selector never generates actions. Blocked descent, an empty
reference, repeated unexpected contact, and physical forecast vetoes (including
clearance or possession loss) take precedence. Geometry changes, poor progress
and a weak handoff are evidence for the model, not automatic overrides. Between
scheduled queries, rule evidence only buys a reference preview, no more often
than the rule detector's minimum probe interval. Each decision retries transient
API errors (429/5xx/timeout, `max_attempts`, short backoff). If it still fails,
the full readiness-based rule detector decides every step of that phase until a
retry (`fallback_retry_steps` later) succeeds. Besides the live errors, the model
sees the error that replaying the rest of the recorded segment from the live pose
would leave (`replay_end_error_m`, `replay_end_margin_m`). LIFT is the exception:
it has no goal band (it lasts until the bowl clears its support, and running out of
recorded lift is the mandatory `reference_exhausted` safeguard), so it reports the
height still needed (`replay_end_lift_shortfall_m`) with that rule stated, instead
of "outside a 0 cm band", which made any few-millimetre shortfall read as a miss. With
`representation: "text"` the measurements are plain statements whose comparisons
(inside/outside the band, margin, progress) are computed in code, as the
Decisions API guidance recommends; `"json"` sends the raw numbers. The ledger
keeps each query's measurements, step, trigger, score, reason and its
probability, or the fallback code, plus attempts, latency, input tokens and
per-phase fallback steps.

**Development first.** In the simulator Python environment, from the checkout:

```bash
python scripts/gemini_development.py                 # offline: validate case separation
for pilot in compact phase-entry phase-0.3 phase-0.5 phase-0.7; do
  python scripts/gemini_development.py --run "$pilot" || break
done
```

The six development scenes are not among the final 153. The runner rebuilds
repeat-reset records for three previously screened but unselected 15–20 cm
scenes under `outputs/benchmarks/gemini-development/`, **not** the frozen
manifest. It compares rule-based and Gemini episodes on the same resets.
On memory-limited machines, pass `--workers 1` on the first development run;
all later pilots reuse that worker count for both methods. This does not change
either final benchmark's saved settings. A new pilot first checks the configured
key/model with one unscored decision request; this preflight isn't an episode.
If the broad screen reports errors on unrelated variants, its checksummed manifest
is still usable only when **every selected case** is valid and repeat-reset verified.
The five pilots compare compact JSON and phase-specific text evidence, entry-only
and entry/periodic (every 8 steps)/handoff queries, and thresholds 0.3/0.5/0.7. `configs/mppi/gemini-decision-1-dev.json`
is a **candidate**, not an empirical result. Earlier pilots that called text-generation
models (`gemini-2.5-flash`, `gemini-3.5-flash`) are kept under
`outputs/benchmarks/gemini-development/superseded-*/` and cannot be frozen. `superseded-v5-lift-band/`
holds the first `gemini-decision-1` pilots, an earlier freeze and the first three final cases it ran before the
LIFT measurement above was corrected; those results are not part of the experiment. Review each pilot's `comparison.json` for
success, fallback fraction, MPPI work, and total time including API waits.
If a pilot is interrupted within a group, preserve its incomplete group directory
under another name before retrying; completed groups are reused after validation.

Once satisfied, run `python scripts/gemini_development.py --freeze PILOT --note 'RATIONALE'`
with the chosen pilot ID and actual rationale. This saves the exact context and
question wording, measurement set and representation, query policy, threshold,
model ID, source hashes and development metrics **once for both benchmarks**.
Do not tune on either final benchmark. Start/pause/resume each Gemini queue in
its existing tab. Pause finishes the case; rendering is separate from scored
wall time. Both queues reuse archived per-case settings and verify trajectory
identity, reset state and traces. Inspect `reset_hash_mismatches` before making
paired claims. A case whose hash differs but whose initial poses pass the 1e-7
tolerance check (floating-point rounding on another machine, as in the earlier
selective experiments) is matched and marked `within_tolerance`
(`tolerance_matched_cases`); other mismatches (`unmatched_resets`) remain in
overall counts but not matched timing.
Investigate the saved reset poses/run identities rather than silently rerunning
until a match appears. Archive the new `data/evaluation/gemini-decision-1/`
tree (including both case directories, videos, checksums and `comparison-153.json`)
alongside, never over, existing results. Historical timing is not a controlled speedup.

## Run and review a case

1. Choose a task, initial state, seed, and variant. A variant is one frozen scene change.
   **Goal only · X +5 cm** moves the goal plate along world X. **Coordinated layout**
   moves the objects specified by that variation. The menu shows which starts are
   valid and whether the reference was replay-verified.
2. Choose **VLA replay → MPPI** to run both on the selected scene. Replay executes
   the actions previously recorded from OpenVLA. Fresh VLA inference on the shifted
   camera images is a separate Colab benchmark.
3. Keep the full step limit to check LIBERO success. A shorter limit is useful for
   checking the first few actions or verifying that video and plots open.
4. Click **Run selected case**. The current phase and step count update during the run.
   MPPI runs many simulator predictions per action, so a single step may take a while.
   **Stop run** waits for the current planning step, then saves the partial recording.
   Stopping during the VLA replay in a comparison ends the comparison at that point.
5. After a method finishes, use **Phase timeline** to jump to its recorded video.
   The step slider shows the mask, chosen action, reference action, MPPI correction,
   and measured phase guards. The two camera views share the same step index.

Try **Task 7**, **initial state 0**, **seed 0**, **Goal only · X +5 cm** for a case
that has reached LIBERO success with the default MPPI settings.

## Set the MPPI workload

**Samples (K)** is the number of candidate action sequences per decision.
**Horizon (H)** is how many control steps each sequence can predict.
The inspector starts at K=64 and H=12. K=32 and H=8 is useful for a quick
check and can change the controller's success rate.
Editing either value applies it across phases. Leaving it at its default uses
the loaded configuration, including any phase-specific settings.

**CPU rollouts** offers one serial worker or two to eight parallel workers.
Each worker restores the same live snapshot and simulates its share of the
candidates. MPPI collects predictions in candidate order and scores them
together. Parallel workers each use memory for their own LIBERO simulator.
The recording saves the chosen K, H and worker count.

Enable **Render MPPI video after planning** to turn off RGB during MPPI and
render the two-camera video by replaying its executed actions afterward. The
inspector checks the replay against the saved robot and object poses before
publishing the video. The timing card reports video rendering separately.

Open **Advanced tuning** to set temperature, translation noise, the MPPI sampling
seed, cost weights and cost scales. Select each motion phase you want to tune.
The inspector keeps its values when you switch phases. **Save tuning** remembers
them in this browser. Edits under **All phases** apply unless a phase has its own
value. The seed and costs apply to the whole run, and the run record saves the
effective configuration.

The live phase panel shows the measured XY error against the current handoff
limit and the temperature and noise in use. MOVE_ABOVE hands off at 4.5 cm
so APPROACH can finish the fine alignment. PLACE uses 2.5 cm for release,
or 2.8 cm when the bowl touches the plate. Both release paths require the bowl
to be within the placement height band.

## Read the output

- **Videos** show what the robot actually did. The MPPI overlay gives the phase,
  active action coordinates, correction size, and candidate and horizon counts.
  Replay labels are from the original nominal recording, which supplies the actions.
- **Height maps** show the scene at reset and after the last executed action. The
  world XY trace is drawn over each map. For MPPI, colors distinguish the executed
  phases. The phase timeline also shows the map at the start of a selected phase
  with just that phase's path.
- **End-effector motion** compares actual replay and MPPI X, Y, and Z in meters.
  **MPPI planner diagnostics** show how far actions moved from the reference and
  how many candidate trajectories the planner could use. The live geometry plot
  shows proximity to the grasp and how the bowl approached the plate.
- **Run record** contains the stop reason, native LIBERO success flag, reset match,
  timing, method settings identity, and the count of extra actions after a phase
  reference ended. The per-method JSON and NPZ hold the timeline and numerical
  state/action traces.

An entry such as `reference_horizon_exhausted` means the phase reached the end
of its recorded reference before its live gate passed. `all_candidates_invalid`
means the planner could not accept any sampled trajectory. The diagnostics show
how many needed a separate exact collision check. An unsupported task can still
be examined with replay when it has a usable recording.

## Run a single case from a terminal

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/inspect_case.py --task 7 --init 0 --seed 0 --variant 'goal_only/x+0.05' --mode compare --camera-free-worker
```

From Ubuntu, start the same command at `bash`. On Apple Silicon, use
`.venv-libero/bin/python scripts/inspect_case.py` followed by the same arguments,
with `MUJOCO_GL=cgl` set as above.

Use `--mode mppi` or `--mode replay` to run just one method. Use `--limit 3`
for a short smoke test. On a fresh install, run this in the terminal first so
you can respond if LIBERO asks where to put its assets. The command prints the
output folder. The UI can reopen these recordings under **Recent runs**.
Add `--samples 32 --horizon 8 --rollout-workers 8` for a short parallel
inspection with eight CPU workers.

The detailed recordings live under `outputs/inspection/` and can be large.
Select a run under **Recent runs** and use **Delete recording** once it has
finished saving. Confirm to permanently remove that run's videos, plots, traces
and log.
The [batch evaluator](benchmark_runs.md) uses its existing lean output path.
The `--camera-free-worker` flag disables RGB only in the private candidate
simulator. The two live cameras still record the executed trajectory.
