# Inspect one LIBERO case

Open PowerShell in the repository and start the local inspector.

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/inspect_case.py --camera-free-worker
```

Open <http://127.0.0.1:8765>. The inspector uses the [local LIBERO setup](benchmark_runs.md)
and the nominal recordings already in the repository. It binds to the local machine.
If WSL is already open in this checkout, use the same command starting at `bash`.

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

## Run a single case from PowerShell

```powershell
wsl -d Ubuntu-22.04 -- bash scripts/run_local_libero.sh scripts/inspect_case.py --task 7 --init 0 --seed 0 --variant 'goal_only/x+0.05' --mode compare --camera-free-worker
```

Use `--mode mppi` or `--mode replay` to run just one method. Use `--limit 3`
for a short smoke test. The command prints the output folder. The UI can reopen
these recordings under **Recent runs**.
Add `--samples 32 --horizon 8 --rollout-workers 8` for a short parallel
inspection with eight CPU workers.

The detailed recordings live under `outputs/inspection/` and can be large.
Select a run under **Recent runs** and use **Delete recording** once it has
finished saving. Confirm to permanently remove that run's videos, plots, traces
and log.
The [batch evaluator](benchmark_runs.md) uses its existing lean output path.
On this machine `--camera-free-worker` disables RGB only in the private candidate
simulator. The two live cameras still record the executed trajectory.
