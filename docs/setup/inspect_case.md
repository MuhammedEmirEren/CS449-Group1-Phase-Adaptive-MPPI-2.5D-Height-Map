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
5. After a method finishes, use **Phase timeline** to jump to its recorded video.
   The step slider shows the mask, chosen action, reference action, MPPI correction,
   and measured phase guards. The two camera views share the same step index.

Try **Task 7**, **initial state 0**, **seed 0**, **Goal only · X +5 cm** for a case
that has reached LIBERO success with the default MPPI settings.
For a recovery example, use **Task 3**, **initial state 0**, **seed 0**,
**Coordinated layout · Y −5 cm**, and **Motion recovery (experimental)**.
In a paired local check, its VLA replay ended at step 83 without success and
its MPPI run reached LIBERO success at step 89.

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

Select **Motion recovery (experimental)** in the inspector to try the motion
continuation settings. For CLI runs, add
`--mppi-config configs/mppi/motion-recovery.json`. That file allows additional
movement in `APPROACH`, `LIFT`, and `TRANSPORT` and strengthens the preference
for lower-cost approach trajectories. It also lets MPPI attempt a short upward
verification move at the end of `GRASP` if live contact evidence is already
present. The FSM confirms the bowl moved with the gripper before advancing to
`LIFT`. If the release reference ends near the goal plate, the profile can
make a small downward correction while holding the bowl. Opening requires
actual plate contact. Use these settings for selected troubleshooting cases.

The detailed recordings live under `outputs/inspection/` and can be large.
The [batch evaluator](benchmark_runs.md) uses its existing lean output path.
On this machine `--camera-free-worker` disables RGB only in the private candidate
simulator. The two live cameras still record the executed trajectory.
