# 01 - VLA setup and nominal trajectory recording

**Owners:** Emir, Ata. **Execution:** Google Colab notebook, as requested.
**Status:** recording/IO/notebook workflow provided; real GPU execution pending.

## Objective and files

Produce a frozen OpenVLA-OFT baseline and reusable synchronized trajectories for
the ten LIBERO-Spatial tasks. Start with task 0; expand only after successful
recording and replay. Read the original [package A](../../docs/sources/01_vla_setup_and_nominal_trajectory_recording.pdf).

| Location | Responsibility |
| --- | --- |
| `notebooks/01_nominal_trajectory_recording.ipynb` | Self-contained upload to Colab; setup, registry, collect, replay, export |
| `src/phase_mppi/vla/` | Recorder, trajectory loading/validation; future varied-scene baseline entry point |
| `src/phase_mppi/environment/` | Installed task registry, explicit fixed reset, scene-state reading |
| `third_party/legacy_adapters/` | Earlier image/action/worker and full snapshot compatibility helpers |
| `configs/vla/` | Pinned Spatial checkpoint and editable pilot configuration |
| `data/nominal/` | Downloaded successful/failed bundles, ignored by Git |

## Run sequence

1. Read [Colab guide](../../docs/setup/colab.md); choose a fresh A100-class runtime
   or validated equivalent. The inherited worker uses BF16, two cameras,
   proprioception and eight-action chunks. Quantization is a different baseline.
2. Run setup cells in order. Keep the simulator kernel and OFT Python 3.10 child
   environment separate. Reuse working environments without reinstalling them;
   validate reused versions rather than assuming presence means compatibility.
3. Enumerate installed `libero_spatial` task IDs 0-9, instructions, BDDL paths
   and fixed-state counts. Save the installed registry; no task-name guessing.
4. Check controller action semantics, gripper opening/closing on independent
   resets, and two resets to the same selected state. Compare physics, camera
   inputs and proprioception before spending model inference time.
5. Run task 0, init 0, seed 0. Record every action and pre/post state; keep failed
   attempts and runtime errors. Run fixed init 1/2 explicitly if more coverage is
   needed; do not choose only successful initializations for baseline statistics.
6. Replay every successful nominal from its saved full initial snapshot. Save
   maximum/RMS EE drift, initial-state error, success and executed-action equality.
   A bounded trace match is not exact simulation determinism.
7. Enable all task IDs and all selected initializations for the suite pass.
   Export videos, trajectories, snapshots, model identity, dependency freezes,
   reset reports, attempt ledger and coverage report. Keep a copy outside Colab.

The initial defaults are a pilot: 320 actions, task 0, init 0, seed 0, 20 Hz,
256x256 observations, eight actions per policy call. They are inherited experiment
choices, not claimed optimal or guaranteed sufficient for every task. Freeze the
cap across methods in any final paired benchmark.

## Recording contract

`T` actions require `T+1` states. Save both raw OFT actions and executable actions,
chunk ID/cursor, per-call latency, EE/joints/gripper, object/support poses,
contacts, official success, simulation time and camera references. Action deltas
are normalized controller inputs, **not** displacements in metres. State XYZ is
in world metres; EE quaternion is XYZW and free-joint quaternion is WXYZ.

The public NPZ/JSON cache loads with NumPy only, without the model, simulator,
pickle or GPU. Initial snapshots are backend-specific; they are separate from
the portable trace. Full 256x256 camera arrays are optional because videos and
proprioception dominate a practical small cache; if omitted, the metadata says so.

## Handoffs

- Step 2 receives a fresh-policy baseline entry point, case identity and timings.
- Step 3 receives synchronized poses, contacts, gripper state and actions.
- Step 4 receives current geometry names and world-frame traces for overlays.
- Step 5 receives executable nominal actions and action/controller metadata.

Later implementation: run the same frozen policy on step 2's validated varied
cases, link `load_nominal(case)` through a coverage manifest, and benchmark fresh
VLA against cached replay as distinct methods. Step 1's current notebook records
nominal cases only; it does not implement the varied-scene benchmark.

## Acceptance gate

- [ ] Task 0 has official success plus a synchronized action/state/video bundle.
- [ ] Gripper sign, reset repeatability and bounded replay verified on real Colab.
- [ ] All ten task IDs load/render/step, with per-task errors and missing demos visible.
- [ ] Reused versions/source SHAs and exact model revision are saved.
- [ ] Another team member loads the downloaded trace locally with NumPy only.

## Presentation questions

**Why frozen OFT?** The experiment isolates controller adaptation rather than
learning a new VLA. Training would change both the reference and the baseline.

**Why record failed trials?** Discarding them overstates baseline reliability and
hides unsupported tasks. Adaptation with a successful cache is a conditional study.

**Why two environments?** The working simulator stack and historical OFT
TensorFlow/NumPy/Transformers pins have different requirements.

**Why not feed simulator object coordinates to OFT?** The VLA baseline receives
its original images, proprioception and language. Ground truth is for logging,
FSM/map costs and validation, so its use by the controller must be disclosed.

**Why is replay separate from VLA?** Fresh VLA reacts to a shifted scene's images;
replay blindly repeats recorded commands. A replay failure is not a fresh-VLA failure.

