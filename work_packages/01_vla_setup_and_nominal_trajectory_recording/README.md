# 01 - VLA setup and nominal trajectory recording

**Owners:** Emir, Ata. **Execution:** Google Colab notebook, as requested.
**Status:** first real Colab collection imported and audited: 30 episodes, 28
original successes, 26 strict references and task 5 init 2 provisionally enabled
for development. See [dataset usage](../../docs/setup/nominal_dataset.md).

## Objective and files

Produce a frozen OpenVLA-OFT baseline and reusable synchronized trajectories for
the ten LIBERO-Spatial tasks. The notebook now selects all ten by default; a
task-0-only pilot remains optional. Read the original [package A](../../docs/sources/01_vla_setup_and_nominal_trajectory_recording.pdf).

| Location | Responsibility |
| --- | --- |
| `notebooks/01_nominal_trajectory_recording.ipynb` | Self-contained upload to Colab; setup, registry, collect, replay, export |
| `src/phase_mppi/vla/` | Recorder, trajectory loading/validation; future varied-scene baseline entry point |
| `src/phase_mppi/environment/` | Installed task registry, explicit fixed reset, scene-state reading |
| `third_party/legacy_adapters/` | Earlier image/action/worker and full snapshot compatibility helpers |
| `configs/vla/` | Pinned Spatial checkpoint and editable pilot configuration |
| `data/nominal/` | Complete first collection shared through Git LFS; later runs ignored until registered |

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
5. Run tasks 0-9, fixed init 0/1/2, seed 0. Record every action and pre/post state;
   keep failed attempts and runtime errors. Do not choose only successful
   initializations for baseline statistics. Optional pilot: task 0/init 0 only.
6. Replay every successful nominal from its saved full initial snapshot. Save
   maximum/RMS EE drift, initial-state error, success and executed-action equality.
   A bounded trace match is not exact simulation determinism.
7. Check coverage across all task IDs and all selected initializations.
   Export videos, trajectories, snapshots, model identity, dependency freezes,
   reset reports, attempt ledger and coverage report. Keep a copy outside Colab.

The collection defaults are: 320 actions, all ten tasks, init 0/1/2, seed 0, 20 Hz,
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
pickle or GPU. Initial and per-state runtime snapshots are backend-specific;
they are separate from the portable trace. Full 256x256 input arrays for both
cameras, complete predicted policy chunks, compiled scene geometry, per-state
geometry transforms, contacts and runtime snapshots are enabled by default.
See [saved fields and downstream consumers](../../docs/architecture/recorded_data.md).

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

