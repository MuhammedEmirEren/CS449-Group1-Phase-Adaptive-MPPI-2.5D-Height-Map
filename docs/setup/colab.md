# Step 1: Google Colab run guide

The notebook is generated from versioned code and contains a hashed source bundle.
Upload `notebooks/01_nominal_trajectory_recording.ipynb` directly to Colab. It
does not need this private/local repository, a GitHub token, RoboMeter, or any
file from `C:\CS490`. A public OFT checkpoint download needs network access.

## Before running

Select a GPU runtime with BF16 support and enough memory for the unquantized
7B policy. A100 is the intended pilot GPU, matching the earlier workflow. The
notebook checks CUDA/BF16 and uses a conservative 20 GiB total-memory guard;
that guard is a planning threshold, not a measured peak-memory guarantee. A
T4/free runtime or the local 8 GB GPU must not silently switch to quantization.
See the [official OFT evaluation setup](https://github.com/moojink/openvla-oft/blob/main/LIBERO.md).

## Cells in order

1. **Configuration:** defaults select tasks 0-9, init states 0/1/2 and seed 0:
   30 requested episodes, with failed attempts retained. This covers every task,
   not every available fixed initialization. Set `MOUNT_DRIVE=True`
   to write directly to your chosen Drive folder. Each execution creates a new
   timestamped run directory; nothing overwrites a previous run.
2. **Embedded code:** verify the bundle hash and import only this revision.
3. **Simulator setup:** install missing LeRobot/LIBERO into the Colab kernel,
   preserving its existing Pillow version. A reused kernel is not reinstalled.
4. **OFT setup:** create a Python 3.10 child venv only if absent, install the
   inherited pins and fixed source revisions, validate CUDA/imports/chunk size.
   Existing OFT environments are validated and frozen; do not repair them silently.
5. **Inventory/reset checks:** list all ten installed tasks; run load/render/reset/
   one-step smoke checks. Test actual open/close behavior on fresh task-0 resets.
6. **Model:** download the exact Spatial checkpoint SHA, launch the persistent
   worker and save actual model/runtime identity.
7. **Collect/replay:** keep each selected case's success, failure or error. Every
   episode starts with an empty action buffer. Replay successful episodes using
   the saved initial snapshot; inspect drift and native success.
8. **Export:** summarize missing nominal coverage, show task-0 video and create
   a ZIP. Close the worker after collection. Download even if no case succeeded.

`SAVE_CAMERA_ARRAYS=True` and `SAVE_FULL_SCENE_DATA=True` are now the defaults.
Both camera streams are saved losslessly alongside the videos. Every state also
has a complete inherited simulator/controller/cache snapshot, host RNG state,
world geometry transforms and detailed contact records. Compiled geometry and
camera parameters are saved once per episode. Keep both flags enabled for the
project's nominal collection; disabling either creates a reduced archive.
See [the exact saved-data inventory](../architecture/recorded_data.md).

Full data requires substantially more storage than videos alone. Drive output is
recommended for the suite run; completed episode files and state streams are
written while collecting, and the final ZIP includes all evidence.

## After the pilot

Review `metadata.json`, `replay.json`, `gripper_check.json`, `smoke_tasks.json`,
`attempts.jsonl`, `coverage.json`, `coverage_by_case.json`, `registry.json` and
`runtime_manifest.json`. Task definitions are copied under `task_definitions/`.
Copy the entire exported directory into `data/nominal/` locally. Run:

```powershell
.venv\Scripts\python scripts/inspect_trajectory.py data/nominal/<run>/<episode>
```

For a quick optional pilot set `TASK_IDS=(0,)` and `INITIAL_STATE_INDICES=(0,)`.
Return to the defaults for the full ten-task collection, or add further fixed
initializations/seeds in a new run. The suite smoke test checks environment hooks; it is
not a VLA success measurement. Missing successes must stay explicit in coverage.

## Failure handling

- If setup/imports fail, retain the log and fix the specific incompatibility in
  versioned setup code. Avoid upgrading the entire dependency stack.
- If a reused module path is from another checkout, restart the runtime; do not
  mix cached imports from different revisions.
- If reset/gripper checks fail, stop before model inference. If replay fails,
  retain the episode as evidence but do not promote it to an adaptation reference.
- Runtime errors are recorded separately from valid policy failures. Partial
  traces remain diagnostic artifacts, not successful nominal references.
- Colab disconnects can lose `/content`; Drive output and frequent per-episode
  writes protect completed runs. Resume/retry semantics are future work; start
  a new run and explicitly merge ledgers if an interrupted run is repeated.

