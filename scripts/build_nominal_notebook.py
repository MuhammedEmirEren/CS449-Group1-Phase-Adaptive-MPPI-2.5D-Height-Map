"""Build a deterministic standalone step-1 Colab notebook from reviewed sources."""

import argparse
import base64
import hashlib
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks/01_nominal_trajectory_recording.ipynb"


def cell(kind, source, index):
    result = dict(cell_type=kind, id=f"cs449-{index:02d}", metadata={},
                  source=textwrap.dedent(source).strip().splitlines(keepends=True))
    if kind == "code":
        result.update(execution_count=None, outputs=[])
        compile("".join(result["source"]), f"<notebook cell {index}>", "exec")
    return result


def source_bundle():
    paths = sorted([*ROOT.glob("src/phase_mppi/**/*.py"),
                    *ROOT.glob("third_party/legacy_adapters/**/*.py"),
                    *ROOT.glob("configs/vla/*.json"),
                    ROOT / "third_party/legacy_adapters/provenance.json"])
    # Local integration/evaluation code is outside the frozen collection runtime.
    paths = [p for p in paths if p.relative_to(ROOT).as_posix() not in {
        "src/phase_mppi/vla/dataset.py", "src/phase_mppi/vla/references.py"}
        and not p.relative_to(ROOT).as_posix().startswith(
            ("src/phase_mppi/phases/", "src/phase_mppi/evaluation/",
             "src/phase_mppi/heightmaps/", "src/phase_mppi/controllers/"))]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return stream.getvalue()


def build():
    cells = []

    def add(kind, source):
        cells.append(cell(kind, source, len(cells)))

    add("markdown", """
    # CS449 step 1: frozen OFT nominal trajectory recording

    Upload this one notebook to **Google Colab** and run in order. It embeds the
    project recorder and minimal reviewed environment/inference/snapshot adapters.
    No private repository, private executor or RoboMeter model is required.

    Defaults collect all ten Spatial tasks, initialization indices 0/1/2, seed 0,
    with lossless camera arrays, geometry/contacts and per-state runtime snapshots.
    Use an A100-class GPU. This is prepared code, not a measured task result.
    Every failed attempt stays visible. A task-0-only pilot is an optional override.
    Fresh VLA on shifted scenes and MPPI are later work packages.
    """)
    add("code", """
    import base64
    import csv
    import hashlib
    import importlib
    import io
    import json
    import os
    import shutil
    import sys
    import traceback
    import zipfile
    from datetime import datetime, timezone
    from pathlib import Path

    TASK_IDS = tuple(range(10))  # All ten LIBERO-Spatial tasks.
    INITIAL_STATE_INDICES = (0, 1, 2)  # Three explicit starts per task, not all fixed states.
    SEEDS = (0,)
    MAX_STEPS = 320
    SAVE_CAMERA_ARRAYS = True  # Lossless arrays for both cameras, plus synchronized videos.
    SAVE_FULL_SCENE_DATA = True  # Geometry/contact archive and complete per-state snapshots.
    MOUNT_DRIVE = False
    DOWNLOAD_ZIP = True
    RUN_SUITE_SMOKE = True

    if not sys.platform.startswith('linux') or not Path('/content').exists():
        raise RuntimeError('Run collection in Google Colab; use local Python for cache analysis.')
    WORK_DIR = Path('/content/cs449_nominal')
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if MOUNT_DRIVE:
        from google.colab import drive
        drive.mount('/content/drive')
        OUTPUT_ROOT = Path('/content/drive/MyDrive/CS449/nominal')
    else:
        OUTPUT_ROOT = WORK_DIR / 'outputs'
    RUN_DIR = OUTPUT_ROOT / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    RUN_DIR.mkdir(parents=True, exist_ok=False)
    # Set these to your existing working OFT repo/interpreter when reusing a session.
    OPENVLA_OFT_DIR = Path(globals().get('OPENVLA_OFT_DIR', '/content/openvla-oft'))
    OPENVLA_PYTHON = Path(globals().get('OPENVLA_PYTHON', '/content/openvla_oft_env/bin/python'))
    if not OPENVLA_PYTHON.is_file():
        OPENVLA_OFT_DIR = WORK_DIR / 'openvla-oft'
        OPENVLA_PYTHON = WORK_DIR / 'openvla_oft_env/bin/python'
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('HF_HUB_DISABLE_IMPLICIT_TOKEN', '1')
    print('Output:', RUN_DIR)
    """)
    payload = source_bundle()
    encoded = base64.b64encode(payload).decode("ascii")
    literal = "\n".join(f"    {part!r}" for part in textwrap.wrap(encoded, 88))
    add("code", f"BUNDLE_SHA256 = {hashlib.sha256(payload).hexdigest()!r}\n"
        f"BUNDLE_BASE64 = (\n{literal}\n)\n" + textwrap.dedent("""
    data = base64.b64decode(BUNDLE_BASE64)
    if hashlib.sha256(data).hexdigest() != BUNDLE_SHA256:
        raise RuntimeError('Embedded runtime checksum mismatch')
    RUNTIME = WORK_DIR / ('runtime-' + BUNDLE_SHA256[:12])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for name in archive.namelist():
            destination = (RUNTIME / name).resolve()
            if not destination.is_relative_to(RUNTIME.resolve()):
                raise RuntimeError('Unsafe archive path')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
    for namespace in ('phase_mppi', 'robometer_mppi', 'task0_trial'):
        if namespace in sys.modules:
            loaded = Path(sys.modules[namespace].__file__).resolve()
            if not loaded.is_relative_to(RUNTIME.resolve()):
                raise RuntimeError(f'{namespace} from another revision is loaded; restart runtime.')
    sys.path[:0] = [str(RUNTIME / 'src'), str(RUNTIME / 'third_party/legacy_adapters')]
    importlib.invalidate_caches()
    PILOT = json.loads((RUNTIME / 'configs/vla/nominal.json').read_text())
    MODEL = json.loads((RUNTIME / 'configs/vla/model.json').read_text())
    SOURCES = json.loads((RUNTIME / 'configs/vla/source_revisions.json').read_text())
    config = dict(task_ids=TASK_IDS, init_state_indices=INITIAL_STATE_INDICES, seeds=SEEDS,
                  max_steps=MAX_STEPS, save_camera_arrays=SAVE_CAMERA_ARRAYS,
                  save_full_scene_data=SAVE_FULL_SCENE_DATA,
                  bundle_sha256=BUNDLE_SHA256, model=MODEL, sources=SOURCES, pilot=PILOT)
    (RUN_DIR / 'run_config.json').write_text(json.dumps(config, indent=2))
    print('Verified embedded sources:', BUNDLE_SHA256)
    """))
    add("markdown", """
    ## Install only missing environments, then validate

    The parent kernel uses the previous LeRobot 0.6.1/Pillow-preservation recipe.
    OFT runs in a separate Python 3.10 child with the inherited Torch 2.8/cu128,
    NumPy/Protobuf/W&B pins. A reused environment is checked, never reinstalled.
    Fresh source SHAs are fixed; they were resolved during repository setup and
    are not claimed to recover historical unrecorded Colab branch revisions.
    """)
    add("code", """
    from phase_mppi.vla.colab_setup import setup_simulator
    setup_simulator()
    """)
    add("code", """
    from phase_mppi.vla.colab_setup import setup_oft, save_runtime_manifest
    oft_setup = setup_oft(OPENVLA_OFT_DIR, OPENVLA_PYTHON, SOURCES)
    print(oft_setup)
    """)
    add("markdown", """
    ## Installed task registry and real simulator preflight

    All IDs are resolved from the installed Spatial suite. Smoke tests load,
    render, reset and step; they are not policy-success measurements. Review any
    unsupported task before a suite pass. Selected-task reset/gripper failures
    stop the pilot before model inference.
    """)
    add("code", """
    import numpy as np
    from phase_mppi.common.contracts import CaseKey
    from phase_mppi.environment.nominal import (
        action_metadata, list_tasks, reset_fixed, scene_roles, verify_gripper,
        verify_reset, write_json,
    )
    from robometer_mppi.libero.environment import LiberoEnvironment, LiberoTaskConfig

    registry = list_tasks()
    write_json(RUN_DIR / 'registry.json', registry)
    task_definitions = RUN_DIR / 'task_definitions'
    task_definitions.mkdir()
    for spec in registry:
        print(spec['task_id'], spec['language'], 'fixed states:', spec['init_state_count'])
        shutil.copyfile(spec['bddl'], task_definitions / ('task%02d.bddl' % spec['task_id']))
    if not TASK_IDS or not INITIAL_STATE_INDICES or not SEEDS or MAX_STEPS < 1:
        raise ValueError('Select tasks, initializations, seeds and a positive step cap')
    for task in TASK_IDS:
        CaseKey(task, 0, 0)  # Validate supported ID before indexing registry.
        for init in INITIAL_STATE_INDICES:
            if not 0 <= init < registry[task]['init_state_count']:
                raise ValueError(f'Invalid initialization {init} for task {task}')

    def make_env(task, seed=0):
        return LiberoEnvironment(LiberoTaskConfig(
            suite='libero_spatial', task_id=task, seed=seed, fps=PILOT['fps'],
            image_height=PILOT['image_size'], image_width=PILOT['image_size'])).open()

    smoke = []
    for task in (range(10) if RUN_SUITE_SMOKE else TASK_IDS):
        env = None
        try:
            env = make_env(task)
            obs, _ = reset_fixed(env, 0, 0)
            semantics = action_metadata(env)
            roles = scene_roles(env)
            reset_report = verify_reset(env, 0, 0, PILOT['reset_atol'])
            frame = env.agent_frame(obs)
            assert frame.shape == (PILOT['image_size'], PILOT['image_size'], 3)
            _, _, _, _, info = env.step([0, 0, 0, 0, 0, 0, -1])
            assert 'is_success' in info
            smoke.append(dict(task_id=task, status='passed', roles=roles,
                              action_metadata=semantics, reset=reset_report))
        except Exception as exc:
            smoke.append(dict(task_id=task, status='runtime_error', error=repr(exc),
                              traceback=traceback.format_exc()))
        finally:
            if env is not None:
                env.close()
            write_json(RUN_DIR / 'smoke_tasks.json', smoke)
    if any(r['status'] != 'passed' for r in smoke if r['task_id'] in TASK_IDS):
        raise RuntimeError('Selected task smoke failed; inspect smoke_tasks.json before inference')
    env = make_env(TASK_IDS[0], SEEDS[0])
    try:
        reset_fixed(env, INITIAL_STATE_INDICES[0], SEEDS[0])
        gripper = verify_gripper(env, INITIAL_STATE_INDICES[0], SEEDS[0])
        write_json(RUN_DIR / 'gripper_check.json', gripper)
    finally:
        env.close()
    save_runtime_manifest(RUN_DIR, OPENVLA_PYTHON, OPENVLA_OFT_DIR,
                          dict(bundle_sha256=BUNDLE_SHA256, model=MODEL, oft_setup=oft_setup))
    print('SIMULATOR_PREFLIGHT_OK')
    """)
    add("markdown", """
    ## Load the exact frozen Spatial policy, collect and replay

    Two camera inputs + proprioception + language enter the VLA. Ground-truth
    object/contact state is logged, not used to generate policy actions. Every
    episode owns a fresh eight-action buffer. Collection stops on native success
    or the episode limit; it does not add an artificial release-success criterion.
    """)
    add("code", """
    from huggingface_hub import snapshot_download
    from robometer_mppi.openvla.client import OpenVLASubprocessConfig, SubprocessOpenVLAPolicy
    from robometer_mppi.openvla.worker import OpenVLAWorkerConfig

    checkpoint = snapshot_download(repo_id=MODEL['repo_id'], revision=MODEL['revision'])
    env = make_env(TASK_IDS[0], SEEDS[0])
    try:
        low, high = env.action_low.copy(), env.action_high.copy()
    finally:
        env.close()
    policy = SubprocessOpenVLAPolicy(OpenVLASubprocessConfig(
        python_executable=str(OPENVLA_PYTHON), working_directory=str(OPENVLA_OFT_DIR),
        action_low=low, action_high=high, echo_worker_output=True,
        worker=OpenVLAWorkerConfig(model_path=checkpoint, unnorm_key=MODEL['unnorm_key'])
    )).open()
    write_json(RUN_DIR / 'worker.json', dict(model=MODEL, actual_model_path=checkpoint,
                                            startup=policy.startup_metrics))
    """)
    add("code", """
    from phase_mppi.vla.recording import run_vla, verify_replay

    attempts = []
    config_hash = hashlib.sha256((RUN_DIR / 'run_config.json').read_bytes()).hexdigest()
    try:
        for task in TASK_IDS:
            for init in INITIAL_STATE_INDICES:
                for seed in SEEDS:
                    case = CaseKey(task, init, seed)
                    episode_dir = RUN_DIR / case.slug
                    env = None
                    record = dict(case=case.to_dict(), episode=case.slug,
                                  status='runtime_error', success=False, replay_passed=False)
                    try:
                        env = make_env(task, seed)
                        np.testing.assert_array_equal(env.action_low, low)
                        np.testing.assert_array_equal(env.action_high, high)
                        reset_fixed(env, init, seed)
                        report = verify_reset(env, init, seed, PILOT['reset_atol'])
                        write_json(RUN_DIR / (case.slug + '_reset.json'), report)
                        summary = run_vla(env, policy, case, episode_dir, max_steps=MAX_STEPS,
                                          save_camera_arrays=SAVE_CAMERA_ARRAYS,
                                          save_full_scene_data=SAVE_FULL_SCENE_DATA,
                                          identity=dict(model=MODEL, bundle_sha256=BUNDLE_SHA256,
                                                        run_config_sha256=config_hash))
                        record.update(status=summary['status'], success=summary['success'],
                                      steps=summary['steps'], seconds=summary['seconds'])
                        if summary['status'] == 'complete' and summary['success']:
                            try:
                                replay = verify_replay(env, episode_dir,
                                                       ee_atol=PILOT['replay_ee_atol'])
                                record['replay_passed'] = replay['passed']
                            except Exception as exc:
                                record['replay_error'] = repr(exc)
                                write_json(episode_dir / 'replay.json',
                                           dict(passed=False, error=repr(exc)))
                    except Exception as exc:
                        record['error'] = repr(exc)
                        record['traceback'] = traceback.format_exc()
                    finally:
                        if env is not None:
                            env.close()
                        attempts.append(record)
                        with (RUN_DIR / 'attempts.jsonl').open('a', encoding='utf-8') as handle:
                            handle.write(json.dumps(record) + '\\n')
                        print(record)
    finally:
        policy.close()
    print('COLLECTION_FINISHED; inspect all attempts before accepting nominal coverage')
    """)
    add("markdown", """
    ## Coverage, video and export

    The denominator includes all selected nominal attempts. Coverage requires
    official success **and** replay verification. A missing demo stays visible.
    Review gripper/reset/replay reports and videos before using a reference in MPPI.
    Download the entire ZIP and place it under local `data/nominal/` for analysis.
    """)
    add("code", """
    from IPython.display import FileLink, Video, display

    attempts = [json.loads(line) for line in (RUN_DIR / 'attempts.jsonl').read_text().splitlines()]
    coverage = []
    for task in range(10):
        rows = [r for r in attempts if r['case']['task_id'] == task]
        coverage.append(dict(task_id=task, attempted=len(rows),
                             complete=sum(r['status'] == 'complete' for r in rows),
                             official_successes=sum(r['success'] and r['status'] == 'complete'
                                                    for r in rows),
                             replay_verified=sum(r['replay_passed'] for r in rows),
                             missing_nominal=not any(r['replay_passed'] for r in rows),
                             episodes=[r['episode'] for r in rows if r['replay_passed']]))
    write_json(RUN_DIR / 'coverage.json', coverage)
    case_coverage = []
    for task in TASK_IDS:
        for init in INITIAL_STATE_INDICES:
            for seed in SEEDS:
                rows = [r for r in attempts if r['case']['task_id'] == task
                        and r['case']['init_state_idx'] == init and r['case']['seed'] == seed]
                case_coverage.append(dict(task_id=task, init_state_idx=init, seed=seed,
                                          attempted=len(rows),
                                          missing_nominal=not any(r['replay_passed'] for r in rows)))
    write_json(RUN_DIR / 'coverage_by_case.json', case_coverage)
    print('All ten tasks have a replay-verified nominal:',
          all(not row['missing_nominal'] for row in coverage))
    print('Requested cases without verified nominal:',
          sum(row['missing_nominal'] for row in case_coverage), '/', len(case_coverage))
    with (RUN_DIR / 'attempts.csv').open('w', newline='', encoding='utf-8') as handle:
        columns = ['task_id', 'init_state_idx', 'seed', 'variant_id', 'status', 'success',
                   'replay_passed', 'steps', 'seconds', 'error', 'replay_error']
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for r in attempts:
            writer.writerow({**r['case'], **{k:v for k,v in r.items() if k != 'case'}})
    print(json.dumps(coverage, indent=2))
    for r in attempts:
        video = RUN_DIR / r['episode'] / 'agent.mp4'
        if video.exists():
            display(Video(str(video), embed=True))
            break
    archive = shutil.make_archive(str(RUN_DIR), 'zip', root_dir=RUN_DIR)
    display(FileLink(archive))
    if DOWNLOAD_ZIP:
        from google.colab import files
        files.download(archive)
    print('Saved:', archive)
    """)
    return dict(cells=cells, metadata=dict(
        kernelspec=dict(display_name="Python 3", language="python", name="python3"),
        language_info=dict(name="python"), colab=dict(name=TARGET.name, provenance=[])),
        nbformat=4, nbformat_minor=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if generated notebook is stale")
    args = parser.parse_args()
    expected = json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if not TARGET.exists() or not notebook_sources_match(
                json.loads(TARGET.read_text(encoding="utf-8")), json.loads(expected)):
            raise SystemExit("Notebook is stale: run scripts/build_nominal_notebook.py")
        print("Notebook source bundle and all code cells are current and compile.")
    else:
        TARGET.write_text(expected, encoding="utf-8", newline="\n")
        print(f"Built {TARGET}")


def notebook_sources_match(actual, expected):
    """Preserve saved outputs and appended user rescue cells while checking generated source."""
    if len(actual["cells"]) < len(expected["cells"]):
        return False
    return all(a["cell_type"] == b["cell_type"] and a["source"] == b["source"]
               for a, b in zip(actual["cells"], expected["cells"]))


if __name__ == "__main__":
    main()

