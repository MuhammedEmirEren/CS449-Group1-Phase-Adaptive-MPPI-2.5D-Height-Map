"""Versioned Colab setup, preserving the earlier two-environment recipe."""

import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path


def run(command, **kwargs):
    subprocess.run([str(v) for v in command], check=True, **kwargs)


def setup_simulator():
    if importlib.util.find_spec("lerobot") is None:
        if not sys.platform.startswith("linux") or sys.version_info < (3, 12):
            raise RuntimeError("fresh simulator setup requires GPU Colab Python 3.12+")
        run(["apt-get", "update", "-qq"])
        run(["apt-get", "install", "-y", "-qq", "ffmpeg", "libegl1", "libgl1",
             "libosmesa6", "libglfw3", "patchelf"])
        pillow = subprocess.check_output(
            [sys.executable, "-c", "import PIL; print(PIL.__version__)"], text=True).strip()
        run([sys.executable, "-m", "pip", "install", "-q", "lerobot[libero]==0.6.1",
             f"Pillow=={pillow}", "imageio[ffmpeg]", "matplotlib", "pandas"])
        importlib.invalidate_caches()
    else:
        print("Reusing existing simulator environment; no dependency installation.")
    if importlib.metadata.version("lerobot") != "0.6.1":
        raise RuntimeError("expected LeRobot 0.6.1; use a fresh runtime or inspect the mismatch")
    run([sys.executable, "-c", "from PIL import Image, ImageDraw; "
         "ImageDraw.Draw(Image.new('RGB',(2,2))); print('PILLOW_OK', Image.__version__)"])


def setup_oft(repo_dir, python_path, source_config):
    repo_dir, python_path = Path(repo_dir), Path(python_path)
    fresh = not python_path.is_file()
    if fresh:
        if repo_dir.exists():
            raise RuntimeError("OFT directory already exists without the selected interpreter; "
                               "select the working interpreter or choose a new directory")
        run([sys.executable, "-m", "pip", "install", "-q", "uv"])
        uv = shutil.which("uv")
        if uv is None:
            raise RuntimeError("uv executable unavailable after installation")
        spec = source_config["openvla_oft"]
        run(["git", "clone", spec["url"], repo_dir])
        run(["git", "checkout", "--detach", spec["revision"]], cwd=repo_dir)
        run([uv, "venv", "--python", "3.10", python_path.parent.parent])
        run([uv, "pip", "install", "--python", python_path,
             "--extra-index-url", "https://download.pytorch.org/whl/cu128",
             "--index-strategy", "unsafe-best-match", "torch==2.8.0", "torchvision==0.23.0",
             "torchaudio==2.8.0", "numpy==1.26.4"])
        run([uv, "pip", "install", "--python", python_path, "--editable", repo_dir, "--no-deps"])
        dependencies = [
            "absl-py==1.4.0", "accelerate>=0.25,<2", "draccus==0.8.0", "einops",
            "googleapis-common-protos==1.60.0", "huggingface_hub", "imageio", "json-numpy",
            "jsonlines", "matplotlib", "peft==0.11.1", "protobuf==3.20.3", "requests", "rich",
            "sentencepiece==0.1.99", "timm==0.9.10", "tokenizers==0.19.1",
            "tensorflow==2.15.0", "tensorflow_datasets==4.9.3", "tensorflow-metadata==1.14.0",
            "wandb==0.17.7", "tensorflow_graphics==2021.12.3", "diffusers==0.30.3",
        ]
        dependencies += [f"git+{source_config[key]['url']}@{source_config[key]['revision']}"
                         for key in ("dlimp", "transformers")]
        run([uv, "pip", "install", "--python", python_path, *dependencies], cwd=repo_dir)
        # Earlier fresh-install compatibility fix; never repair a reused environment silently.
        run([uv, "pip", "install", "--python", python_path,
             "--reinstall", "--no-deps", "wandb==0.17.7"], cwd=repo_dir)
    else:
        print("Reusing selected OFT interpreter; installs and repairs skipped.")
    validation = textwrap.dedent('''
        import importlib.metadata as m
        import torch
        import wandb
        from experiments.robot.openvla_utils import get_vla_action
        from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
        expected = {'numpy':'1.26.4', 'timm':'0.9.10', 'tokenizers':'0.19.1',
                    'protobuf':'3.20.3', 'tensorflow-metadata':'1.14.0', 'wandb':'0.17.7'}
        for name, version in expected.items():
            actual = m.version(name)
            if actual != version:
                raise RuntimeError(f'{name}: expected {version}, got {actual}')
        assert torch.__version__.split('+')[0] == '2.8.0', torch.__version__
        assert NUM_ACTIONS_CHUNK == 8 and PROPRIO_DIM == 8
        assert torch.cuda.is_available(), 'CUDA unavailable'
        assert torch.cuda.is_bf16_supported(), 'Inherited worker requires BF16'
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        if memory < 20:
            raise RuntimeError(f'Only {memory:.1f} GiB VRAM; use the working A100-class runtime')
        print('OPENVLA_OFT_ENV_OK', torch.__version__, torch.version.cuda,
              torch.cuda.get_device_name(0), memory)
    ''').strip()
    compile(validation, "<OFT import/CUDA check>", "exec")
    run([python_path, "-c", validation], cwd=repo_dir)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_dir, text=True)
    return dict(fresh_install=fresh, python=str(python_path), repository=str(repo_dir),
                actual_oft_revision=head, dirty=dirty, requested_sources=source_config)


def save_runtime_manifest(output, oft_python, oft_repo, extra):
    output = Path(output)
    for label, python in (("parent", sys.executable), ("oft", str(oft_python))):
        # uv venvs do not necessarily have pip: inspect installed distributions directly.
        script = "import importlib.metadata as m,json; print(json.dumps([" \
                 "{'name':d.metadata['Name'],'version':d.version," \
                 "'direct_url':d.read_text('direct_url.json')} for d in m.distributions()]," \
                 "sort_keys=True,indent=2))"
        freeze = subprocess.check_output([python, "-c", script], text=True)
        (output / f"{label}_packages.json").write_text(freeze, encoding="utf-8")
    modules = {}
    for name in ("lerobot", "libero", "robosuite", "mujoco", "PIL", "numpy"):
        spec = importlib.util.find_spec(name)
        if spec is not None:
            info = dict(path=str(spec.origin), source_git=None)
            if spec.origin:
                for parent in Path(spec.origin).resolve().parents:
                    if (parent / ".git").exists():
                        result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=parent,
                                                text=True, capture_output=True)
                        if result.returncode == 0:
                            info["source_git"] = dict(root=str(parent), revision=result.stdout.strip())
                        break
            modules[name] = info
    report = dict(python=sys.version, executable=sys.executable, platform=sys.platform,
                  modules=modules, environment={key: os.environ.get(key) for key in
                  ("MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "CUDA_VISIBLE_DEVICES")},
                  oft_repository=str(oft_repo), **extra)
    (output / "runtime_manifest.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    return report

