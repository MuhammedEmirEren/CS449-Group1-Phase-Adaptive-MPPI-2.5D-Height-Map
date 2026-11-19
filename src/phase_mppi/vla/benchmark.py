"""Colab-only factory for the existing frozen OFT subprocess; local MPPI does not import it."""

import atexit
import json
import os
import subprocess
from pathlib import Path


def make_policy():
    """Use a validated OFT child environment prepared by the recording notebook."""
    from huggingface_hub import snapshot_download
    from robometer_mppi.openvla.client import OpenVLASubprocessConfig, SubprocessOpenVLAPolicy
    from robometer_mppi.openvla.worker import OpenVLAWorkerConfig

    root = Path(__file__).resolve().parents[3]
    model = json.loads((root / "configs/vla/model.json").read_text(encoding="utf-8"))
    # Launch the venv entry point. Resolving its symlink can discard the venv's packages.
    child = Path(os.environ["CS449_OFT_PYTHON"]).absolute()
    if not child.is_file():
        raise FileNotFoundError(f"OpenVLA Python was not found: {child}")
    checkout = Path(os.environ["CS449_OFT_CHECKOUT"]).resolve(strict=True)
    oftrev = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain",
                                     "--untracked-files=no"], text=True).strip()
    if dirty:
        raise ValueError("the benchmark needs a clean OFT source checkout")
    # Use the same executable bounds as the recorded and tested LIBERO controller.
    from phase_mppi.evaluation.ledger import load_evaluation_config

    run_id = load_evaluation_config().nominal_run_id
    meta_path = root / "data/nominal" / run_id / "task00_init000_seed0/metadata.json"
    semantics = json.loads(meta_path.read_text(encoding="utf-8"))["action_metadata"]
    checkpoint = snapshot_download(repo_id=model["repo_id"], revision=model["revision"])
    policy = SubprocessOpenVLAPolicy(OpenVLASubprocessConfig(
        python_executable=str(child), working_directory=str(checkout), action_low=semantics["low"],
        action_high=semantics["high"], echo_worker_output=True,
        worker=OpenVLAWorkerConfig(model_path=checkpoint, unnorm_key=model["unnorm_key"]),
    )).open()
    atexit.register(policy.close)
    return policy, dict(model=model, oft_revision=oftrev, action_bounds={
        key: semantics[key] for key in ("low", "high")}, chunk_actions=8)
