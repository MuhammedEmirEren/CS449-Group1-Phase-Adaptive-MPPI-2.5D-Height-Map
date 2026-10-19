from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.typing import NDArray


class OpenVLADependencyError(RuntimeError):
    """Raised when the isolated OpenVLA-OFT inference runtime is unavailable."""


@dataclass(frozen=True)
class OpenVLAWorkerConfig:
    """Configuration for one persistent official OpenVLA-OFT model instance."""

    model_path: str = "moojink/openvla-7b-oft-finetuned-libero-object"
    unnorm_key: str = "libero_object_no_noops"
    device: str = "cuda:0"
    image_size: int = 224
    center_crop: bool = True
    action_chunk_size: int = 8

    def __post_init__(self) -> None:
        for name in ("model_path", "unnorm_key", "device"):
            value = getattr(self, name).strip()
            if not value:
                raise ValueError(f"{name} must be a non-empty string")
            object.__setattr__(self, name, value)
        if self.device not in {"cuda", "cuda:0"}:
            raise ValueError("the official OpenVLA-OFT worker currently supports cuda:0")
        if self.image_size != 224:
            raise ValueError("the official OpenVLA-OFT LIBERO policy requires image_size=224")
        if self.action_chunk_size != 8:
            raise ValueError("the official OpenVLA-OFT LIBERO checkpoint predicts 8-action chunks")


@dataclass(frozen=True)
class OpenVLARawPrediction:
    """One raw eight-action OpenVLA-OFT prediction and its model latency."""

    action_chunk: NDArray[np.float64]
    inference_seconds: float

    def __post_init__(self) -> None:
        action_chunk = np.asarray(self.action_chunk, dtype=np.float64)
        if action_chunk.shape != (8, 7):
            raise ValueError(
                f"OpenVLA-OFT action chunk must have shape (8, 7), got {action_chunk.shape}"
            )
        if not np.all(np.isfinite(action_chunk)):
            raise ValueError("OpenVLA-OFT action chunk must contain only finite values")
        if self.inference_seconds < 0 or not np.isfinite(self.inference_seconds):
            raise ValueError("inference_seconds must be finite and non-negative")
        action_chunk = action_chunk.copy()
        action_chunk.setflags(write=False)
        object.__setattr__(self, "action_chunk", action_chunk)


class OpenVLAOFTWorker:
    """Load the official OpenVLA-OFT policy and predict native action chunks."""

    def __init__(self, config: OpenVLAWorkerConfig | None = None) -> None:
        self.config = OpenVLAWorkerConfig() if config is None else config
        self._torch: Any | None = None
        self._vla: Any | None = None
        self._processor: Any | None = None
        self._action_head: Any | None = None
        self._proprio_projector: Any | None = None
        self._get_vla_action: Any | None = None
        self._load_seconds = 0.0

    @property
    def is_open(self) -> bool:
        return self._vla is not None

    @property
    def load_seconds(self) -> float:
        return self._load_seconds

    def open(self) -> OpenVLAOFTWorker:
        if self.is_open:
            return self
        load_started = perf_counter()
        try:
            import torch
            from experiments.robot.openvla_utils import (
                get_action_head,
                get_processor,
                get_proprio_projector,
                get_vla,
                get_vla_action,
            )
            from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM
        except (ImportError, ModuleNotFoundError) as error:
            raise OpenVLADependencyError(
                "OpenVLA-OFT dependencies are unavailable. Run this worker from an "
                "isolated environment with the official openvla-oft repository installed."
            ) from error

        if not torch.cuda.is_available():
            raise OpenVLADependencyError("OpenVLA-OFT requires a CUDA GPU")
        if NUM_ACTIONS_CHUNK != self.config.action_chunk_size:
            raise RuntimeError(
                "OpenVLA-OFT repository chunk size does not match this experiment: "
                f"{NUM_ACTIONS_CHUNK} != {self.config.action_chunk_size}"
            )
        if PROPRIO_DIM != 8:
            raise RuntimeError(f"OpenVLA-OFT LIBERO proprioception must be 8-D, got {PROPRIO_DIM}")
        torch.cuda.set_device(0)

        official_config = SimpleNamespace(
            pretrained_checkpoint=self.config.model_path,
            use_l1_regression=True,
            use_diffusion=False,
            use_film=False,
            num_images_in_input=2,
            use_proprio=True,
            load_in_8bit=False,
            load_in_4bit=False,
            center_crop=self.config.center_crop,
            lora_rank=32,
            unnorm_key=self.config.unnorm_key,
            num_diffusion_steps_train=50,
            num_diffusion_steps_inference=50,
        )
        vla = get_vla(official_config)
        if self.config.unnorm_key not in vla.norm_stats:
            available_keys = sorted(vla.norm_stats)
            raise KeyError(
                f"OpenVLA-OFT un-normalization key {self.config.unnorm_key!r} is absent; "
                f"available keys: {available_keys}"
            )
        processor = get_processor(official_config)
        action_head = get_action_head(official_config, llm_dim=vla.llm_dim)
        proprio_projector = get_proprio_projector(
            official_config,
            llm_dim=vla.llm_dim,
            proprio_dim=PROPRIO_DIM,
        )
        torch.cuda.synchronize(0)

        self._torch = torch
        self._vla = vla
        self._processor = processor
        self._action_head = action_head
        self._proprio_projector = proprio_projector
        self._get_vla_action = get_vla_action
        self._load_seconds = perf_counter() - load_started
        return self

    def predict(
        self,
        agent_frame: NDArray[np.uint8],
        wrist_frame: NDArray[np.uint8],
        proprioception: NDArray[np.floating[Any]],
        task_description: str,
    ) -> OpenVLARawPrediction:
        """Predict one native [8, 7] OFT action chunk from one LIBERO observation."""

        agent = self._validate_frame(agent_frame, "agent_frame")
        wrist = self._validate_frame(wrist_frame, "wrist_frame")
        proprio = self._validate_proprioception(proprioception)
        task = task_description.strip()
        if not task:
            raise ValueError("task_description must be a non-empty string")
        self.open()

        torch = self._require_runtime_value(self._torch, "torch")
        vla = self._require_runtime_value(self._vla, "VLA")
        processor = self._require_runtime_value(self._processor, "processor")
        action_head = self._require_runtime_value(self._action_head, "action head")
        proprio_projector = self._require_runtime_value(
            self._proprio_projector,
            "proprio projector",
        )
        get_vla_action = self._require_runtime_value(self._get_vla_action, "inference function")
        official_config = SimpleNamespace(
            center_crop=self.config.center_crop,
            num_images_in_input=2,
            use_proprio=True,
            unnorm_key=self.config.unnorm_key,
        )
        observation = {
            "full_image": agent,
            "wrist_image": wrist,
            "state": proprio,
        }

        torch.cuda.synchronize(0)
        inference_started = perf_counter()
        actions = get_vla_action(
            official_config,
            vla,
            processor,
            observation,
            task,
            action_head=action_head,
            proprio_projector=proprio_projector,
            noisy_action_projector=None,
            use_film=False,
        )
        torch.cuda.synchronize(0)
        return OpenVLARawPrediction(
            action_chunk=np.asarray(actions, dtype=np.float64),
            inference_seconds=perf_counter() - inference_started,
        )

    def close(self) -> None:
        torch = self._torch
        self._torch = None
        self._vla = None
        self._processor = None
        self._action_head = None
        self._proprio_projector = None
        self._get_vla_action = None
        self._load_seconds = 0.0
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> OpenVLAOFTWorker:
        return self.open()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    @staticmethod
    def _validate_frame(frame: NDArray[np.uint8], name: str = "frame") -> NDArray[np.uint8]:
        value = np.asarray(frame)
        if value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError(f"{name} must have shape [height, width, 3], got {value.shape}")
        if value.dtype != np.uint8:
            raise ValueError(f"{name} must use uint8 pixels, got {value.dtype}")
        return np.ascontiguousarray(value)

    @staticmethod
    def _validate_proprioception(
        proprioception: NDArray[np.floating[Any]],
    ) -> NDArray[np.float64]:
        value = np.asarray(proprioception, dtype=np.float64)
        if value.shape != (8,):
            raise ValueError(f"proprioception must have shape (8,), got {value.shape}")
        if not np.all(np.isfinite(value)):
            raise ValueError("proprioception must contain only finite values")
        return value.copy()

    @staticmethod
    def _require_runtime_value(value: Any | None, name: str) -> Any:
        if value is None:
            raise RuntimeError(f"OpenVLA-OFT {name} is unavailable; call open() first")
        return value


_PROTOCOL_PREFIX = "ROBOMETER_MPPI_OPENVLA_RESPONSE "


def _emit_worker_response(payload: dict[str, Any]) -> None:
    print(_PROTOCOL_PREFIX + json.dumps(payload), flush=True)


def _run_worker_process(arguments: Sequence[str] | None = None) -> int:
    """Run the persistent worker inside the isolated OpenVLA-OFT environment."""

    parser = argparse.ArgumentParser(description="Persistent official OpenVLA-OFT worker")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--unnorm-key", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--action-chunk-size", type=int, default=8)
    parser.add_argument("--no-center-crop", action="store_true")
    parsed = parser.parse_args(arguments)
    worker = OpenVLAOFTWorker(
        OpenVLAWorkerConfig(
            model_path=parsed.model_path,
            unnorm_key=parsed.unnorm_key,
            device=parsed.device,
            image_size=parsed.image_size,
            center_crop=not parsed.no_center_crop,
            action_chunk_size=parsed.action_chunk_size,
        )
    )
    try:
        worker.open()
    except Exception as error:
        _emit_worker_response(
            {
                "request_id": "startup",
                "status": "error",
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
        )
        return 1

    _emit_worker_response(
        {
            "request_id": "startup",
            "status": "ready",
            "load_seconds": worker.load_seconds,
            "action_chunk_size": worker.config.action_chunk_size,
        }
    )
    try:
        for request_line in sys.stdin:
            request_line = request_line.strip()
            if not request_line:
                continue
            request_id = "unknown"
            try:
                request = json.loads(request_line)
                request_id = str(request.get("request_id", "unknown"))
                command = request.get("command")
                if command == "shutdown":
                    _emit_worker_response(
                        {"request_id": request_id, "status": "shutdown_complete"}
                    )
                    return 0
                if command != "predict":
                    raise ValueError(f"unsupported worker command: {command!r}")

                input_path = Path(request["input_path"])
                output_path = Path(request["output_path"])
                with np.load(input_path, allow_pickle=False) as archive:
                    agent_frame = archive["agent_frame"].copy()
                    wrist_frame = archive["wrist_frame"].copy()
                    proprioception = archive["proprioception"].copy()
                prediction = worker.predict(
                    agent_frame,
                    wrist_frame,
                    proprioception,
                    str(request["task_description"]),
                )
                np.savez(
                    output_path,
                    action_chunk=prediction.action_chunk,
                    inference_seconds=np.asarray(prediction.inference_seconds),
                )
                _emit_worker_response(
                    {"request_id": request_id, "status": "prediction_complete"}
                )
            except Exception as error:
                _emit_worker_response(
                    {
                        "request_id": request_id,
                        "status": "error",
                        "message": str(error),
                        "traceback": traceback.format_exc(),
                    }
                )
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_worker_process())
