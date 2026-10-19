from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, TextIO

import numpy as np
from numpy.typing import NDArray

from robometer_mppi.openvla.worker import (
    _PROTOCOL_PREFIX,
    OpenVLAOFTWorker,
    OpenVLARawPrediction,
    OpenVLAWorkerConfig,
)


@dataclass(frozen=True)
class OpenVLAActionChunk:
    """Raw OFT output plus the bounded eight-action chunk executable by LIBERO."""

    raw_actions: NDArray[np.float64]
    actions: NDArray[np.float64]
    inference_seconds: float

    def __post_init__(self) -> None:
        raw = np.asarray(self.raw_actions, dtype=np.float64)
        actions = np.asarray(self.actions, dtype=np.float64)
        if raw.shape != (8, 7) or actions.shape != raw.shape:
            raise ValueError("raw_actions and actions must both have shape (8, 7)")
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(actions)):
            raise ValueError("OpenVLA-OFT action arrays must contain only finite values")
        if self.inference_seconds < 0 or not np.isfinite(self.inference_seconds):
            raise ValueError("inference_seconds must be finite and non-negative")
        for name, value in (("raw_actions", raw), ("actions", actions)):
            value = value.copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)


class OpenVLAPolicy(Protocol):
    """Boundary used by the OpenVLA-OFT warm-start rollout."""

    def predict_action_chunk(
        self,
        agent_frame: NDArray[np.uint8],
        wrist_frame: NDArray[np.uint8],
        proprioception: NDArray[np.floating[Any]],
        task_description: str,
    ) -> OpenVLAActionChunk: ...


@dataclass(frozen=True)
class OpenVLASubprocessConfig:
    """Launch settings and LIBERO bounds for an isolated OpenVLA process."""

    python_executable: str
    working_directory: str
    action_low: NDArray[np.float64]
    action_high: NDArray[np.float64]
    worker: OpenVLAWorkerConfig = field(default_factory=OpenVLAWorkerConfig)
    startup_timeout_seconds: float = 1200.0
    request_timeout_seconds: float = 120.0
    echo_worker_output: bool = False

    def __post_init__(self) -> None:
        python_executable = self.python_executable.strip()
        working_directory = self.working_directory.strip()
        if not python_executable or not working_directory:
            raise ValueError("python_executable and working_directory must be non-empty paths")
        low = np.asarray(self.action_low, dtype=np.float64)
        high = np.asarray(self.action_high, dtype=np.float64)
        if low.shape != (7,) or high.shape != low.shape:
            raise ValueError("OpenVLA LIBERO action bounds must both have shape (7,)")
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)):
            raise ValueError("action bounds must contain only finite values")
        if np.any(low >= high):
            raise ValueError("every action_low entry must be smaller than action_high")
        for name, value in (
            ("startup_timeout_seconds", self.startup_timeout_seconds),
            ("request_timeout_seconds", self.request_timeout_seconds),
        ):
            if value <= 0 or not np.isfinite(value):
                raise ValueError(f"{name} must be finite and positive")
        low = low.copy()
        high = high.copy()
        low.setflags(write=False)
        high.setflags(write=False)
        object.__setattr__(self, "python_executable", python_executable)
        object.__setattr__(self, "working_directory", working_directory)
        object.__setattr__(self, "action_low", low)
        object.__setattr__(self, "action_high", high)


def convert_openvla_action_to_libero(
    raw_action: NDArray[np.floating[Any]],
    action_low: NDArray[np.floating[Any]],
    action_high: NDArray[np.floating[Any]],
) -> NDArray[np.float64]:
    """Apply the official binary gripper conversion and clip to LIBERO bounds."""

    action = np.asarray(raw_action, dtype=np.float64).copy()
    low = np.asarray(action_low, dtype=np.float64)
    high = np.asarray(action_high, dtype=np.float64)
    if action.ndim not in (1, 2) or action.shape[-1] != 7:
        raise ValueError("raw action must have shape (7,) or [chunk, 7]")
    if low.shape != (7,) or high.shape != low.shape:
        raise ValueError("LIBERO action bounds must both have shape (7,)")
    if not all(np.all(np.isfinite(value)) for value in (action, low, high)):
        raise ValueError("raw action and bounds must contain only finite values")
    # ``-sign(2 * g - 1)`` leaves the threshold value g == 0.5 at zero.
    # That is not an executable binary LIBERO gripper command and breaks the
    # frozen-gripper MPPI proposal invariant.  Make the tie deterministic by
    # assigning the threshold to the closing side of the OpenVLA plan.
    action[..., -1] = np.where(action[..., -1] < 0.5, 1.0, -1.0)
    return np.clip(action, low, high)


class SubprocessOpenVLAPolicy:
    """Keep OpenVLA alive in an isolated Python process between control steps."""

    def __init__(self, config: OpenVLASubprocessConfig) -> None:
        self.config = config
        self._process: subprocess.Popen[str] | None = None
        self._output_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._request_counter = 0
        self._lock = threading.RLock()
        self._recent_output: deque[str] = deque(maxlen=100)
        self._startup_metrics: dict[str, Any] = {}

    @property
    def is_open(self) -> bool:
        return self._process is not None and self._process.poll() is None

    @property
    def recent_output(self) -> tuple[str, ...]:
        return tuple(self._recent_output)

    @property
    def startup_metrics(self) -> dict[str, Any]:
        return dict(self._startup_metrics)

    def open(self) -> SubprocessOpenVLAPolicy:
        with self._lock:
            if self.is_open:
                return self
            python_path = Path(self.config.python_executable)
            working_directory = Path(self.config.working_directory)
            worker_script = Path(__file__).with_name("worker.py")
            if not python_path.is_file():
                raise FileNotFoundError(f"OpenVLA Python was not found: {python_path}")
            if not working_directory.is_dir():
                raise FileNotFoundError(
                    f"OpenVLA working directory was not found: {working_directory}"
                )
            command = [
                str(python_path),
                "-u",
                str(worker_script),
                "--model-path",
                self.config.worker.model_path,
                "--unnorm-key",
                self.config.worker.unnorm_key,
                "--device",
                self.config.worker.device,
                "--image-size",
                str(self.config.worker.image_size),
                "--action-chunk-size",
                str(self.config.worker.action_chunk_size),
            ]
            if not self.config.worker.center_crop:
                command.append("--no-center-crop")
            environment = os.environ.copy()
            environment["PYTHONUNBUFFERED"] = "1"
            environment["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
            environment.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            process = subprocess.Popen(
                command,
                cwd=working_directory,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._process = process
            self._output_queue = queue.Queue()
            self._reader_thread = threading.Thread(
                target=self._read_process_output,
                args=(process.stdout,),
                daemon=True,
                name="openvla-output-reader",
            )
            self._reader_thread.start()
            try:
                response = self._wait_for_response(
                    "startup",
                    timeout_seconds=self.config.startup_timeout_seconds,
                )
                self._require_status(response, "ready")
                worker_chunk_size = int(response.get("action_chunk_size", 0))
                if worker_chunk_size != self.config.worker.action_chunk_size:
                    raise RuntimeError(
                        "OpenVLA-OFT worker reported an unexpected action chunk size: "
                        f"{worker_chunk_size} != {self.config.worker.action_chunk_size}"
                    )
                self._startup_metrics = {
                    "load_seconds": float(response.get("load_seconds", 0.0)),
                    "action_chunk_size": worker_chunk_size,
                }
            except Exception:
                self.close()
                raise
            return self

    def predict_action_chunk(
        self,
        agent_frame: NDArray[np.uint8],
        wrist_frame: NDArray[np.uint8],
        proprioception: NDArray[np.floating[Any]],
        task_description: str,
    ) -> OpenVLAActionChunk:
        with self._lock:
            prepared_agent_frame = OpenVLAOFTWorker._validate_frame(
                agent_frame,
                "agent_frame",
            )
            prepared_wrist_frame = OpenVLAOFTWorker._validate_frame(
                wrist_frame,
                "wrist_frame",
            )
            prepared_proprioception = OpenVLAOFTWorker._validate_proprioception(
                proprioception
            )
            task = task_description.strip()
            if not task:
                raise ValueError("task_description must be a non-empty string")
            self.open()
            self._request_counter += 1
            request_id = str(self._request_counter)
            with tempfile.TemporaryDirectory(prefix="robometer_mppi_openvla_") as directory:
                temporary_path = Path(directory)
                input_path = temporary_path / "input.npz"
                output_path = temporary_path / "output.npz"
                np.savez(
                    input_path,
                    agent_frame=prepared_agent_frame,
                    wrist_frame=prepared_wrist_frame,
                    proprioception=prepared_proprioception,
                )
                self._send_request(
                    {
                        "request_id": request_id,
                        "command": "predict",
                        "input_path": str(input_path.resolve()),
                        "output_path": str(output_path.resolve()),
                        "task_description": task,
                    }
                )
                response = self._wait_for_response(
                    request_id,
                    timeout_seconds=self.config.request_timeout_seconds,
                )
                self._require_status(response, "prediction_complete")
                prediction = self._load_prediction_archive(output_path)
            actions = convert_openvla_action_to_libero(
                prediction.action_chunk,
                self.config.action_low,
                self.config.action_high,
            )
            return OpenVLAActionChunk(
                raw_actions=prediction.action_chunk,
                actions=actions,
                inference_seconds=prediction.inference_seconds,
            )

    def close(self) -> None:
        with self._lock:
            process = self._process
            if process is None:
                return
            if process.poll() is None and process.stdin is not None:
                try:
                    self._send_request({"request_id": "shutdown", "command": "shutdown"})
                    response = self._wait_for_response("shutdown", timeout_seconds=10.0)
                    self._require_status(response, "shutdown_complete")
                    process.wait(timeout=10.0)
                except (BrokenPipeError, RuntimeError, subprocess.TimeoutExpired, TimeoutError):
                    process.terminate()
                    try:
                        process.wait(timeout=10.0)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10.0)
            if process.stdin is not None:
                process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()
            self._process = None
            self._reader_thread = None
            self._startup_metrics = {}

    def __enter__(self) -> SubprocessOpenVLAPolicy:
        return self.open()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def _send_request(self, request: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.poll() is not None or process.stdin is None:
            raise RuntimeError("the OpenVLA subprocess is not running")
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()

    def _wait_for_response(
        self,
        request_id: str,
        *,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        deadline = perf_counter() + timeout_seconds
        while True:
            remaining = deadline - perf_counter()
            if remaining <= 0:
                raise TimeoutError(
                    f"timed out waiting for OpenVLA request {request_id}; "
                    f"recent output:\n{''.join(self._recent_output)}"
                )
            try:
                line = self._output_queue.get(timeout=remaining)
            except queue.Empty as error:
                raise TimeoutError(
                    f"timed out waiting for OpenVLA request {request_id}; "
                    f"recent output:\n{''.join(self._recent_output)}"
                ) from error
            if line is None:
                return_code = self._process.poll() if self._process is not None else None
                raise RuntimeError(
                    f"OpenVLA subprocess exited with code {return_code}; "
                    f"recent output:\n{''.join(self._recent_output)}"
                )
            if not line.startswith(_PROTOCOL_PREFIX):
                self._recent_output.append(line)
                continue
            response = json.loads(line[len(_PROTOCOL_PREFIX) :])
            response_id = str(response.get("request_id"))
            if response_id != request_id and self._is_stale_response(
                response_id,
                request_id,
            ):
                continue
            if response_id != request_id:
                raise RuntimeError(
                    "received an out-of-order OpenVLA response: "
                    f"{response.get('request_id')} != {request_id}"
                )
            if response.get("status") == "error":
                message = response.get("message", "unknown OpenVLA worker error")
                remote_traceback = response.get("traceback", "")
                raise RuntimeError(f"OpenVLA worker failed: {message}\n{remote_traceback}")
            return response

    @staticmethod
    def _is_stale_response(response_id: str, request_id: str) -> bool:
        """Recognize a completed request abandoned by a prior interruption."""

        return (
            response_id.isdecimal()
            and request_id.isdecimal()
            and int(response_id) < int(request_id)
        )

    def _read_process_output(self, stdout: TextIO | None) -> None:
        if stdout is None:
            self._output_queue.put(None)
            return
        for line in stdout:
            if self.config.echo_worker_output and not line.startswith(_PROTOCOL_PREFIX):
                print(line, end="", flush=True)
            self._output_queue.put(line)
        self._output_queue.put(None)

    @staticmethod
    def _require_status(response: dict[str, Any], expected_status: str) -> None:
        if response.get("status") != expected_status:
            raise RuntimeError(
                f"unexpected OpenVLA worker status: {response.get('status')!r}; "
                f"expected {expected_status!r}"
            )

    @staticmethod
    def _load_prediction_archive(output_path: Path) -> OpenVLARawPrediction:
        if not output_path.is_file():
            raise RuntimeError("OpenVLA worker did not create its prediction archive")
        with np.load(output_path, allow_pickle=False) as archive:
            action_chunk = archive["action_chunk"].copy()
            inference_seconds = float(archive["inference_seconds"].item())
        return OpenVLARawPrediction(
            action_chunk=action_chunk,
            inference_seconds=inference_seconds,
        )
