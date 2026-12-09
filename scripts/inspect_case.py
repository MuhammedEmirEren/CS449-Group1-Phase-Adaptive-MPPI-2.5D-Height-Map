"""Inspect one LIBERO case interactively, or run the same recording from the CLI."""

import argparse
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]

from evaluation_campaign import (  # noqa: E402
    ADAPTIVE_RERUN_METHOD, COLD_START_METHOD, FINAL_COMPARISON, FULL_SPACE_GROUP, GROUPS,
    LARGE_SHIFT_CONFIG, LARGE_SHIFT_GROUPS, REFERENCE_FREE_METHOD, RERUN_GROUP,
    EvaluationCampaign, FullSpaceCampaign, LargeShiftCampaign,
)
from run_full_space_baseline_rerun import DEFAULT_ROOT as ADAPTIVE_RERUN_ROOT  # noqa: E402
from run_full_space_baseline_rerun import (  # noqa: E402
    COLD_START_ROOT, REFERENCE_FREE_ROOT, ColdStartRerun, PhaseAdaptiveRerun, ReferenceFreeRerun,
)
from selective_evaluation_campaign import SelectiveEvaluationCampaign  # noqa: E402
from gemini_evaluation_campaign import GROUPS as GEMINI_GROUPS, METHOD as GEMINI_METHOD, GeminiCampaign  # noqa: E402
from cost_ablation_campaign import EXPERIMENTS as COST_ABLATIONS, CostAblationCampaign  # noqa: E402
from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.controllers.config import TUNABLE_PHASES, load_config, with_run_settings  # noqa: E402
from phase_mppi.controllers.simulator import MAX_CPU_WORKERS  # noqa: E402
from phase_mppi.evaluation.inspection import (  # noqa: E402
    METHODS, STOP_REQUEST, inspect_case, process_start, save_json,
)
from phase_mppi.evaluation.ledger import VariantManifest, load_evaluation_config  # noqa: E402
from phase_mppi.phases.contracts import plain  # noqa: E402

WEB = Path(__file__).with_name("inspector")
RUN_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}")
ACTIVE_STATES = {"queued", "running", "rendering", "stopping"}
EVALUATION_GROUP = "|".join(map(re.escape, (*GROUPS, RERUN_GROUP, *LARGE_SHIFT_GROUPS,
                                          "selective", FULL_SPACE_GROUP, *COST_ABLATIONS, *GEMINI_GROUPS)))
CAMPAIGN_NAMES = "|".join(map(re.escape, ("large-shifts", "selective", FULL_SPACE_GROUP, *COST_ABLATIONS, *GEMINI_GROUPS)))
CASE_METHODS = "|".join(map(re.escape, (
    "fresh_vla", "nominal_replay", "phase_adaptive_mppi", "selective_phase_adaptive_mppi", "full_space_mppi",
    GEMINI_METHOD, ADAPTIVE_RERUN_METHOD, COLD_START_METHOD, REFERENCE_FREE_METHOD,
    *(spec.method for spec in COST_ABLATIONS.values()))))
FULL_SPACE_RERUN_ARTIFACT = re.compile(
    r"/api/evaluation/full-space/(rerun|cold-start|reference-free)/(log|comparison\.json|ledger\.csv)"
)


def catalog(large_shifts=None):
    config = load_evaluation_config()
    manifest = VariantManifest(config.variant_manifest)
    directory = REPO / "data/manifests" / config.nominal_run_id
    refs = json.loads((directory / "reference_index.json").read_bytes())["references"]
    references = {CaseKey(**entry["case"]): entry["validation_status"] for entry in refs}
    instructions = {}
    for entry in refs:
        task_id = entry["case"]["task_id"]
        if task_id not in instructions:
            metadata = REPO / entry["episode_path"] / "metadata.json"
            if metadata.is_file():
                instructions[task_id] = json.loads(metadata.read_bytes()).get("instruction", "")
    profiles = json.loads((REPO / "configs/phases/fsm.json").read_bytes())["task_overrides"]
    manifests = [(manifest, False)]
    if large_shifts is not None:
        manifests.append((large_shifts, True))
    return dict(manifest=manifest.name, cap=config.episode_cap, instructions=instructions, cases=[
        dict(**case.to_dict(), status=source.row(case)["status"], reasons=source.row(case)["reasons"],
             reference=references.get(CaseKey(case.task_id, case.init_state_idx, case.seed), "missing"),
             supported=profiles[str(case.task_id)]["task_profile"]["value"]["supported"], large_shift=large)
        for source, large in manifests for case in source.cases()])


class InspectorServer(ThreadingHTTPServer):
    def __init__(self, address, output, config_path, camera_free_worker, *,
                 reuse_snapshot_decoding=False, cache_table_layer=False):
        super().__init__(address, InspectorHandler)
        self.output = output
        self.config_path = config_path.resolve() if config_path is not None else None
        self.camera_free_worker = camera_free_worker
        self.reuse_snapshot_decoding = reuse_snapshot_decoding
        self.cache_table_layer = cache_table_layer
        self.lock = Lock()
        self.active = None
        self.evaluation = EvaluationCampaign()
        self.large_shifts = LargeShiftCampaign()
        self.selective = SelectiveEvaluationCampaign()
        self.full_space_reruns = {
            "rerun": PhaseAdaptiveRerun(ADAPTIVE_RERUN_ROOT),
            "cold-start": ColdStartRerun(COLD_START_ROOT),
            "reference-free": ReferenceFreeRerun(REFERENCE_FREE_ROOT),
        }
        self.full_space = FullSpaceCampaign(timing_rerun=self.full_space_reruns["rerun"],
                                           cold_start=self.full_space_reruns["cold-start"],
                                           reference_free=self.full_space_reruns["reference-free"])
        self.cost_ablations = {name: CostAblationCampaign(name) for name in COST_ABLATIONS}
        self.campaigns = {"standard": self.evaluation, "large-shifts": self.large_shifts,
                          "selective": self.selective, FULL_SPACE_GROUP: self.full_space,
                          **self.cost_ablations, **{g: GeminiCampaign(g) for g in GEMINI_GROUPS}}
        self.evaluation_worker = None
        self.worker_campaign = None
        self.evaluation_clip = None
        self.catalog = catalog(self.large_shifts.manifest)
        controller = load_config(self.config_path)
        effective_phases = {phase: controller.for_phase(phase) for phase in TUNABLE_PHASES}
        self.catalog["run_controls"] = True
        self.catalog["deferred_video"] = True
        self.catalog["mppi_defaults"] = dict(samples=controller.samples, horizon=controller.horizon,
            rollout_workers=1, max_rollout_workers=MAX_CPU_WORKERS, tuning=dict(
                multi_phase=True,
                temperature=controller.temperature, noise_std=controller.noise_std,
                seed=controller.seed, costs=plain(controller.costs), phases={
                    phase: dict(temperature=settings.temperature, noise_std=settings.noise_std)
                    for phase, settings in effective_phases.items()
                }))
        self.cases = {(c["task_id"], c["init_state_idx"], c["seed"], c["variant_id"]): c
                      for c in self.catalog["cases"]}

    def start_run(self, payload):
        if "profile" in payload:
            raise ValueError("Refresh the inspector to use its current controller settings.")
        case = CaseKey(payload["task"], payload["init"], payload["seed"], payload["variant"])
        selected = self.cases.get((case.task_id, case.init_state_idx, case.seed, case.variant_id))
        if not selected or selected["status"] != "valid":
            raise ValueError("Choose a valid case from the frozen manifest.")
        mode = payload["mode"]
        if mode not in METHODS:
            raise ValueError("Choose one of the listed methods.")
        if selected["reference"] == "provisional" and payload.get("provisional") is not True:
            raise ValueError("Enable the provisional reference explicitly for this case.")
        if selected["reference"] not in ("provisional", "verified"):
            raise ValueError("The selected case has no usable nominal reference.")
        limit = payload["limit"]
        if type(limit) is not int or not 1 <= limit <= self.catalog["cap"]:
            raise ValueError(f"Step limit must be between 1 and {self.catalog['cap']}.")
        samples, horizon = payload.get("samples"), payload.get("horizon")
        for label, value in (("Samples (K)", samples), ("Horizon (H)", horizon)):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{label} must be a positive integer.")
        rollout_workers = payload.get("rollout_workers", 1)
        if type(rollout_workers) is not int or not 1 <= rollout_workers <= MAX_CPU_WORKERS:
            raise ValueError(f"CPU workers must be an integer from 1 to {MAX_CPU_WORKERS}.")
        tuning = payload.get("tuning")
        defer_video = payload.get("defer_video", False)
        if type(defer_video) is not bool:
            raise ValueError("Choose whether to render video after MPPI planning.")
        if tuning is not None:
            with_run_settings(load_config(self.config_path), samples=samples, horizon=horizon, tuning=tuning)
        with self.lock:
            if self.evaluation_active():
                raise RuntimeError("Pause the evaluation and wait for the current case to finish.")
            if self.evaluation_clip_active():
                raise RuntimeError("Wait for the requested evaluation clip to finish.")
            if self.active is not None and self.active[1].poll() is None:
                raise RuntimeError("An inspection is already running on this server.")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            directory = self.output / run_id
            directory.mkdir()
            save_json(directory / "status.json", dict(state="queued", case=case.to_dict(),
                                                       mode=mode, limit=limit, stop_supported=True))
            command = [sys.executable, str(Path(__file__).resolve()), "--task", str(case.task_id),
                       "--init", str(case.init_state_idx), "--seed", str(case.seed),
                       "--variant", case.variant_id, "--mode", mode, "--limit", str(limit),
                       "--output", str(directory), "--existing-output"]
            if selected["large_shift"]:
                command.extend(["--evaluation-config", str(LARGE_SHIFT_CONFIG)])
            if self.config_path is not None:
                command.extend(["--mppi-config", str(self.config_path)])
            if samples is not None:
                command.extend(["--samples", str(samples)])
            if horizon is not None:
                command.extend(["--horizon", str(horizon)])
            if tuning:
                command.extend(["--mppi-tuning", json.dumps(tuning, allow_nan=False)])
            command.extend(["--rollout-workers", str(rollout_workers)])
            if payload.get("provisional") is True:
                command.append("--allow-provisional")
            if self.camera_free_worker:
                command.append("--camera-free-worker")
            if self.reuse_snapshot_decoding:
                command.append("--reuse-snapshot-decoding")
            if self.cache_table_layer:
                command.append("--cache-table-layer")
            if defer_video:
                command.append("--defer-video")
            with (directory / "run.log").open("wb") as log:
                process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=os.name == "posix")
            self.active = run_id, process
            Thread(target=self.finish_recording, args=(directory, process), daemon=True).start()
        return run_id

    def campaign(self, name):
        try:
            return self.campaigns[name]
        except KeyError as error:
            raise ValueError("Unknown evaluation campaign.") from error

    def case_campaign(self, group):
        if group in GEMINI_GROUPS:
            return self.campaign(group)
        if group == "selective":
            return self.selective
        if group == FULL_SPACE_GROUP:
            return self.full_space
        if group in self.cost_ablations:
            return self.cost_ablations[group]
        return self.large_shifts if group in LARGE_SHIFT_GROUPS else self.evaluation

    def worker_active(self):
        return self.evaluation_worker is not None and self.evaluation_worker.poll() is None

    def full_space_rerun_active(self):
        return any(rerun.running() for rerun in self.full_space_reruns.values())

    def evaluation_active(self):
        return (self.worker_active() or self.full_space_rerun_active()
                or any(campaign.running() for campaign in self.campaigns.values()))

    def evaluation_status(self, name="standard"):
        campaign = self.campaign(name)
        snapshot = campaign.status()
        if self.worker_active() and self.worker_campaign is campaign and snapshot["can_run"]:
            snapshot.update(state="running", can_run=False)
        if ((self.worker_active() and self.worker_campaign is not campaign)
                or any(other.running() for other in self.campaigns.values() if other is not campaign)):
            snapshot.update(can_run=False, other_active=True)
        if self.full_space_rerun_active():
            snapshot["can_run"] = False
            if campaign is not self.full_space:
                snapshot["other_active"] = True
        clip = self.evaluation_clip
        if clip is not None:
            group, name, method, directory, process = clip
            code = process.poll()
            job = dict(group=group, name=name, method=method,
                       state="rendering" if code is None else "complete" if code == 0 else "error")
            if code is None:
                snapshot["can_run"] = False
            elif code:
                job["error"] = self.exit_message(code)
                with suppress(OSError, ValueError, KeyError):
                    errors = json.loads((directory / "video_errors.json").read_bytes())
                    if errors:
                        job["error"] = errors[-1]["error"]
            snapshot["video_job"] = job
        return snapshot

    def evaluation_clip_active(self):
        return self.evaluation_clip is not None and self.evaluation_clip[-1].poll() is None

    def start_evaluation_clip(self, payload):
        group, name, method = payload["group"], payload["case"], payload["method"]
        with self.lock:
            if self.evaluation_active():
                raise RuntimeError("Pause the evaluation and wait for the current case to finish.")
            if self.evaluation_clip_active() or (self.active and self.active[1].poll() is None):
                raise RuntimeError("Wait for the current recording to finish.")
            campaign = self.case_campaign(group)
            directory = campaign.video_source(group, name, method)
            if campaign.case_artifact(group, name, method, "video").is_file():
                return
            command = [sys.executable, "-u", str(Path(__file__).with_name("render_benchmark_videos.py")),
                       str(directory), "--method", method]
            with (directory / "video-render.log").open("wb") as log:
                process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=os.name == "posix")
            self.evaluation_clip = group, name, method, directory, process

    def start_evaluation(self, name="standard"):
        with self.lock:
            if self.active is not None and self.active[1].poll() is None:
                raise RuntimeError("Wait for the current trajectory recording to finish.")
            if self.evaluation_active():
                raise RuntimeError("An evaluation is already running.")
            if self.evaluation_clip_active():
                raise RuntimeError("Wait for the requested evaluation clip to finish.")
            campaign = self.campaign(name)
            snapshot = campaign.status()
            if not snapshot["can_run"]:
                error = next((group["input_error"] for group in snapshot["groups"]
                              if group.get("input_error")), "The evaluation is already complete.")
                raise RuntimeError(error)
            campaign.pause_path.unlink(missing_ok=True)
            campaign.control.mkdir(parents=True, exist_ok=True)
            script = ("selective_evaluation_campaign.py" if campaign is self.selective
                      else "gemini_evaluation_campaign.py" if name in GEMINI_GROUPS
                      else "cost_ablation_campaign.py" if name in self.cost_ablations
                      else "evaluation_campaign.py")
            command = [sys.executable, "-u", str(Path(__file__).with_name(script))]
            if campaign is self.selective:
                command.append("--run")
            if name in GEMINI_GROUPS:
                command.extend([name, "--run"])
            if campaign is self.large_shifts:
                command.append("--large-shifts")
            elif campaign is self.full_space:
                command.append("--full-space")
            elif name in self.cost_ablations:
                command.extend(["--experiment", name])
            with (campaign.control / "worker.log").open("ab") as log:
                self.evaluation_worker = subprocess.Popen(
                    command,
                    cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=os.name == "posix",
                )
                self.worker_campaign = campaign

    def pause_evaluation(self, name="standard"):
        with self.lock:
            campaign = self.campaign(name)
            if not ((self.worker_active() and self.worker_campaign is campaign) or campaign.running()):
                raise RuntimeError("The evaluation is not running.")
            campaign.pause_path.touch()

    @staticmethod
    def stop_recording(process):
        if os.name == "posix":
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
        elif process.poll() is None:
            process.terminate()

    @staticmethod
    def exit_message(code):
        if code == -getattr(signal, "SIGKILL", 9):
            return "The operating system killed the recording. Try fewer CPU workers or wait for other runs to finish."
        return f"The recording process exited (code {code}). See the run log."

    def finish_recording(self, directory, process):
        code = process.wait()
        self.stop_recording(process)
        path = directory / "status.json"
        with self.lock, suppress(FileNotFoundError):
            data = json.loads(path.read_bytes())
            if data["state"] in ACTIVE_STATES:
                data.update(state="error", error=self.exit_message(code))
                save_json(path, data)

    def run_directory(self, run_id):
        if not RUN_ID.fullmatch(run_id):
            raise FileNotFoundError("Recording not found.")
        root = self.output.resolve()
        directory = root / run_id
        status = directory / "status.json"
        if directory.resolve() != directory or status.is_symlink() or not status.is_file():
            raise FileNotFoundError("Recording not found.")
        return directory

    def status(self, run_id):
        directory = self.run_directory(run_id)
        data = json.loads((directory / "status.json").read_bytes())
        data["has_log"] = (directory / "run.log").is_file()
        active = self.active
        if data["state"] in ACTIVE_STATES:
            if active and active[0] == run_id:
                code = active[1].poll()
                if code is not None:
                    data.update(state="error", error=self.exit_message(code))
            elif data.get("process_start") and data["process_start"] != process_start(data["pid"]):
                data.update(state="interrupted", error="The recording process has stopped.")
        if data["state"] in ("queued", "running") and (directory / STOP_REQUEST).is_file():
            data["state"] = "stopping"
        data["can_stop"] = bool(data.get("stop_supported") and data["state"] in ("queued", "running"))
        return data

    def request_stop(self, run_id):
        with self.lock:
            data = self.status(run_id)
            if data["state"] == "stopping":
                return
            if not data["can_stop"]:
                raise RuntimeError("This recording can no longer be stopped.")
            with suppress(FileExistsError):
                (self.run_directory(run_id) / STOP_REQUEST).touch(exist_ok=False)

    def delete_recording(self, run_id):
        with self.lock:
            if self.status(run_id)["state"] in ACTIVE_STATES:
                raise RuntimeError("Stop the recording and wait for it to finish saving before deleting it.")
            shutil.rmtree(self.run_directory(run_id))


class InspectorHandler(BaseHTTPRequestHandler):
    def _local_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def _json(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path):
        try:
            stream = path.open("rb")
        except (FileNotFoundError, IsADirectoryError):
            self.send_error(404)
            return
        with stream:
            size = path.stat().st_size
            start, stop = 0, size
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
                if match:
                    first, last = match.groups()
                    if first:
                        start = int(first)
                        stop = min(size, int(last)+1) if last else size
                    elif last:
                        start = max(0, size-int(last))
                if not match or not start < stop:
                    self.send_error(416)
                    return
            self.send_response(206 if header else 200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(stop-start))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if header:
                self.send_header("Content-Range", f"bytes {start}-{stop-1}/{size}")
            self.end_headers()
            stream.seek(start)
            try:
                while start < stop:
                    chunk = stream.read(min(stop-start, 65536))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    start += len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self):
        if not self._local_host():
            self.send_error(403)
            return
        path = unquote(urlsplit(self.path).path)
        if path in ("/", "/app.js", "/evaluation.js", "/style.css"):
            self._file(WEB / (path[1:] or "index.html"))
        elif evaluation := re.fullmatch(rf"/api/evaluation(?:/({CAMPAIGN_NAMES}))?(/log)?", path):
            name = evaluation[1] or "standard"
            if evaluation[2]:
                self._file(self.server.campaign(name).log_path)
            else:
                self._json(self.server.evaluation_status(name))
        elif rerun := FULL_SPACE_RERUN_ARTIFACT.fullmatch(path):
            campaign = self.server.full_space_reruns[rerun[1]]
            if rerun[2] == "log":
                self._file(campaign.log_path)
            else:
                self._file(campaign.results_folder(FULL_SPACE_GROUP) / rerun[2])
        elif case := re.fullmatch(
                rf"/api/evaluation/case/({EVALUATION_GROUP})/([a-zA-Z0-9_+.-]+)"
                rf"(?:/({CASE_METHODS})/(trace|video))?", path):
            group, name, method, kind = case.groups()
            campaign = self.server.case_campaign(group)
            try:
                if method is None:
                    self._json(campaign.case_details(group, name))
                else:
                    self._file(campaign.case_artifact(group, name, method, kind))
            except FileNotFoundError:
                self.send_error(404)
            except (OSError, ValueError, KeyError) as error:
                self._json({"error": str(error)}, 500)
        elif artifact := re.fullmatch(
                rf"/api/evaluation/({EVALUATION_GROUP})/(comparison\.json|ledger\.csv|examples\.json)", path):
            campaign = self.server.case_campaign(artifact[1])
            directory = (campaign.published_comparison()
                         if campaign is self.server.large_shifts and artifact[1] == "large-shifts" else None)
            if directory is None:
                if hasattr(campaign, "comparison_folder"):
                    directory = campaign.comparison_folder(artifact[1])
                else:
                    directory = campaign.results_folder(artifact[1])
                    if campaign is not self.server.selective:
                        directory /= "comparison"
            self._file(directory / artifact[2])
        elif artifact := re.fullmatch(r"/api/evaluation/init0/final/(comparison\.json|ledger\.csv|examples\.json)", path):
            self._file(self.server.evaluation.results_folder("init0") / FINAL_COMPARISON / artifact[1])
        elif path == "/api/catalog":
            self._json(self.server.catalog)
        elif path == "/api/runs":
            runs = []
            for directory in sorted(self.server.output.iterdir(), reverse=True):
                with suppress(FileNotFoundError):
                    item = self.server.status(directory.name)
                    runs.append(dict(id=directory.name, case=item["case"], state=item["state"]))
            self._json(runs)
        elif path.startswith("/api/run/") and RUN_ID.fullmatch(path.split("/")[-1]):
            try:
                self._json(self.server.status(path.split("/")[-1]))
            except FileNotFoundError:
                self.send_error(404)
        elif path.startswith("/files/"):
            parts = path.split("/")[2:]
            if len(parts) >= 2 and RUN_ID.fullmatch(parts[0]) and all(
                    re.fullmatch(r"[a-zA-Z0-9_.-]+", part) and part not in (".", "..") for part in parts):
                try:
                    root = self.server.run_directory(parts[0])
                except FileNotFoundError:
                    self.send_error(404)
                    return
                artifact = root.joinpath(*parts[1:]).resolve()
                if artifact.is_relative_to(root.resolve()) and artifact.suffix in (
                        ".json", ".mp4", ".png", ".npz", ".log"):
                    self._file(artifact)
                    return
            self.send_error(404)
        else:
            self.send_error(404)

    def _allow_mutation(self):
        origin = self.headers.get("Origin")
        expected = f"http://{self.headers.get('Host')}"
        if (self._local_host() and self.headers.get_content_type() == "application/json"
                and (origin is None or origin == expected)):
            return True
        self.send_error(403)
        return False

    def do_POST(self):
        if not self._allow_mutation():
            return
        stop = re.fullmatch(r"/api/run/([^/]+)/stop", urlsplit(self.path).path)
        if self.path not in ("/api/run", "/api/evaluation/start", "/api/evaluation/pause",
                             "/api/evaluation/video") and not stop:
            self.send_error(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(size))
            if self.path == "/api/evaluation/start":
                self.server.start_evaluation(payload.get("campaign", "standard"))
                self._json(dict(state="starting"), 202)
            elif self.path == "/api/evaluation/pause":
                self.server.pause_evaluation(payload.get("campaign", "standard"))
                self._json(dict(state="pausing"), 202)
            elif self.path == "/api/evaluation/video":
                self.server.start_evaluation_clip(payload)
                self._json(dict(state="rendering"), 202)
            elif stop:
                self.server.request_stop(stop[1])
                self._json(dict(id=stop[1]), 202)
            else:
                self._json(dict(id=self.server.start_run(payload)), 202)
        except FileNotFoundError as error:
            self._json(dict(error=str(error)), 404)
        except (KeyError, TypeError, ValueError) as error:
            self._json(dict(error=str(error)), 400)
        except RuntimeError as error:
            self._json(dict(error=str(error)), 409)
        except OSError as error:
            self._json(dict(error=str(error)), 500)

    def do_DELETE(self):
        if not self._allow_mutation():
            return
        match = re.fullmatch(r"/api/run/([^/]+)", urlsplit(self.path).path)
        if not match:
            self.send_error(404)
            return
        try:
            self.server.delete_recording(match[1])
            self._json(dict(id=match[1]))
        except FileNotFoundError as error:
            self._json(dict(error=str(error)), 404)
        except RuntimeError as error:
            self._json(dict(error=str(error)), 409)
        except OSError as error:
            self._json(dict(error=f"Could not delete recording: {error}"), 500)

    def log_message(self, format, *args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--task", type=int)
    parser.add_argument("--init", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", default="nominal")
    parser.add_argument("--mode", choices=METHODS, default="compare")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mppi-config", type=Path)
    parser.add_argument("--gate-config", type=Path, help="detector settings for --mode selective")
    parser.add_argument("--evaluation-config", type=Path, help="case manifest protocol for one CLI recording")
    parser.add_argument("--mppi-tuning", type=json.loads, help="JSON overrides for temperature, noise, seed, and costs")
    parser.add_argument("--defer-video", action="store_true", help="render MPPI video after planning")
    parser.add_argument("--samples", type=int, help="MPPI candidate count for all phases")
    parser.add_argument("--horizon", type=int, help="MPPI planning horizon for all phases")
    parser.add_argument("--rollout-workers", type=int, choices=range(1, MAX_CPU_WORKERS + 1),
                        default=1, help="private CPU simulators for MPPI rollouts")
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--camera-free-worker", action="store_true")
    parser.add_argument("--reuse-snapshot-decoding", action=argparse.BooleanOptionalAction,
                        default=False, help="reuse decoded arrays within each camera-free worker batch")
    parser.add_argument("--cache-table-layer", action=argparse.BooleanOptionalAction,
                        default=False, help="reuse the table raster when its exact geometry matches")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/inspection")
    parser.add_argument("--existing-output", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.gate_config is not None and (args.task is None or args.mode != "selective"):
        parser.error("--gate-config requires --task and --mode selective")
    if args.task is not None:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if any(value is not None and value < 1 for value in (args.samples, args.horizon)):
            parser.error("--samples and --horizon must be positive")
        if args.mppi_tuning is not None:
            try:
                with_run_settings(load_config(args.mppi_config), tuning=args.mppi_tuning)
            except ValueError as error:
                parser.error(str(error))
        if args.existing_output:
            if not (output / "status.json").is_file():
                parser.error("worker output must be initialized")
        elif args.output == REPO / "outputs/inspection":
            output = output / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        output.mkdir(parents=True, exist_ok=args.existing_output)
        case = CaseKey(args.task, args.init, args.seed, args.variant)
        print(f"Inspection output: {output}", flush=True)
        inspect_case(case, output, mode=args.mode, allow_provisional=args.allow_provisional,
                     limit=args.limit, config_path=args.mppi_config, samples=args.samples, horizon=args.horizon,
                     rollout_workers=args.rollout_workers, camera_free_worker=args.camera_free_worker,
                     tuning=args.mppi_tuning, defer_video=args.defer_video,
                     reuse_snapshot_decoding=args.reuse_snapshot_decoding,
                     cache_table_layer=args.cache_table_layer, evaluation_config_path=args.evaluation_config,
                     gate_config_path=args.gate_config)
        return
    if (args.samples is not None or args.horizon is not None or args.mppi_tuning is not None
            or args.rollout_workers != 1 or args.defer_video or args.evaluation_config is not None):
        parser.error("Per-run options require --task in CLI mode")
    output.mkdir(parents=True, exist_ok=True)
    with InspectorServer(("127.0.0.1", args.port), output, args.mppi_config,
                         args.camera_free_worker, reuse_snapshot_decoding=args.reuse_snapshot_decoding,
                         cache_table_layer=args.cache_table_layer) as server:
        print(f"LIBERO inspector: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Inspection outputs: {output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.active and server.active[1].poll() is None:
                server.stop_recording(server.active[1])


if __name__ == "__main__":
    main()
