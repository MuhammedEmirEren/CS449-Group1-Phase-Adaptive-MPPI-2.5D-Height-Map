"""Inspect one LIBERO case interactively, or run the same recording from the CLI."""

import argparse
import json
import mimetypes
import re
import subprocess
import sys
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "third_party/legacy_adapters")]

from phase_mppi.common.contracts import CaseKey  # noqa: E402
from phase_mppi.evaluation.inspection import METHODS, inspect_case, process_start, save_json  # noqa: E402
from phase_mppi.evaluation.ledger import VariantManifest, load_evaluation_config  # noqa: E402

WEB = Path(__file__).with_name("inspector")
RUN_ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{8}")


def catalog():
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
    return dict(manifest=manifest.name, cap=config.episode_cap, instructions=instructions, cases=[
        dict(**case.to_dict(), status=manifest.row(case)["status"], reasons=manifest.row(case)["reasons"],
             reference=references.get(CaseKey(case.task_id, case.init_state_idx, case.seed), "missing"),
             supported=profiles[str(case.task_id)]["task_profile"]["value"]["supported"])
        for case in manifest.cases()])


class InspectorServer(ThreadingHTTPServer):
    def __init__(self, address, output, config_path, camera_free_worker):
        super().__init__(address, InspectorHandler)
        from threading import Lock

        self.output = output
        self.camera_free_worker = camera_free_worker
        self.lock = Lock()
        self.active = None
        self.catalog = catalog()
        self.profiles = {"core": ("Core", None), "recovery": (
            "Motion recovery (experimental)", REPO / "configs/mppi/motion-recovery.json")}
        if config_path is not None:
            self.profiles["custom"] = (f"Configured · {config_path.name}", config_path.resolve())
        self.default_profile = "custom" if config_path is not None else "core"
        self.catalog.update(profiles={key: label for key, (label, _) in self.profiles.items()},
                            default_profile=self.default_profile)
        self.cases = {(c["task_id"], c["init_state_idx"], c["seed"], c["variant_id"]): c
                      for c in self.catalog["cases"]}

    def start_run(self, payload):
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
        profile = payload.get("profile", self.default_profile)
        if profile not in self.profiles:
            raise ValueError("Choose one of the listed MPPI settings.")
        config_path = self.profiles[profile][1]
        limit = payload["limit"]
        if type(limit) is not int or not 1 <= limit <= self.catalog["cap"]:
            raise ValueError(f"Step limit must be between 1 and {self.catalog['cap']}.")
        with self.lock:
            if self.active is not None and self.active[1].poll() is None:
                raise RuntimeError("An inspection is already running on this server.")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
            directory = self.output / run_id
            directory.mkdir()
            save_json(directory / "status.json", dict(state="queued", case=case.to_dict(),
                                                       mode=mode, limit=limit))
            command = [sys.executable, str(Path(__file__).resolve()), "--task", str(case.task_id),
                       "--init", str(case.init_state_idx), "--seed", str(case.seed),
                       "--variant", case.variant_id, "--mode", mode, "--limit", str(limit),
                       "--output", str(directory), "--existing-output"]
            if config_path:
                command.extend(["--mppi-config", str(config_path)])
            if payload.get("provisional") is True:
                command.append("--allow-provisional")
            if self.camera_free_worker:
                command.append("--camera-free-worker")
            with (directory / "run.log").open("wb") as log:
                process = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
            self.active = run_id, process
        return run_id

    def status(self, run_id):
        directory = self.output / run_id
        data = json.loads((directory / "status.json").read_bytes())
        data["has_log"] = (directory / "run.log").is_file()
        active = self.active
        if data["state"] in ("queued", "running", "rendering"):
            if active and active[0] == run_id:
                if active[1].poll() is not None:
                    data.update(state="error", error="The recording process exited. See the run log.")
            elif data.get("process_start") and data["process_start"] != process_start(data["pid"]):
                data.update(state="interrupted", error="The recording process has stopped.")
        return data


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
        if path in ("/", "/app.js", "/style.css"):
            self._file(WEB / (path[1:] or "index.html"))
        elif path == "/api/catalog":
            self._json(self.server.catalog)
        elif path == "/api/runs":
            runs = []
            for directory in sorted(self.server.output.iterdir(), reverse=True):
                if RUN_ID.fullmatch(directory.name) and (directory / "status.json").is_file():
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
                root = self.server.output / parts[0]
                artifact = root.joinpath(*parts[1:]).resolve()
                if artifact.is_relative_to(root.resolve()) and artifact.suffix in (
                        ".json", ".mp4", ".png", ".npz", ".log"):
                    self._file(artifact)
                    return
            self.send_error(404)
        else:
            self.send_error(404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        expected = f"http://{self.headers.get('Host')}"
        if (not self._local_host() or self.path != "/api/run"
                or self.headers.get_content_type() != "application/json"
                or (origin is not None and origin != expected)):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("Invalid request size.")
            payload = json.loads(self.rfile.read(size))
            self._json(dict(id=self.server.start_run(payload)), 202)
        except (KeyError, TypeError, ValueError) as error:
            self._json(dict(error=str(error)), 400)
        except RuntimeError as error:
            self._json(dict(error=str(error)), 409)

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
    parser.add_argument("--allow-provisional", action="store_true")
    parser.add_argument("--camera-free-worker", action="store_true")
    parser.add_argument("--output", type=Path, default=REPO / "outputs/inspection")
    parser.add_argument("--existing-output", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if args.task is not None:
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
        if args.existing_output:
            if not (output / "status.json").is_file():
                parser.error("worker output must be initialized")
        elif args.output == REPO / "outputs/inspection":
            output = output / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8])
        output.mkdir(parents=True, exist_ok=args.existing_output)
        case = CaseKey(args.task, args.init, args.seed, args.variant)
        print(f"Inspection output: {output}", flush=True)
        inspect_case(case, output, mode=args.mode, allow_provisional=args.allow_provisional,
                     limit=args.limit, config_path=args.mppi_config, camera_free_worker=args.camera_free_worker)
        return
    output.mkdir(parents=True, exist_ok=True)
    with InspectorServer(("127.0.0.1", args.port), output, args.mppi_config,
                         args.camera_free_worker) as server:
        print(f"LIBERO inspector: http://127.0.0.1:{server.server_port}", flush=True)
        print(f"Inspection outputs: {output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.active and server.active[1].poll() is None:
                server.active[1].terminate()


if __name__ == "__main__":
    main()
