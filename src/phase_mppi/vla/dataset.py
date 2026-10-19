"""Import and audit a recorded Colab run without a simulator or GPU."""

import gzip
import hashlib
import json
import shutil
import zipfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.vla.trajectory import load_trajectory


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_run_files(repo_root, run_id):
    """Check a teammate's downloaded files against the immutable import inventory."""
    if not run_id or run_id in (".", "..") or any(c in run_id for c in "/\\:"):
        raise ValueError("run_id must be a single directory name")
    repo_root = Path(repo_root).resolve()
    run = (repo_root / "data/nominal" / run_id).resolve()
    inventory = read_json(repo_root / "data/manifests" / run_id / "file_inventory.json")
    problems, verified_files, verified_bytes, seen = [], 0, 0, set()
    for entry in inventory:
        name = entry["path"]
        relative = PurePosixPath(name)
        path = (run / name).resolve()
        key = str(path).casefold()
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name
                or not path.is_relative_to(run) or key in seen):
            raise ValueError(f"unsafe or duplicate inventory path: {name}")
        seen.add(key)
        if not path.is_file():
            problems.append(dict(path=name, reason="missing"))
        elif path.stat().st_size != entry["bytes"]:
            with path.open("rb") as stream:
                pointer = stream.read(128).startswith(b"version https://git-lfs.github.com/spec/v1\n")
            problems.append(dict(path=name, reason="lfs_pointer" if pointer else "size_mismatch"))
        elif file_hash(path) != entry["sha256"]:
            problems.append(dict(path=name, reason="sha256_mismatch"))
        else:
            verified_files += 1
            verified_bytes += entry["bytes"]
    return dict(run_id=run_id, passed=not problems, expected_files=len(inventory),
                verified_files=verified_files, verified_bytes=verified_bytes, problems=problems)


def extract_run(archive_path, target):
    """Validate ZIP paths and CRC, preserve existing identical extracted files."""
    target = Path(target).resolve()
    seen = set()
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for member in members:
            name = PurePosixPath(member.filename)
            destination = (target / member.filename).resolve()
            normalized = str(destination).casefold()
            if (name.is_absolute() or ".." in name.parts or "\\" in member.filename
                    or ":" in member.filename or not destination.is_relative_to(target)
                    or normalized in seen or (member.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f"unsafe or duplicate ZIP path: {member.filename}")
            seen.add(normalized)
        target.mkdir(parents=True, exist_ok=True)
        reused = False
        for member in members:
            destination = target / member.filename
            if member.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            if destination.exists():
                reused = True
                crc = 0
                with destination.open("rb") as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                        crc = zlib.crc32(block, crc)
                if destination.stat().st_size != member.file_size or crc != member.CRC:
                    raise ValueError(f"existing extracted file differs: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
        # New extraction checks CRC through archive.open; reused files also require checking ZIP data.
        if reused:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"ZIP CRC failure: {bad}")
    return dict(archive_sha256=file_hash(archive_path), archive_bytes=Path(archive_path).stat().st_size,
                members=len(members), extracted_bytes=sum(m.file_size for m in members),
                zip_crc="passed")


def _same(actual, expected, label):
    if not np.array_equal(np.asarray(actual), np.asarray(expected)):
        raise ValueError(f"{label} differs from the portable trajectory")


def inspect_initial_pose_consistency(episode, trace):
    """Compare saved root free-body poses with qpos, without rerunning dynamics.

    This is an offline diagnostic of derived-pose consistency, not a new replay.
    Only world-parented free joints have a directly comparable world XYZ/WXYZ pose.
    """
    episode = Path(episode)
    if not (episode / "scene_model.xml").exists() or not (episode / "scene_states.npz").exists():
        return dict(available=False)
    xml = ElementTree.parse(episode / "scene_model.xml")
    joints, offset = {}, 0

    def walk(body, parent=None):
        nonlocal offset
        for child in body:
            if child.tag in ("joint", "freejoint"):
                kind = "free" if child.tag == "freejoint" else child.get("type", "hinge")
                width = {"free": 7, "ball": 4, "hinge": 1, "slide": 1}[kind]
                joints.setdefault(body.get("name"), []).append((kind, offset, parent))
                offset += width
            elif child.tag == "body":
                walk(child, body.get("name"))

    walk(xml.getroot().find("worldbody"))
    with np.load(episode / "scene_states.npz", allow_pickle=False) as scene:
        qpos = scene["qpos"][0]
    if len(qpos) != offset:
        return dict(available=False, reason="XML joint ordering does not match saved qpos size")
    differences = []
    for i, name in enumerate(trace.metadata["object_names"]):
        specs = joints.get(trace.metadata["object_bodies"][name], [])
        if len(specs) != 1 or specs[0][0] != "free" or specs[0][2] is not None:
            continue
        start = specs[0][1]
        fresh = qpos[start:start + 7]
        recorded = trace.arrays["object_poses_wxyz"][0, i]
        delta = recorded - fresh
        q1, q2 = recorded[3:], fresh[3:]
        cosine = np.clip(abs(np.dot(q1, q2)) / (np.linalg.norm(q1) * np.linalg.norm(q2)), 0, 1)
        differences.append(dict(object=name, xyz_max_m=float(np.max(np.abs(delta[:3]))),
                                quaternion_max_component=float(np.max(np.abs(delta[3:]))),
                                quaternion_angle_degrees=float(np.degrees(2 * np.arccos(cosine)))))
    return dict(available=True, objects=differences,
                interpretation="Derived body-pose versus free-joint consistency; no new simulator run.")


def audit_episode(episode):
    """Verify alignment, hashes, complete snapshots, contacts, geometry, chunks and logs."""
    episode = Path(episode)
    trace = load_trajectory(episode)
    arrays, metadata = trace.arrays, trace.metadata
    case = CaseKey(**metadata["case"])
    if case.slug != episode.name:
        raise ValueError("episode folder and CaseKey disagree")
    t = len(arrays["actions"])
    if metadata["camera_arrays_saved"]:
        for camera in ("agent", "wrist"):
            frames = arrays[f"{camera}_frames"]
            if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[0] != t + 1:
                raise ValueError(f"invalid lossless camera arrays: {camera}")
            if not (episode / f"{camera}.mp4").is_file():
                raise ValueError(f"missing diagnostic video: {camera}")
    with np.load(episode / "policy_chunks.npz", allow_pickle=False) as chunks:
        indices = arrays["chunk_id"].astype(int)
        cursors = arrays["chunk_cursor"].astype(int)
        _same(chunks["actions"][indices, cursors], arrays["actions"], "policy chunks/actions")
        _same(chunks["raw_actions"][indices, cursors], arrays["raw_actions"], "raw policy chunks")
        _same(chunks["state_index"], np.flatnonzero(cursors == 0), "chunk input-state indices")
        calls = len(chunks["actions"])
    steps = [json.loads(line) for line in (episode / "steps.jsonl").read_text(
        encoding="utf-8").splitlines()]
    if len(steps) != t:
        raise ValueError("steps.jsonl length mismatch")
    for index, row in enumerate(steps):
        if row["step"] != index or row["success"] != bool(arrays["success"][index + 1]):
            raise ValueError("step log alignment mismatch")
        _same(row["action"], arrays["actions"][index], "step action")
        _same(row["raw_action"], arrays["raw_actions"][index], "step raw action")
    snapshot_count = contact_count = None
    if metadata.get("full_scene_data_requested"):
        with np.load(episode / "scene_geometry.npz", allow_pickle=False) as geometry:
            ngeom = len(geometry["geom_type"])
        with np.load(episode / "scene_states.npz", allow_pickle=False) as scene:
            for name in scene.files:
                if len(scene[name]) != t + 1 or not np.all(np.isfinite(scene[name])):
                    raise ValueError(f"invalid scene state array: {name}")
            _same(scene["time_s"], arrays["time_s"], "scene clock")
        snapshot_count = 0
        with gzip.open(episode / "runtime_states.jsonl.gz", "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                if index > t or row["state_index"] != index:
                    raise ValueError("runtime snapshot index mismatch")
                _same(row["mujoco_state"], arrays["sim_state"][index], "full snapshot physics")
                state = row["metadata"]
                for required in ("runtime_state", "python_rng", "numpy_rng", "timestep", "done"):
                    if required not in state or state[required] is None:
                        raise ValueError(f"missing full snapshot field: {required}")
                snapshot_count += 1
        contact_count = 0
        with gzip.open(episode / "contacts.jsonl.gz", "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                row = json.loads(line)
                if index > t or row["state_index"] != index:
                    raise ValueError("contact state index mismatch")
                if len(row["contacts"]) != arrays["contact_count"][index]:
                    raise ValueError("contact counts disagree")
                for contact in row["contacts"]:
                    if not (0 <= contact["geom1"] < ngeom and 0 <= contact["geom2"] < ngeom):
                        raise ValueError("contact geometry index out of range")
                    if not np.all(np.isfinite([contact["dist"], *contact["pos"], *contact["frame"]])):
                        raise ValueError("nonfinite contact geometry")
                contact_count += 1
        if snapshot_count != t + 1 or contact_count != t + 1:
            raise ValueError("incomplete full runtime/contact stream")
    replay_path = episode / "replay.json"
    replay = read_json(replay_path) if replay_path.exists() else None
    strict_verified = bool(metadata["status"] == "complete" and metadata["success"]
                           and replay is not None and replay.get("passed")
                           and replay.get("trajectory_sha256") == metadata["trajectory_sha256"])
    return dict(case=case.to_dict(), episode=episode.name, integrity="passed", steps=t,
                official_success=metadata["success"], collection_status=metadata["status"],
                strict_replay_verified=strict_verified, replay=replay,
                trajectory_sha256=metadata["trajectory_sha256"],
                replay_sha256=file_hash(replay_path) if replay_path.exists() else None,
                cameras_lossless=metadata["camera_arrays_saved"],
                full_scene_data=metadata.get("full_scene_data_requested", False),
                runtime_snapshot_count=snapshot_count, contact_state_count=contact_count,
                model_calls=calls, initial_pose_consistency=inspect_initial_pose_consistency(
                    episode, trace) if replay is not None and not replay.get("passed") else None)


def register_run(archive_path, repo_root, *, progress=print):
    """Preserve raw data and register auditable small manifests for Git."""
    repo_root, archive_path = Path(repo_root).resolve(), Path(archive_path).resolve()
    run_id = archive_path.stem
    run = repo_root / "data/nominal" / run_id
    manifest = repo_root / "data/manifests" / run_id
    if manifest.exists():
        raise FileExistsError(f"manifest already exists: {manifest}")
    archive_evidence = extract_run(archive_path, run)
    config = read_json(run / "run_config.json")
    config_hash = file_hash(run / "run_config.json")
    expected = [CaseKey(task, init, seed) for task in config["task_ids"]
                for init in config["init_state_indices"] for seed in config["seeds"]]
    report = []
    for i, case in enumerate(expected):
        row = audit_episode(run / case.slug)
        metadata = read_json(run / case.slug / "metadata.json")
        if metadata["identity"]["run_config_sha256"] != config_hash:
            raise ValueError(f"run config hash mismatch: {case.slug}")
        if metadata["identity"]["model"] != config["model"]:
            raise ValueError(f"model identity mismatch: {case.slug}")
        report.append(row)
        progress(f"Validated {i + 1}/{len(expected)}: {case.slug}; "
                 f"success={row['official_success']} strict_replay={row['strict_replay_verified']}")
    ledger = [json.loads(line) for line in (run / "attempts.jsonl").read_text(
        encoding="utf-8").splitlines()]
    keyed = {CaseKey(**row["case"]): row for row in ledger}
    if len(keyed) != len(ledger) or set(keyed) != set(expected):
        raise ValueError("attempt ledger does not match the requested cases")
    for row in report:
        recorded = keyed[CaseKey(**row["case"])]
        if (recorded["success"] != row["official_success"]
                or recorded["replay_passed"] != row["strict_replay_verified"]):
            raise ValueError(f"attempt ledger disagrees: {row['episode']}")
    summary = dict(requested_cases=len(expected), validated_episodes=len(report),
                   official_successes=sum(r["official_success"] for r in report),
                   strict_replay_verified=sum(r["strict_replay_verified"] for r in report),
                   strict_tasks_covered=sorted({r["case"]["task_id"] for r in report
                                                if r["strict_replay_verified"]}),
                   archive=archive_evidence,
                   imported_on=datetime.now(timezone(timedelta(hours=3))).date().isoformat(),
                   raw_data_path=run.relative_to(repo_root).as_posix(),
                   scope="Local file/protocol audit; no new simulator or VLA execution.")
    manifest.mkdir(parents=True)
    for path in run.iterdir():
        if path.is_file() and path.suffix in (".json", ".jsonl", ".csv"):
            shutil.copyfile(path, manifest / path.name)
    inventory = [dict(path=p.relative_to(run).as_posix(), bytes=p.stat().st_size, sha256=file_hash(p))
                 for p in sorted(run.rglob("*")) if p.is_file()]
    write_json(manifest / "file_inventory.json", inventory)
    write_json(manifest / "validation_report.json", dict(summary=summary, episodes=report))
    write_json(manifest / "episode_metadata.json", [read_json(run / c.slug / "metadata.json")
                                                   for c in expected])
    write_json(manifest / "replay_reports.json", {r["episode"]: r["replay"] for r in report})
    write_json(manifest / "archive.json", dict(filename=archive_path.name, **archive_evidence,
                                              persistent_team_download_url=None))
    references = [dict(case=r["case"], episode_path=(run / r["episode"]).relative_to(
        repo_root).as_posix(), validation_status="verified" if r["strict_replay_verified"]
        else "unavailable", provisional_authorization=None) for r in report]
    write_json(manifest / "reference_index.json", dict(schema_version=1, run_id=run_id,
                                                       references=references))
    return summary, report, manifest
