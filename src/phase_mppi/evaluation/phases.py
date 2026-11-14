"""Reproducible phase-interface evaluation with explicit incomplete acceptance gates."""

import csv
import importlib
import inspect
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from phase_mppi.common.contracts import CaseKey
from phase_mppi.phases import ControllerSpec, FSM, NominalReference, PhaseComponents, PhaseObservation
from phase_mppi.phases.configuration import load_configuration, read_config
from phase_mppi.phases.contracts import content_hash, nominal_case, plain, vector
from phase_mppi.vla.dataset import file_hash, read_json, verify_run_files, write_json
from phase_mppi.vla.references import load_registered_reference
from phase_mppi.vla.trajectory import load_trajectory


def source_identity(repo):
    def git(*args):
        result = subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=True)
        return result.stdout.strip()

    files = [*Path(repo).glob("src/phase_mppi/phases/*.py"), Path(__file__),
             Path(repo) / "scripts/evaluate_phases.py"]
    return dict(code_revision=git("rev-parse", "HEAD"),
                worktree_dirty=bool(git("status", "--porcelain")),
                python=platform.python_version(), numpy=np.__version__,
                implementation_hash=content_hash({p.relative_to(repo).as_posix(): file_hash(p)
                                                  for p in files}),
                scope="Portable integration audit; no VLA or simulator execution inferred.")


def prepare_output(repo, output):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    if output.is_relative_to((repo / "data").resolve()) or output.is_relative_to((repo / ".git").resolve()):
        raise ValueError("evaluation outputs must not overwrite data/manifests or Git storage")
    output.mkdir(parents=True, exist_ok=False)
    return output


def load_factory(specification):
    if specification is None:
        return None, None
    module_name, separator, name = specification.partition(":")
    if not separator or not module_name or not name or ":" in name:
        raise ValueError("component factory must be module:callable")
    module = importlib.import_module(module_name)
    factory = getattr(module, name)
    if not callable(factory):
        raise ValueError("component factory must be callable")
    source = inspect.getsourcefile(module)
    if source is None:
        raise ValueError("component factory must have a recorded source file")
    return factory, dict(factory=specification, source_sha256=file_hash(source))


def frozen_cases(repo, run_id, manifest_path):
    if not run_id or run_id in (".", "..") or any(c in run_id for c in "/\\:"):
        raise ValueError("run_id must be a single directory name")
    index_path = repo / "data/manifests" / run_id / "reference_index.json"
    index = read_config(index_path)
    manifest = read_config(manifest_path)
    if (manifest["schema_version"] != 1 or manifest["run_id"] != run_id
            or index["run_id"] != run_id
            or manifest["reference_index_content_sha256"] != content_hash(index)):
        raise ValueError("frozen case manifest does not match this run/reference index")
    entries = {}
    for row in index["references"]:
        case = CaseKey(**row["case"])
        key = content_hash(case)
        if key in entries or case.variant_id != "nominal":
            raise ValueError("reference index contains duplicate or non-nominal cases")
        expected_path = f"data/nominal/{run_id}/{case.slug}"
        if row["episode_path"] != expected_path or row["validation_status"] not in (
                "verified", "provisional", "unavailable"):
            raise ValueError("reference entry has an unsafe path or unsupported status")
        entries[key] = row
    selected = []
    for row in manifest["cases"]:
        case = CaseKey(**row["case"])
        key = content_hash(case)
        expected = entries.get(key)
        if expected is None:
            raise ValueError("frozen selection contains an unknown case")
        status = expected["validation_status"]
        split = ("development" if status == "verified" and case.init_state_idx == 0 else
                 "consistency" if status == "verified" else
                 "provisional_development" if status == "provisional" else "diagnostic")
        if row["split"] != split:
            raise ValueError("case split contradicts strict/provisional reference status")
        selected.append((case, expected, split))
    if len(selected) != len(entries) or len({content_hash(c) for c, _, _ in selected}) != len(entries):
        raise ValueError("frozen selection must retain every registered case exactly once")
    return selected


def _row(case, entry, split):
    return dict(case=case.to_dict(), split=split, reference_status=entry["validation_status"],
        benchmark_eligible=entry["validation_status"] == "verified", reference_loaded=False,
        reference_available=False, original_native_success=None, original_replay_passed=None,
        original_replay_status="not_evaluated",
        reset_hash=None, source_trajectory_sha256=None, requested_shift_m=[0.0]*3,
        variation_family="nominal",
        realized_shift_m=[0.0]*3, analysis_status="blocked", reason=None,
        phase_support_status="not_evaluated", annotation_status="not_evaluated",
        video_review_status="pending", observed_events=None, missing_events=None,
        ambiguous_events=None, illegal_transitions=None, failure_reasons=None,
        state_count=None, action_count=None, active_dimensions=None,
        timings_seconds=None, artifacts={}, runtime_error=None)


def _validate_adapter(obs, trace, index):
    metadata, arrays = trace.metadata, trace.arrays
    if (not isinstance(obs, PhaseObservation) or obs.case != CaseKey(**metadata["case"])
            or obs.state_index != index or obs.reset_hash != metadata["reset_hash"]):
        raise ValueError("observation adapter changed case/reset/state identity")
    if obs.official_success != bool(arrays["success"][index]):
        raise ValueError("observation adapter changed native success")
    if obs.controller != ControllerSpec.from_metadata(metadata["action_metadata"]):
        raise ValueError("observation adapter changed controller semantics")
    if obs.grasped is not None and obs.grasped != bool(arrays["grasped"][index]):
        raise ValueError("observation adapter changed recorded grasp evidence")
    if obs.gripper_qpos is not None:
        np.testing.assert_allclose(obs.gripper_qpos, arrays["gripper_qpos"][index], rtol=0, atol=1e-7)
    np.testing.assert_allclose(obs.time_s, arrays["time_s"][index], rtol=0, atol=1e-9)
    np.testing.assert_allclose(obs.ee_pose.xyz, arrays["ee_xyz"][index], rtol=0, atol=1e-7)
    expected = arrays["ee_quat_xyzw"][index]
    actual = np.asarray(obs.ee_pose.quat_xyzw)
    if min(np.max(np.abs(actual-expected)), np.max(np.abs(actual+expected))) > 1e-7:
        raise ValueError("observation adapter changed EE orientation")
    if dict(obs.roles).get("bowl") != metadata["scene_roles"]["bowl"] or dict(obs.roles).get("plate") != metadata["scene_roles"]["plate"]:
        raise ValueError("observation adapter changed target roles")
    for name, expected in zip(metadata["object_names"], arrays["object_poses_wxyz"][index]):
        np.testing.assert_allclose(obs.object_poses_wxyz[name], expected, rtol=0, atol=1e-7)


def _execute(trace, components, config_hash, reference, case_dir, allow_provisional, provenance,
             episode_path):
    if not isinstance(components, PhaseComponents) or components.observe is None:
        raise ValueError("offline factory must return PhaseComponents with observe")
    facade = FSM(components, config_hash, allow_provisional=allow_provisional)
    previous, outputs, events = None, [], []
    adapter_seconds = 0.0
    with (case_dir / "states.jsonl").open("w", encoding="utf-8") as states:
        for index in range(len(trace.arrays["actions"])+1):
            tick = perf_counter()
            observation = components.observe(episode_path, index)
            _validate_adapter(observation, trace, index)
            adapter_seconds += perf_counter()-tick
            output = facade.update(observation, previous, reference)
            states.write(json.dumps(dict(provenance=provenance, output=plain(output)), allow_nan=False) + "\n")
            if (previous is None or output.phase != previous.phase
                    or output.decision.status != previous.decision.status
                    or output.planning_reason != previous.planning_reason):
                events.append(dict(provenance=provenance, state_index=index, video_frame=index, time_s=observation.time_s,
                    from_phase=previous.phase.value if previous else None, to_phase=output.phase.value,
                    reason=output.decision.reason, planning_reason=output.planning_reason,
                    status=output.decision.status.value, guard_metrics=plain(output.decision.guard_metrics)))
            outputs.append(output)
            previous = output
    phases = np.asarray([o.phase.value for o in outputs], dtype="U32")
    masks = np.asarray([o.action_mask for o in outputs])
    cursors = np.asarray([o.alignment.cursor if o.alignment.cursor is not None else -1 for o in outputs])
    np.savez_compressed(case_dir / "labels.npz", state_phase=phases, action_phase=phases[:-1],
        state_mask=masks, action_mask=masks[:-1], reference_cursor=cursors,
        phase_progress=np.asarray([o.alignment.progress for o in outputs]),
        planning_allowed=np.asarray([o.planning_allowed for o in outputs], dtype=bool),
        provenance_json=np.asarray(json.dumps(provenance, allow_nan=False)))
    with (case_dir / "events.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
    statuses = {o.decision.status.value for o in outputs}
    return dict(analysis_status="executed", reason="component_outputs_require_semantic_review",
        annotation_status="computed_unreviewed", phase_support_status=(
            "component_reported_unsupported" if "unsupported" in statuses else "component_executed"),
        observed_events=events, missing_events="requires_event_annotation_review",
        ambiguous_events="requires_video_review", illegal_transitions=None,
        failure_reasons=sorted({o.decision.reason for o in outputs
                                if o.decision.status.value not in ("running", "complete")}),
        state_count=len(outputs), action_count=len(outputs)-1,
        active_dimensions=sorted({int(sum(o.action_mask)) for o in outputs}),
        timings_seconds={"adapter": adapter_seconds, **{
            name: sum(o.timings_seconds[name] for o in outputs)
            for name in ("decision", "alignment", "mask", "total")}},
        artifacts={name: dict(path=(case_dir / name).name, sha256=file_hash(case_dir / name))
                   for name in ("states.jsonl", "labels.npz", "events.jsonl")})


def _write_report(output, rows, summary):
    write_json(output / "summary.json", summary)
    with (output / "cases.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    with (output / "cases.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["task_id", "init_state_idx", "seed", "variant_id", "split", "reference_status",
                  "original_native_success", "original_replay_passed", "analysis_status", "reason"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (row["case"].get(k) if k in row["case"] else row[k]) for k in fields})
    return summary


def evaluate_offline(repo, run_id, config_dir, case_manifest, output, *,
                     components_factory=None, allow_provisional=False):
    repo = Path(repo).resolve()
    selected = frozen_cases(repo, run_id, case_manifest)
    output = prepare_output(repo, output)
    identity = source_identity(repo)
    data = verify_run_files(repo, run_id)
    startup_error, config, factory, provider = None, None, None, None
    try:
        config = load_configuration(config_dir)
        factory, provider = load_factory(components_factory)
    except Exception as error:
        startup_error = f"{type(error).__name__}: {error}"
    rows = []
    episode_prefixes = tuple(case.slug + "/" for case, _, _ in selected)
    global_problems = [p for p in data["problems"] if not p["path"].startswith(episode_prefixes)]
    for case, entry, split in selected:
        row = _row(case, entry, split)
        row.update(allow_provisional=allow_provisional, config_hash=config.sha256 if config else None,
                   code_revision=identity["code_revision"])
        rows.append(row)
        try:
            problems = global_problems + [p for p in data["problems"]
                                         if p["path"].startswith(case.slug + "/")]
            if problems:
                raise ValueError(f"data integrity failure: {problems}")
            episode = repo / entry["episode_path"]
            metadata = read_json(episode / "metadata.json")
            if CaseKey(**metadata["case"]) != case:
                raise ValueError("raw metadata belongs to another case")
            replay_path = episode / "replay.json"
            replay = read_json(replay_path) if replay_path.is_file() else None
            row.update(original_native_success=metadata["success"],
                       original_replay_passed=replay["passed"] if replay is not None else None,
                       original_replay_status=("passed" if replay["passed"] else "failed")
                                             if replay is not None else "not_run_original_failure",
                       reset_hash=metadata["reset_hash"], source_trajectory_sha256=metadata["trajectory_sha256"],
                       action_count=metadata["steps"], state_count=metadata["steps"]+1)
            status = entry["validation_status"]
            if replay is None and (metadata["success"] or status != "unavailable"):
                raise ValueError("successful or permitted reference is missing its required replay report")
            row["reference_available"] = status == "verified" or (status == "provisional" and allow_provisional)
            if status == "verified" and (not replay["passed"] or not metadata["success"]
                    or replay["trajectory_sha256"] != metadata["trajectory_sha256"]):
                raise ValueError("strict reference contradicts original evidence")
            if startup_error:
                raise ValueError(startup_error)
            missing = list(config.missing)
            if factory is None:
                missing.append("phase component factory (--components module:callable)")
            if missing:
                row["reason"] = "missing_dependencies: " + ", ".join(missing)
                continue
            components = factory(config, allow_provisional=allow_provisional)
            trace = load_trajectory(episode)
            reference = None
            if row["reference_available"]:
                registered = load_registered_reference(repo, run_id, case, allow_provisional=allow_provisional)
                reference = NominalReference.from_registered(registered)
                row["reference_loaded"] = True
                del registered
            case_dir = output / case.slug
            case_dir.mkdir()
            provenance = dict(schema_version=1, case=case.to_dict(), run_id=run_id,
                trajectory_sha256=metadata["trajectory_sha256"], config_sha256=config.sha256,
                code_revision=identity["code_revision"], implementation_hash=identity["implementation_hash"],
                reference_status=status, allow_provisional=allow_provisional)
            row.update(_execute(trace, components, config.sha256, reference, case_dir,
                                allow_provisional, provenance, episode))
            for artifact in row["artifacts"].values():
                artifact["path"] = case.slug + "/" + artifact["path"]
            row["component_identity"] = dict(name=components.name, version=components.version)
        except Exception as error:
            row.update(analysis_status="error", reason="unexpected_error",
                       runtime_error=f"{type(error).__name__}: {error}")
    errors = sum(r["analysis_status"] == "error" for r in rows)
    executed = sum(r["analysis_status"] == "executed" for r in rows)
    gates = dict(data_integrity="passed" if data["passed"] else "failed",
        component_configuration="failed" if startup_error else "blocked" if config.missing else "passed",
        offline_execution="failed" if errors else "passed" if executed == len(rows) else "blocked",
        semantic_guard_tests="blocked", video_review="blocked", online_nominal_shift="blocked")
    summary = dict(schema_version=1, mode="offline", run_id=run_id, source_identity=identity,
        component_provider=provider, allow_provisional=allow_provisional,
        configuration=dict(sha256=config.sha256, files=plain(config.file_hashes), missing=list(config.missing))
                      if config else dict(error=startup_error),
        case_manifest_content_sha256=content_hash(read_config(case_manifest)), data_integrity=data,
        requested_cases=len(rows), executed_cases=executed, error_cases=errors,
        reference_counts=dict(Counter(r["reference_status"] for r in rows)),
        original_native_successes=sum(r["original_native_success"] is True for r in rows),
        split_counts=dict(Counter(r["split"] for r in rows)),
        analysis_counts=dict(Counter(r["analysis_status"] for r in rows)),
        strict_reference_tasks=sorted({r["case"]["task_id"] for r in rows if r["reference_status"] == "verified"}),
        gates=gates, acceptance_passed=all(s == "passed" for s in gates.values()),
        limitations=["No phase accuracy or controller success rate is inferred from reference coverage.",
                     "Manual video review and real semantic guard tests require the component implementations.",
                     "Real task-0 nominal/+5 cm validation requires the step-2 runtime and valid variants."])
    return _write_report(output, rows, summary)


def evaluate_online_preflight(repo, config_dir, case_manifest, output):
    """Validate pilot requests without inventing variants, observations or runtime evidence."""
    repo = Path(repo).resolve()
    manifest = read_config(case_manifest)
    if manifest["schema_version"] != 1 or manifest["driver"] != "nominal_replay_observer":
        raise ValueError("unsupported pilot manifest/driver")
    run_id = manifest["run_id"]
    if not run_id or run_id in (".", "..") or any(c in run_id for c in "/\\:"):
        raise ValueError("pilot run_id must be a single directory name")
    index_path = repo / "data/manifests" / run_id / "reference_index.json"
    if manifest["reference_index_content_sha256"] != content_hash(read_config(index_path)):
        raise ValueError("pilot reference index identity changed")
    reference_entries = read_config(index_path)["references"]
    rows, identities = [], set()
    for spec in manifest["cases"]:
        case = CaseKey(**spec["case"])
        shift = vector(spec["requested_shift_m"], 3, "requested shift")
        key = content_hash(case)
        if key in identities or case.task_id != 0 or nominal_case(case) != CaseKey(0, 0, 0):
            raise ValueError("pilot requires unique task-0 init-0 seed-0 cases")
        identities.add(key)
        if case.variant_id == "nominal":
            if shift != (0, 0, 0) or spec["family"] != "nominal":
                raise ValueError("nominal pilot cannot request a shift")
        elif (spec["family"] != "object_only" or sum(v != 0 for v in shift) != 1
              or max(shift) != 0.05 or shift[2] != 0):
            raise ValueError("shifted pilot must explicitly request +5 cm along world X or Y")
        source = [e for e in reference_entries if CaseKey(**e["case"]) == nominal_case(case)]
        if len(source) != 1:
            raise ValueError("pilot nominal reference is missing or duplicated")
        row = _row(case, source[0], "online_pilot")
        row.update(requested_shift_m=list(shift), realized_shift_m=None,
                   variation_family=spec["family"],
                   benchmark_eligible=False, validity_status="not_validated",
                   reason="blocked_missing_step2_variant_validation_and_online_driver")
        rows.append(row)
    if len(rows) != 2 or sum(r["case"]["variant_id"] == "nominal" for r in rows) != 1:
        raise ValueError("pilot requires one nominal and one explicit shifted case")
    output = prepare_output(repo, output)
    config = load_configuration(config_dir)
    summary = dict(schema_version=1, mode="online_preflight", requested_cases=len(rows), executed_cases=0,
        error_cases=0, acceptance_passed=False, source_identity=source_identity(repo),
        case_manifest_content_sha256=content_hash(manifest), config_hash=config.sha256,
        gates=dict(variant_validity="blocked", online_driver="blocked", phase_components="blocked"),
        limitations=["This preflight performs no reset, object teleport, simulator step or VLA call.",
                     "Pending pilot requests are not a frozen valid-case benchmark."])
    return _write_report(output, rows, summary)
