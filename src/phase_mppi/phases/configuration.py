"""Small versioned configuration validator; no simulator or schema dependency."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from phase_mppi.phases.contracts import (
    ACTION_NAMES, Phase, content_hash, freeze, natural, sha256_identity,
)
from phase_mppi.vla.dataset import file_hash

COMPONENT_KINDS = ("fsm", "masks", "alignment")
REQUIRED_PARAMETERS = {
    "fsm": {"hysteresis", "min_dwell_s", "timeout_s", "max_retries",
            "grasp_confirm_steps", "loss_confirm_steps"},
    "masks": {"phase_coordinates"},
    "alignment": {"cursor_policy", "horizon_end_policy", "progress_features"},
}
CONTROLLER = dict(name="OSC_POSE", relative=True, frame="world",
                  gripper_convention="+1_close_-1_open")
POLICY = dict(schema_version=1, freeze_horizon_phase=True,
              preserve_coordinates=["drot_x", "drot_y", "drot_z", "gripper"])


def read_config(path):
    def reject_constant(value):
        raise ValueError(f"nonfinite JSON constant: {value}")

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate configuration key: {key}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=reject_constant, object_pairs_hook=unique_keys)


def validate_parameter(parameter):
    if not isinstance(parameter, dict) or set(parameter) != {"value", "unit", "rationale", "evidence"}:
        raise ValueError("parameter requires value, unit, rationale and evidence")
    if any(not isinstance(parameter[k], str) or not parameter[k].strip()
           for k in ("unit", "rationale")):
        raise ValueError("parameter unit/rationale must be explicit")
    if (not isinstance(parameter["evidence"], list) or not parameter["evidence"]
            or any(not isinstance(e, str) or not e.strip() for e in parameter["evidence"])):
        raise ValueError("parameter requires calibration evidence identifiers")
    freeze(parameter["value"])


def validate_component_config(config, kind):
    keys = {"schema_version", "kind", "controller", "parameters", "task_overrides", "provenance"}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError("component config has missing or unknown top-level fields")
    if type(config["schema_version"]) is not int or config["schema_version"] != 1:
        raise ValueError("unsupported phase configuration schema")
    if (config["kind"] != kind or kind not in COMPONENT_KINDS or config["controller"] != CONTROLLER
            or type(config["controller"].get("relative")) is not bool):
        raise ValueError("phase config kind/controller semantics mismatch")
    params = config["parameters"]
    if not isinstance(params, dict) or not REQUIRED_PARAMETERS[kind] <= params.keys():
        raise ValueError(f"{kind} config missing required parameters")
    for parameter in params.values():
        validate_parameter(parameter)
    provenance = config["provenance"]
    if (not isinstance(provenance, dict)
            or set(provenance) != {"calibration_cases_sha256", "code_revision"}
            or not isinstance(provenance["code_revision"], str) or not provenance["code_revision"]):
        raise ValueError("config provenance requires a case hash and code revision")
    sha256_identity(provenance["calibration_cases_sha256"], "calibration_cases_sha256")
    overrides = config["task_overrides"]
    if not isinstance(overrides, dict) or any(k not in {str(n) for n in range(10)} for k in overrides):
        raise ValueError("task overrides must use registered IDs 0-9")
    for task_params in overrides.values():
        if not isinstance(task_params, dict) or not task_params:
            raise ValueError("task override must contain documented parameters")
        for parameter in task_params.values():
            validate_parameter(parameter)
    # Validate semantics on each effective task profile, not just the base config.
    for override in ({}, *overrides.values()):
        values = {k: v["value"] for k, v in {**params, **override}.items()}
        if kind == "fsm":
            for key in ("min_dwell_s", "timeout_s"):
                value = values[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{key} must be finite seconds")
                if value < 0 or (key == "timeout_s" and value <= 0):
                    raise ValueError(f"{key} outside duration bounds")
                if {**params, **override}[key]["unit"] != "s":
                    raise ValueError(f"{key} must use seconds")
            if values["timeout_s"] <= values["min_dwell_s"]:
                raise ValueError("timeout must exceed minimum dwell")
            for key in ("max_retries", "grasp_confirm_steps", "loss_confirm_steps"):
                natural(values[key], key)
                unit = "count" if key == "max_retries" else "steps"
                if {**params, **override}[key]["unit"] != unit:
                    raise ValueError(f"{key} must use {unit}")
                if key != "max_retries" and values[key] == 0:
                    raise ValueError("contact confirmation requires positive steps")
            guards = values["hysteresis"]
            if not isinstance(guards, dict) or not guards:
                raise ValueError("hysteresis requires named entry/exit guards")
            for guard in guards.values():
                if (not isinstance(guard, dict) or set(guard) != {"enter", "exit", "unit"}
                        or not isinstance(guard["unit"], str) or not guard["unit"]
                        or any(isinstance(guard[k], bool) or not isinstance(guard[k], (int, float))
                               or not math.isfinite(guard[k]) for k in ("enter", "exit"))
                        or guard["enter"] == guard["exit"]):
                    raise ValueError("hysteresis requires finite distinct entry/exit thresholds and units")
        elif kind == "masks":
            masks = values["phase_coordinates"]
            if not isinstance(masks, dict) or set(masks) != {p.value for p in Phase}:
                raise ValueError("phase_coordinates must document every phase")
            for active in masks.values():
                if (not isinstance(active, list) or any(not isinstance(x, str) for x in active)
                        or len(active) != len(set(active))
                        or not set(active) <= ACTION_NAMES - {"drot_x", "drot_y", "drot_z", "gripper"}):
                    raise ValueError("phase-adaptive masks may perturb named translations only")
        else:
            if values["cursor_policy"] != "phase_monotonic" or values["horizon_end_policy"] != "truncate":
                raise ValueError("version 1 requires phase_monotonic alignment and truncate horizon")
            features = values["progress_features"]
            if not isinstance(features, dict) or any(k not in {p.value for p in Phase} for k in features):
                raise ValueError("progress features require named phases")
            if not features or any(not isinstance(v, str) or not v.strip() for v in features.values()):
                raise ValueError("progress features require documented geometric features")
    return freeze(config)


@dataclass(frozen=True)
class PhaseConfiguration:
    policy: object
    components: object
    file_hashes: object
    missing: tuple

    @property
    def sha256(self):
        return content_hash(self.file_hashes)


def load_configuration(directory):
    directory = Path(directory)
    policy = read_config(directory / "integration.json")
    if (policy != POLICY or type(policy.get("schema_version")) is not int
            or type(policy.get("freeze_horizon_phase")) is not bool):
        raise ValueError("unsupported integration policy; version 1 freezes phase and rotation/gripper")
    schema = read_config(directory / "schema.json")
    if schema.get("$id") != "urn:cs449:phase-component-config:v1":
        raise ValueError("phase configuration schema identity is missing or unsupported")
    hashes = {name: file_hash(directory / name) for name in ("integration.json", "schema.json")}
    components, missing = {}, []
    for kind in COMPONENT_KINDS:
        path = directory / f"{kind}.json"
        if path.is_file():
            components[kind] = validate_component_config(read_config(path), kind)
            hashes[path.name] = file_hash(path)
        else:
            missing.append(path.name)
            hashes[path.name] = None
    return PhaseConfiguration(freeze(policy), freeze(components), freeze(hashes), tuple(missing))
