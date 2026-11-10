import json
from copy import deepcopy
from pathlib import Path

import pytest

from phase_mppi.phases.configuration import (
    POLICY, load_configuration, read_config, validate_component_config,
)
from phase_fixtures import component_config, parameter

ROOT = Path(__file__).resolve().parents[1]


def test_missing_algorithm_configs_are_reported_without_inventing_thresholds(tmp_path):
    for name in ("integration.json", "schema.json", "fsm.json"):
        (tmp_path / name).write_bytes((ROOT / "configs/phases" / name).read_bytes())
    partial = load_configuration(tmp_path)
    assert partial.missing == ("masks.json", "alignment.json")
    assert partial.file_hashes["masks.json"] is None
    config = load_configuration(ROOT / "configs/phases")
    assert config.missing == ()
    assert config.components["fsm"]["kind"] == "fsm"
    assert len(config.sha256) == 64
    assert config.policy["freeze_horizon_phase"] is True


@pytest.mark.parametrize("kind", ["fsm", "masks", "alignment"])
def test_valid_component_envelopes(kind):
    result = validate_component_config(component_config(kind), kind)
    assert result["kind"] == kind


def test_effective_task_override_cannot_bypass_dwell_or_mask_rules():
    config = component_config("fsm")
    config["task_overrides"]["4"] = dict(timeout_s=parameter(0.01, "s"))
    with pytest.raises(ValueError, match="timeout"):
        validate_component_config(config, "fsm")
    config = component_config("masks")
    changed = deepcopy(config["parameters"]["phase_coordinates"]["value"])
    changed["GRASP"] = ["gripper"]
    config["task_overrides"]["5"] = dict(phase_coordinates=parameter(changed))
    with pytest.raises(ValueError, match="translations"):
        validate_component_config(config, "masks")


@pytest.mark.parametrize("mutation", [
    lambda c: c.update(schema_version=True),
    lambda c: c["parameters"]["min_dwell_s"].update(unit="steps"),
    lambda c: c["parameters"]["max_retries"].update(value=-1),
    lambda c: c["parameters"]["timeout_s"].update(evidence=[]),
    lambda c: c["parameters"]["hysteresis"]["value"]["distance"].update(exit=0.01),
])
def test_config_rejects_ambiguous_units_missing_evidence_and_invalid_guards(mutation):
    config = component_config("fsm")
    mutation(config)
    with pytest.raises(ValueError):
        validate_component_config(config, "fsm")


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '{"x": NaN}'])
def test_json_parser_rejects_duplicate_keys_and_nonfinite_values(tmp_path, text):
    path = tmp_path / "config.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_config(path)


def test_configuration_hash_changes_with_component_content(tmp_path):
    (tmp_path / "integration.json").write_text(json.dumps(POLICY))
    (tmp_path / "schema.json").write_bytes((ROOT / "configs/phases/schema.json").read_bytes())
    before = load_configuration(tmp_path)
    (tmp_path / "alignment.json").write_text(json.dumps(component_config("alignment")))
    after = load_configuration(tmp_path)
    assert after.sha256 != before.sha256 and "alignment.json" not in after.missing
