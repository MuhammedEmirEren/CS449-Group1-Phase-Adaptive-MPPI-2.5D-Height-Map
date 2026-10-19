import ast
import base64
import hashlib
import importlib.util
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def builder():
    spec = importlib.util.spec_from_file_location("builder", ROOT / "scripts/build_nominal_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_is_current_self_contained_and_compiles():
    notebook = json.loads((ROOT / "notebooks/01_nominal_trajectory_recording.ipynb").read_text(
        encoding="utf-8"))
    module = builder()
    assert module.notebook_sources_match(notebook, module.build())
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell{i}", "exec")
    tree = ast.parse("".join(notebook["cells"][2]["source"]))
    constants = {node.targets[0].id: ast.literal_eval(node.value)
                 for node in tree.body[:2] if isinstance(node, ast.Assign)}
    data = base64.b64decode(constants["BUNDLE_BASE64"])
    assert hashlib.sha256(data).hexdigest() == constants["BUNDLE_SHA256"]
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert "src/phase_mppi/vla/recording.py" in archive.namelist()
        assert "third_party/legacy_adapters/task0_trial/state.py" in archive.namelist()
        for name in archive.namelist():
            assert not Path(name).is_absolute() and ".." not in Path(name).parts
            assert archive.read(name) == (ROOT / name).read_bytes()
            if name.endswith(".py"):
                compile(archive.read(name), name, "exec")


def test_legacy_copies_match_recorded_hashes():
    provenance = json.loads((ROOT / "third_party/legacy_adapters/provenance.json").read_text())
    for entry in provenance["files"]:
        assert hashlib.sha256((ROOT / entry["destination"]).read_bytes()).hexdigest() == entry["sha256"]


def test_default_collection_requests_all_spatial_tasks_and_full_data():
    notebook = builder().build()
    tree = ast.parse("".join(notebook["cells"][1]["source"]))
    names = {"TASK_IDS", "INITIAL_STATE_INDICES", "SAVE_CAMERA_ARRAYS", "SAVE_FULL_SCENE_DATA"}
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names]
    namespace = {}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), "<collection defaults>", "exec"),
         namespace)
    defaults = json.loads((ROOT / "configs/vla/nominal.json").read_text())
    assert list(namespace["TASK_IDS"]) == defaults["task_ids"] == list(range(10))
    assert list(namespace["INITIAL_STATE_INDICES"]) == defaults["init_state_indices"] == [0, 1, 2]
    assert namespace["SAVE_CAMERA_ARRAYS"] is defaults["save_camera_arrays"] is True
    assert namespace["SAVE_FULL_SCENE_DATA"] is defaults["save_full_scene_data"] is True



