import gzip
import json
from types import SimpleNamespace

import numpy as np

from phase_mppi.environment.archive import SceneArchive, model_name
from phase_mppi.vla.recording import snapshot_metadata


def test_archive_preserves_meshes_contacts_and_each_full_runtime_state(tmp_path, monkeypatch):
    import task0_trial.state as legacy
    from robometer_mppi.libero.state import LiberoState

    model = SimpleNamespace(
        nbody=3, ngeom=2, ncam=1, body_parentid=np.array([0, 0, 1]),
        geom_type=np.array([6, 7]), geom_bodyid=np.array([1, 2]),
        geom_dataid=np.array([-1, 0]), geom_size=np.ones((2, 3)),
        geom_pos=np.zeros((2, 3)), geom_quat=np.tile([1, 0, 0, 0], (2, 1)),
        geom_contype=np.ones(2), geom_conaffinity=np.ones(2),
        mesh_vertadr=np.array([0]), mesh_vertnum=np.array([3]),
        mesh_faceadr=np.array([0]), mesh_facenum=np.array([1]),
        mesh_vert=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
        mesh_face=np.array([[0, 1, 2]]), cam_fovy=np.array([45]),
        cam_pos=np.zeros((1, 3)), cam_quat=np.array([[1, 0, 0, 0]]), cam_bodyid=np.array([1]),
        body_id2name=lambda i: ["world", "robot", "bowl"][i],
        geom_id2name=lambda i: ["finger", "bowl_mesh"][i],
        camera_id2name=lambda i: "agentview", get_xml=lambda: "<mujoco/>"
    )
    data = SimpleNamespace(
        geom_xpos=np.zeros((2, 3)), geom_xmat=np.tile(np.eye(3).reshape(9), (2, 1)),
        cam_xpos=np.zeros((1, 3)), cam_xmat=np.eye(3).reshape(1, 9),
        qpos=np.zeros(8), qvel=np.zeros(8), act=np.zeros(0), ctrl=np.zeros(2),
        time=0.0, ncon=1,
        contact=[SimpleNamespace(geom1=0, geom2=1, dist=-0.001,
                                 pos=np.array([0.1, 0.2, 0.3]), frame=np.eye(3).reshape(9))])
    base = SimpleNamespace(sim=SimpleNamespace(model=model, data=data),
                           robots=[SimpleNamespace(robot_model=SimpleNamespace(root_body="robot"))])
    env = SimpleNamespace(_get_robosuite_environment=lambda: base,
                          config=SimpleNamespace(image_height=256, image_width=256,
                                                 rotate_images_180=True))
    monkeypatch.setattr(legacy, "capture_state", lambda env: LiberoState(
        np.array([data.time]), runtime_state={"controller": {"goal_pos": [1, 2, 3]}}))
    archive = SceneArchive(env, tmp_path, snapshot_metadata)
    archive.capture(env, 0)
    data.time = 0.05
    data.geom_xpos[1, 0] = 0.1
    archive.capture(env, 1)
    result = archive.close()
    assert result["state_count"] == 2
    with np.load(tmp_path / "scene_geometry.npz", allow_pickle=False) as values:
        np.testing.assert_array_equal(values["mesh_vert"], model.mesh_vert)
        np.testing.assert_array_equal(values["geom_bodyid"], [1, 2])
    with np.load(tmp_path / "scene_states.npz", allow_pickle=False) as values:
        np.testing.assert_allclose(values["geom_xpos"][:, 1, 0], [0.0, 0.1])
        np.testing.assert_allclose(values["time_s"], [0.0, 0.05])
    with gzip.open(tmp_path / "contacts.jsonl.gz", "rt") as stream:
        contacts = [json.loads(line) for line in stream]
    assert [r["state_index"] for r in contacts] == [0, 1]
    assert contacts[0]["contacts"][0]["dist"] == -0.001
    with gzip.open(tmp_path / "runtime_states.jsonl.gz", "rt") as stream:
        snapshots = [json.loads(line) for line in stream]
    assert snapshots[1]["mujoco_state"] == [0.05]
    assert snapshots[0]["metadata"]["runtime_state"]["controller"]["goal_pos"] == [1, 2, 3]
    assert "python_rng" in snapshots[0]["metadata"] and "numpy_rng" in snapshots[0]["metadata"]
    assert (tmp_path / "scene_model.xml").read_text() == "<mujoco/>"


def test_modern_camera_name_accessor():
    model = SimpleNamespace(camera=lambda i: SimpleNamespace(name=f"camera_{i}"))
    assert model_name(model, "camera", 1) == "camera_1"

