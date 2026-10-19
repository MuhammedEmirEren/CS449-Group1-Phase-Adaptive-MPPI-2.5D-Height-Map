"""Portable scene geometry and contact evidence plus full runtime-state streams."""

import gzip
import json
from pathlib import Path

import numpy as np


def model_name(model, kind, index):
    """Handle historical robosuite bindings and modern named model accessors."""
    legacy = getattr(model, f"{kind}_id2name", None)
    if callable(legacy):
        return legacy(index)
    accessor = getattr(model, kind, None)
    if kind == "camera" and not callable(accessor):
        accessor = getattr(model, "cam", None)
    if not callable(accessor):
        raise RuntimeError(f"no {kind} ID-to-name API on {type(model).__name__}")
    return accessor(index).name


class SceneArchive:
    """Record data needed for offline maps and later simulator-state investigations."""

    def __init__(self, env, output, snapshot_metadata):
        self.output = Path(output)
        self.snapshot_metadata = snapshot_metadata
        self.rows = []
        self.snapshot_count = 0
        self.contacts = None
        self.snapshots = None
        base = env._get_robosuite_environment()
        model = base.sim.model
        fields = ("body_parentid", "geom_type", "geom_bodyid", "geom_dataid", "geom_size",
                  "geom_pos", "geom_quat", "geom_contype", "geom_conaffinity",
                  "mesh_vertadr", "mesh_vertnum", "mesh_faceadr", "mesh_facenum",
                  "mesh_vert", "mesh_face", "cam_fovy", "cam_pos", "cam_quat", "cam_bodyid")
        arrays = {name: np.asarray(getattr(model, name)).copy() for name in fields}
        if np.any(arrays["geom_type"] == 1):
            arrays.update({name: np.asarray(getattr(model, name)).copy() for name in
                           ("hfield_adr", "hfield_nrow", "hfield_ncol", "hfield_size", "hfield_data")})
        for name, array in arrays.items():
            if not np.all(np.isfinite(array)):
                raise ValueError(f"nonfinite static geometry: {name}")
        np.savez_compressed(self.output / "scene_geometry.npz", **arrays)
        metadata = dict(
            schema_version=1, frame="world", units="metres",
            body_names=[model_name(model, "body", i) for i in range(model.nbody)],
            geom_names=[model_name(model, "geom", i) for i in range(model.ngeom)],
            camera_names=[model_name(model, "camera", i) for i in range(model.ncam)],
            robot_root_bodies=[robot.robot_model.root_body for robot in base.robots],
            geom_type_codes={"plane": 0, "hfield": 1, "sphere": 2, "capsule": 3,
                             "ellipsoid": 4, "cylinder": 5, "box": 6, "mesh": 7},
            meshes="compiled local vertices/faces; use geom_xpos/xmat for world transforms",
            camera_inputs=dict(height=env.config.image_height, width=env.config.image_width,
                               rotate_images_180=env.config.rotate_images_180),
            contact_fields=["geom1", "geom2", "dist", "pos", "frame"],
            limitations=["Contact forces are not exported.",
                         "Runtime snapshot replay requires compatible LIBERO/assets/backend.",
                         "XML, when available, may reference assets from the installed packages."])
        get_xml = getattr(model, "get_xml", None)
        metadata["model_xml_saved"] = callable(get_xml)
        if callable(get_xml):
            xml = get_xml()
            if isinstance(xml, bytes):
                xml = xml.decode("utf-8")
            (self.output / "scene_model.xml").write_text(xml, encoding="utf-8")
        (self.output / "scene_geometry.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                                         encoding="utf-8")
        try:
            self.contacts = gzip.open(self.output / "contacts.jsonl.gz", "xt", encoding="utf-8")
            self.snapshots = gzip.open(self.output / "runtime_states.jsonl.gz", "xt",
                                       encoding="utf-8")
        except Exception:
            if self.contacts is not None:
                self.contacts.close()
            raise

    def capture(self, env, state_index):
        from task0_trial.state import capture_state

        data = env._get_robosuite_environment().sim.data
        row = {name: np.asarray(getattr(data, name)).copy() for name in
               ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "qpos", "qvel", "act", "ctrl")}
        row["time_s"] = np.asarray(float(data.time))
        if any(not np.all(np.isfinite(value)) for value in row.values()):
            raise ValueError("nonfinite scene state")
        snapshot = capture_state(env)
        runtime = dict(state_index=state_index, mujoco_state=snapshot.mujoco_state.tolist(),
                       metadata=self.snapshot_metadata(snapshot))
        contacts = []
        for i in range(data.ncon):
            contact = data.contact[i]
            contacts.append(dict(geom1=int(contact.geom1), geom2=int(contact.geom2),
                                 dist=float(contact.dist), pos=np.asarray(contact.pos).tolist(),
                                 frame=np.asarray(contact.frame).tolist()))
        self.snapshots.write(json.dumps(runtime) + "\n")
        self.snapshots.flush()
        self.contacts.write(json.dumps(dict(state_index=state_index, time_s=float(data.time),
                                            contacts=contacts)) + "\n")
        self.contacts.flush()
        self.rows.append(row)
        self.snapshot_count += 1

    def close(self):
        for stream in (self.contacts, self.snapshots):
            if stream is not None:
                stream.close()
        arrays = {key: np.asarray([row[key] for row in self.rows])
                  for key in self.rows[0]} if self.rows else {}
        np.savez_compressed(self.output / "scene_states.npz", **arrays)
        names = ["scene_geometry.npz", "scene_geometry.json", "scene_states.npz",
                 "contacts.jsonl.gz", "runtime_states.jsonl.gz"]
        if (self.output / "scene_model.xml").exists():
            names.append("scene_model.xml")
        return dict(state_count=self.snapshot_count, files=names)

