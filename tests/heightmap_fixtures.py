"""Synthetic box scenes with known analytic heights for height-map tests."""

from dataclasses import dataclass

import numpy as np

from phase_mppi.heightmaps.config import load_config
from phase_mppi.heightmaps.scene import SceneGeometry, TaskSpec

TABLE_Z = 0.9
BODIES = ("world", "table", "robot0_base", "bowl_main", "plate_main", "cookies_main",
          "cabinet_main", "loose_body")
OBJECTS = {"bowl": "bowl_main", "plate": "plate_main", "cookies": "cookies_main",
           "cabinet": "cabinet_main"}


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


def rot_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])


def scene(extra=(), **overrides):
    """Table, robot box, floor, bowl, plate, cookie box and an overhanging cabinet.

    ``overrides`` maps geom name -> dict(pos=..., rot=..., size=...).
    """
    geoms = [
        # name, type, body, size, pos, rotation
        ("floor", 0, "world", (0, 0, .05), (0, 0, 0), np.eye(3)),
        ("table_collision", 6, "table", (.5, .6, .025), (0, 0, TABLE_Z - .025), np.eye(3)),
        ("robot_link", 6, "robot0_base", (.05, .05, .3), (-.3, -.3, 1.2), np.eye(3)),
        ("bowl_g0", 6, "bowl_main", (.04, .04, .025), (.1, 0, TABLE_Z + .025), np.eye(3)),
        ("plate_g0", 6, "plate_main", (.06, .06, .005), (-.2, .1, TABLE_Z + .005), np.eye(3)),
        ("cookies_g0", 6, "cookies_main", (.03, .05, .04), (.2, .2, TABLE_Z + .04), np.eye(3)),
        # Cabinet: a post plus a top board overhanging free space (2.5D undercut).
        ("cabinet_post", 6, "cabinet_main", (.02, .02, .05), (-.3, -.3, TABLE_Z + .05),
         np.eye(3)),
        ("cabinet_top", 6, "cabinet_main", (.08, .08, .01), (-.3, -.3, TABLE_Z + .11),
         np.eye(3)),
    ] + list(extra)
    rows = []
    for name, kind, body, size, pos, rotation in geoms:
        change = overrides.get(name, {})
        rows.append((name, kind, body, change.get("size", size), change.get("pos", pos),
                     change.get("rot", rotation)))
    return SceneGeometry(
        geom_names=[r[0] for r in rows], geom_type=[r[1] for r in rows],
        geom_size=[r[3] for r in rows], geom_bodyid=[BODIES.index(r[2]) for r in rows],
        geom_collides=[True] * len(rows), geom_xpos=[r[4] for r in rows],
        geom_xmat=[np.asarray(r[5]).reshape(9) for r in rows], body_names=BODIES,
        body_parentid=[0, 0, 0, 0, 0, 0, 0, 0], object_bodies=OBJECTS,
        robot_root_bodies=("robot0_base",), source="synthetic")


TASK = TaskSpec(0, "bowl", "plate", "table")


def config(task_id=0):
    return load_config(task_id)


@dataclass(frozen=True)
class Decision:
    """Duck-typed FSM decision: phase, held object and intended pairs."""
    phase: str
    held_object: object = None
    intended_contacts: tuple = ()


@dataclass(frozen=True)
class Held:
    """phases.targets.HeldObject-like carried bowl: bowl hangs 0.03 m below the EE."""
    name: str = "bowl"
    T_ee_bowl: tuple = tuple(map(tuple, np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, .03],
                                                  [0, 0, 0, 1.]])))
    points_local: tuple = tuple(tuple(p) for p in np.array(
        np.meshgrid([-.04, .04], [-.04, .04], [-.025, .025])).reshape(3, -1).T)


# EE pointing down (180 degrees about x), as in the recorded traces: XYZW.
DOWN = np.array([1., 0, 0, 0])
