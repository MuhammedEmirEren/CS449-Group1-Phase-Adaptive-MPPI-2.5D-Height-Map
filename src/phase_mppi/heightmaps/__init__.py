"""2.5D height maps and phase-aware clearance features (work package 4)."""

from phase_mppi.heightmaps.clearance import (
    ClearanceContext, ClearanceFeatures, clearance_context, clearance_features,
)
from phase_mppi.heightmaps.config import HeightMapConfig, load_config
from phase_mppi.heightmaps.heightmap import HeightMap, TableLayerCache, build_map, refresh_map
from phase_mppi.heightmaps.scene import (
    ArchiveScenes, SceneGeometry, TaskSpec, scene_from_sim, task_from_sim,
)

__all__ = [
    "ArchiveScenes", "ClearanceContext", "ClearanceFeatures", "HeightMap", "HeightMapConfig",
    "SceneGeometry", "TableLayerCache", "TaskSpec", "build_map", "clearance_context", "clearance_features",
    "load_config", "refresh_map", "scene_from_sim", "task_from_sim",
]
