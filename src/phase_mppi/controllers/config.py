"""Small, explicit settings for the phase-adaptive controller."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from phase_mppi.phases.contracts import REFERENCE_HOLD_PHASES, Phase, content_hash, freeze, natural


@dataclass(frozen=True)
class CostWeights:
    goal: float = 1.0
    clearance: float = 1.0
    smoothness: float = 0.01
    nominal: float = 0.01
    goal_scale_m: float = 0.05
    clearance_scale_m: float = 0.01

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if (isinstance(value, bool) or not np.isfinite(value) or value < 0
                    or (name.endswith("_m") and value == 0)):
                raise ValueError(f"{name} must be finite and nonnegative; scales must be positive")


@dataclass(frozen=True)
class MPPIConfig:
    samples: int = 64
    horizon: int = 12
    temperature: float = 1.0
    noise_std: tuple = (0.25, 0.25, 0.25)  # semantic dx, dy, dz; covariance = diag(std**2)
    goal_axes: tuple = ("x", "y", "z")
    seed: int = 0
    reference_hold_steps: Mapping = field(default_factory=dict)
    costs: CostWeights = field(default_factory=CostWeights)
    phase_overrides: object = field(default_factory=lambda: {
        "MOVE_ABOVE": {"goal_axes": ("x", "y")},
        "TRANSPORT": {"goal_axes": ("x", "y")},
        "LIFT": {"goal_axes": ("z",)},
    })

    def __post_init__(self):
        for name in ("samples", "horizon", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name in ("samples", "horizon") else 0):
                raise ValueError(f"{name} must be an integer in its admissible range")
        if (isinstance(self.temperature, bool) or not np.isfinite(self.temperature)
                or self.temperature <= 0):
            raise ValueError("temperature must be finite and positive")
        sigma = np.asarray(self.noise_std, dtype=float)
        if sigma.shape != (3,) or not np.all(np.isfinite(sigma)) or np.any(sigma < 0):
            raise ValueError("noise_std requires three nonnegative finite dx/dy/dz scales")
        axes = tuple(self.goal_axes)
        if not axes or len(set(axes)) != len(axes) or not set(axes) <= {"x", "y", "z"}:
            raise ValueError("goal_axes must be a nonempty subset of x/y/z")
        if not isinstance(self.costs, CostWeights):
            raise ValueError("costs must be CostWeights")
        if not isinstance(self.reference_hold_steps, Mapping):
            raise ValueError("reference_hold_steps must map motion phases to control-step budgets")
        holds = freeze(self.reference_hold_steps)
        if not set(holds) <= REFERENCE_HOLD_PHASES:
            raise ValueError("reference hold is unsupported for this phase")
        for phase, steps in holds.items():
            natural(steps, f"reference_hold_steps.{phase}")
        object.__setattr__(self, "reference_hold_steps", holds)
        object.__setattr__(self, "noise_std", tuple(sigma.tolist()))
        object.__setattr__(self, "goal_axes", axes)
        overrides = freeze(self.phase_overrides)
        allowed = {"samples", "horizon", "temperature", "noise_std", "goal_axes"}
        for phase, values in overrides.items():
            Phase(phase)
            if not set(values) <= allowed:
                raise ValueError("phase overrides may change only K/H/temperature/noise/goal axes")
            replace(self, **values, phase_overrides={})
        object.__setattr__(self, "phase_overrides", overrides)

    def for_phase(self, phase):
        return replace(self, **self.phase_overrides.get(Phase(phase).value, {}), phase_overrides={})

    @property
    def sha256(self):
        return content_hash(self)


def load_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[3] / "configs/mppi/core.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.pop("schema_version", None) != 1:
        raise ValueError("unsupported MPPI configuration version")
    raw["costs"] = CostWeights(**raw.get("costs", {}))
    return MPPIConfig(**raw)
