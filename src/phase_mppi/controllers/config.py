"""Small, explicit settings for the phase-adaptive controller."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from phase_mppi.phases.contracts import (
    ARM_COORDINATES, REFERENCE_HOLD_PHASES, Phase, content_hash, finite, freeze,
)

TUNABLE_PHASES = ("MOVE_ABOVE", "APPROACH", "LIFT", "TRANSPORT", "PLACE", "RETREAT")
NOISE_AXES = ARM_COORDINATES[:3]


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
    noise_std: tuple = (0.25, 0.25, 0.25)  # In ARM_COORDINATES order; covariance = diag(std**2).
    goal_axes: tuple = ("x", "y", "z")
    seed: int = 0
    reference_hold_phases: tuple[str, ...] = ()
    costs: CostWeights = field(default_factory=CostWeights)
    phase_overrides: object = field(default_factory=lambda: {
        "MOVE_ABOVE": {"goal_axes": ("x", "y")},
        "TRANSPORT": {"goal_axes": ("x", "y")},
        "LIFT": {"goal_axes": ("z",)},
    })
    transport_live_xy_prior: bool = False

    def __post_init__(self):
        if type(self.transport_live_xy_prior) is not bool:
            raise ValueError("transport_live_xy_prior must be a boolean")
        for name in ("samples", "horizon", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < (1 if name in ("samples", "horizon") else 0):
                raise ValueError(f"{name} must be an integer in its admissible range")
        if (isinstance(self.temperature, bool) or not np.isfinite(self.temperature)
                or self.temperature <= 0):
            raise ValueError("temperature must be finite and positive")
        sigma = np.asarray(self.noise_std, dtype=float)
        if sigma.shape not in ((3,), (6,)) or not np.all(np.isfinite(sigma)) or np.any(sigma < 0):
            raise ValueError("noise_std requires three or six nonnegative finite OSC scales")
        axes = tuple(self.goal_axes)
        if not axes or len(set(axes)) != len(axes) or not set(axes) <= {"x", "y", "z"}:
            raise ValueError("goal_axes must be a nonempty subset of x/y/z")
        if not isinstance(self.costs, CostWeights):
            raise ValueError("costs must be CostWeights")
        holds = self.reference_hold_phases
        if not isinstance(holds, (tuple, list)) or any(
                not isinstance(phase, str) or phase not in REFERENCE_HOLD_PHASES for phase in holds):
            raise ValueError("reference hold is supported only for translation phases")
        object.__setattr__(self, "reference_hold_phases", tuple(sorted(set(holds))))
        object.__setattr__(self, "noise_std", tuple(sigma.tolist()))
        object.__setattr__(self, "goal_axes", axes)
        overrides = freeze(self.phase_overrides)
        allowed = {"samples", "horizon", "temperature", "noise_std", "goal_axes"}
        for phase, values in overrides.items():
            Phase(phase)
            if not set(values) <= allowed:
                raise ValueError("phase overrides may change only K/H/temperature/noise/goal axes")
            replace(self, **self._phase_settings(values), phase_overrides={})
        object.__setattr__(self, "phase_overrides", overrides)

    def _phase_settings(self, overrides):
        noise = overrides.get("noise_std")
        if isinstance(noise, tuple) and len(noise) != len(self.noise_std):
            if len(self.noise_std) == 6 and len(noise) == 3:
                return {**overrides, "noise_std": (*noise, *self.noise_std[3:])}
            raise ValueError("phase noise_std must preserve the base covariance dimension")
        return overrides

    def for_phase(self, phase):
        settings = self._phase_settings(self.phase_overrides.get(Phase(phase).value, {}))
        return replace(self, **settings, phase_overrides={})

    @property
    def action_axes(self):
        return ARM_COORDINATES[:len(self.noise_std)]

    def validate_full_space(self):
        if len(self.noise_std) != len(ARM_COORDINATES) or any(scale <= 0 for scale in self.noise_std):
            raise ValueError("full-space MPPI requires six positive noise_std scales")
        for phase in self.phase_overrides:
            if any(scale <= 0 for scale in self.for_phase(phase).noise_std):
                raise ValueError(f"full-space MPPI requires six positive noise_std scales in {phase}")

    @property
    def sha256(self):
        return content_hash(self)


def load_config(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[3] / "configs/mppi/core.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.pop("schema_version", None) != 1:
        raise ValueError("unsupported MPPI configuration version")
    raw.setdefault("reference_hold_phases", tuple(sorted(phase.value for phase in REFERENCE_HOLD_PHASES)))
    raw["costs"] = CostWeights(**raw.get("costs", {}))
    return MPPIConfig(**raw)


def _tuning_number(value, label):
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a number.")
    try:
        return finite(value, label)
    except OverflowError as error:
        raise ValueError(f"{label} must be finite.") from error


def _tune_translations(scales, noise):
    translation_scales = tuple(noise.get(axis, value) for axis, value in zip(NOISE_AXES, scales))
    return (*translation_scales, *scales[3:])


def with_run_settings(config, *, samples=None, horizon=None, tuning=None):
    """Apply one inspection's overrides and preserve unspecified phase settings."""
    if tuning is None:
        tuning = {}
    if not isinstance(tuning, dict) or set(tuning) - {"phase", "phases", "temperature", "noise", "seed", "costs"}:
        raise ValueError("Unknown MPPI tuning option.")
    phases = tuning.get("phases", {})
    if not isinstance(phases, dict) or set(phases) - set(TUNABLE_PHASES):
        raise ValueError("Phase tuning must use motion phases.")
    if "phases" in tuning:
        base = {key: value for key, value in tuning.items() if key != "phases"}
        config = with_run_settings(config, samples=samples, horizon=horizon, tuning=base)
        for phase, settings in phases.items():
            if not isinstance(settings, dict) or set(settings) - {"temperature", "noise"}:
                raise ValueError("Phase tuning can only change noise and temperature.")
            config = with_run_settings(config, tuning={**settings, "phase": phase})
        return config
    scope = tuning.get("phase")
    if scope is not None and scope not in TUNABLE_PHASES:
        raise ValueError("Choose a motion phase or all phases for noise and temperature.")
    noise = tuning.get("noise", {})
    if not isinstance(noise, dict) or set(noise) - set(NOISE_AXES):
        raise ValueError("Noise settings must use dx, dy, and dz.")
    noise = {axis: _tuning_number(value, f"{axis} noise") for axis, value in noise.items()}
    costs = tuning.get("costs", {})
    if not isinstance(costs, dict) or set(costs) - CostWeights.__dataclass_fields__.keys():
        raise ValueError("Unknown MPPI cost setting.")
    costs = {name: _tuning_number(value, name) for name, value in costs.items()}
    global_settings = {name: value for name, value in (("samples", samples), ("horizon", horizon))
                       if value is not None}
    if "seed" in tuning:
        global_settings["seed"] = tuning["seed"]
    if costs:
        global_settings["costs"] = replace(config.costs, **costs)
    motion = {}
    if "temperature" in tuning:
        motion["temperature"] = _tuning_number(tuning["temperature"], "temperature")
    if not (global_settings or motion or noise):
        return config
    phase_overrides = {phase: {key: value for key, value in values.items() if key not in global_settings}
                       for phase, values in config.phase_overrides.items()}
    if scope is not None:
        settings = phase_overrides.setdefault(scope, {})
        if noise:
            motion["noise_std"] = _tune_translations(
                settings.get("noise_std", config.noise_std[:3]), noise)
        settings.update(motion)
    else:
        global_settings.update(motion)
        for settings in phase_overrides.values():
            for name in motion:
                settings.pop(name, None)
            if noise and "noise_std" in settings:
                settings["noise_std"] = _tune_translations(settings["noise_std"], noise)
        if noise:
            global_settings["noise_std"] = _tune_translations(config.noise_std, noise)
    return replace(config, phase_overrides=phase_overrides, **global_settings)
