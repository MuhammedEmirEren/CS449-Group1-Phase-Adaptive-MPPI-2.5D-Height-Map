"""Metadata-driven phase perturbation masks.

The central invariant is ``candidate = reference + mask * noise``. A mask gates
*perturbations*; it never multiplies, zeroes or rewrites the nominal command.
Coordinates are resolved from the controller's semantic names, never from fixed
integer indices, so a permuted controller order still masks the intended axes.

* ``reduced``: the phase-adaptive choice (MOVE_ABOVE XY, APPROACH XYZ, LIFT Z, ...).
* ``full_space``: the translation-only profile used by existing annotation artifacts.
* ``full_arm``: all six continuous arm coordinates in each planning phase.

All modes preserve the gripper coordinate.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from phase_mppi.phases.contracts import (
    ACTION_NAMES, ARM_COORDINATES, ControllerSpec, Phase, PhaseStatus, content_hash,
)

TRANSLATIONS = ("dx", "dy", "dz")
PROTECTED = frozenset(("drot_x", "drot_y", "drot_z", "gripper"))
CONFIG_MODES = {"reduced": "phase_coordinates", "full_space": "full_space_coordinates"}
MODES = (*CONFIG_MODES, "full_arm")
NONPLANNING = frozenset((Phase.START, Phase.PRE_EXTRACT, Phase.RECOVER, Phase.DONE))


def resolve_indices(order):
    """Map each semantic action name to its index in the actual controller order."""
    order = tuple(order)
    if len(order) != 7 or len(set(order)) != 7 or set(order) != ACTION_NAMES:
        missing = sorted(ACTION_NAMES - set(order))
        duplicate = sorted({n for n in order if order.count(n) > 1})
        unknown = sorted(set(order) - ACTION_NAMES)
        raise ValueError(f"controller order must name the seven OSC_POSE coordinates exactly once "
                         f"(missing={missing}, duplicate={duplicate}, unknown={unknown})")
    return MappingProxyType({name: index for index, name in enumerate(order)})


def controller_from(source):
    """Accept a validated ControllerSpec or raw recorded ``action_metadata``.

    Raw metadata must state relative world-frame OSC_POSE, normalized units and the
    +1 close / -1 open gripper convention; anything else is rejected, not reinterpreted.
    """
    if isinstance(source, ControllerSpec):
        resolve_indices(source.order)
        return source
    if not isinstance(source, Mapping):
        raise ValueError("controller semantics require ControllerSpec or action metadata")
    resolve_indices(source.get("order", ()))
    if "OSC_POSE" not in str(source.get("frame", "")):
        raise ValueError("unsupported controller: OSC_POSE frame required")
    try:
        return ControllerSpec.from_metadata(source)
    except KeyError as error:
        raise ValueError(f"controller metadata missing field: {error}") from error


def _coordinates(table, label):
    if not isinstance(table, Mapping) or set(table) != {p.value for p in Phase}:
        raise ValueError(f"{label} must document every phase exactly once")
    full_arm = label == "full_arm"
    allowed = set(ARM_COORDINATES if full_arm else TRANSLATIONS)
    result = {}
    for phase, names in table.items():
        names = tuple(names)
        if len(names) != len(set(names)) or any(not isinstance(n, str) for n in names):
            raise ValueError(f"{label}[{phase}] must list unique coordinate names")
        nonplanning = Phase(phase) in NONPLANNING
        if nonplanning and names:
            raise ValueError(f"{label}[{phase}] is a nonplanning phase and must stay empty")
        if full_arm and not nonplanning:
            if set(names) != allowed:
                raise ValueError(f"{label}[{phase}] requires all six named arm coordinates")
        elif not set(names) <= allowed:
            raise ValueError(f"{label}[{phase}]: version 1 perturbs named translations only")
        result[phase] = names
    return MappingProxyType(result)


@dataclass(frozen=True)
class MaskPolicy:
    """Phase -> perturbable coordinate names; callable with the PhaseComponents signature."""
    mode: str
    phase_coordinates: Mapping
    version: str

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mask mode must be one of {sorted(MODES)}")
        object.__setattr__(self, "phase_coordinates",
                           _coordinates(self.phase_coordinates, self.mode))
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("mask policy requires a version/config identity")

    @classmethod
    def from_config(cls, config, mode="reduced"):
        """Build from a validated ``masks.json`` component (``PhaseConfiguration.components``)."""
        if mode not in MODES:
            raise ValueError(f"mask mode must be one of {sorted(MODES)}")
        if config.get("kind") != "masks":
            raise ValueError("mask policy requires the masks component configuration")
        if mode == "full_arm":
            return cls(mode, {p.value: () if p in NONPLANNING else ARM_COORDINATES for p in Phase},
                       content_hash({"mode": mode, "coordinates": ARM_COORDINATES, "config": config}))
        parameters = config["parameters"]
        if CONFIG_MODES[mode] not in parameters:
            raise ValueError(f"masks config lacks {CONFIG_MODES[mode]}")
        return cls(mode, parameters[CONFIG_MODES[mode]]["value"],
                   content_hash({"mode": mode, "config": config}))

    def coordinates(self, phase):
        return self.phase_coordinates[Phase(phase).value]

    def mask(self, phase, controller):
        """Binary mask in the controller's own order."""
        indices = resolve_indices(controller_from(controller).order)
        result = [0] * 7
        for name in self.coordinates(phase):
            result[indices[name]] = 1
        return tuple(result)

    def __call__(self, observation, decision):
        """``PhaseComponents.mask`` signature: frozen live phase -> mask[D]."""
        if PhaseStatus(decision.status) != PhaseStatus.RUNNING:
            return (0,) * 7
        return self.mask(decision.phase, observation.controller)

    def diagnostics(self, phase, controller):
        controller = controller_from(controller)
        mask = self.mask(phase, controller)
        return dict(mode=self.mode, version=self.version, phase=Phase(phase).value,
                    active_dimension=int(sum(mask)),
                    active_coordinates=[n for n, m in zip(controller.order, mask) if m],
                    preserved_coordinates=[n for n, m in zip(controller.order, mask) if not m],
                    mask=list(mask))


def _array(value, label):
    array = np.array(value, dtype=float)  # copy: callers' buffers are never aliased
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must be finite")
    return array


def validate_mask(mask, controller=None):
    mask = np.asarray(mask)
    if mask.shape != (7,):
        raise ValueError("mask must have shape (7,)")
    if mask.dtype == bool:
        mask = mask.astype(int)
    if not np.all(np.isfinite(mask.astype(float))) or not np.all(np.isin(mask, (0, 1))):
        raise ValueError("mask must be binary")
    if controller is not None:
        order = controller_from(controller).order
        if any(mask[i] and name in PROTECTED for i, name in enumerate(order)):
            raise ValueError("version 1 masks must preserve nominal rotation and gripper")
    return mask.astype(bool)


def broadcast_mask(mask, horizon, samples=None):
    """Freeze one live-phase mask over a planning horizon: (H,7) or (K,H,7), read-only."""
    mask = validate_mask(mask)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    shape = (horizon, 7) if samples is None else (samples, horizon, 7)
    if samples is not None and (isinstance(samples, bool) or not isinstance(samples, int)
                                or samples < 1):
        raise ValueError("samples must be a positive integer")
    result = np.broadcast_to(mask, shape).copy()
    result.setflags(write=False)
    return result


def apply_perturbation(reference, mask, noise, low, high, *, order=None, bound_atol=1e-9):
    """Return ``(candidates, diagnostics)`` for ``reference + mask * noise``.

    ``reference`` is (H,7) or (7,); ``noise`` has the reference shape or (K, *shape).
    Only active coordinates receive noise and are clipped to the actual controller
    bounds; inactive coordinates are bit-for-bit the reference. Inputs are never
    mutated and the returned candidates are read-only copies.
    """
    ref = _array(reference, "reference")
    if ref.ndim not in (1, 2) or ref.shape[-1] != 7:
        raise ValueError("reference must have shape (7,) or (H,7)")
    lo, hi = _array(low, "low"), _array(high, "high")
    if lo.shape != (7,) or hi.shape != (7,) or np.any(lo >= hi):
        raise ValueError("bounds must be increasing seven-vectors")
    if np.any(ref < lo - bound_atol) or np.any(ref > hi + bound_atol):
        raise ValueError("reference action outside controller bounds; refusing to perturb")
    active = validate_mask(mask)
    if order is not None:
        indices = resolve_indices(order)
        if any(active[indices[name]] for name in PROTECTED):
            raise ValueError("version 1 masks must preserve nominal rotation and gripper")
    eps = _array(noise, "noise")
    if eps.shape != ref.shape and eps.shape[1:] != ref.shape:
        raise ValueError(f"noise shape {eps.shape} does not match reference {ref.shape}")
    candidates = np.broadcast_to(ref, eps.shape).copy()
    proposed = ref[..., active] + eps[..., active]
    bounded = np.clip(proposed, lo[active], hi[active])
    candidates[..., active] = bounded
    candidates.setflags(write=False)
    saturated = proposed != bounded
    names = list(order) if order is not None else [f"index_{i}" for i in range(7)]
    per_coordinate = {names[i]: float(np.mean(saturated[..., j]))
                      for j, i in enumerate(np.flatnonzero(active))}
    diagnostics = dict(active_dimension=int(active.sum()),
                       active_coordinates=[names[i] for i in np.flatnonzero(active)],
                       saturation_fraction=float(np.mean(saturated)) if saturated.size else 0.0,
                       saturation_by_coordinate=per_coordinate,
                       candidate_shape=list(candidates.shape))
    return candidates, diagnostics
