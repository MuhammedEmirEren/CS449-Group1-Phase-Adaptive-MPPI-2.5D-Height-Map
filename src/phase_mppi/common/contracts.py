"""Portable case identity; no model or simulator imports."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CaseKey:
    task_id: int
    init_state_idx: int
    seed: int
    variant_id: str = "nominal"
    suite: str = "libero_spatial"

    def __post_init__(self):
        if self.suite != "libero_spatial":
            raise ValueError("this project currently supports libero_spatial")
        for field, value in (("task_id", self.task_id), ("init_state_idx", self.init_state_idx),
                             ("seed", self.seed)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if self.task_id > 9 or not self.variant_id.strip():
            raise ValueError("task_id must be 0-9 and variant_id nonempty")

    def to_dict(self):
        return asdict(self)

    @property
    def slug(self):
        # Paths use fixed nominal labels; arbitrary variant strings stay in JSON only.
        return f"task{self.task_id:02d}_init{self.init_state_idx:03d}_seed{self.seed}"

