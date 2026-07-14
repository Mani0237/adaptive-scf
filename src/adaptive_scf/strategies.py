from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass(frozen=True)
class Strategy:
    name: str
    damping: float = 0.0
    level_shift: float = 0.0
    diis_kind: str = "diis"
    diis_start_cycle: int = 1
    newton: bool = False

    def settings(self) -> Dict[str, Any]:
        return {
            "damping": self.damping,
            "level_shift": self.level_shift,
            "diis_kind": self.diis_kind,
            "diis_start_cycle": self.diis_start_cycle,
            "newton": self.newton,
            "iteration_unit": "newton_callback" if self.newton else "scf_cycle",
        }


STRATEGIES = {
    "default": Strategy("default"),
    "damped": Strategy("damped", damping=0.35, diis_start_cycle=4),
    "level_shift": Strategy("level_shift", level_shift=0.5),
    "adiis": Strategy("adiis", diis_kind="adiis"),
    "ediis": Strategy("ediis", diis_kind="ediis"),
    "newton": Strategy("newton", newton=True),
}


def get_strategy(name: str) -> Strategy:
    try:
        return STRATEGIES[name]
    except KeyError as exc:
        choices = ", ".join(sorted(STRATEGIES))
        raise ValueError(f"Unknown strategy {name!r}; choose from {choices}") from exc
