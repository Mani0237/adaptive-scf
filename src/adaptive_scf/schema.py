from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "0.2"


@dataclass(frozen=True)
class MoleculeSpec:
    molecule_id: str
    atoms: str
    charge: int = 0
    spin: int = 0
    basis: str = "def2-svp"
    xc: str = "pbe"
    family: str = "unspecified"
    grid_level: int = 3
    density_fit: bool = False
    density_fit_auxbasis: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "MoleculeSpec":
        allowed = cls.__dataclass_fields__.keys()
        unknown = set(value) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown molecule fields: {sorted(unknown)}")
        return cls(**value)


@dataclass(frozen=True)
class SCFStep:
    cycle: int
    energy: Optional[float]
    delta_energy: Optional[float]
    gradient_norm: Optional[float]
    density_change_norm: Optional[float]
    homo: Optional[float]
    lumo: Optional[float]
    gap: Optional[float]
    commutator_norm: Optional[float] = None
    idempotency_error: Optional[float] = None
    density_step_cosine: Optional[float] = None
    xc_energy: Optional[float] = None
    coulomb_energy: Optional[float] = None
    exchange_matrix_norm: Optional[float] = None


@dataclass
class RunResult:
    run_id: str
    molecule: MoleculeSpec
    strategy: str
    settings: Dict[str, Any]
    converged: bool
    final_energy: Optional[float]
    cycles: int
    wall_seconds: float
    steps: List[SCFStep] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
