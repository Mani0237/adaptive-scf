from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from .schema import MoleculeSpec


@dataclass(frozen=True)
class DiatomicSeries:
    """Definition of a chemically related bond-stretching series."""

    name: str
    atom_a: str
    atom_b: str
    charge: int
    spin: int
    equilibrium_distance: float


# These systems are intentionally small. They exercise closed shells, radicals,
# ions, and bond dissociation without making the pilot prohibitively expensive.
DIATOMIC_SERIES = (
    DiatomicSeries("h2", "H", "H", 0, 0, 0.74),
    DiatomicSeries("n2", "N", "N", 0, 0, 1.10),
    DiatomicSeries("o2_triplet", "O", "O", 0, 2, 1.21),
    DiatomicSeries("o2_anion", "O", "O", -1, 1, 1.33),
    DiatomicSeries("f2", "F", "F", 0, 0, 1.42),
    DiatomicSeries("co", "C", "O", 0, 0, 1.13),
    DiatomicSeries("no", "N", "O", 0, 1, 1.15),
    DiatomicSeries("no_cation", "N", "O", 1, 0, 1.06),
    DiatomicSeries("oh", "O", "H", 0, 1, 0.97),
    DiatomicSeries("ch", "C", "H", 0, 1, 1.12),
)


def generate_diatomic_pilot(
    *,
    basis: str = "def2-svp",
    xc: str = "pbe",
    stretch_factors: Sequence[float] = (0.8, 1.0, 1.25, 1.6, 2.2, 3.0),
    grid_level: int = 3,
) -> Iterator[MoleculeSpec]:
    for series in DIATOMIC_SERIES:
        for factor in stretch_factors:
            distance = series.equilibrium_distance * factor
            label = f"{factor:.2f}".replace(".", "p")
            yield MoleculeSpec(
                molecule_id=f"{series.name}_r{label}",
                atoms=f"{series.atom_a} 0 0 0; {series.atom_b} 0 0 {distance:.8f}",
                charge=series.charge,
                spin=series.spin,
                basis=basis,
                xc=xc,
                family=series.name,
                grid_level=grid_level,
                metadata={
                    "dataset": "diatomic_pilot_v1",
                    "bond_length_angstrom": distance,
                    "stretch_factor": factor,
                    "parent_series": asdict(series),
                },
            )


def write_molecules(path: Path, molecules: Iterable[MoleculeSpec]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as stream:
        for molecule in molecules:
            stream.write(json.dumps(asdict(molecule), separators=(",", ":")) + "\n")
            count += 1
    return count
