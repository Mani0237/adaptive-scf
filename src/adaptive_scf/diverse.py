from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Iterable, Iterator, Sequence

import numpy as np

from .datasets import generate_diatomic_pilot
from .schema import MoleculeSpec


DEFAULT_FUNCTIONALS = ("pbe", "b3lyp", "pbe0", "r2scan")
DEFAULT_BASES = ("def2-svp", "def2-tzvp")


def generate_diverse_challenge() -> Iterator[MoleculeSpec]:
    """Generate curated non-equilibrium and open-shell SCF challenges."""
    for molecule in generate_diatomic_pilot(
        stretch_factors=(0.8, 1.0, 1.25, 1.6, 2.2, 3.0)
    ):
        yield replace(
            molecule,
            metadata={**molecule.metadata, "distortion_type": "bond_stretch"},
        )
    yield from _torsion_series()
    yield from _proton_transfer_series()
    yield from _charge_transfer_series()
    yield from _transition_metal_series()


def expand_electronic_conditions(
    molecules: Iterable[MoleculeSpec],
    *,
    functionals: Sequence[str] = DEFAULT_FUNCTIONALS,
    bases: Sequence[str] = DEFAULT_BASES,
) -> Iterator[MoleculeSpec]:
    """Expand geometries over an XC-functional and orbital-basis matrix."""
    for molecule in molecules:
        for functional in functionals:
            for basis in bases:
                condition = f"{_safe(functional)}_{_safe(basis)}"
                metadata = {
                    **molecule.metadata,
                    "base_molecule_id": molecule.molecule_id,
                    "benchmark_functional": functional,
                    "benchmark_basis": basis,
                    "electronic_condition": condition,
                }
                yield replace(
                    molecule,
                    molecule_id=f"{molecule.molecule_id}__{condition}",
                    xc=functional,
                    basis=basis,
                    metadata=metadata,
                )


def _torsion_series() -> Iterator[MoleculeSpec]:
    for degrees in (0, 30, 60, 90, 120, 150, 180):
        yield _ethane(degrees)
        yield _hydrogen_peroxide(degrees)


def _ethane(degrees: float) -> MoleculeSpec:
    carbon_distance = 1.54
    ch_distance = 1.09
    radial = ch_distance * math.sqrt(8.0 / 9.0)
    x_component = ch_distance / 3.0
    atoms = [
        ("C", -carbon_distance / 2, 0.0, 0.0),
        ("C", carbon_distance / 2, 0.0, 0.0),
    ]
    for angle in (0.0, 120.0, 240.0):
        theta = math.radians(angle)
        atoms.append(
            (
                "H",
                -carbon_distance / 2 - x_component,
                radial * math.cos(theta),
                radial * math.sin(theta),
            )
        )
    for angle in (degrees, degrees + 120.0, degrees + 240.0):
        theta = math.radians(angle)
        atoms.append(
            (
                "H",
                carbon_distance / 2 + x_component,
                radial * math.cos(theta),
                radial * math.sin(theta),
            )
        )
    return _molecule(
        f"ethane_torsion_{int(degrees):03d}",
        atoms,
        family="ethane_torsion",
        distortion_type="torsion",
        coordinate=degrees,
    )


def _hydrogen_peroxide(degrees: float) -> MoleculeSpec:
    oo_distance = 1.46
    oh_distance = 0.97
    angle = math.radians(100.0)
    axial = oh_distance * math.cos(math.pi - angle)
    radial = oh_distance * math.sin(math.pi - angle)
    theta = math.radians(degrees)
    atoms = [
        ("O", -oo_distance / 2, 0.0, 0.0),
        ("O", oo_distance / 2, 0.0, 0.0),
        ("H", -oo_distance / 2 - axial, radial, 0.0),
        (
            "H",
            oo_distance / 2 + axial,
            radial * math.cos(theta),
            radial * math.sin(theta),
        ),
    ]
    return _molecule(
        f"h2o2_torsion_{int(degrees):03d}",
        atoms,
        family="h2o2_torsion",
        distortion_type="torsion",
        coordinate=degrees,
    )


def _proton_transfer_series() -> Iterator[MoleculeSpec]:
    # H5O2+ (Zundel cation): the shared proton moves along the O--O axis.
    for index, proton_x in enumerate(np.linspace(-0.60, 0.60, 7)):
        atoms = [
            ("O", -1.20, 0.0, 0.0),
            ("O", 1.20, 0.0, 0.0),
            ("H", float(proton_x), 0.0, 0.0),
            ("H", -1.55, 0.88, 0.0),
            ("H", -1.55, -0.88, 0.0),
            ("H", 1.55, 0.88, 0.0),
            ("H", 1.55, -0.88, 0.0),
        ]
        yield _molecule(
            f"zundel_transfer_{index:02d}",
            atoms,
            family="zundel_proton_transfer",
            charge=1,
            spin=0,
            distortion_type="proton_transfer",
            coordinate=float(proton_x),
        )


def _charge_transfer_series() -> Iterator[MoleculeSpec]:
    # A neutral NH3...F2 donor--acceptor complex at varying separation.
    for separation in (2.5, 3.0, 3.5, 4.0, 5.0):
        atoms = [
            ("N", 0.0, 0.0, 0.0),
            ("H", -0.32, 0.94, 0.0),
            ("H", -0.32, -0.47, 0.81),
            ("H", -0.32, -0.47, -0.81),
            ("F", separation, 0.0, 0.0),
            ("F", separation + 1.42, 0.0, 0.0),
        ]
        label = str(separation).replace(".", "p")
        yield _molecule(
            f"nh3_f2_separation_{label}",
            atoms,
            family="nh3_f2_charge_transfer",
            distortion_type="charge_transfer_separation",
            coordinate=separation,
        )


def _transition_metal_series() -> Iterator[MoleculeSpec]:
    systems = (
        ("feo_quintet", "Fe", "O", 4, 1.62),
        ("nio_triplet", "Ni", "O", 2, 1.63),
        ("cuo_doublet", "Cu", "O", 1, 1.73),
    )
    for name, metal, ligand, spin, equilibrium in systems:
        for factor in (0.8, 1.0, 1.3, 1.7, 2.2):
            label = f"{factor:.2f}".replace(".", "p")
            yield _molecule(
                f"{name}_r{label}",
                [
                    (metal, 0.0, 0.0, 0.0),
                    (ligand, 0.0, 0.0, equilibrium * factor),
                ],
                family=name,
                spin=spin,
                distortion_type="transition_metal_bond_stretch",
                coordinate=factor,
            )


def _molecule(
    molecule_id: str,
    atoms: Sequence[tuple[str, float, float, float]],
    *,
    family: str,
    charge: int = 0,
    spin: int = 0,
    distortion_type: str,
    coordinate: float,
) -> MoleculeSpec:
    atom_string = "; ".join(
        f"{symbol} {x:.10f} {y:.10f} {z:.10f}" for symbol, x, y, z in atoms
    )
    return MoleculeSpec(
        molecule_id=molecule_id,
        atoms=atom_string,
        charge=charge,
        spin=spin,
        basis="def2-svp",
        xc="pbe",
        family=family,
        grid_level=3,
        density_fit=True,
        density_fit_auxbasis="def2-universal-jfit",
        metadata={
            "dataset": "diverse_scf_challenge_v1",
            "distortion_type": distortion_type,
            "reaction_coordinate": coordinate,
        },
    )


def _safe(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
