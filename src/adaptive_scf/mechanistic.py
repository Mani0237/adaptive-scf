from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterator, Sequence

from .schema import MoleculeSpec


MECHANISTIC_FUNCTIONALS = ("pbe", "pbe0", "r2scan")
MECHANISTIC_BASES = ("def2-svp", "def2-tzvp")


def generate_mechanistic_atlas() -> Iterator[MoleculeSpec]:
    """Chemical-physics coordinates that expose distinct SCF instabilities."""
    yield from _h2_dissociation()
    yield from _n2_dissociation()
    yield from _h4_rectangular_degeneracy()
    yield from _ethylene_torsion()
    yield from _no2_bending()


def expand_mechanistic_conditions(
    molecules: Iterator[MoleculeSpec],
    *,
    functionals: Sequence[str] = MECHANISTIC_FUNCTIONALS,
    bases: Sequence[str] = MECHANISTIC_BASES,
) -> Iterator[MoleculeSpec]:
    for molecule in molecules:
        for xc in functionals:
            for basis in bases:
                condition = f"{xc}_{basis}"
                yield replace(
                    molecule,
                    molecule_id=f"{molecule.molecule_id}__{condition}",
                    xc=xc,
                    basis=basis,
                    metadata={
                        **molecule.metadata,
                        "base_molecule_id": molecule.molecule_id,
                        "benchmark_functional": xc,
                        "benchmark_basis": basis,
                        "electronic_condition": condition,
                    },
                )


def _h2_dissociation() -> Iterator[MoleculeSpec]:
    for distance in (0.6, 0.74, 1.0, 1.4, 1.8, 2.2, 2.8, 3.5):
        yield _spec(
            f"h2_dissociation_{_label(distance)}",
            [("H", 0.0, 0.0, -distance / 2), ("H", 0.0, 0.0, distance / 2)],
            family="h2_dissociation",
            coordinate=distance,
            mechanism="homolytic_bond_breaking_static_correlation",
        )


def _n2_dissociation() -> Iterator[MoleculeSpec]:
    for distance in (0.9, 1.10, 1.4, 1.8, 2.2, 2.8, 3.5):
        yield _spec(
            f"n2_dissociation_{_label(distance)}",
            [("N", 0.0, 0.0, -distance / 2), ("N", 0.0, 0.0, distance / 2)],
            family="n2_dissociation",
            coordinate=distance,
            mechanism="multiple_bond_breaking_near_degeneracy",
        )


def _h4_rectangular_degeneracy() -> Iterator[MoleculeSpec]:
    # Constant-area H4 rectangles pass through the orbitally degenerate square.
    area = 2.25
    for aspect in (0.55, 0.70, 0.85, 0.95, 1.0, 1.05, 1.18, 1.43, 1.82):
        width = math.sqrt(area * aspect)
        height = math.sqrt(area / aspect)
        atoms = [
            ("H", -width / 2, -height / 2, 0.0),
            ("H", width / 2, -height / 2, 0.0),
            ("H", width / 2, height / 2, 0.0),
            ("H", -width / 2, height / 2, 0.0),
        ]
        yield _spec(
            f"h4_rectangle_{_label(aspect)}",
            atoms,
            family="h4_rectangular_degeneracy",
            coordinate=aspect,
            mechanism="symmetry_driven_orbital_degeneracy",
        )


def _ethylene_torsion() -> Iterator[MoleculeSpec]:
    for degrees in (0, 30, 60, 75, 85, 90, 95, 105, 120, 150, 180):
        yield _ethylene(degrees)


def _ethylene(degrees: float) -> MoleculeSpec:
    cc = 1.34
    ch = 1.09
    h_angle = math.radians(121.0)
    axial = ch * math.cos(math.pi - h_angle)
    radial = ch * math.sin(math.pi - h_angle)
    theta = math.radians(degrees)
    atoms = [
        ("C", -cc / 2, 0.0, 0.0),
        ("C", cc / 2, 0.0, 0.0),
        ("H", -cc / 2 - axial, radial, 0.0),
        ("H", -cc / 2 - axial, -radial, 0.0),
        ("H", cc / 2 + axial, radial * math.cos(theta), radial * math.sin(theta)),
        (
            "H",
            cc / 2 + axial,
            -radial * math.cos(theta),
            -radial * math.sin(theta),
        ),
    ]
    return _spec(
        f"ethylene_torsion_{int(degrees):03d}",
        atoms,
        family="ethylene_torsional_diradical",
        coordinate=degrees,
        mechanism="pi_bond_breaking_torsional_diradical",
    )


def _no2_bending() -> Iterator[MoleculeSpec]:
    bond = 1.20
    for degrees in (75, 90, 105, 120, 134, 150, 170):
        half = math.radians(degrees / 2)
        atoms = [
            ("N", 0.0, 0.0, 0.0),
            ("O", bond * math.sin(half), 0.0, bond * math.cos(half)),
            ("O", -bond * math.sin(half), 0.0, bond * math.cos(half)),
        ]
        yield _spec(
            f"no2_bend_{int(degrees):03d}",
            atoms,
            family="no2_open_shell_bending",
            coordinate=degrees,
            mechanism="open_shell_orbital_reordering",
            spin=1,
        )


def _spec(
    molecule_id: str,
    atoms,
    *,
    family: str,
    coordinate: float,
    mechanism: str,
    charge: int = 0,
    spin: int = 0,
) -> MoleculeSpec:
    atom_string = "; ".join(
        f"{symbol} {x:.10f} {y:.10f} {z:.10f}" for symbol, x, y, z in atoms
    )
    return MoleculeSpec(
        molecule_id=molecule_id,
        atoms=atom_string,
        charge=charge,
        spin=spin,
        family=family,
        grid_level=3,
        metadata={
            "dataset": "mechanistic_scf_stability_atlas_v1",
            "reaction_coordinate": float(coordinate),
            "physics_mechanism": mechanism,
            "distortion_type": "mechanistic_coordinate",
        },
    )


def _label(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")
