from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any, Iterable, Iterator, Sequence

import numpy as np

from .schema import MoleculeSpec


ATLAS_FUNCTIONALS = ("lda", "pbe", "b3lyp", "pbe0", "r2scan")
ATLAS_BASES = ("def2-svp", "def2-tzvp")
ATLAS_POLICIES = (
    "default",
    "damped",
    "level_shift",
    "adiis",
    "ediis",
    "newton",
    "cascade_default_ediis_adiis_newton",
    "physics_rule",
    "adaptive",
)


def generate_dft_difficulty_atlas(
    *,
    functionals: Sequence[str] = ATLAS_FUNCTIONALS,
    bases: Sequence[str] = ATLAS_BASES,
    grid_level: int = 3,
) -> Iterator[MoleculeSpec]:
    """Generate the preregistered chemically diverse DFT-SCF difficulty atlas.

    The atlas is intentionally geometry-centric.  Each base geometry is expanded
    over exchange-correlation approximations and orbital bases so the same
    physical deformation can be used for functional and basis-transfer tests.
    With the default matrix the manifest contains more than 2,000 DFT inputs;
    evaluating the nine preregistered policies gives more than 20,000 SCF
    calculations before the separate DFT-grid audit.
    """
    base = [
        *_bond_breaking_geometries(),
        *_torsion_geometries(),
        *_proton_transfer_geometries(),
        *_charge_transfer_geometries(),
        *_open_shell_geometries(),
        *_larger_molecule_geometries(),
    ]
    yield from expand_atlas_conditions(
        base, functionals=functionals, bases=bases, grid_level=grid_level
    )


def expand_atlas_conditions(
    molecules: Iterable[MoleculeSpec],
    *,
    functionals: Sequence[str],
    bases: Sequence[str],
    grid_level: int,
) -> Iterator[MoleculeSpec]:
    for molecule in molecules:
        for functional in functionals:
            for basis in bases:
                condition = f"{_safe(functional)}_{_safe(basis)}_grid{grid_level}"
                metadata = {
                    **molecule.metadata,
                    "dataset": "dft_scf_difficulty_atlas_v1",
                    "base_molecule_id": molecule.molecule_id,
                    "benchmark_functional": functional,
                    "benchmark_basis": basis,
                    "benchmark_grid_level": grid_level,
                    "electronic_condition": condition,
                    "transfer_domain": _transfer_domain(molecule),
                }
                yield replace(
                    molecule,
                    molecule_id=f"{molecule.molecule_id}__{condition}",
                    xc=functional,
                    basis=basis,
                    grid_level=grid_level,
                    metadata=metadata,
                )


def atlas_scale_report(
    molecules: Sequence[MoleculeSpec],
    *,
    policies: Sequence[str] = ATLAS_POLICIES,
) -> dict[str, Any]:
    base_ids = {
        str(molecule.metadata.get("base_molecule_id", molecule.molecule_id))
        for molecule in molecules
    }
    domains: dict[str, int] = {}
    for molecule in molecules:
        domain = str(molecule.metadata.get("transfer_domain", "unspecified"))
        domains[domain] = domains.get(domain, 0) + 1
    return {
        "schema_version": 1,
        "manifest_records": len(molecules),
        "base_geometries": len(base_ids),
        "functionals": sorted({molecule.xc for molecule in molecules}),
        "basis_sets": sorted({molecule.basis for molecule in molecules}),
        "spin_states": sorted({molecule.spin for molecule in molecules}),
        "charges": sorted({molecule.charge for molecule in molecules}),
        "distortion_types": sorted(
            {str(molecule.metadata.get("distortion_type")) for molecule in molecules}
        ),
        "transfer_domains": dict(sorted(domains.items())),
        "policies": list(policies),
        "planned_scf_calculations": len(molecules) * len(policies),
        "scientific_question": (
            "Can early DFT-SCF trajectories predict solver difficulty across "
            "functional, basis, spin, size, and chemical-distortion transfer?"
        ),
    }


def make_transfer_split_manifest(molecules: Sequence[MoleculeSpec]) -> dict[str, Any]:
    """Define preregistered domain-transfer splits for model assessment."""
    families = sorted({molecule.family for molecule in molecules})
    by_family: dict[str, MoleculeSpec] = {}
    for molecule in molecules:
        by_family.setdefault(molecule.family, molecule)

    small_closed = [
        family
        for family, molecule in by_family.items()
        if _atom_count(molecule) <= 8 and molecule.spin == 0
    ]
    large_or_open = [
        family
        for family, molecule in by_family.items()
        if _atom_count(molecule) > 8 or molecule.spin > 0
    ]
    proton_charge = [
        family
        for family, molecule in by_family.items()
        if molecule.metadata.get("distortion_type")
        in {"proton_transfer", "charge_transfer_separation"}
    ]
    bond_torsion = [
        family
        for family, molecule in by_family.items()
        if molecule.metadata.get("distortion_type")
        in {"bond_breaking", "torsion", "ethylene_twist"}
    ]
    train = sorted(set(small_closed) & set(bond_torsion))
    if not train:
        train = families[: max(1, len(families) // 2)]
    calibration = sorted(set(small_closed) - set(train))[: max(1, len(families) // 8)]
    test = sorted(set(families) - set(train) - set(calibration))

    return {
        "schema_version": 1,
        "split_unit": "chemical_family",
        "splits": {
            "train": train,
            "calibration": calibration,
            "test": test,
        },
        "primary_split": {
            "train": train,
            "calibration": calibration,
            "test": test,
        },
        "transfer_tests": {
            "small_to_large_or_open_shell": {
                "train": sorted(set(small_closed) - set(large_or_open)),
                "test": large_or_open,
            },
            "bond_torsion_to_proton_charge_transfer": {
                "train": bond_torsion,
                "test": proton_charge,
            },
            "closed_shell_to_open_shell": {
                "train": [
                    family
                    for family, molecule in by_family.items()
                    if molecule.spin == 0
                ],
                "test": [
                    family
                    for family, molecule in by_family.items()
                    if molecule.spin > 0
                ],
            },
        },
        "functional_transfer_tests": {
            "semilocal_to_hybrid": {
                "train_functionals": ["lda", "pbe", "r2scan"],
                "test_functionals": ["b3lyp", "pbe0"],
            },
            "gga_to_meta_gga": {
                "train_functionals": ["pbe"],
                "test_functionals": ["r2scan"],
            },
        },
        "basis_transfer_tests": {
            "def2_svp_to_def2_tzvp": {
                "train_basis_sets": ["def2-svp"],
                "test_basis_sets": ["def2-tzvp"],
            }
        },
        "note": (
            "Family splits prevent near-duplicate geometries from appearing in "
            "both training and testing. Functional and basis splits are crossed "
            "with the same family-safe IDs during post-processing."
        ),
    }


def _bond_breaking_geometries() -> Iterator[MoleculeSpec]:
    specs = (
        ("h2", (("H", 0.0), ("H", 0.741)), 0, 0),
        ("n2", (("N", 0.0), ("N", 1.098)), 0, 0),
        ("o2_triplet", (("O", 0.0), ("O", 1.208)), 0, 2),
        ("f2", (("F", 0.0), ("F", 1.412)), 0, 0),
        ("co", (("C", 0.0), ("O", 1.128)), 0, 0),
        ("no_doublet", (("N", 0.0), ("O", 1.151)), 0, 1),
        ("cn_doublet", (("C", 0.0), ("N", 1.172)), 0, 1),
        ("oh_doublet", (("O", 0.0), ("H", 0.970)), 0, 1),
        ("hf", (("H", 0.0), ("F", 0.917)), 0, 0),
        ("lif", (("Li", 0.0), ("F", 1.564)), 0, 0),
        ("feo_quintet", (("Fe", 0.0), ("O", 1.620)), 0, 4),
        ("cuo_doublet", (("Cu", 0.0), ("O", 1.730)), 0, 1),
    )
    for family, atoms_1d, charge, spin in specs:
        equilibrium = atoms_1d[1][1]
        for factor in np.linspace(0.70, 4.00, 12):
            label = f"{factor:.2f}".replace(".", "p")
            yield _molecule(
                f"{family}_stretch_{label}",
                [
                    (atoms_1d[0][0], 0.0, 0.0, 0.0),
                    (atoms_1d[1][0], 0.0, 0.0, float(equilibrium * factor)),
                ],
                family=family,
                charge=charge,
                spin=spin,
                distortion_type="bond_breaking",
                coordinate=float(factor),
                size_class="small",
            )


def _torsion_geometries() -> Iterator[MoleculeSpec]:
    for degrees in range(0, 181, 15):
        yield _ethane(degrees)
        yield _h2o2(degrees)
        yield _ethylene_twist(degrees)
        yield _butane(degrees)


def _proton_transfer_geometries() -> Iterator[MoleculeSpec]:
    for index, proton_x in enumerate(np.linspace(-0.70, 0.70, 15)):
        yield _zundel(index, float(proton_x))
        yield _fhf(index, float(proton_x))
        yield _ammonium_ammonia(index, float(proton_x))


def _charge_transfer_geometries() -> Iterator[MoleculeSpec]:
    for separation in np.linspace(2.4, 6.0, 13):
        yield _nh3_f2(float(separation))
        yield _h2o_cl2(float(separation))
        yield _tcnq_like_acceptor(float(separation))


def _open_shell_geometries() -> Iterator[MoleculeSpec]:
    for angle in np.linspace(90.0, 150.0, 13):
        theta = math.radians(float(angle) / 2.0)
        r = 1.20
        yield _molecule(
            f"no2_bend_{int(angle):03d}",
            [
                ("N", 0.0, 0.0, 0.0),
                ("O", r * math.sin(theta), 0.0, r * math.cos(theta)),
                ("O", -r * math.sin(theta), 0.0, r * math.cos(theta)),
            ],
            family="no2_doublet_bend",
            spin=1,
            distortion_type="open_shell_bending",
            coordinate=float(angle),
            size_class="small",
        )
    for distance in np.linspace(1.10, 3.50, 11):
        yield _molecule(
            f"allyl_radical_central_{distance:.2f}".replace(".", "p"),
            _allyl_atoms(float(distance)),
            family="allyl_radical",
            spin=1,
            distortion_type="open_shell_delocalization",
            coordinate=float(distance),
            size_class="medium",
        )


def _larger_molecule_geometries() -> Iterator[MoleculeSpec]:
    for degrees in range(0, 181, 15):
        yield _biphenyl(degrees)
        yield _glycine_proton_transfer(degrees)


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
        coordinate=float(degrees),
        size_class="small",
    )


def _h2o2(degrees: float) -> MoleculeSpec:
    oo_distance = 1.46
    oh_distance = 0.97
    angle = math.radians(100.0)
    axial = oh_distance * math.cos(math.pi - angle)
    radial = oh_distance * math.sin(math.pi - angle)
    theta = math.radians(degrees)
    return _molecule(
        f"h2o2_torsion_{int(degrees):03d}",
        [
            ("O", -oo_distance / 2, 0.0, 0.0),
            ("O", oo_distance / 2, 0.0, 0.0),
            ("H", -oo_distance / 2 - axial, radial, 0.0),
            (
                "H",
                oo_distance / 2 + axial,
                radial * math.cos(theta),
                radial * math.sin(theta),
            ),
        ],
        family="h2o2_torsion",
        distortion_type="torsion",
        coordinate=float(degrees),
        size_class="small",
    )


def _ethylene_twist(degrees: float) -> MoleculeSpec:
    cc = 1.34
    ch = 1.09
    angle = math.radians(121.0)
    x = ch * math.cos(math.pi - angle)
    r = ch * math.sin(math.pi - angle)
    theta = math.radians(degrees)
    left = [("H", -cc / 2 - x, r, 0.0), ("H", -cc / 2 - x, -r, 0.0)]
    right = [
        ("H", cc / 2 + x, r * math.cos(theta), r * math.sin(theta)),
        ("H", cc / 2 + x, -r * math.cos(theta), -r * math.sin(theta)),
    ]
    return _molecule(
        f"ethylene_twist_{int(degrees):03d}",
        [("C", -cc / 2, 0.0, 0.0), ("C", cc / 2, 0.0, 0.0), *left, *right],
        family="ethylene_twist",
        distortion_type="ethylene_twist",
        coordinate=float(degrees),
        size_class="small",
    )


def _butane(degrees: float) -> MoleculeSpec:
    # Minimal all-trans carbon backbone plus hydrogens near tetrahedral sites.
    theta = math.radians(degrees)
    atoms = [
        ("C", -2.31, 0.0, 0.0),
        ("C", -0.77, 0.0, 0.0),
        ("C", 0.77, 0.0, 0.0),
        ("C", 2.31, 0.0, 0.0),
    ]
    for center, phase in [
        (-2.31, 0.0),
        (-0.77, 60.0),
        (0.77, degrees),
        (2.31, degrees + 60.0),
    ]:
        for offset in (0.0, 120.0, 240.0):
            phi = theta + math.radians(offset + phase)
            atoms.append(("H", center, 1.05 * math.cos(phi), 1.05 * math.sin(phi)))
    return _molecule(
        f"butane_torsion_{int(degrees):03d}",
        atoms,
        family="butane_torsion",
        distortion_type="torsion",
        coordinate=float(degrees),
        size_class="medium",
    )


def _zundel(index: int, proton_x: float) -> MoleculeSpec:
    return _molecule(
        f"zundel_transfer_{index:02d}",
        [
            ("O", -1.20, 0.0, 0.0),
            ("O", 1.20, 0.0, 0.0),
            ("H", proton_x, 0.0, 0.0),
            ("H", -1.55, 0.88, 0.0),
            ("H", -1.55, -0.88, 0.0),
            ("H", 1.55, 0.88, 0.0),
            ("H", 1.55, -0.88, 0.0),
        ],
        family="zundel_proton_transfer",
        charge=1,
        spin=0,
        distortion_type="proton_transfer",
        coordinate=proton_x,
        size_class="small",
    )


def _fhf(index: int, proton_x: float) -> MoleculeSpec:
    return _molecule(
        f"fhf_transfer_{index:02d}",
        [("F", -1.25, 0.0, 0.0), ("H", proton_x, 0.0, 0.0), ("F", 1.25, 0.0, 0.0)],
        family="fhf_anion_proton_transfer",
        charge=-1,
        distortion_type="proton_transfer",
        coordinate=proton_x,
        size_class="small",
    )


def _ammonium_ammonia(index: int, proton_x: float) -> MoleculeSpec:
    return _molecule(
        f"nh4_nh3_transfer_{index:02d}",
        [
            ("N", -1.40, 0.0, 0.0),
            ("N", 1.40, 0.0, 0.0),
            ("H", proton_x, 0.0, 0.0),
            ("H", -1.75, 0.94, 0.0),
            ("H", -1.75, -0.47, 0.81),
            ("H", -1.75, -0.47, -0.81),
            ("H", 1.75, 0.94, 0.0),
            ("H", 1.75, -0.47, 0.81),
            ("H", 1.75, -0.47, -0.81),
        ],
        family="ammonium_ammonia_transfer",
        charge=1,
        distortion_type="proton_transfer",
        coordinate=proton_x,
        size_class="medium",
    )


def _nh3_f2(separation: float) -> MoleculeSpec:
    label = f"{separation:.2f}".replace(".", "p")
    return _molecule(
        f"nh3_f2_separation_{label}",
        [
            ("N", 0.0, 0.0, 0.0),
            ("H", -0.32, 0.94, 0.0),
            ("H", -0.32, -0.47, 0.81),
            ("H", -0.32, -0.47, -0.81),
            ("F", separation, 0.0, 0.0),
            ("F", separation + 1.42, 0.0, 0.0),
        ],
        family="nh3_f2_charge_transfer",
        distortion_type="charge_transfer_separation",
        coordinate=separation,
        size_class="small",
    )


def _h2o_cl2(separation: float) -> MoleculeSpec:
    label = f"{separation:.2f}".replace(".", "p")
    return _molecule(
        f"h2o_cl2_separation_{label}",
        [
            ("O", 0.0, 0.0, 0.0),
            ("H", 0.76, 0.59, 0.0),
            ("H", -0.76, 0.59, 0.0),
            ("Cl", separation, 0.0, 0.0),
            ("Cl", separation + 1.99, 0.0, 0.0),
        ],
        family="h2o_cl2_charge_transfer",
        distortion_type="charge_transfer_separation",
        coordinate=separation,
        size_class="small",
    )


def _tcnq_like_acceptor(separation: float) -> MoleculeSpec:
    label = f"{separation:.2f}".replace(".", "p")
    return _molecule(
        f"amine_dicyanoethylene_separation_{label}",
        [
            ("N", 0.0, 0.0, 0.0),
            ("H", -0.32, 0.94, 0.0),
            ("H", -0.32, -0.47, 0.81),
            ("H", -0.32, -0.47, -0.81),
            ("C", separation, 0.0, 0.0),
            ("C", separation + 1.34, 0.0, 0.0),
            ("C", separation + 1.95, 1.05, 0.0),
            ("N", separation + 2.95, 1.05, 0.0),
            ("C", separation + 1.95, -1.05, 0.0),
            ("N", separation + 2.95, -1.05, 0.0),
        ],
        family="amine_dicyanoethylene_charge_transfer",
        distortion_type="charge_transfer_separation",
        coordinate=separation,
        size_class="medium",
    )


def _allyl_atoms(distance: float) -> list[tuple[str, float, float, float]]:
    return [
        ("C", -distance, 0.0, 0.0),
        ("C", 0.0, 0.0, 0.0),
        ("C", distance, 0.0, 0.0),
        ("H", -distance - 0.65, 0.90, 0.0),
        ("H", -distance - 0.65, -0.90, 0.0),
        ("H", 0.0, 1.08, 0.0),
        ("H", distance + 0.65, 0.90, 0.0),
        ("H", distance + 0.65, -0.90, 0.0),
    ]


def _biphenyl(degrees: float) -> MoleculeSpec:
    theta = math.radians(degrees)
    ring1 = _phenyl_ring(-1.48, 0.0)
    ring2 = [
        (symbol, 1.48 + x, y * math.cos(theta), y * math.sin(theta))
        for symbol, x, y, _ in _phenyl_ring(0.0, 0.0)
    ]
    return _molecule(
        f"biphenyl_torsion_{int(degrees):03d}",
        [*ring1, *ring2],
        family="biphenyl_torsion",
        distortion_type="torsion",
        coordinate=float(degrees),
        size_class="large",
    )


def _phenyl_ring(
    x_shift: float, y_shift: float
) -> list[tuple[str, float, float, float]]:
    atoms = []
    for index in range(6):
        angle = math.radians(60.0 * index)
        atoms.append(
            (
                "C",
                x_shift + 1.39 * math.cos(angle),
                y_shift + 1.39 * math.sin(angle),
                0.0,
            )
        )
        atoms.append(
            (
                "H",
                x_shift + 2.47 * math.cos(angle),
                y_shift + 2.47 * math.sin(angle),
                0.0,
            )
        )
    return atoms


def _glycine_proton_transfer(degrees: float) -> MoleculeSpec:
    fraction = (1.0 - math.cos(math.radians(degrees))) / 2.0
    h_x = -1.20 + 2.10 * fraction
    return _molecule(
        f"glycine_zwitterion_transfer_{int(degrees):03d}",
        [
            ("N", -1.60, 0.0, 0.0),
            ("H", -2.10, 0.86, 0.0),
            ("H", -2.10, -0.86, 0.0),
            ("C", -0.20, 0.0, 0.0),
            ("H", -0.05, 1.05, 0.0),
            ("H", -0.05, -1.05, 0.0),
            ("C", 1.20, 0.0, 0.0),
            ("O", 1.85, 1.05, 0.0),
            ("O", 1.85, -1.05, 0.0),
            ("H", h_x, -0.55, 0.0),
        ],
        family="glycine_intramolecular_proton_transfer",
        distortion_type="proton_transfer",
        coordinate=float(degrees),
        size_class="medium",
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
    size_class: str,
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
            "dataset": "dft_scf_difficulty_atlas_v1_base",
            "distortion_type": distortion_type,
            "reaction_coordinate": coordinate,
            "size_class": size_class,
        },
    )


def _transfer_domain(molecule: MoleculeSpec) -> str:
    if molecule.spin > 0:
        return "open_shell"
    if molecule.metadata.get("size_class") == "large":
        return "larger_molecule"
    return str(molecule.metadata.get("distortion_type", "unspecified"))


def _atom_count(molecule: MoleculeSpec) -> int:
    return len([record for record in molecule.atoms.split(";") if record.strip()])


def _safe(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
