from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .analysis import read_result_dicts
from .diverse import generate_diverse_challenge
from .mechanistic import generate_mechanistic_atlas
from .schema import MoleculeSpec


GRID_AUDIT_FUNCTIONALS = ("pbe", "b3lyp", "pbe0", "r2scan")
GRID_AUDIT_BASES = ("def2-svp", "def2-tzvp")
GRID_AUDIT_LEVELS = (1, 2, 3, 5)
GRID_AUDIT_POLICIES = ("default", "newton", "physics_rule", "adaptive")
GRID_AUDIT_BASE_IDS = (
    "h2_dissociation_2p80",
    "n2_dissociation_2p20",
    "n2_dissociation_3p50",
    "h4_rectangle_0p95",
    "h4_rectangle_1p00",
    "ethylene_torsion_085",
    "ethylene_torsion_090",
    "no2_bend_090",
    "no2_bend_134",
    "zundel_transfer_03",
)


def generate_grid_sensitivity_audit() -> list[MoleculeSpec]:
    pool = {
        molecule.molecule_id: molecule
        for molecule in (
            *generate_mechanistic_atlas(),
            *generate_diverse_challenge(),
        )
    }
    missing = sorted(set(GRID_AUDIT_BASE_IDS) - set(pool))
    if missing:
        raise ValueError(f"Missing grid-audit base geometries: {missing}")
    output = []
    for base_id in GRID_AUDIT_BASE_IDS:
        molecule = pool[base_id]
        for xc in GRID_AUDIT_FUNCTIONALS:
            for basis in GRID_AUDIT_BASES:
                for level in GRID_AUDIT_LEVELS:
                    condition = f"{xc}_{basis}_grid{level}"
                    output.append(
                        replace(
                            molecule,
                            molecule_id=f"{base_id}__{condition}",
                            xc=xc,
                            basis=basis,
                            grid_level=level,
                            metadata={
                                **molecule.metadata,
                                "dataset": "dft_grid_sensitivity_audit_v1",
                                "base_molecule_id": base_id,
                                "benchmark_functional": xc,
                                "benchmark_basis": basis,
                                "grid_audit_level": level,
                                "electronic_condition": condition,
                            },
                        )
                    )
    return output


def analyze_grid_sensitivity(
    rows: Iterable[Mapping[str, Any]],
    *,
    reference_grid: int = 5,
    energy_tolerance: float = 1e-5,
    dipole_tolerance: float = 0.05,
    grid_electron_tolerance: float = 1e-4,
) -> dict[str, Any]:
    rows = list(rows)
    keyed = {}
    for row in rows:
        molecule = row["molecule"]
        metadata = molecule.get("metadata", {})
        key = (
            metadata.get("base_molecule_id"),
            molecule["xc"],
            molecule["basis"],
            row["strategy"],
            int(molecule["grid_level"]),
        )
        keyed[key] = row

    comparisons = []
    grouped = defaultdict(list)
    for key, row in keyed.items():
        base_id, xc, basis, strategy, level = key
        reference = keyed.get((base_id, xc, basis, strategy, reference_grid))
        if level == reference_grid or reference is None:
            continue
        record = _compare_grid_rows(
            row,
            reference,
            energy_tolerance=energy_tolerance,
            dipole_tolerance=dipole_tolerance,
            grid_electron_tolerance=grid_electron_tolerance,
        )
        record.update(
            {
                "base_molecule_id": base_id,
                "functional": xc,
                "basis": basis,
                "strategy": strategy,
                "grid_level": level,
                "reference_grid": reference_grid,
            }
        )
        comparisons.append(record)
        grouped[(xc, strategy, level)].append(record)

    strata = {}
    for (xc, strategy, level), group in sorted(grouped.items()):
        energy_errors = [
            row["absolute_energy_error_hartree"]
            for row in group
            if row["absolute_energy_error_hartree"] is not None
        ]
        dipole_errors = [
            row["dipole_vector_error_debye"]
            for row in group
            if row["dipole_vector_error_debye"] is not None
        ]
        electron_errors = [
            row["absolute_grid_electron_count_error"]
            for row in group
            if row["absolute_grid_electron_count_error"] is not None
        ]
        strata[f"{xc}|{strategy}|grid{level}"] = {
            "comparisons": len(group),
            "both_converged": sum(row["both_converged"] for row in group),
            "grid_sensitive": sum(row["grid_sensitive"] for row in group),
            "median_absolute_energy_error_hartree": (
                statistics.median(energy_errors) if energy_errors else None
            ),
            "maximum_absolute_energy_error_hartree": (
                max(energy_errors) if energy_errors else None
            ),
            "median_dipole_vector_error_debye": (
                statistics.median(dipole_errors) if dipole_errors else None
            ),
            "maximum_grid_electron_count_error": (
                max(electron_errors) if electron_errors else None
            ),
        }

    return {
        "schema_version": 1,
        "reference_grid_level": reference_grid,
        "energy_tolerance_hartree": energy_tolerance,
        "dipole_tolerance_debye": dipole_tolerance,
        "grid_electron_tolerance": grid_electron_tolerance,
        "records": len(rows),
        "comparisons": comparisons,
        "stratified": strata,
        "grid_sensitive_count": sum(row["grid_sensitive"] for row in comparisons),
    }


def analyze_grid_files(paths: Sequence[Path], **kwargs) -> dict[str, Any]:
    rows = [row for path in paths for row in read_result_dicts(path)]
    return analyze_grid_sensitivity(rows, **kwargs)


def write_grid_analysis(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _compare_grid_rows(
    row,
    reference,
    *,
    energy_tolerance,
    dipole_tolerance,
    grid_electron_tolerance,
):
    both_converged = bool(row.get("converged") and reference.get("converged"))
    energy_error = None
    dipole_error = None
    electron_error = row.get("diagnostics", {}).get("grid_electron_count_error")
    if electron_error is not None:
        electron_error = abs(float(electron_error))
    if (
        both_converged
        and row.get("final_energy") is not None
        and reference.get("final_energy") is not None
    ):
        energy_error = abs(
            float(row["final_energy"]) - float(reference["final_energy"])
        )
    left_dipole = row.get("diagnostics", {}).get("dipole_debye")
    right_dipole = reference.get("diagnostics", {}).get("dipole_debye")
    if both_converged and left_dipole is not None and right_dipole is not None:
        dipole_error = float(
            np.linalg.norm(np.asarray(left_dipole) - np.asarray(right_dipole))
        )
    sensitive = (
        not both_converged
        or (energy_error is not None and energy_error > energy_tolerance)
        or (dipole_error is not None and dipole_error > dipole_tolerance)
        or (electron_error is not None and electron_error > grid_electron_tolerance)
    )
    return {
        "both_converged": both_converged,
        "absolute_energy_error_hartree": energy_error,
        "dipole_vector_error_debye": dipole_error,
        "absolute_grid_electron_count_error": electron_error,
        "grid_sensitive": bool(sensitive),
    }
