from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .analysis import read_result_dicts
from .elements import ATOMIC_NUMBER
from .io import read_molecules
from .schema import MoleculeSpec


DEFAULT_POLICIES = (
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


def validate_diverse_manifest(
    molecules: Iterable[MoleculeSpec],
) -> dict[str, Any]:
    molecules = list(molecules)
    ids = [molecule.molecule_id for molecule in molecules]
    duplicate_ids = sorted(
        molecule_id for molecule_id, count in Counter(ids).items() if count > 1
    )
    invalid: list[dict[str, str]] = []
    conditions: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for molecule in molecules:
        try:
            nuclear_charge = sum(
                ATOMIC_NUMBER[token.split()[0]] for token in molecule.atoms.split(";")
            )
            electrons = nuclear_charge - molecule.charge
            if molecule.spin < 0 or molecule.spin > electrons:
                raise ValueError("spin is outside the electron-count range")
            if (electrons - molecule.spin) % 2:
                raise ValueError(
                    "electron count and PySCF spin have inconsistent parity"
                )
        except (KeyError, ValueError) as exc:
            invalid.append({"molecule_id": molecule.molecule_id, "reason": str(exc)})
        base_id = str(molecule.metadata.get("base_molecule_id", molecule.molecule_id))
        conditions[base_id].add((molecule.xc, molecule.basis))

    condition_counts = Counter(len(value) for value in conditions.values())
    return {
        "schema_version": 1,
        "records": len(molecules),
        "base_geometries": len(conditions),
        "families": len({molecule.family for molecule in molecules}),
        "functionals": sorted({molecule.xc for molecule in molecules}),
        "basis_sets": sorted({molecule.basis for molecule in molecules}),
        "charges": sorted({molecule.charge for molecule in molecules}),
        "spins": sorted({molecule.spin for molecule in molecules}),
        "distortion_types": sorted(
            {
                str(molecule.metadata.get("distortion_type", "unspecified"))
                for molecule in molecules
            }
        ),
        "electronic_conditions_per_geometry": {
            str(count): frequency
            for count, frequency in sorted(condition_counts.items())
        },
        "duplicate_molecule_ids": duplicate_ids,
        "invalid_electronic_states": invalid,
        "valid": not duplicate_ids and not invalid,
    }


def validate_family_splits(
    molecules: Iterable[MoleculeSpec], split_manifest: Mapping[str, Any]
) -> dict[str, Any]:
    families = {molecule.family for molecule in molecules}
    splits = split_manifest["splits"]
    assignments = {
        family: split_name
        for split_name, split_families in splits.items()
        for family in split_families
    }
    listed = [family for split_families in splits.values() for family in split_families]
    duplicates = sorted(
        family for family, count in Counter(listed).items() if count > 1
    )
    missing = sorted(families - set(assignments))
    unknown = sorted(set(assignments) - families)
    return {
        "split_unit": "family",
        "families": len(families),
        "counts": {name: len(set(values)) for name, values in splits.items()},
        "duplicate_families": duplicates,
        "missing_families": missing,
        "unknown_families": unknown,
        "valid": not duplicates and not missing and not unknown,
    }


def analyze_diverse_benchmark(
    manifest_path: Path,
    result_paths: Sequence[Path],
    *,
    expected_policies: Sequence[str] = DEFAULT_POLICIES,
    threads: int = 4,
    energy_tolerance: float = 1e-5,
    bootstrap_samples: int = 10000,
    seed: int = 20260705,
) -> dict[str, Any]:
    molecules = list(read_molecules(manifest_path))
    manifest = validate_diverse_manifest(molecules)
    molecule_by_id = {molecule.molecule_id: molecule for molecule in molecules}
    rows = [row for path in result_paths for row in read_result_dicts(path)]

    keyed: dict[tuple[str, str], Mapping[str, Any]] = {}
    duplicates = []
    unexpected = []
    for row in rows:
        molecule_id = str(row["molecule"]["molecule_id"])
        strategy = str(row["strategy"])
        key = (molecule_id, strategy)
        if molecule_id not in molecule_by_id or strategy not in expected_policies:
            unexpected.append({"molecule_id": molecule_id, "strategy": strategy})
        if key in keyed:
            duplicates.append({"molecule_id": molecule_id, "strategy": strategy})
        keyed[key] = row

    expected = {
        (molecule_id, strategy)
        for molecule_id in molecule_by_id
        for strategy in expected_policies
    }
    missing = sorted(expected - set(keyed))
    policy_summary = {
        strategy: _summarize_policy(
            [
                keyed[(molecule_id, strategy)]
                for molecule_id in molecule_by_id
                if (molecule_id, strategy) in keyed
            ],
            expected=len(molecule_by_id),
            threads=threads,
        )
        for strategy in expected_policies
    }

    energy_checks = _energy_checks(
        keyed, molecule_by_id, energy_tolerance=energy_tolerance
    )
    strata = _stratified_summary(keyed, molecule_by_id, expected_policies)
    comparisons = {}
    for comparator in expected_policies:
        if comparator == "adaptive":
            continue
        comparisons[comparator] = _paired_policy_comparison(
            keyed,
            molecule_by_id,
            left="adaptive",
            right=comparator,
            energy_tolerance=energy_tolerance,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )

    return {
        "schema_version": 1,
        "manifest": manifest,
        "result_files": [str(path) for path in result_paths],
        "expected_policies": list(expected_policies),
        "expected_records": len(expected),
        "observed_unique_records": len(keyed),
        "coverage_fraction": len(set(keyed) & expected) / len(expected)
        if expected
        else 1.0,
        "missing_records": [
            {"molecule_id": molecule_id, "strategy": strategy}
            for molecule_id, strategy in missing
        ],
        "duplicate_records": duplicates,
        "unexpected_records": unexpected,
        "policies": policy_summary,
        "stratified": strata,
        "energy_validation": energy_checks,
        "electronic_state_validation": _electronic_state_checks(keyed, molecule_by_id),
        "spin_validation": _spin_checks(keyed, molecule_by_id),
        "adaptive_comparisons": comparisons,
        "resource_accounting": {
            "threads_per_calculation": threads,
            "estimated_core_hours": sum(
                float(row.get("wall_seconds", 0.0)) * threads for row in keyed.values()
            )
            / 3600.0,
            "note": (
                "Wall-time-derived core-hours; report scheduler TotalCPU separately "
                "from sacct for the final HPC claim."
            ),
        },
        "analysis_complete": (
            not missing and not duplicates and not unexpected and manifest["valid"]
        ),
    }


def write_benchmark_analysis(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _summarize_policy(
    rows: Sequence[Mapping[str, Any]], *, expected: int, threads: int
) -> dict[str, Any]:
    converged = [row for row in rows if row.get("converged")]
    walls = [float(row["wall_seconds"]) for row in rows]
    return {
        "expected": expected,
        "observed": len(rows),
        "converged": len(converged),
        "convergence_rate_observed": len(converged) / len(rows) if rows else None,
        "mean_wall_seconds_all": float(np.mean(walls)) if walls else None,
        "median_wall_seconds_all": statistics.median(walls) if walls else None,
        "total_wall_hours": sum(walls) / 3600.0,
        "estimated_core_hours": sum(walls) * threads / 3600.0,
    }


def _energy_checks(keyed, molecule_by_id, *, energy_tolerance):
    disagreements = []
    comparable = 0
    for molecule_id in molecule_by_id:
        reference = keyed.get((molecule_id, "newton"))
        if not reference or not reference.get("converged"):
            continue
        reference_energy = reference.get("final_energy")
        if reference_energy is None:
            continue
        for (candidate_id, strategy), row in keyed.items():
            if candidate_id != molecule_id or strategy == "newton":
                continue
            if not row.get("converged") or row.get("final_energy") is None:
                continue
            comparable += 1
            difference = abs(float(row["final_energy"]) - float(reference_energy))
            if difference > energy_tolerance:
                disagreements.append(
                    {
                        "molecule_id": molecule_id,
                        "strategy": strategy,
                        "absolute_difference_hartree": difference,
                    }
                )
    return {
        "reference_policy": "newton",
        "tolerance_hartree": energy_tolerance,
        "comparable_results": comparable,
        "disagreements": disagreements,
    }


def _stratified_summary(keyed, molecule_by_id, policies):
    dimensions = {
        "functional": lambda molecule: molecule.xc,
        "basis": lambda molecule: molecule.basis,
        "distortion_type": lambda molecule: str(
            molecule.metadata.get("distortion_type", "unspecified")
        ),
        "charge": lambda molecule: str(molecule.charge),
        "spin": lambda molecule: str(molecule.spin),
        "shell_class": lambda molecule: (
            "closed_shell" if molecule.spin == 0 else "open_shell"
        ),
        "family": lambda molecule: molecule.family,
    }
    output = {}
    for name, getter in dimensions.items():
        groups = defaultdict(list)
        for molecule_id, molecule in molecule_by_id.items():
            groups[getter(molecule)].append(molecule_id)
        output[name] = {}
        for group, molecule_ids in sorted(groups.items()):
            output[name][group] = {}
            for policy in policies:
                rows = [
                    keyed[(molecule_id, policy)]
                    for molecule_id in molecule_ids
                    if (molecule_id, policy) in keyed
                ]
                output[name][group][policy] = _summarize_policy(
                    rows, expected=len(molecule_ids), threads=1
                )
    return output


def _spin_checks(keyed, molecule_by_id, contamination_tolerance=0.5):
    checked = 0
    missing = []
    flagged = []
    for (molecule_id, strategy), row in keyed.items():
        molecule = molecule_by_id.get(molecule_id)
        if molecule is None or molecule.spin == 0 or not row.get("converged"):
            continue
        contamination = row.get("diagnostics", {}).get("spin_contamination")
        if contamination is None:
            missing.append({"molecule_id": molecule_id, "strategy": strategy})
            continue
        checked += 1
        if abs(float(contamination)) > contamination_tolerance:
            flagged.append(
                {
                    "molecule_id": molecule_id,
                    "strategy": strategy,
                    "spin_contamination": float(contamination),
                }
            )
    return {
        "absolute_contamination_tolerance": contamination_tolerance,
        "checked_converged_open_shell_results": checked,
        "missing_diagnostics": missing,
        "flagged_results": flagged,
    }


def _electronic_state_checks(
    keyed,
    molecule_by_id,
    *,
    dipole_tolerance_debye=0.1,
    mulliken_charge_tolerance=0.1,
    spin_square_tolerance=0.1,
):
    compared = Counter()
    disagreements = []
    for molecule_id in molecule_by_id:
        reference = keyed.get((molecule_id, "newton"))
        if not reference or not reference.get("converged"):
            continue
        for (candidate_id, strategy), row in keyed.items():
            if (
                candidate_id != molecule_id
                or strategy == "newton"
                or not row.get("converged")
            ):
                continue
            reasons = _observable_disagreements(
                row,
                reference,
                dipole_tolerance_debye=dipole_tolerance_debye,
                mulliken_charge_tolerance=mulliken_charge_tolerance,
                spin_square_tolerance=spin_square_tolerance,
            )
            for reason in reasons:
                compared[reason["observable"]] += 1
                if reason["disagrees"]:
                    disagreements.append(
                        {
                            "molecule_id": molecule_id,
                            "strategy": strategy,
                            **reason,
                        }
                    )
    return {
        "reference_policy": "newton",
        "tolerances": {
            "dipole_vector_debye": dipole_tolerance_debye,
            "maximum_mulliken_charge": mulliken_charge_tolerance,
            "spin_square": spin_square_tolerance,
        },
        "comparisons_by_observable": dict(compared),
        "disagreements": disagreements,
    }


def _paired_policy_comparison(
    keyed,
    molecule_by_id,
    *,
    left,
    right,
    energy_tolerance,
    bootstrap_samples,
    seed,
):
    differences = []
    families = []
    excluded = Counter()
    for molecule_id, molecule in molecule_by_id.items():
        left_row = keyed.get((molecule_id, left))
        right_row = keyed.get((molecule_id, right))
        if left_row is None or right_row is None:
            excluded["missing"] += 1
            continue
        if not left_row.get("converged") or not right_row.get("converged"):
            excluded["nonconverged"] += 1
            continue
        if (
            left_row.get("final_energy") is None
            or right_row.get("final_energy") is None
        ):
            excluded["missing_energy"] += 1
            continue
        if (
            abs(float(left_row["final_energy"]) - float(right_row["final_energy"]))
            > energy_tolerance
        ):
            excluded["energy_disagreement"] += 1
            continue
        observable_disagreements = _observable_disagreements(left_row, right_row)
        if any(item["disagrees"] for item in observable_disagreements):
            excluded["electronic_state_disagreement"] += 1
            continue
        differences.append(
            float(left_row["wall_seconds"]) - float(right_row["wall_seconds"])
        )
        families.append(molecule.family)

    interval = _clustered_interval(
        differences, families, bootstrap_samples=bootstrap_samples, seed=seed
    )
    return {
        "difference": f"{left}_minus_{right}",
        "comparable_calculations": len(differences),
        "excluded": dict(excluded),
        "mean_wall_seconds": float(np.mean(differences)) if differences else None,
        "median_wall_seconds": (
            statistics.median(differences) if differences else None
        ),
        "parent_clustered_95_percent_interval": interval,
    }


def _observable_disagreements(
    left,
    right,
    *,
    dipole_tolerance_debye=0.1,
    mulliken_charge_tolerance=0.1,
    spin_square_tolerance=0.1,
):
    left_diagnostics = left.get("diagnostics", {})
    right_diagnostics = right.get("diagnostics", {})
    results = []
    left_dipole = left_diagnostics.get("dipole_debye")
    right_dipole = right_diagnostics.get("dipole_debye")
    if left_dipole is not None and right_dipole is not None:
        difference = float(
            np.linalg.norm(
                np.asarray(left_dipole, dtype=float)
                - np.asarray(right_dipole, dtype=float)
            )
        )
        results.append(
            {
                "observable": "dipole_vector_debye",
                "difference": difference,
                "disagrees": difference > dipole_tolerance_debye,
            }
        )
    left_charges = left_diagnostics.get("mulliken_charges")
    right_charges = right_diagnostics.get("mulliken_charges")
    if left_charges is not None and right_charges is not None:
        difference = float(
            np.max(
                np.abs(
                    np.asarray(left_charges, dtype=float)
                    - np.asarray(right_charges, dtype=float)
                )
            )
        )
        results.append(
            {
                "observable": "maximum_mulliken_charge",
                "difference": difference,
                "disagrees": difference > mulliken_charge_tolerance,
            }
        )
    left_spin = left_diagnostics.get("spin_square")
    right_spin = right_diagnostics.get("spin_square")
    if left_spin is not None and right_spin is not None:
        difference = abs(float(left_spin) - float(right_spin))
        results.append(
            {
                "observable": "spin_square",
                "difference": difference,
                "disagrees": difference > spin_square_tolerance,
            }
        )
    return results


def _clustered_interval(values, groups, *, bootstrap_samples, seed):
    if not values:
        return None
    by_group = defaultdict(list)
    for value, group in zip(values, groups):
        by_group[group].append(float(value))
    names = sorted(by_group)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(bootstrap_samples):
        selected = rng.choice(names, size=len(names), replace=True)
        sample = [value for name in selected for value in by_group[name]]
        draws.append(float(np.mean(sample)))
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return [float(lower), float(upper)]
