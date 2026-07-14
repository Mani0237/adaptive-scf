from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .analysis import read_result_dicts


def classify_failure_mode(row: Mapping[str, Any]) -> str:
    """Assign an interpretable SCF-difficulty category from trace diagnostics."""
    molecule = row.get("molecule", {})
    metadata = molecule.get("metadata", {})
    diagnostics = row.get("diagnostics", {})
    steps = list(row.get("steps", []))
    distortion = str(metadata.get("distortion_type", "unspecified"))

    spin_contamination = diagnostics.get("spin_contamination")
    if spin_contamination is not None and abs(float(spin_contamination)) > 0.5:
        return "spin_contamination"

    gaps = _series(steps, "gap")
    if gaps and min(abs(value) for value in gaps) < 1e-3:
        return "small_gap_or_near_degeneracy"

    density_cosines = _series(steps, "density_step_cosine")
    energy_changes = _series(steps, "delta_energy")
    if (
        _oscillatory(density_cosines, threshold=0.4)
        or _sign_changes(energy_changes) >= 3
    ):
        return "oscillatory_convergence"

    if distortion in {"bond_breaking", "transition_metal_bond_stretch"}:
        return "bond_breaking_or_multireference"
    if distortion == "charge_transfer_separation":
        return "charge_transfer"
    if distortion == "proton_transfer":
        return "proton_transfer"
    if "open_shell" in distortion or int(molecule.get("spin", 0)) > 0:
        return "open_shell"
    if not row.get("converged"):
        return "unclassified_nonconvergence"
    return "converged_without_flagged_pathology"


def analyze_failure_modes(
    result_paths: Sequence[Path],
    *,
    primary_strategy: str = "default",
) -> dict[str, Any]:
    rows = [row for path in result_paths for row in read_result_dicts(path)]
    selected = [row for row in rows if row.get("strategy") == primary_strategy]
    counts = Counter(classify_failure_mode(row) for row in selected)
    by_distortion: dict[str, Counter[str]] = defaultdict(Counter)
    by_functional: dict[str, Counter[str]] = defaultdict(Counter)
    by_spin: dict[str, Counter[str]] = defaultdict(Counter)
    hard_examples = []
    for row in selected:
        label = classify_failure_mode(row)
        molecule = row.get("molecule", {})
        metadata = molecule.get("metadata", {})
        by_distortion[str(metadata.get("distortion_type", "unspecified"))][label] += 1
        by_functional[str(molecule.get("xc", "unknown"))][label] += 1
        by_spin[str(molecule.get("spin", 0))][label] += 1
        if label != "converged_without_flagged_pathology":
            hard_examples.append(
                {
                    "molecule_id": molecule.get("molecule_id"),
                    "family": molecule.get("family"),
                    "functional": molecule.get("xc"),
                    "basis": molecule.get("basis"),
                    "spin": molecule.get("spin"),
                    "converged": bool(row.get("converged")),
                    "cycles": row.get("cycles"),
                    "failure_mode": label,
                    "distortion_type": metadata.get("distortion_type"),
                    "gap": row.get("diagnostics", {}).get("gap"),
                    "spin_contamination": row.get("diagnostics", {}).get(
                        "spin_contamination"
                    ),
                }
            )
    hard_examples = sorted(
        hard_examples,
        key=lambda item: (
            item["converged"],
            -(item["cycles"] or 0),
            str(item["molecule_id"]),
        ),
    )[:50]
    return {
        "schema_version": 1,
        "strategy": primary_strategy,
        "records": len(selected),
        "failure_mode_counts": dict(sorted(counts.items())),
        "by_distortion_type": _counter_table(by_distortion),
        "by_functional": _counter_table(by_functional),
        "by_spin": _counter_table(by_spin),
        "representative_hard_examples": hard_examples,
        "interpretation": {
            "small_gap_or_near_degeneracy": (
                "Tiny early HOMO-LUMO gaps indicate weak fixed-point contraction "
                "and frequent orbital reordering."
            ),
            "oscillatory_convergence": (
                "Alternating density steps or energy sign changes indicate a "
                "poorly damped SCF fixed-point map."
            ),
            "spin_contamination": (
                "Large <S^2> excess suggests the converged determinant may not "
                "represent the intended spin state."
            ),
        },
    }


def write_failure_mode_analysis(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _series(steps: Sequence[Mapping[str, Any]], key: str) -> list[float]:
    values = []
    for step in steps:
        value = step.get(key)
        if value is None:
            continue
        value = float(value)
        if np.isfinite(value):
            values.append(value)
    return values


def _sign_changes(values: Sequence[float]) -> int:
    signs = [np.sign(value) for value in values if value != 0]
    return sum(left != right for left, right in zip(signs, signs[1:]))


def _oscillatory(values: Sequence[float], *, threshold: float) -> bool:
    if len(values) < 4:
        return False
    return sum(value < -threshold for value in values[-4:]) >= 2


def _counter_table(table: Mapping[str, Counter[str]]) -> dict[str, dict[str, int]]:
    return {
        group: dict(sorted(counter.items())) for group, counter in sorted(table.items())
    }
