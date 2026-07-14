from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np


def analyze_frozen_transfer(
    default_path: Path, adaptive_path: Path, *, threads: int = 4
) -> Dict[str, Any]:
    default_rows = _rows_by_id(default_path)
    adaptive_rows = _rows_by_id(adaptive_path)
    molecule_ids = sorted(set(default_rows) & set(adaptive_rows))
    if not molecule_ids:
        raise ValueError("No matching default and adaptive transfer records")

    records = []
    parent_rows: Dict[str, list[dict[str, Any]]] = {}
    for molecule_id in molecule_ids:
        default = default_rows[molecule_id]
        adaptive = adaptive_rows[molecule_id]
        default_failed = not bool(default["converged"])
        decision = str(adaptive["metadata"].get("controller_decision"))
        predicted_failure = decision == "newton"
        probability = adaptive["metadata"].get("newton_probability")
        row = {
            "molecule_id": molecule_id,
            "family": str(adaptive["molecule"]["family"]),
            "atom_count": int(
                adaptive["molecule"].get("metadata", {}).get("atom_count", 0)
            ),
            "stretch_factor": adaptive["molecule"]
            .get("metadata", {})
            .get("stretch_factor"),
            "default_failed": default_failed,
            "predicted_failure": predicted_failure,
            "controller_decision": decision,
            "newton_probability": (
                float(probability) if probability is not None else None
            ),
            "adaptive_converged": bool(adaptive["converged"]),
            "default_wall_seconds": float(default["wall_seconds"]),
            "adaptive_wall_seconds": float(adaptive["wall_seconds"]),
        }
        records.append(row)
        parent_rows.setdefault(row["family"], []).append(row)

    actual = np.asarray([row["default_failed"] for row in records], dtype=bool)
    predicted = np.asarray([row["predicted_failure"] for row in records], dtype=bool)
    tp = int(np.sum(actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    fp = int(np.sum(~actual & predicted))
    tn = int(np.sum(~actual & ~predicted))
    recall = tp / (tp + fn) if tp + fn else 1.0
    specificity = tn / (tn + fp) if tn + fp else 1.0
    precision = tp / (tp + fp) if tp + fp else 1.0

    return {
        "schema_version": 1,
        "records": len(records),
        "parents": len(parent_rows),
        "default_converged": int(np.sum(~actual)),
        "default_failed": int(np.sum(actual)),
        "adaptive_converged": sum(row["adaptive_converged"] for row in records),
        "early_newton": int(np.sum(predicted)),
        "confusion": {
            "true_failure_predicted_failure": tp,
            "true_failure_predicted_continue": fn,
            "true_easy_predicted_failure": fp,
            "true_easy_predicted_continue": tn,
        },
        "failure_recall": float(recall),
        "easy_case_specificity": float(specificity),
        "failure_precision": float(precision),
        "balanced_accuracy": float((recall + specificity) / 2),
        "incorrect_predictions": [
            row for row in records if row["default_failed"] != row["predicted_failure"]
        ],
        "records_detail": records,
        "parent_summary": {
            family: {
                "geometries": len(rows),
                "default_failures": sum(row["default_failed"] for row in rows),
                "failures_caught_early": sum(
                    row["default_failed"] and row["predicted_failure"] for row in rows
                ),
                "unnecessary_interventions": sum(
                    not row["default_failed"] and row["predicted_failure"]
                    for row in rows
                ),
            }
            for family, rows in parent_rows.items()
        },
        "resource_accounting": {
            "default_wall_hours": float(
                sum(row["default_wall_seconds"] for row in records) / 3600
            ),
            "adaptive_wall_hours": float(
                sum(row["adaptive_wall_seconds"] for row in records) / 3600
            ),
            "default_cpu_hours": float(
                threads * sum(row["default_wall_seconds"] for row in records) / 3600
            ),
            "adaptive_cpu_hours": float(
                threads * sum(row["adaptive_wall_seconds"] for row in records) / 3600
            ),
            "threads_per_calculation": threads,
        },
    }


def write_transfer_analysis(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _rows_by_id(path: Path) -> Dict[str, dict[str, Any]]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        molecule_id = str(row["molecule"]["molecule_id"])
        if molecule_id in rows:
            raise ValueError(f"Duplicate molecule result {molecule_id!r}")
        rows[molecule_id] = row
    return rows
