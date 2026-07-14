from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping


def read_result_dicts(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def summarize_results(
    rows: Iterable[Mapping[str, Any]], energy_tolerance: float = 1e-5
) -> Dict[str, Any]:
    rows = list(rows)
    by_strategy: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    by_molecule: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_strategy[str(row["strategy"])].append(row)
        by_molecule[str(row["molecule"]["molecule_id"])].append(row)

    strategy_summary: Dict[str, Any] = {}
    for name, group in sorted(by_strategy.items()):
        converged = [row for row in group if row["converged"]]
        strategy_summary[name] = {
            "runs": len(group),
            "converged": len(converged),
            "convergence_rate": len(converged) / len(group) if group else 0.0,
            "median_wall_seconds": _median(
                float(row["wall_seconds"]) for row in converged
            ),
            "median_iterations": _median(int(row["cycles"]) for row in converged),
        }

    disagreements = []
    unsolved = []
    for molecule_id, group in sorted(by_molecule.items()):
        energies = [
            float(row["final_energy"])
            for row in group
            if row["converged"] and row["final_energy"] is not None
        ]
        if len(energies) >= 2:
            spread = max(energies) - min(energies)
            if spread > energy_tolerance:
                disagreements.append(
                    {"molecule_id": molecule_id, "energy_spread_hartree": spread}
                )
        if not energies:
            unsolved.append(molecule_id)

    molecule_count = len(by_molecule)
    oracle_converged = molecule_count - len(unsolved)

    return {
        "runs": len(rows),
        "molecules": molecule_count,
        "strategies": strategy_summary,
        "oracle": {
            "converged": oracle_converged,
            "convergence_rate": (
                oracle_converged / molecule_count if molecule_count else 0.0
            ),
            "unsolved_molecule_ids": unsolved,
        },
        "energy_tolerance_hartree": energy_tolerance,
        "electronic_solution_disagreements": disagreements,
    }


def format_markdown(summary: Mapping[str, Any]) -> str:
    lines = [
        "| Strategy | Converged | Rate | Median iterations | Median seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in summary["strategies"].items():
        iterations = _display(stats["median_iterations"])
        seconds = _display(stats["median_wall_seconds"])
        lines.append(
            f"| {name} | {stats['converged']}/{stats['runs']} | "
            f"{stats['convergence_rate']:.1%} | {iterations} | {seconds} |"
        )
    lines.extend(
        [
            "",
            f"Any-strategy oracle: {summary['oracle']['converged']}/"
            f"{summary['molecules']} "
            f"({summary['oracle']['convergence_rate']:.1%})",
            f"Electronic-solution disagreements: "
            f"{len(summary['electronic_solution_disagreements'])}",
        ]
    )
    return "\n".join(lines)


def _median(values: Iterable[float]) -> float | None:
    values = list(values)
    return statistics.median(values) if values else None


def _display(value: Any) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}"
