from __future__ import annotations

import gc
import json
import random
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import joblib
import numpy as np

from .controller import run_adaptive_calculation
from .io import acquire_output_lock, append_results, read_molecules
from .runner import run_calculation
from .strategies import get_strategy


METHODS = ("adaptive", "newton")


def paired_schedule(
    molecule_ids: Sequence[str],
    repeats: int,
    seed: int,
    methods: tuple[str, str] = METHODS,
) -> list[tuple[int, str, str, int]]:
    """Return (repeat, molecule_id, method, within-pair position) entries."""
    if len(set(methods)) != 2:
        raise ValueError("Paired schedule requires two distinct methods")
    schedule = []
    for repeat in range(1, repeats + 1):
        rng = random.Random(seed + repeat)
        shuffled = list(molecule_ids)
        rng.shuffle(shuffled)
        first_count = len(shuffled) // 2
        if len(shuffled) % 2 and repeat % 2 == 0:
            first_count += 1
        first_methods = [methods[0]] * first_count + [methods[1]] * (
            len(shuffled) - first_count
        )
        rng.shuffle(first_methods)
        for molecule_id, first_method in zip(shuffled, first_methods):
            second_method = methods[1] if first_method == methods[0] else methods[0]
            order = (first_method, second_method)
            for position, method in enumerate(order, start=1):
                schedule.append((repeat, molecule_id, method, position))
    return schedule


def read_completed_pairs(path: Path) -> set[tuple[str, int, str]]:
    if not path.exists():
        return set()
    completed = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                metadata = row["metadata"]["paired_benchmark"]
                completed.add(
                    (
                        row["molecule"]["molecule_id"],
                        int(metadata["repeat"]),
                        str(metadata["method"]),
                    )
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid paired result at {path}:{line_number}"
                ) from exc
    return completed


def run_paired_benchmark(
    input_path: Path,
    output_path: Path,
    model_path: Path,
    *,
    repeats: int = 3,
    seed: int = 20260702,
    decision_cycle: int = 5,
    threshold: float = 0.68,
    max_cycle: int = 50,
    comparator: str = "newton",
    comparator_model_path: Path | None = None,
    limit: int | None = None,
    resume: bool = False,
) -> int:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if comparator not in {"newton", "heuristic", "density_reuse"}:
        raise ValueError("comparator must be 'newton', 'heuristic', or 'density_reuse'")
    if comparator == "heuristic" and comparator_model_path is None:
        raise ValueError("heuristic comparator requires comparator_model_path")
    molecules = list(read_molecules(input_path))
    if limit is not None:
        molecules = molecules[:limit]
    by_id = {molecule.molecule_id: molecule for molecule in molecules}
    if len(by_id) != len(molecules):
        raise ValueError("Paired benchmark input contains duplicate molecule IDs")
    methods = ("adaptive", comparator)
    schedule = paired_schedule(list(by_id), repeats, seed, methods=methods)
    bundle = joblib.load(model_path)
    comparator_bundle = (
        joblib.load(comparator_model_path)
        if comparator_model_path is not None
        else None
    )
    completed = read_completed_pairs(output_path) if resume else set()
    output_lock = acquire_output_lock(output_path)
    written = 0
    try:
        for repeat, molecule_id, method, position in schedule:
            key = (molecule_id, repeat, method)
            if key in completed:
                print(f"r{repeat} {molecule_id:30s} {method:8s} skipped")
                continue
            molecule = by_id[molecule_id]
            gc.collect()
            if method == "adaptive":
                result = run_adaptive_calculation(
                    molecule,
                    bundle,
                    model_path=model_path,
                    decision_cycle=decision_cycle,
                    threshold=threshold,
                    max_cycle=max_cycle,
                    newton_start="fresh",
                    late_fallback=True,
                )
            elif method == "newton":
                result = run_calculation(
                    molecule, get_strategy("newton"), max_cycle=max_cycle
                )
            elif method == "density_reuse":
                result = run_adaptive_calculation(
                    molecule,
                    bundle,
                    model_path=model_path,
                    decision_cycle=decision_cycle,
                    threshold=threshold,
                    max_cycle=max_cycle,
                    newton_start="density",
                    late_fallback=True,
                )
            else:
                result = run_adaptive_calculation(
                    molecule,
                    comparator_bundle,
                    model_path=comparator_model_path,
                    decision_cycle=decision_cycle,
                    threshold=0.5,
                    max_cycle=max_cycle,
                    newton_start="fresh",
                    late_fallback=True,
                )
            result.strategy = f"paired_{method}_r{repeat:02d}"
            result.settings["paired_benchmark_seed"] = seed
            result.metadata["paired_benchmark"] = {
                "schema_version": 1,
                "repeat": repeat,
                "method": method,
                "position_within_pair": position,
                "seed": seed,
            }
            append_results(output_path, [result])
            completed.add(key)
            written += 1
            state = "converged" if result.converged else "failed"
            print(
                f"r{repeat} {molecule_id:30s} {method:13s} "
                f"{state:9s} position={position} seconds={result.wall_seconds:.3f}"
            )
    finally:
        output_lock.close()
    return written


def analyze_paired_benchmark(
    path: Path,
    *,
    right_method: str = "newton",
    bootstrap_samples: int = 10000,
    seed: int = 20260702,
) -> Dict[str, Any]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                rows.append(json.loads(line))
    pairs: Dict[tuple[str, int], Dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        metadata = row["metadata"]["paired_benchmark"]
        key = (row["molecule"]["molecule_id"], int(metadata["repeat"]))
        method = str(metadata["method"])
        if method in pairs.setdefault(key, {}):
            raise ValueError(f"Duplicate paired result for {key} and {method}")
        pairs[key][method] = row
    methods_expected = {"adaptive", right_method}
    complete = {
        key: methods
        for key, methods in pairs.items()
        if set(methods) == methods_expected
    }
    if not complete:
        raise ValueError(f"No complete adaptive/{right_method} pairs")

    differences = []
    ratios = []
    parent_differences: Dict[str, list[float]] = {}
    order_differences: Dict[str, list[float]] = {
        "adaptive_first": [],
        f"{right_method}_first": [],
    }
    convergence = {method: 0 for method in methods_expected}
    for methods in complete.values():
        adaptive = methods["adaptive"]
        right = methods[right_method]
        difference = float(adaptive["wall_seconds"]) - float(right["wall_seconds"])
        differences.append(difference)
        ratios.append(float(adaptive["wall_seconds"]) / float(right["wall_seconds"]))
        family = str(adaptive["molecule"]["family"])
        parent_differences.setdefault(family, []).append(difference)
        first = (
            "adaptive_first"
            if adaptive["metadata"]["paired_benchmark"]["position_within_pair"] == 1
            else f"{right_method}_first"
        )
        order_differences[first].append(difference)
        convergence["adaptive"] += int(bool(adaptive["converged"]))
        convergence[right_method] += int(bool(right["converged"]))

    parent_means = {
        family: float(np.mean(values)) for family, values in parent_differences.items()
    }
    values = np.asarray(list(parent_means.values()))
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        values, size=(bootstrap_samples, len(values)), replace=True
    ).mean(axis=1)
    return {
        "schema_version": 1,
        "records": len(rows),
        "complete_pairs": len(complete),
        "incomplete_pairs": len(pairs) - len(complete),
        "parents": len(parent_means),
        "left_method": "adaptive",
        "right_method": right_method,
        "adaptive_converged": convergence["adaptive"],
        f"{right_method}_converged": convergence[right_method],
        f"mean_adaptive_minus_{right_method}_seconds": float(np.mean(differences)),
        f"median_adaptive_minus_{right_method}_seconds": float(np.median(differences)),
        f"mean_adaptive_over_{right_method}_ratio": float(np.mean(ratios)),
        "parent_clustered_ci95_seconds": [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        "probability_adaptive_is_faster": float(np.mean(draws < 0)),
        "order_effect": {
            name: {
                "pairs": len(values),
                "mean_difference_seconds": (float(np.mean(values)) if values else None),
            }
            for name, values in order_differences.items()
        },
        "parent_mean_differences_seconds": parent_means,
    }


def write_paired_analysis(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def project_discordant_pairs_to_population(
    paired_path: Path,
    population_path: Path,
    *,
    right_method: str,
    bootstrap_samples: int = 10000,
    seed: int = 20260703,
) -> Dict[str, Any]:
    """Project repeated discordant-case differences over the full population."""
    paired_rows = [
        json.loads(line)
        for line in paired_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    population_rows = [
        json.loads(line)
        for line in population_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grouped: Dict[tuple[str, int], Dict[str, Mapping[str, Any]]] = {}
    for row in paired_rows:
        metadata = row["metadata"]["paired_benchmark"]
        key = (row["molecule"]["molecule_id"], int(metadata["repeat"]))
        grouped.setdefault(key, {})[str(metadata["method"])] = row
    molecule_differences: Dict[str, list[float]] = {}
    for (molecule_id, _), methods in grouped.items():
        if {"adaptive", right_method} <= set(methods):
            difference = float(methods["adaptive"]["wall_seconds"]) - float(
                methods[right_method]["wall_seconds"]
            )
            molecule_differences.setdefault(molecule_id, []).append(difference)
    molecule_means = {
        molecule_id: float(np.mean(values))
        for molecule_id, values in molecule_differences.items()
    }

    family_sizes: Dict[str, int] = {}
    molecule_families: Dict[str, str] = {}
    for row in population_rows:
        family = str(row["family"])
        molecule_id = str(row["molecule_id"])
        family_sizes[family] = family_sizes.get(family, 0) + 1
        molecule_families[molecule_id] = family
    parent_effects = {family: 0.0 for family in family_sizes}
    for molecule_id, difference in molecule_means.items():
        family = molecule_families[molecule_id]
        parent_effects[family] += difference / family_sizes[family]

    values = np.asarray(list(parent_effects.values()))
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        values, size=(bootstrap_samples, len(values)), replace=True
    ).mean(axis=1)
    return {
        "schema_version": 1,
        "right_method": right_method,
        "population_geometries": len(population_rows),
        "population_parents": len(parent_effects),
        "discordant_geometries": len(molecule_means),
        "mean_adaptive_minus_comparator_seconds": float(np.mean(values)),
        "parent_clustered_ci95_seconds": [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        "probability_adaptive_is_faster": float(np.mean(draws < 0)),
        "parent_mean_differences_seconds": parent_effects,
        "discordant_molecule_mean_differences_seconds": molecule_means,
    }
