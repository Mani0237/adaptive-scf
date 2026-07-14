from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from .modeling import (
    _make_model,
    build_early_warning_dataset,
    load_jsonl,
)


HEURISTICS = {
    "small_gap": ("last_gap", -1.0),
    "large_gradient": ("last_gradient_log10", 1.0),
    "large_density_change": ("last_density_change_log10", 1.0),
    "large_energy_residual": ("last_abs_delta_energy_log10", 1.0),
    "energy_oscillation": ("delta_energy_sign_changes", 1.0),
}


def nested_policy_comparison(
    baseline_path: Path,
    newton_path: Path,
    *,
    prefix_cycles: int = 5,
    energy_tolerance: float = 1e-5,
) -> Dict[str, Any]:
    baseline_rows = load_jsonl(baseline_path)
    newton_rows = load_jsonl(newton_path)
    features, labels, groups, molecule_ids = build_early_warning_dataset(
        baseline_rows,
        newton_rows,
        prefix_cycles=prefix_cycles,
        energy_tolerance=energy_tolerance,
    )
    feature_names = sorted(features[0])
    matrix = np.asarray(
        [[row.get(name, np.nan) for name in feature_names] for row in features],
        dtype=float,
    )
    target = np.asarray(labels, dtype=int)
    group_array = np.asarray(groups)
    default_by_id = {
        row["molecule"]["molecule_id"]: row
        for row in baseline_rows
        if row["strategy"] == "default"
    }
    newton_by_id = {
        row["molecule"]["molecule_id"]: row
        for row in newton_rows
        if row["strategy"] == "newton"
    }
    costs = _cost_arrays(
        molecule_ids, default_by_id, newton_by_id, prefix_cycles=prefix_cycles
    )

    outer = LeaveOneGroupOut()
    probabilities = np.zeros(len(target))
    chosen_thresholds: Dict[str, float] = {}
    for train_index, test_index in outer.split(matrix, target, group_array):
        inner_groups = group_array[train_index]
        inner = LeaveOneGroupOut()
        inner_model = _make_model(7, len(feature_names))
        inner_probability = cross_val_predict(
            inner_model,
            matrix[train_index],
            target[train_index],
            groups=inner_groups,
            cv=inner,
            method="predict_proba",
        )[:, 1]
        threshold, _ = select_probability_threshold(
            inner_probability,
            costs["early"][train_index],
            costs["default_then_fallback"][train_index],
        )
        held_out = str(group_array[test_index][0])
        chosen_thresholds[held_out] = threshold
        outer_model = _make_model(7, len(feature_names))
        outer_model.fit(matrix[train_index], target[train_index])
        probabilities[test_index] = outer_model.predict_proba(matrix[test_index])[:, 1]

    ml_decisions = np.asarray(
        [
            probability >= chosen_thresholds[group]
            for probability, group in zip(probabilities, group_array)
        ],
        dtype=bool,
    )
    policies: Dict[str, Any] = {
        "ml_nested_cost_sensitive": evaluate_decisions(
            ml_decisions, target, costs, molecule_ids
        )
    }
    policies["ml_nested_cost_sensitive"]["thresholds_by_held_out_family"] = (
        chosen_thresholds
    )

    for name, (feature_name, direction) in HEURISTICS.items():
        scores = matrix[:, feature_names.index(feature_name)] * direction
        decisions = np.zeros(len(target), dtype=bool)
        thresholds = {}
        for train_index, test_index in outer.split(matrix, target, group_array):
            threshold, _ = select_score_threshold(
                scores[train_index],
                costs["early"][train_index],
                costs["default_then_fallback"][train_index],
            )
            decisions[test_index] = scores[test_index] >= threshold
            thresholds[str(group_array[test_index][0])] = float(threshold)
        policies[name] = evaluate_decisions(decisions, target, costs, molecule_ids)
        policies[name]["thresholds_by_held_out_family"] = thresholds

    policies["always_default_with_late_fallback"] = evaluate_decisions(
        np.zeros(len(target), dtype=bool), target, costs, molecule_ids
    )
    policies["always_newton_after_prefix"] = evaluate_decisions(
        np.ones(len(target), dtype=bool), target, costs, molecule_ids
    )
    return {
        "samples": len(target),
        "families": len(set(groups)),
        "prefix_cycles": prefix_cycles,
        "cost_definition": {
            "early_newton": "estimated five-cycle DIIS prefix + measured fresh Newton",
            "default_then_fallback": (
                "measured default; add measured fresh Newton only if default fails"
            ),
        },
        "policies": policies,
    }


def select_probability_threshold(
    probabilities: Sequence[float],
    early_cost: Sequence[float],
    default_cost: Sequence[float],
) -> Tuple[float, float]:
    candidates = np.linspace(0.0, 1.0, 101)
    return _best_threshold(probabilities, early_cost, default_cost, candidates)


def select_score_threshold(
    scores: Sequence[float],
    early_cost: Sequence[float],
    default_cost: Sequence[float],
) -> Tuple[float, float]:
    finite = np.asarray(scores, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return float("inf"), float(np.mean(default_cost))
    unique = np.unique(finite)
    candidates = np.concatenate(
        (
            [np.nextafter(unique[0], -np.inf)],
            (unique[:-1] + unique[1:]) / 2,
            [np.nextafter(unique[-1], np.inf)],
        )
    )
    return _best_threshold(scores, early_cost, default_cost, candidates)


def evaluate_decisions(
    decisions: Sequence[bool],
    labels: Sequence[int],
    costs: Mapping[str, np.ndarray],
    molecule_ids: Sequence[str],
) -> Dict[str, Any]:
    decisions = np.asarray(decisions, dtype=bool)
    target = np.asarray(labels, dtype=bool)
    realized = np.where(decisions, costs["early"], costs["default_then_fallback"])
    late = (~decisions) & target
    unnecessary = decisions & (~target)
    return {
        "estimated_median_seconds": float(statistics.median(realized)),
        "estimated_mean_seconds": float(np.mean(realized)),
        "estimated_p95_seconds": float(np.percentile(realized, 95)),
        "estimated_max_seconds": float(np.max(realized)),
        "early_newton": int(decisions.sum()),
        "late_fallback": int(late.sum()),
        "unnecessary_early_newton": int(unnecessary.sum()),
        "newton_needed_recall": float(
            np.sum(decisions & target) / np.sum(target) if np.sum(target) else 1.0
        ),
        "late_fallback_molecule_ids": [
            molecule_id for molecule_id, is_late in zip(molecule_ids, late) if is_late
        ],
    }


def write_comparison(path: Path, comparison: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")


def _best_threshold(scores, early_cost, default_cost, candidates):
    scores = np.asarray(scores, dtype=float)
    early_cost = np.asarray(early_cost, dtype=float)
    default_cost = np.asarray(default_cost, dtype=float)
    best = None
    for threshold in candidates:
        decisions = scores >= threshold
        mean_cost = float(np.mean(np.where(decisions, early_cost, default_cost)))
        candidate = (mean_cost, float(threshold))
        if best is None or candidate < best:
            best = candidate
    return best[1], best[0]


def _cost_arrays(
    molecule_ids,
    default_by_id,
    newton_by_id,
    *,
    prefix_cycles,
):
    early = []
    default_then_fallback = []
    for molecule_id in molecule_ids:
        default = default_by_id[molecule_id]
        newton = newton_by_id[molecule_id]
        prefix_fraction = min(prefix_cycles / max(int(default["cycles"]), 1), 1.0)
        prefix_cost = float(default["wall_seconds"]) * prefix_fraction
        early.append(prefix_cost + float(newton["wall_seconds"]))
        fallback_cost = float(default["wall_seconds"])
        if not default["converged"]:
            fallback_cost += float(newton["wall_seconds"])
        default_then_fallback.append(fallback_cost)
    return {
        "early": np.asarray(early),
        "default_then_fallback": np.asarray(default_then_fallback),
    }
