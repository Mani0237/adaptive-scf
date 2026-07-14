from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from .calibration import (
    HEURISTICS,
    _cost_arrays,
    evaluate_decisions,
    select_probability_threshold,
    select_score_threshold,
)
from .modeling import (
    _make_model,
    build_early_warning_dataset,
    load_jsonl,
    save_model,
)


def freeze_parent_splits(
    baseline_rows: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20260702,
) -> Dict[str, Any]:
    """Create deterministic 60/20/20 parent splits within every size stratum."""
    parent_sizes: Dict[str, int] = {}
    for row in baseline_rows:
        molecule = row["molecule"]
        family = str(molecule["family"])
        size = int(molecule["metadata"]["atom_count"])
        previous = parent_sizes.setdefault(family, size)
        if previous != size:
            raise ValueError(f"Parent {family!r} appears in multiple size strata")

    by_size: Dict[int, list[str]] = {}
    for family, size in parent_sizes.items():
        by_size.setdefault(size, []).append(family)

    rng = np.random.default_rng(seed)
    splits = {"train": [], "calibration": [], "test": []}
    strata: Dict[str, Dict[str, int]] = {}
    for size, families in sorted(by_size.items()):
        families = sorted(families)
        rng.shuffle(families)
        n = len(families)
        n_train = int(round(0.6 * n))
        n_calibration = int(round(0.2 * n))
        splits["train"].extend(families[:n_train])
        splits["calibration"].extend(families[n_train : n_train + n_calibration])
        splits["test"].extend(families[n_train + n_calibration :])
        strata[str(size)] = {
            "parents": n,
            "train": n_train,
            "calibration": n_calibration,
            "test": n - n_train - n_calibration,
        }

    return {
        "schema_version": 1,
        "seed": seed,
        "unit": "SCFbench parent molecule",
        "stratification": "atom_count",
        "splits": {name: sorted(values) for name, values in splits.items()},
        "strata": strata,
    }


def evaluate_production_policy(
    baseline_path: Path,
    newton_path: Path,
    split_path: Path,
    *,
    output_model: Path | None = None,
    prefix_cycles: int = 5,
    energy_tolerance: float = 1e-5,
    seed: int = 20260702,
    bootstrap_samples: int = 10000,
) -> Dict[str, Any]:
    baseline_rows = load_jsonl(baseline_path)
    newton_rows = load_jsonl(newton_path)
    manifest = _load_or_create_splits(split_path, baseline_rows, seed=seed)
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
    id_array = np.asarray(molecule_ids)
    split_sets = {name: set(values) for name, values in manifest["splits"].items()}
    masks = {
        name: np.asarray([group in families for group in group_array])
        for name, families in split_sets.items()
    }
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"Split {name!r} has no decision-cycle samples")
    if len(set(target[masks["train"]])) < 2:
        raise ValueError("Training split must contain both controller classes")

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

    model = _make_model(seed, len(feature_names))
    model.fit(matrix[masks["train"]], target[masks["train"]])
    model.feature_names_ = feature_names
    calibration_probability = model.predict_proba(matrix[masks["calibration"]])[:, 1]
    threshold, calibration_cost = select_probability_threshold(
        calibration_probability,
        costs["early"][masks["calibration"]],
        costs["default_then_fallback"][masks["calibration"]],
    )
    test_probability = model.predict_proba(matrix[masks["test"]])[:, 1]
    ml_decisions = test_probability >= threshold

    policies: Dict[str, Any] = {}
    test_indices = np.flatnonzero(masks["test"])
    test_ids = id_array[test_indices].tolist()
    test_target = target[test_indices]
    test_costs = {name: values[test_indices] for name, values in costs.items()}
    policies["ml_cost_sensitive"] = _policy_report(
        ml_decisions,
        test_target,
        test_costs,
        test_ids,
        split_sets["test"],
        default_by_id,
        newton_by_id,
        prefix_cycles,
        bootstrap_samples,
        seed,
    )
    policies["ml_cost_sensitive"].update(
        {
            "probability_threshold": float(threshold),
            "calibration_conditional_mean_seconds": float(calibration_cost),
        }
    )

    calibration_indices = np.flatnonzero(masks["calibration"])
    heuristic_calibration_costs: Dict[str, float] = {}
    for offset, (name, (feature_name, direction)) in enumerate(HEURISTICS.items()):
        scores = matrix[:, feature_names.index(feature_name)] * direction
        heuristic_threshold, calibration_mean = select_score_threshold(
            scores[calibration_indices],
            costs["early"][calibration_indices],
            costs["default_then_fallback"][calibration_indices],
        )
        decisions = scores[test_indices] >= heuristic_threshold
        policies[name] = _policy_report(
            decisions,
            test_target,
            test_costs,
            test_ids,
            split_sets["test"],
            default_by_id,
            newton_by_id,
            prefix_cycles,
            bootstrap_samples,
            seed + offset + 1,
        )
        policies[name].update(
            {
                "score_threshold": float(heuristic_threshold),
                "calibration_conditional_mean_seconds": float(calibration_mean),
            }
        )
        heuristic_calibration_costs[name] = float(calibration_mean)

    policies["always_default_with_late_fallback"] = _policy_report(
        np.zeros(len(test_indices), dtype=bool),
        test_target,
        test_costs,
        test_ids,
        split_sets["test"],
        default_by_id,
        newton_by_id,
        prefix_cycles,
        bootstrap_samples,
        seed + 100,
    )
    policies["always_newton_after_prefix"] = _policy_report(
        np.ones(len(test_indices), dtype=bool),
        test_target,
        test_costs,
        test_ids,
        split_sets["test"],
        default_by_id,
        newton_by_id,
        prefix_cycles,
        bootstrap_samples,
        seed + 101,
    )
    policies["fresh_newton"] = _fresh_newton_report(split_sets["test"], newton_by_id)

    best_heuristic = min(
        heuristic_calibration_costs, key=heuristic_calibration_costs.get
    )
    comparisons = {}
    ml_parent_costs = policies["ml_cost_sensitive"]["parent_mean_seconds"]
    for name in (best_heuristic, "always_default_with_late_fallback"):
        comparisons[f"ml_minus_{name}"] = _paired_parent_bootstrap(
            ml_parent_costs,
            policies[name]["parent_mean_seconds"],
            bootstrap_samples,
            seed + 500,
        )

    model_report = {
        "validation": "frozen-parent-held-out-test",
        "feature_names": feature_names,
        "prefix_cycles": prefix_cycles,
        "probability_threshold": float(threshold),
        "training_parents": len(split_sets["train"]),
        "calibration_parents": len(split_sets["calibration"]),
        "test_parents": len(split_sets["test"]),
    }
    if output_model is not None:
        save_model(output_model, model, model_report)

    return {
        "schema_version": 1,
        "split_manifest": str(split_path),
        "prefix_cycles": prefix_cycles,
        "decision_samples": {name: int(mask.sum()) for name, mask in masks.items()},
        "newton_needed": {
            name: int(target[mask].sum()) for name, mask in masks.items()
        },
        "test_geometries": sum(
            row["molecule"]["family"] in split_sets["test"]
            for row in baseline_rows
            if row["strategy"] == "default"
        ),
        "best_heuristic_selected_on_calibration": best_heuristic,
        "policies": policies,
        "paired_parent_bootstrap": comparisons,
        "model_report": model_report,
    }


def _load_or_create_splits(path, baseline_rows, *, seed):
    expected = freeze_parent_splits(baseline_rows, seed=seed)
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest != expected:
            raise ValueError("Existing split manifest does not match frozen split")
        return manifest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(expected, indent=2), encoding="utf-8")
    return expected


def _policy_report(
    decisions,
    labels,
    costs,
    molecule_ids,
    test_families,
    default_by_id,
    newton_by_id,
    prefix_cycles,
    bootstrap_samples,
    seed,
):
    report = evaluate_decisions(decisions, labels, costs, molecule_ids)
    decision_by_id = dict(zip(molecule_ids, np.asarray(decisions, dtype=bool)))
    label_by_id = dict(zip(molecule_ids, np.asarray(labels, dtype=bool)))
    realized: Dict[str, float] = {}
    converged: Dict[str, bool] = {}
    for molecule_id, default in default_by_id.items():
        if default["molecule"]["family"] not in test_families:
            continue
        if molecule_id not in decision_by_id:
            realized[molecule_id] = float(default["wall_seconds"])
            converged[molecule_id] = bool(default["converged"])
            continue
        newton = newton_by_id[molecule_id]
        if decision_by_id[molecule_id]:
            fraction = min(prefix_cycles / max(int(default["cycles"]), 1), 1.0)
            realized[molecule_id] = float(default["wall_seconds"]) * fraction + float(
                newton["wall_seconds"]
            )
            converged[molecule_id] = bool(newton["converged"])
        else:
            needs_fallback = bool(label_by_id[molecule_id])
            realized[molecule_id] = float(default["wall_seconds"])
            converged[molecule_id] = bool(default["converged"])
            if needs_fallback:
                realized[molecule_id] += float(newton["wall_seconds"])
                converged[molecule_id] = bool(newton["converged"])
    values = np.asarray(list(realized.values()))
    parent_costs = _parent_means(realized, default_by_id)
    report.update(
        {
            "full_test_mean_seconds": float(np.mean(values)),
            "full_test_median_seconds": float(np.median(values)),
            "full_test_p95_seconds": float(np.percentile(values, 95)),
            "full_test_converged": int(sum(converged.values())),
            "full_test_total": len(converged),
            "parent_mean_seconds": parent_costs,
            "mean_seconds_parent_bootstrap_ci95": _mean_parent_bootstrap(
                parent_costs, bootstrap_samples, seed
            ),
        }
    )
    return report


def _fresh_newton_report(test_families, newton_by_id):
    realized = {
        molecule_id: float(row["wall_seconds"])
        for molecule_id, row in newton_by_id.items()
        if row["molecule"]["family"] in test_families
    }
    values = np.asarray(list(realized.values()))
    parent_costs = _parent_means(realized, newton_by_id)
    return {
        "full_test_mean_seconds": float(np.mean(values)),
        "full_test_median_seconds": float(np.median(values)),
        "full_test_p95_seconds": float(np.percentile(values, 95)),
        "full_test_converged": len(values),
        "full_test_total": len(values),
        "parent_mean_seconds": parent_costs,
    }


def _parent_means(realized, rows_by_id):
    grouped: Dict[str, list[float]] = {}
    for molecule_id, seconds in realized.items():
        family = str(rows_by_id[molecule_id]["molecule"]["family"])
        grouped.setdefault(family, []).append(float(seconds))
    return {family: float(np.mean(values)) for family, values in grouped.items()}


def _mean_parent_bootstrap(parent_costs, samples, seed):
    values = np.asarray(list(parent_costs.values()))
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(samples, len(values)), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def _paired_parent_bootstrap(left, right, samples, seed):
    families = sorted(set(left) & set(right))
    differences = np.asarray([left[name] - right[name] for name in families])
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        differences, size=(samples, len(differences)), replace=True
    ).mean(axis=1)
    return {
        "mean_seconds": float(np.mean(differences)),
        "ci95_seconds": [
            float(np.percentile(draws, 2.5)),
            float(np.percentile(draws, 97.5)),
        ],
        "probability_ml_is_faster": float(np.mean(draws < 0)),
        "parents": len(families),
    }
