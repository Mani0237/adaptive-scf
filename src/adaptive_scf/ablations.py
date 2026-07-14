from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .calibration import _cost_arrays, evaluate_decisions, select_probability_threshold
from .modeling import _make_model, build_early_warning_dataset, load_jsonl


STATIC_FEATURES = {
    "charge",
    "spin",
    "atom_count",
    "nuclear_charge",
    "electron_count",
    "max_atomic_number",
    "heteronuclear",
}
DENSITY_FEATURES = {
    "last_density_change_log10",
    "density_change_log_reduction",
}
GAP_FEATURES = {"last_gap", "minimum_gap", "gap_change"}
ENERGY_FEATURES = {
    "last_abs_delta_energy_log10",
    "min_abs_delta_energy_log10",
    "delta_energy_sign_changes",
    "energy_span",
}
GRADIENT_FEATURES = {"last_gradient_log10", "gradient_log_reduction"}
FIXED_POINT_FEATURES = {
    "last_commutator_log10",
    "commutator_log_reduction",
    "commutator_contraction_factor",
    "last_idempotency_error_log10",
    "idempotency_log_reduction",
    "density_step_antialignment_fraction",
    "last_density_step_cosine",
    "energy_increase_fraction",
    "gap_scaled_commutator_log10",
}
DFT_FEATURES = {
    "grid_level",
    "density_fitted",
    "is_hybrid_functional",
    "is_meta_gga_functional",
    "exact_exchange_fraction",
    "jacobs_ladder_rung",
    "last_abs_xc_energy_change_log10",
    "xc_energy_change_log_reduction",
    "xc_energy_span",
    "last_abs_coulomb_change_log10",
    "exchange_matrix_norm_log10",
}


def feature_ablation_sets(feature_names: Sequence[str]) -> Dict[str, list[str]]:
    names = set(feature_names)
    dynamic = names - STATIC_FEATURES - {"prefix_length"}
    return {
        "full_random_forest": sorted(names),
        "trajectory_only": sorted(dynamic),
        "static_only": sorted(names & STATIC_FEATURES),
        "without_density": sorted(names - DENSITY_FEATURES),
        "without_gap": sorted(names - GAP_FEATURES),
        "without_energy": sorted(names - ENERGY_FEATURES),
        "without_gradient": sorted(names - GRADIENT_FEATURES),
        "without_fixed_point_physics": sorted(names - FIXED_POINT_FEATURES),
        "without_dft_features": sorted(names - DFT_FEATURES),
    }


def run_production_ablations(
    baseline_path: Path,
    newton_path: Path,
    split_path: Path,
    *,
    prefix_cycles: int = 5,
    energy_tolerance: float = 1e-5,
    seed: int = 20260702,
) -> Dict[str, Any]:
    baseline_rows = load_jsonl(baseline_path)
    newton_rows = load_jsonl(newton_path)
    split_manifest = json.loads(split_path.read_text(encoding="utf-8"))
    split_sets = {
        name: set(values) for name, values in split_manifest["splits"].items()
    }
    features, labels, groups, molecule_ids = build_early_warning_dataset(
        baseline_rows,
        newton_rows,
        prefix_cycles=prefix_cycles,
        energy_tolerance=energy_tolerance,
    )
    all_names = sorted(features[0])
    target = np.asarray(labels, dtype=int)
    group_array = np.asarray(groups)
    id_array = np.asarray(molecule_ids)
    masks = {
        name: np.asarray([group in families for group in group_array])
        for name, families in split_sets.items()
    }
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

    variants = feature_ablation_sets(all_names)
    reports: Dict[str, Any] = {}
    full_decisions = None
    for name, selected_names in variants.items():
        matrix = _matrix(features, selected_names)
        model = _make_model(seed, len(selected_names))
        report, decisions = _fit_calibrate_test(
            model,
            matrix,
            target,
            masks,
            costs,
            id_array,
        )
        report["model"] = "random_forest"
        report["features"] = selected_names
        reports[name] = report
        if name == "full_random_forest":
            full_decisions = decisions

    matrix = _matrix(features, all_names)
    logistic = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
    report, decisions = _fit_calibrate_test(
        logistic, matrix, target, masks, costs, id_array
    )
    report["model"] = "logistic_regression"
    report["features"] = all_names
    reports["full_logistic_regression"] = report

    histogram_boosting = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    learning_rate=0.05,
                    max_leaf_nodes=15,
                    min_samples_leaf=10,
                    random_state=seed,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    report, decisions = _fit_calibrate_test(
        histogram_boosting, matrix, target, masks, costs, id_array
    )
    report["model"] = "histogram_gradient_boosting"
    report["features"] = all_names
    reports["full_histogram_gradient_boosting"] = report

    optional_models = _optional_gradient_boosting_models(seed)
    for name, optional_model in optional_models.items():
        if optional_model is None:
            reports[name] = {
                "model": name.replace("full_", ""),
                "available": False,
                "reason": "Optional dependency is not installed in this environment.",
                "features": all_names,
            }
            continue
        report, decisions = _fit_calibrate_test(
            optional_model, matrix, target, masks, costs, id_array
        )
        report["model"] = name.replace("full_", "")
        report["available"] = True
        report["features"] = all_names
        reports[name] = report

    for report, decisions in [
        (reports[name], _decisions_from_report(reports[name])) for name in reports
    ]:
        if full_decisions is not None and decisions is not None:
            report["decision_disagreement_with_full_rf"] = int(
                np.sum(decisions != full_decisions)
            )
        report.pop("_test_decisions", None)

    return {
        "schema_version": 1,
        "validation": "frozen-parent train/calibration/test ablation",
        "prefix_cycles": prefix_cycles,
        "train_parents": len(split_sets["train"]),
        "calibration_parents": len(split_sets["calibration"]),
        "test_parents": len(split_sets["test"]),
        "test_samples": int(masks["test"].sum()),
        "variants": reports,
        "caveat": (
            "Cost metrics are trajectory-replay estimates; classification and "
            "decision metrics are the primary ablation outcomes."
        ),
    }


def _fit_calibrate_test(model, matrix, target, masks, costs, molecule_ids):
    model.fit(matrix[masks["train"]], target[masks["train"]])
    calibration_probability = model.predict_proba(matrix[masks["calibration"]])[:, 1]
    threshold, calibration_cost = select_probability_threshold(
        calibration_probability,
        costs["early"][masks["calibration"]],
        costs["default_then_fallback"][masks["calibration"]],
    )
    probability = model.predict_proba(matrix[masks["test"]])[:, 1]
    decisions = probability >= threshold
    actual = target[masks["test"]]
    ids = molecule_ids[masks["test"]].tolist()
    test_costs = {name: values[masks["test"]] for name, values in costs.items()}
    policy = evaluate_decisions(decisions, actual, test_costs, ids)
    return {
        "feature_count": int(matrix.shape[1]),
        "probability_threshold": float(threshold),
        "calibration_replay_mean_seconds": float(calibration_cost),
        "test_accuracy": float(accuracy_score(actual, decisions)),
        "test_balanced_accuracy": float(balanced_accuracy_score(actual, decisions)),
        "test_newton_precision": float(
            precision_score(actual, decisions, zero_division=0)
        ),
        "test_newton_recall": float(recall_score(actual, decisions, zero_division=0)),
        "test_early_newton": policy["early_newton"],
        "test_late_fallback": policy["late_fallback"],
        "test_unnecessary_early_newton": policy["unnecessary_early_newton"],
        "test_replay_mean_seconds": policy["estimated_mean_seconds"],
        "_test_decisions": decisions.astype(int).tolist(),
    }, decisions


def _decisions_from_report(report):
    values = report.get("_test_decisions")
    return np.asarray(values, dtype=bool) if values is not None else None


def _matrix(features: Sequence[Mapping[str, float]], names: Sequence[str]):
    return np.asarray(
        [[row.get(name, np.nan) for name in names] for row in features],
        dtype=float,
    )


def _optional_gradient_boosting_models(seed: int):
    models = {}
    try:
        from xgboost import XGBClassifier

        models["full_xgboost"] = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=3,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=1,
                    ),
                ),
            ]
        )
    except ImportError:
        models["full_xgboost"] = None
    try:
        from lightgbm import LGBMClassifier

        models["full_lightgbm"] = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                (
                    "classifier",
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=15,
                        class_weight="balanced",
                        random_state=seed,
                        n_jobs=1,
                        verbose=-1,
                    ),
                ),
            ]
        )
    except ImportError:
        models["full_lightgbm"] = None
    return models


def write_ablation_report(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
