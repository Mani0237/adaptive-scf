from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

from .modeling import build_early_warning_dataset, load_jsonl


def evaluate_model_diagnostics(
    baseline_path: Path,
    newton_path: Path,
    split_path: Path,
    model_path: Path,
    *,
    prefix_cycles: int = 5,
    threshold: float = 0.68,
    bins: int = 10,
    permutation_repeats: int = 50,
    seed: int = 20260702,
) -> Dict[str, Any]:
    baseline = load_jsonl(baseline_path)
    newton = load_jsonl(newton_path)
    features, labels, groups, molecule_ids = build_early_warning_dataset(
        baseline, newton, prefix_cycles=prefix_cycles
    )
    split = json.loads(split_path.read_text(encoding="utf-8"))["splits"]
    test_parents = set(split["test"])
    test_indices = [
        index for index, group in enumerate(groups) if group in test_parents
    ]
    bundle = joblib.load(model_path)
    model = bundle["model"]
    names = list(model.feature_names_)
    matrix = np.asarray(
        [[row.get(name, np.nan) for name in names] for row in features],
        dtype=float,
    )
    matrix = matrix[test_indices]
    actual = np.asarray(labels, dtype=int)[test_indices]
    probabilities = model.predict_proba(matrix)[:, 1]
    predictions = probabilities >= threshold
    ids = np.asarray(molecule_ids)[test_indices]
    test_groups = np.asarray(groups)[test_indices]

    edges = np.linspace(0.0, 1.0, bins + 1)
    calibration = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities >= lower) & (
            probabilities <= upper if index == bins - 1 else probabilities < upper
        )
        calibration.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "count": int(mask.sum()),
                "mean_predicted_probability": (
                    float(np.mean(probabilities[mask])) if mask.any() else None
                ),
                "observed_newton_fraction": (
                    float(np.mean(actual[mask])) if mask.any() else None
                ),
            }
        )
    nonempty = [row for row in calibration if row["count"]]
    expected_calibration_error = float(
        sum(
            row["count"]
            / len(actual)
            * abs(row["mean_predicted_probability"] - row["observed_newton_fraction"])
            for row in nonempty
        )
    )

    importance = permutation_importance(
        model,
        matrix,
        actual,
        scoring="balanced_accuracy",
        n_repeats=permutation_repeats,
        random_state=seed,
        n_jobs=1,
    )
    importances = sorted(
        (
            {
                "feature": name,
                "mean_balanced_accuracy_decrease": float(mean),
                "std": float(std),
            }
            for name, mean, std in zip(
                names, importance.importances_mean, importance.importances_std
            )
        ),
        key=lambda row: row["mean_balanced_accuracy_decrease"],
        reverse=True,
    )
    shap_report = _optional_shap_summary(model, matrix, names, seed=seed)
    failures = []
    for molecule_id, group, probability, truth, prediction in zip(
        ids, test_groups, probabilities, actual, predictions
    ):
        if bool(truth) == bool(prediction):
            continue
        failures.append(
            {
                "molecule_id": str(molecule_id),
                "family": str(group),
                "newton_needed": int(truth),
                "predicted_newton": int(prediction),
                "newton_probability": float(probability),
                "error_type": "false_negative" if truth else "false_positive",
            }
        )

    return {
        "schema_version": 1,
        "validation": "frozen held-out test parents; post hoc diagnostics",
        "test_samples": len(actual),
        "probability_threshold": threshold,
        "balanced_accuracy": float(balanced_accuracy_score(actual, predictions)),
        "brier_score": float(brier_score_loss(actual, probabilities)),
        "log_loss": float(log_loss(actual, probabilities)),
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "expected_calibration_error": expected_calibration_error,
        "calibration_bins": calibration,
        "permutation_importance": importances,
        "shap_summary": shap_report,
        "incorrect_predictions": failures,
        "false_negatives": sum(
            row["error_type"] == "false_negative" for row in failures
        ),
        "false_positives": sum(
            row["error_type"] == "false_positive" for row in failures
        ),
    }


def write_model_diagnostics(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _optional_shap_summary(model, matrix, names, *, seed: int) -> Dict[str, Any]:
    try:
        import shap
    except ImportError:
        return {
            "available": False,
            "reason": "The optional shap package is not installed.",
        }
    rng = np.random.default_rng(seed)
    sample_size = min(len(matrix), 250)
    sample_indices = (
        rng.choice(len(matrix), size=sample_size, replace=False)
        if len(matrix) > sample_size
        else np.arange(len(matrix))
    )
    sample = matrix[sample_indices]
    try:
        explainer = shap.Explainer(model.predict_proba, sample)
        values = explainer(sample)
        shap_values = np.asarray(values.values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        mean_abs = np.mean(np.abs(shap_values), axis=0)
    except Exception as exc:  # pragma: no cover - depends on optional SHAP internals
        return {
            "available": False,
            "reason": f"SHAP calculation failed: {type(exc).__name__}: {exc}",
        }
    ranked = sorted(
        (
            {"feature": name, "mean_absolute_shap": float(value)}
            for name, value in zip(names, mean_abs)
        ),
        key=lambda row: row["mean_absolute_shap"],
        reverse=True,
    )
    return {
        "available": True,
        "sample_size": int(sample_size),
        "top_features": ranked[:25],
        "note": (
            "Computed with optional SHAP against predict_proba on the held-out "
            "test matrix; use the saved JSON to make a final SHAP bar plot."
        ),
    }
