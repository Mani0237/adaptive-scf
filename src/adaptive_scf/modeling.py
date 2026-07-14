from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline

from .elements import ATOMIC_NUMBER


def build_early_warning_dataset(
    baseline_rows: Iterable[Mapping[str, Any]],
    newton_rows: Iterable[Mapping[str, Any]],
    *,
    prefix_cycles: int = 5,
    energy_tolerance: float = 1e-5,
) -> Tuple[List[Dict[str, float]], List[int], List[str], List[str]]:
    """Build features available after an early default-DIIS trajectory prefix.

    Cases already converged by the decision cycle are excluded: an online
    controller would never be called for them.
    """
    defaults = {
        row["molecule"]["molecule_id"]: row
        for row in baseline_rows
        if row["strategy"] == "default"
    }
    newton = {
        row["molecule"]["molecule_id"]: row
        for row in newton_rows
        if row["strategy"] == "newton"
    }
    features: List[Dict[str, float]] = []
    labels: List[int] = []
    groups: List[str] = []
    molecule_ids: List[str] = []

    for molecule_id, default in sorted(defaults.items()):
        if molecule_id not in newton:
            continue
        if default["converged"] and int(default["cycles"]) <= prefix_cycles:
            continue
        newton_row = newton[molecule_id]
        needs_newton = not default["converged"]
        if default["converged"] and newton_row["converged"]:
            needs_newton = (
                float(default["final_energy"])
                > float(newton_row["final_energy"]) + energy_tolerance
            )
        features.append(
            trajectory_features(
                default["molecule"], default["steps"], prefix_cycles=prefix_cycles
            )
        )
        labels.append(int(needs_newton))
        groups.append(str(default["molecule"]["family"]))
        molecule_ids.append(molecule_id)
    return features, labels, groups, molecule_ids


def train_and_evaluate(
    features: Sequence[Mapping[str, float]],
    labels: Sequence[int],
    groups: Sequence[str],
    *,
    sample_ids: Sequence[str] | None = None,
    random_state: int = 7,
) -> Tuple[Pipeline, Dict[str, Any]]:
    if len(set(labels)) < 2:
        raise ValueError("Training requires both controller classes")
    if sample_ids is not None and len(sample_ids) != len(labels):
        raise ValueError("sample_ids must match the number of training samples")
    feature_names = sorted(features[0])
    matrix = np.asarray(
        [[row.get(name, np.nan) for name in feature_names] for row in features],
        dtype=float,
    )
    target = np.asarray(labels, dtype=int)
    group_array = np.asarray(groups)

    model = _make_model(random_state, len(feature_names))
    splitter = LeaveOneGroupOut()
    predictions = cross_val_predict(
        model, matrix, target, groups=group_array, cv=splitter, method="predict"
    )
    report = {
        "samples": len(target),
        "families": len(set(groups)),
        "needs_newton": int(target.sum()),
        "accuracy": float(accuracy_score(target, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "newton_precision": float(
            precision_score(target, predictions, zero_division=0)
        ),
        "newton_recall": float(recall_score(target, predictions, zero_division=0)),
        "confusion": {
            "true_default_pred_default": int(
                np.sum((target == 0) & (predictions == 0))
            ),
            "true_default_pred_newton": int(np.sum((target == 0) & (predictions == 1))),
            "true_newton_pred_default": int(np.sum((target == 1) & (predictions == 0))),
            "true_newton_pred_newton": int(np.sum((target == 1) & (predictions == 1))),
        },
        "feature_names": feature_names,
        "validation": "leave-one-chemical-family-out",
    }
    if sample_ids is not None:
        report["out_of_fold_predictions"] = [
            {
                "molecule_id": molecule_id,
                "family": group,
                "needs_newton": int(actual),
                "predicted_newton": int(predicted),
            }
            for molecule_id, group, actual, predicted in zip(
                sample_ids, groups, target, predictions
            )
        ]
    model.fit(matrix, target)
    model.feature_names_ = feature_names
    return model, report


def train_group_models(
    features: Sequence[Mapping[str, float]],
    labels: Sequence[int],
    groups: Sequence[str],
    output_dir: Path,
    *,
    random_state: int = 7,
) -> Dict[str, Any]:
    feature_names = sorted(features[0])
    matrix = np.asarray(
        [[row.get(name, np.nan) for name in feature_names] for row in features],
        dtype=float,
    )
    target = np.asarray(labels, dtype=int)
    group_array = np.asarray(groups)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {
        "validation": "leave-one-chemical-family-out-live",
        "models": {},
    }
    for held_out in sorted(set(groups)):
        train_mask = group_array != held_out
        if len(set(target[train_mask])) < 2:
            raise ValueError(f"Fold excluding {held_out!r} has only one class")
        model = _make_model(random_state, len(feature_names))
        model.fit(matrix[train_mask], target[train_mask])
        model.feature_names_ = feature_names
        filename = f"fold_{_safe_name(held_out)}.joblib"
        bundle = {
            "model": model,
            "report": {
                "validation": "held-out-parent-live",
                "held_out_family": held_out,
                "training_samples": int(train_mask.sum()),
                "training_families": sorted(set(group_array[train_mask])),
                "feature_names": feature_names,
            },
        }
        joblib.dump(bundle, output_dir / filename)
        manifest["models"][held_out] = filename
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def _make_model(random_state: int, feature_count: int) -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [
                        (
                            "numeric",
                            SimpleImputer(strategy="median", add_indicator=True),
                            list(range(feature_count)),
                        )
                    ]
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def save_model(path: Path, model: Pipeline, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "report": dict(report)}, path)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def trajectory_features(
    molecule: Mapping[str, Any],
    steps: Sequence[Mapping[str, Any]],
    *,
    prefix_cycles: int,
) -> Dict[str, float]:
    steps = list(steps)[:prefix_cycles]
    symbols = _symbols(molecule["atoms"])
    atomic_numbers = [ATOMIC_NUMBER[symbol] for symbol in symbols]
    delta_energy = _values(steps, "delta_energy")
    gradients = _values(steps, "gradient_norm")
    density_changes = _values(steps, "density_change_norm")
    gaps = _values(steps, "gap")
    energies = _values(steps, "energy")
    commutators = _values(steps, "commutator_norm")
    idempotency = _values(steps, "idempotency_error")
    density_cosines = _values(steps, "density_step_cosine")
    xc_energies = _values(steps, "xc_energy")
    coulomb_energies = _values(steps, "coulomb_energy")
    exchange_norms = _values(steps, "exchange_matrix_norm")
    xc_changes = np.diff(xc_energies).tolist()
    coulomb_changes = np.diff(coulomb_energies).tolist()
    functional = _functional_descriptors(str(molecule.get("xc", "")))
    return {
        "charge": float(molecule["charge"]),
        "spin": float(molecule["spin"]),
        "atom_count": float(len(symbols)),
        "nuclear_charge": float(sum(atomic_numbers)),
        "electron_count": float(sum(atomic_numbers) - molecule["charge"]),
        "max_atomic_number": float(max(atomic_numbers)),
        "heteronuclear": float(len(set(symbols)) > 1),
        "grid_level": float(molecule.get("grid_level", 3)),
        "density_fitted": float(bool(molecule.get("density_fit", False))),
        **functional,
        "prefix_length": float(len(steps)),
        "last_abs_delta_energy_log10": _last_log_abs(delta_energy),
        "min_abs_delta_energy_log10": _min_log_abs(delta_energy),
        "delta_energy_sign_changes": float(_sign_changes(delta_energy)),
        "energy_span": _span(energies),
        "last_gradient_log10": _last_log_abs(gradients),
        "gradient_log_reduction": _log_reduction(gradients),
        "last_density_change_log10": _last_log_abs(density_changes),
        "density_change_log_reduction": _log_reduction(density_changes),
        "last_gap": gaps[-1] if gaps else math.nan,
        "minimum_gap": min(gaps) if gaps else math.nan,
        "gap_change": gaps[-1] - gaps[0] if len(gaps) >= 2 else math.nan,
        "last_commutator_log10": _last_log_abs(commutators),
        "commutator_log_reduction": _log_reduction(commutators),
        "commutator_contraction_factor": _contraction_factor(commutators),
        "last_idempotency_error_log10": _last_log_abs(idempotency),
        "idempotency_log_reduction": _log_reduction(idempotency),
        "density_step_antialignment_fraction": _fraction_below(density_cosines, 0.0),
        "last_density_step_cosine": (
            density_cosines[-1] if density_cosines else math.nan
        ),
        "energy_increase_fraction": _fraction_above(delta_energy, 0.0),
        "gap_scaled_commutator_log10": _gap_scaled_residual(commutators, gaps),
        "last_abs_xc_energy_change_log10": _last_log_abs(xc_changes),
        "xc_energy_change_log_reduction": _log_reduction(xc_changes),
        "xc_energy_span": _span(xc_energies),
        "last_abs_coulomb_change_log10": _last_log_abs(coulomb_changes),
        "exchange_matrix_norm_log10": _last_log_abs(exchange_norms),
    }


def _symbols(atoms: str) -> List[str]:
    records = atoms.replace(";", "\n").splitlines()
    symbols = [record.split()[0] for record in records if record.strip()]
    unknown = sorted(set(symbols) - set(ATOMIC_NUMBER))
    if unknown:
        raise ValueError(f"Unknown element symbols: {unknown}")
    return symbols


def _values(steps: Sequence[Mapping[str, Any]], key: str) -> List[float]:
    return [
        float(step[key])
        for step in steps
        if step.get(key) is not None and math.isfinite(float(step[key]))
    ]


def _log_abs(value: float) -> float:
    return math.log10(max(abs(value), 1e-16))


def _last_log_abs(values: Sequence[float]) -> float:
    return _log_abs(values[-1]) if values else math.nan


def _min_log_abs(values: Sequence[float]) -> float:
    return _log_abs(min(values, key=abs)) if values else math.nan


def _log_reduction(values: Sequence[float]) -> float:
    return _log_abs(values[0]) - _log_abs(values[-1]) if len(values) >= 2 else math.nan


def _span(values: Sequence[float]) -> float:
    return max(values) - min(values) if values else math.nan


def _sign_changes(values: Sequence[float]) -> int:
    signs = [np.sign(value) for value in values if value != 0]
    return sum(left != right for left, right in zip(signs, signs[1:]))


def _contraction_factor(values: Sequence[float]) -> float:
    ratios = [
        current / previous
        for previous, current in zip(values, values[1:])
        if previous > 1e-16
    ]
    return float(np.median(ratios[-3:])) if ratios else math.nan


def _fraction_below(values: Sequence[float], threshold: float) -> float:
    return (
        sum(value < threshold for value in values) / len(values) if values else math.nan
    )


def _fraction_above(values: Sequence[float], threshold: float) -> float:
    return (
        sum(value > threshold for value in values) / len(values) if values else math.nan
    )


def _gap_scaled_residual(residuals: Sequence[float], gaps: Sequence[float]) -> float:
    if not residuals or not gaps:
        return math.nan
    return _log_abs(residuals[-1] / max(abs(gaps[-1]), 1e-8))


def _functional_descriptors(xc: str) -> Dict[str, float]:
    name = xc.lower().replace("-", "")
    exact_exchange = {
        "pbe0": 0.25,
        "pbe1pbe": 0.25,
        "b3lyp": 0.20,
    }.get(name, 0.0)
    meta_gga = float("scan" in name)
    hybrid = float(exact_exchange > 0.0)
    rung = 1.0 if "lda" in name or "vwn" in name else 2.0
    if meta_gga:
        rung = 3.0
    if hybrid:
        rung = 4.0
    return {
        "is_hybrid_functional": hybrid,
        "is_meta_gga_functional": meta_gga,
        "exact_exchange_fraction": exact_exchange,
        "jacobs_ladder_rung": rung,
    }
