from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib


def _set_matplotlib_cache() -> None:
    root = Path(__file__).resolve().parents[1]
    cache = root / "work" / ".mplconfig"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))


_set_matplotlib_cache()
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402


STRATEGIES = ["default", "damped", "level_shift", "adiis", "ediis", "newton"]
COLORS = {
    "default": "#4c78a8",
    "damped": "#72b7b2",
    "level_shift": "#f58518",
    "adiis": "#54a24b",
    "ediis": "#b279a2",
    "newton": "#e45756",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def median(values: list[float | int | None]) -> float | None:
    xs = [
        float(x)
        for x in values
        if x is not None and not (isinstance(x, float) and math.isnan(x))
    ]
    return statistics.median(xs) if xs else None


def mean(values: list[float | int | None]) -> float | None:
    xs = [
        float(x)
        for x in values
        if x is not None and not (isinstance(x, float) and math.isnan(x))
    ]
    return sum(xs) / len(xs) if xs else None


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def classify_regime(rows: list[dict[str, Any]]) -> str:
    converged = {r["strategy"] for r in rows if r.get("converged")}
    if len(rows) != 6:
        return "incomplete"
    if len(converged) == 6:
        return "easy_all_methods"
    if not converged:
        return "pathological_none_converged"
    if "newton" in converged and "default" not in converged:
        return "newton_rescue"
    if "newton" in converged:
        return "solver_selective_newton_converged"
    if "default" in converged:
        return "non_newton_default_only_or_mixed"
    return "non_newton_only_or_mixed"


def step_features(row: dict[str, Any], prefix_cycles: int = 5) -> dict[str, float]:
    steps = row.get("steps") or []
    prefix = steps[:prefix_cycles]
    features: dict[str, float] = {
        "default_cycles_observed": float(len(prefix)),
        "default_wall_seconds": float(row.get("wall_seconds") or 0.0),
    }
    fields = [
        "energy",
        "delta_energy",
        "gradient_norm",
        "density_change_norm",
        "gap",
        "commutator_norm",
        "idempotency_error",
        "density_step_cosine",
        "xc_energy",
        "coulomb_energy",
    ]
    for field in fields:
        vals = [
            float(step[field])
            for step in prefix
            if step.get(field) is not None
            and not (isinstance(step.get(field), float) and math.isnan(step[field]))
        ]
        features[f"{field}_first"] = vals[0] if vals else math.nan
        features[f"{field}_last"] = vals[-1] if vals else math.nan
        features[f"{field}_mean"] = mean(vals)
        features[f"{field}_max_abs"] = max([abs(v) for v in vals], default=math.nan)
        features[f"{field}_slope"] = vals[-1] - vals[0] if len(vals) >= 2 else math.nan
    return features


def build_tables(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_strategy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_molecule: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_strategy[row["strategy"]].append(row)
        by_molecule[row["molecule"]["molecule_id"]].append(row)

    strategy_summary: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        strategy_rows = by_strategy[strategy]
        converged = [r for r in strategy_rows if r.get("converged")]
        strategy_summary.append(
            {
                "strategy": strategy,
                "runs": len(strategy_rows),
                "converged": len(converged),
                "convergence_rate": len(converged) / len(strategy_rows),
                "median_wall_seconds_converged": median(
                    [r.get("wall_seconds") for r in converged]
                ),
                "mean_wall_seconds_converged": mean(
                    [r.get("wall_seconds") for r in converged]
                ),
                "median_cycles_converged": median([r.get("cycles") for r in converged]),
                "mean_cycles_converged": mean([r.get("cycles") for r in converged]),
                "failures": len(strategy_rows) - len(converged),
            }
        )

    molecule_rows: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    fastest_counts: Counter[str] = Counter()
    regimes: Counter[str] = Counter()
    for molecule_id, molecule_strategy_rows in by_molecule.items():
        first = molecule_strategy_rows[0]
        molecule = first["molecule"]
        metadata = molecule.get("metadata", {})
        converged_rows = [r for r in molecule_strategy_rows if r.get("converged")]
        converged_strategies = {r["strategy"] for r in converged_rows}
        regime = classify_regime(molecule_strategy_rows)
        regimes[regime] += 1
        if converged_rows:
            fastest = min(
                converged_rows,
                key=lambda r: r.get("wall_seconds")
                if r.get("wall_seconds") is not None
                else float("inf"),
            )
            fastest_counts[fastest["strategy"]] += 1
        energies = [
            r.get("final_energy")
            for r in converged_rows
            if r.get("final_energy") is not None
        ]
        energy_spread = max(energies) - min(energies) if len(energies) >= 2 else 0.0
        record = {
            "molecule_id": molecule_id,
            "family": molecule.get("family"),
            "functional": molecule.get("xc"),
            "basis": molecule.get("basis"),
            "charge": molecule.get("charge"),
            "spin": molecule.get("spin"),
            "distortion_type": metadata.get("distortion_type"),
            "transfer_domain": metadata.get("transfer_domain"),
            "size_class": metadata.get("size_class"),
            "reaction_coordinate": metadata.get("reaction_coordinate"),
            "complete": len(molecule_strategy_rows) == 6,
            "n_converged": len(converged_rows),
            "default_converged": "default" in converged_strategies,
            "newton_converged": "newton" in converged_strategies,
            "newton_rescue": "newton" in converged_strategies
            and "default" not in converged_strategies,
            "regime": regime,
            "energy_spread_hartree": energy_spread,
        }
        molecule_rows.append(record)
        if energy_spread > 1.0e-5:
            disagreements.append(
                {
                    **{
                        key: record[key]
                        for key in [
                            "molecule_id",
                            "family",
                            "functional",
                            "basis",
                            "spin",
                            "distortion_type",
                        ]
                    },
                    "energy_spread_hartree": energy_spread,
                    "converged_strategies": ",".join(sorted(converged_strategies)),
                }
            )

    family_summary: list[dict[str, Any]] = []
    for family, family_molecules in group_records(molecule_rows, "family").items():
        total_possible = 6 * len(family_molecules)
        total_converged = sum(m["n_converged"] for m in family_molecules)
        unsolved = sum(m["n_converged"] == 0 for m in family_molecules)
        family_summary.append(
            {
                "family": family,
                "molecules": len(family_molecules),
                "oracle_unsolved": unsolved,
                "oracle_unsolved_rate": unsolved / len(family_molecules),
                "strategy_convergence_fraction": total_converged / total_possible,
                "newton_rescue_cases": sum(m["newton_rescue"] for m in family_molecules),
                "solution_disagreements": sum(
                    m["energy_spread_hartree"] > 1.0e-5 for m in family_molecules
                ),
            }
        )
    family_summary.sort(
        key=lambda d: (
            -d["oracle_unsolved_rate"],
            d["strategy_convergence_fraction"],
            -d["newton_rescue_cases"],
        )
    )

    grouped_convergence: list[dict[str, Any]] = []
    attributes = {
        "functional": lambda r: r["molecule"].get("xc"),
        "basis": lambda r: r["molecule"].get("basis"),
        "family": lambda r: r["molecule"].get("family"),
        "distortion_type": lambda r: r["molecule"].get("metadata", {}).get("distortion_type"),
        "spin": lambda r: str(r["molecule"].get("spin")),
    }
    for attribute, getter in attributes.items():
        buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            buckets[(str(getter(row)), row["strategy"])].append(row)
        for (value, strategy), bucket_rows in sorted(buckets.items()):
            converged = sum(r.get("converged") for r in bucket_rows)
            grouped_convergence.append(
                {
                    "attribute": attribute,
                    "value": value,
                    "strategy": strategy,
                    "runs": len(bucket_rows),
                    "converged": converged,
                    "convergence_rate": converged / len(bucket_rows),
                }
            )

    ml_rows = build_ml_rows(by_molecule, molecule_rows)

    return {
        "strategy_summary": strategy_summary,
        "molecule_regimes": molecule_rows,
        "family_summary": family_summary,
        "grouped_convergence": grouped_convergence,
        "electronic_solution_disagreements": sorted(
            disagreements, key=lambda d: -d["energy_spread_hartree"]
        ),
        "ml_dataset": ml_rows,
        "regimes": regimes,
        "fastest_counts": fastest_counts,
        "by_molecule": by_molecule,
    }


def build_ml_rows(
    by_molecule: dict[str, list[dict[str, Any]]],
    molecule_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    molecule_lookup = {row["molecule_id"]: row for row in molecule_rows}
    ml_rows: list[dict[str, Any]] = []
    for molecule_id, strategy_rows in by_molecule.items():
        default_rows = [r for r in strategy_rows if r["strategy"] == "default"]
        if not default_rows:
            continue
        default_row = default_rows[0]
        base = molecule_lookup[molecule_id]
        features = step_features(default_row)
        ml_rows.append(
            {
                "molecule_id": molecule_id,
                "family": base["family"],
                "functional": base["functional"],
                "basis": base["basis"],
                "charge": base["charge"],
                "spin": base["spin"],
                "distortion_type": base["distortion_type"],
                "transfer_domain": base["transfer_domain"],
                "size_class": base["size_class"],
                "reaction_coordinate": base["reaction_coordinate"],
                "label_newton_rescue": int(base["newton_rescue"]),
                "label_pathological": int(base["regime"] == "pathological_none_converged"),
                "label_default_fails": int(not base["default_converged"]),
                "regime": base["regime"],
                **features,
            }
        )
    return ml_rows


def group_records(rows: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return groups


def train_ml_baselines(ml_rows: list[dict[str, Any]]) -> dict[str, Any]:
    categorical = [
        "functional",
        "basis",
        "charge",
        "spin",
        "distortion_type",
        "transfer_domain",
        "size_class",
    ]
    numeric = [
        key
        for key in ml_rows[0]
        if key
        not in {
            "molecule_id",
            "family",
            "regime",
            "label_newton_rescue",
            "label_pathological",
            "label_default_fails",
            *categorical,
        }
    ]
    X = pd.DataFrame(
        [{key: row.get(key) for key in categorical + numeric} for row in ml_rows]
    )
    y = np.array([row["label_newton_rescue"] for row in ml_rows])
    groups = np.array([row["family"] for row in ml_rows])

    preprocessor = ColumnTransformer(
        [
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical,
            ),
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
        ]
    )
    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=7
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=350,
            class_weight="balanced_subsample",
            min_samples_leaf=4,
            random_state=7,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=7),
    }

    splitter = GroupShuffleSplit(n_splits=10, test_size=0.30, random_state=7)
    scores: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    for split_id, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups)):
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]
        for model_name, model in models.items():
            pipeline = Pipeline([("pre", preprocessor), ("model", model)])
            pipeline.fit(X_train, y_train)
            probability = pipeline.predict_proba(X_test)[:, 1]
            prediction = (probability >= 0.5).astype(int)
            scores.append(
                {
                    "model": model_name,
                    "split": split_id,
                    "families_train": len(set(groups[train_idx])),
                    "families_test": len(set(groups[test_idx])),
                    "test_cases": len(test_idx),
                    "positive_rate": float(np.mean(y_test)),
                    "roc_auc": safe_metric(roc_auc_score, y_test, probability),
                    "average_precision": safe_metric(
                        average_precision_score, y_test, probability
                    ),
                    "brier_score": safe_metric(brier_score_loss, y_test, probability),
                    "balanced_accuracy": safe_metric(
                        balanced_accuracy_score, y_test, prediction
                    ),
                    "precision": safe_metric(
                        precision_score, y_test, prediction, zero_division=0
                    ),
                    "recall": safe_metric(recall_score, y_test, prediction, zero_division=0),
                    "f1": safe_metric(f1_score, y_test, prediction, zero_division=0),
                }
            )
            if model_name == "random_forest" and split_id == 0:
                calibration_rows.extend(
                    {
                        "probability": float(p),
                        "label": int(label),
                        "family": str(groups[i]),
                    }
                    for p, label, i in zip(probability, y_test, test_idx)
                )

    aggregate: list[dict[str, Any]] = []
    for model_name in models:
        model_scores = [s for s in scores if s["model"] == model_name]
        row = {"model": model_name}
        for metric in [
            "roc_auc",
            "average_precision",
            "brier_score",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
        ]:
            values = [s[metric] for s in model_scores if s[metric] is not None]
            row[f"{metric}_mean"] = mean(values)
            row[f"{metric}_sd"] = statistics.stdev(values) if len(values) >= 2 else 0.0
        aggregate.append(row)

    return {
        "scores": scores,
        "aggregate": aggregate,
        "calibration": calibration_rows,
        "target": "label_newton_rescue",
        "positive_cases": int(y.sum()),
        "cases": len(y),
    }


def safe_metric(function, *args, **kwargs) -> float | None:
    try:
        value = function(*args, **kwargs)
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    except ValueError:
        return None


def make_figures(tables: dict[str, Any], ml: dict[str, Any], figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
        }
    )
    make_strategy_figure(tables["strategy_summary"], figure_dir)
    make_regime_figure(tables["regimes"], figure_dir)
    make_family_figure(tables["family_summary"], figure_dir)
    make_grouped_functional_figure(tables["grouped_convergence"], figure_dir)
    make_solution_disagreement_figure(
        tables["electronic_solution_disagreements"], figure_dir
    )
    make_ml_figure(ml, figure_dir)


def save_figure(fig: plt.Figure, path: Path) -> None:
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def make_strategy_figure(rows: list[dict[str, Any]], figure_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(rows))
    rates = [100 * r["convergence_rate"] for r in rows]
    walls = [r["median_wall_seconds_converged"] for r in rows]
    labels = [r["strategy"].replace("_", "\n") for r in rows]
    colors = [COLORS[r["strategy"]] for r in rows]
    axes[0].bar(x, rates, color=colors)
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Convergence rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("Reliability")
    for i, rate in enumerate(rates):
        axes[0].text(i, rate + 2, f"{rate:.1f}", ha="center", fontsize=8)
    axes[1].bar(x, walls, color=colors)
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Median wall time for converged runs (s)")
    axes[1].set_title("Cost when successful")
    for i, wall in enumerate(walls):
        axes[1].text(i, wall + 0.12, f"{wall:.1f}", ha="center", fontsize=8)
    fig.suptitle("Fixed SCF strategies on 3,300 DFT calculations", fontweight="bold")
    save_figure(fig, figure_dir / "figure9_fixed_strategy_reliability")


def make_regime_figure(regimes: Counter[str], figure_dir: Path) -> None:
    label_map = {
        "easy_all_methods": "Easy\nall strategies converge",
        "solver_selective_newton_converged": "Solver-selective\nNewton also converges",
        "newton_rescue": "Newton rescue\ndefault fails",
        "pathological_none_converged": "Pathological\nnone converge",
        "non_newton_default_only_or_mixed": "Rare mixed\ndefault/non-Newton",
        "non_newton_only_or_mixed": "Rare mixed\nnon-Newton only",
    }
    color_map = {
        "easy_all_methods": "#54a24b",
        "solver_selective_newton_converged": "#4c78a8",
        "newton_rescue": "#e45756",
        "pathological_none_converged": "#7f7f7f",
        "non_newton_default_only_or_mixed": "#f58518",
        "non_newton_only_or_mixed": "#b279a2",
    }
    ordered = [key for key, _ in regimes.most_common()]
    labels = [label_map.get(key, key.replace("_", " ")) for key in ordered]
    values = [regimes[key] for key in ordered]
    colors = [color_map.get(key, "#9e9e9e") for key in ordered]
    y = np.arange(len(values))
    total = sum(values)
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.barh(y, values, color=colors)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("DFT cases")
    ax.set_title("Solver-regime taxonomy from the fixed-strategy oracle", pad=14)
    ax.set_xlim(0, max(values) * 1.20)
    for i, value in enumerate(values):
        ax.text(
            value + max(values) * 0.015,
            i,
            f"{value} ({value/total:.1%})",
            va="center",
            fontsize=8.5,
        )
    save_figure(fig, figure_dir / "figure10_solver_regimes")


def make_family_figure(rows: list[dict[str, Any]], figure_dir: Path) -> None:
    subset = sorted(rows, key=lambda d: d["strategy_convergence_fraction"])[:15]
    labels = [d["family"] for d in subset]
    values = [100 * d["strategy_convergence_fraction"] for d in subset]
    unsolved = [d["oracle_unsolved"] for d in subset]
    y = np.arange(len(subset))
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.barh(y, values, color="#4c78a8")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Mean convergence across six fixed strategies (%)")
    ax.set_title("Hardest chemical families")
    for i, (value, count) in enumerate(zip(values, unsolved)):
        text = f"{value:.1f}%"
        if count:
            text += f"  ({count} oracle-unsolved)"
        ax.text(value + 1.2, i, text, va="center", fontsize=8)
    ax.set_xlim(0, max(values) + 18)
    save_figure(fig, figure_dir / "figure11_hardest_families")


def make_grouped_functional_figure(rows: list[dict[str, Any]], figure_dir: Path) -> None:
    functional_rows = [r for r in rows if r["attribute"] == "functional"]
    functionals = ["lda", "pbe", "b3lyp", "pbe0", "r2scan"]
    matrix = np.full((len(STRATEGIES), len(functionals)), np.nan)
    lookup = {(r["strategy"], r["value"]): r["convergence_rate"] for r in functional_rows}
    for i, strategy in enumerate(STRATEGIES):
        for j, functional in enumerate(functionals):
            matrix[i, j] = lookup.get((strategy, functional), np.nan)
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    image = ax.imshow(100 * matrix, vmin=0, vmax=100, cmap="viridis")
    ax.set_xticks(np.arange(len(functionals)), functionals)
    ax.set_yticks(np.arange(len(STRATEGIES)), STRATEGIES)
    ax.set_title("Convergence rate by functional and strategy")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{100*matrix[i,j]:.0f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="Convergence rate (%)")
    save_figure(fig, figure_dir / "figure12_functional_strategy_heatmap")


def make_solution_disagreement_figure(
    rows: list[dict[str, Any]], figure_dir: Path
) -> None:
    top = rows[:25]
    labels = [r["molecule_id"].split("__")[0] for r in top]
    values = [r["energy_spread_hartree"] for r in top]
    y = np.arange(len(top))
    fig, ax = plt.subplots(figsize=(8.5, 7.0))
    ax.barh(y, values, color="#e45756")
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Energy spread among converged strategies (Ha, log scale)")
    ax.set_title("Largest electronic-solution disagreements")
    save_figure(fig, figure_dir / "figure13_solution_disagreements")


def make_ml_figure(ml: dict[str, Any], figure_dir: Path) -> None:
    aggregate = ml["aggregate"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    labels = [r["model"].replace("_", "\n") for r in aggregate]
    x = np.arange(len(labels))
    for metric, offset, color in [
        ("roc_auc_mean", -0.2, "#4c78a8"),
        ("average_precision_mean", 0.0, "#54a24b"),
        ("f1_mean", 0.2, "#e45756"),
    ]:
        values = [r[metric] for r in aggregate]
        axes[0].bar(x + offset, values, width=0.18, color=color, label=metric.replace("_mean", ""))
    axes[0].set_xticks(x, labels)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Grouped-family test score")
    axes[0].set_title("Newton-rescue prediction")
    axes[0].legend(fontsize=7)

    calibration = ml["calibration"]
    bins = np.linspace(0, 1, 6)
    bin_centers = []
    observed = []
    counts = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        bucket = [
            r
            for r in calibration
            if lo <= r["probability"] < hi or (hi == 1.0 and r["probability"] <= hi)
        ]
        if bucket:
            bin_centers.append((lo + hi) / 2)
            observed.append(mean([r["label"] for r in bucket]))
            counts.append(len(bucket))
    axes[1].plot([0, 1], [0, 1], "--", color="#9e9e9e", linewidth=1)
    axes[1].plot(bin_centers, observed, marker="o", color="#4c78a8")
    for x0, y0, n in zip(bin_centers, observed, counts):
        axes[1].text(x0, y0 + 0.04, str(n), ha="center", fontsize=8)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("Predicted probability")
    axes[1].set_ylabel("Observed Newton-rescue frequency")
    axes[1].set_title("Random-forest calibration, split 0")
    fig.suptitle("Early-trajectory ML baseline from fixed oracle labels", fontweight="bold")
    save_figure(fig, figure_dir / "figure14_ml_newton_rescue_baselines")


def write_report(
    output_dir: Path,
    tables: dict[str, Any],
    ml: dict[str, Any],
    input_path: Path,
) -> None:
    strategy_summary = tables["strategy_summary"]
    regimes = tables["regimes"]
    family_summary = tables["family_summary"]
    disagreements = tables["electronic_solution_disagreements"]
    total_cases = sum(regimes.values())
    oracle_converged = total_cases - regimes.get("pathological_none_converged", 0)

    lines = [
        "# Fixed-strategy HPC benchmark analysis v1\n\n",
        f"- Input: `{input_path}`\n",
        f"- DFT cases: {total_cases:,}\n",
        f"- Complete six-strategy cases: {total_cases:,}\n",
        f"- Oracle-converged cases: {oracle_converged:,}/{total_cases:,} ({oracle_converged/total_cases:.1%})\n",
        f"- Oracle-unsolved cases: {regimes.get('pathological_none_converged', 0):,}\n",
        f"- Electronic-solution disagreements (>1e-5 Ha): {len(disagreements):,}\n\n",
        "## Strategy convergence\n\n",
        "| Strategy | Converged / runs | Rate | Median wall s | Median cycles |\n",
        "|---|---:|---:|---:|---:|\n",
    ]
    for row in strategy_summary:
        lines.append(
            f"| {row['strategy']} | {row['converged']}/{row['runs']} | "
            f"{row['convergence_rate']:.1%} | "
            f"{row['median_wall_seconds_converged']:.2f} | "
            f"{row['median_cycles_converged']:.1f} |\n"
        )

    lines.extend(
        [
            "\n## Solver regimes\n\n",
            "| Regime | Cases | Fraction |\n",
            "|---|---:|---:|\n",
        ]
    )
    for regime, count in regimes.most_common():
        lines.append(f"| {regime} | {count} | {count/total_cases:.1%} |\n")

    lines.extend(
        [
            "\n## Hardest families\n\n",
            "| Family | Cases | Oracle unsolved | Mean strategy convergence | Newton-rescue cases |\n",
            "|---|---:|---:|---:|---:|\n",
        ]
    )
    for row in family_summary[:15]:
        lines.append(
            f"| {row['family']} | {row['molecules']} | {row['oracle_unsolved']} | "
            f"{row['strategy_convergence_fraction']:.1%} | {row['newton_rescue_cases']} |\n"
        )

    lines.extend(
        [
            "\n## ML baseline: predicting Newton-rescue cases\n\n",
            f"- Target: {ml['target']}\n",
            f"- Positive cases: {ml['positive_cases']}/{ml['cases']} ({ml['positive_cases']/ml['cases']:.1%})\n",
            "- Evaluation: 10 random family-grouped train/test splits; test families are held out.\n\n",
            "| Model | ROC-AUC | PR-AUC | Brier | Balanced accuracy | F1 |\n",
            "|---|---:|---:|---:|---:|---:|\n",
        ]
    )
    for row in ml["aggregate"]:
        lines.append(
            f"| {row['model']} | {row['roc_auc_mean']:.3f} ± {row['roc_auc_sd']:.3f} | "
            f"{row['average_precision_mean']:.3f} ± {row['average_precision_sd']:.3f} | "
            f"{row['brier_score_mean']:.3f} | {row['balanced_accuracy_mean']:.3f} | "
            f"{row['f1_mean']:.3f} |\n"
        )

    lines.extend(
        [
            "\n## Largest electronic-solution disagreements\n\n",
            "| Molecule | Spread (Ha) | Family | Functional | Basis | Spin |\n",
            "|---|---:|---|---|---|---:|\n",
        ]
    )
    for row in disagreements[:15]:
        lines.append(
            f"| {row['molecule_id']} | {row['energy_spread_hartree']:.4g} | "
            f"{row['family']} | {row['functional']} | {row['basis']} | {row['spin']} |\n"
        )
    (output_dir / "REPORT.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("work/hpc_analysis_fixed_v1"), type=Path)
    parser.add_argument("--figure-dir", default=Path("figures"), type=Path)
    args = parser.parse_args()

    rows = read_jsonl(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tables = build_tables(rows)
    ml = train_ml_baselines(tables["ml_dataset"])

    csv_tables = {
        "strategy_summary.csv": tables["strategy_summary"],
        "molecule_regimes.csv": tables["molecule_regimes"],
        "family_summary.csv": tables["family_summary"],
        "grouped_convergence.csv": tables["grouped_convergence"],
        "electronic_solution_disagreements.csv": tables[
            "electronic_solution_disagreements"
        ],
        "ml_newton_rescue_dataset.csv": tables["ml_dataset"],
        "ml_newton_rescue_scores.csv": ml["scores"],
        "ml_newton_rescue_summary.csv": ml["aggregate"],
        "ml_newton_rescue_calibration.csv": ml["calibration"],
    }
    for name, table_rows in csv_tables.items():
        write_csv(args.output_dir / name, table_rows)

    summary = {
        "input": str(args.input),
        "rows": len(rows),
        "molecules": len(tables["molecule_regimes"]),
        "regimes": dict(tables["regimes"]),
        "fastest_converged_strategy_counts": dict(tables["fastest_counts"]),
        "strategy_summary": tables["strategy_summary"],
        "ml_newton_rescue": {
            key: value for key, value in ml.items() if key not in {"scores", "calibration"}
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    make_figures(tables, ml, args.figure_dir)
    write_report(args.output_dir, tables, ml, args.input)
    print(args.output_dir)


if __name__ == "__main__":
    main()
