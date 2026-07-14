from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
OUT = ROOT / "figures"
DATA = OUT / "data"

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#6B7280"
LIGHT_GREY = "#D1D5DB"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def paired_differences(path: Path, right_method: str):
    rows = load_jsonl(path)
    grouped = {}
    for row in rows:
        meta = row["metadata"]["paired_benchmark"]
        key = (row["molecule"]["molecule_id"], int(meta["repeat"]))
        grouped.setdefault(key, {})[meta["method"]] = row
    records = []
    for (molecule_id, repeat), methods in grouped.items():
        if {"adaptive", right_method} <= set(methods):
            adaptive = methods["adaptive"]
            right = methods[right_method]
            records.append(
                {
                    "molecule_id": molecule_id,
                    "family": adaptive["molecule"]["family"],
                    "repeat": repeat,
                    "adaptive_seconds": float(adaptive["wall_seconds"]),
                    f"{right_method}_seconds": float(right["wall_seconds"]),
                    "difference_seconds": (
                        float(adaptive["wall_seconds"]) - float(right["wall_seconds"])
                    ),
                }
            )
    return records


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, stem: str):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{suffix}", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _wrap_feature(name: str) -> str:
    replacements = {
        "Full random forest": "Full\nRF",
        "Trajectory only": "Trajectory\nonly",
        "Static only": "Static\nonly",
        "Without density": "No\ndensity",
        "Without gap": "No\ngap",
        "Without energy": "No\nenergy",
        "Without gradient": "No\ngradient",
        "Full logistic regression": "Full\nlogistic",
    }
    return replacements.get(name, name.replace(" ", "\n"))


def figure_primary():
    raw = paired_differences(WORK / "paired_production_v1.jsonl", "newton")
    analysis = load_json(WORK / "paired_production_analysis_v1.json")
    write_csv(DATA / "figure1_pair_differences.csv", raw)
    parent_rows = [
        {"parent": family, "mean_difference_seconds": value}
        for family, value in analysis["parent_mean_differences_seconds"].items()
    ]
    write_csv(DATA / "figure1_parent_means.csv", parent_rows)

    differences = np.asarray([row["difference_seconds"] for row in raw])
    parent_values = sorted(
        analysis["parent_mean_differences_seconds"].items(),
        key=lambda item: item[1],
    )
    mean = analysis["mean_adaptive_minus_newton_seconds"]
    ci = analysis["parent_clustered_ci95_seconds"]

    fig, axes = plt.subplots(
        1, 2, figsize=(8.8, 3.7), gridspec_kw={"width_ratios": [1.0, 1.2]}
    )
    ax = axes[0]
    bins = np.linspace(
        np.percentile(differences, 1), np.percentile(differences, 99), 23
    )
    ax.hist(differences, bins=bins, color=BLUE, alpha=0.8, edgecolor="white")
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.axvline(mean, color=ORANGE, linewidth=1.8)
    ax.set_xlabel("Adaptive − Newton wall time (s)")
    ax.set_ylabel("Paired calculations")
    ax.set_title("a  Randomized paired timing", loc="left", fontweight="bold")
    ax.text(
        0.03,
        0.95,
        f"mean = {mean:.2f} s\n300 pairs",
        transform=ax.transAxes,
        va="top",
    )

    ax = axes[1]
    labels = [name.rsplit("_", 1)[-1] for name, _ in parent_values]
    values = np.asarray([value for _, value in parent_values])
    colors = np.where(values < 0, BLUE, ORANGE)
    y = np.arange(len(values))
    ax.scatter(values, y, c=colors, s=22, zorder=3)
    ax.hlines(y, 0, values, colors=colors, linewidth=1)
    ax.axvline(0, color="black", linewidth=1, linestyle="--")
    ax.errorbar(
        mean,
        -2,
        xerr=[[mean - ci[0]], [ci[1] - mean]],
        fmt="D",
        color=GREEN,
        capsize=3,
        markersize=5,
        linewidth=1.5,
    )
    ax.text(
        0.03,
        0.04,
        f"overall: {mean:.2f} s [{ci[0]:.2f}, {ci[1]:.2f}]",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        color=GREEN,
    )
    ax.set_yticks(y, labels)
    ax.set_ylim(-3.8, len(values) - 0.2)
    ax.set_xlabel("Parent mean difference (s)")
    ax.set_ylabel("Held-out parent ID suffix")
    ax.set_title("b  Parent-level effects", loc="left", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "figure1_primary_paired_benchmark")


def figure_generalization():
    ood = load_json(WORK / "paired_ood_26_35_analysis_v1.json")
    heuristic = load_json(WORK / "paired_ml_heuristic_population_projection_v1.json")
    ood_rows = [
        {
            "atom_count": int(name.rsplit("_", 1)[-1]),
            "mean_difference_seconds": value,
        }
        for name, value in ood["parent_mean_differences_seconds"].items()
    ]
    ood_rows.sort(key=lambda row: row["atom_count"])
    heuristic_rows = [
        {"parent": family, "mean_difference_seconds": value}
        for family, value in heuristic["parent_mean_differences_seconds"].items()
    ]
    write_csv(DATA / "figure2_ood_by_size.csv", ood_rows)
    write_csv(DATA / "figure2_heuristic_parent_effects.csv", heuristic_rows)

    fig, axes = plt.subplots(
        1, 2, figsize=(8.8, 3.7), gridspec_kw={"width_ratios": [1.0, 1.2]}
    )
    ax = axes[0]
    sizes = np.asarray([row["atom_count"] for row in ood_rows])
    effects = np.asarray([row["mean_difference_seconds"] for row in ood_rows])
    ax.bar(sizes, effects, color=BLUE, width=0.72)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_xticks(sizes)
    ax.tick_params(axis="x", rotation=0)
    ax.set_xlabel("OOD molecule size (atoms)")
    ax.set_ylabel("Adaptive − Newton wall time (s)")
    ax.set_title("a  Size-transfer efficiency", loc="left", fontweight="bold")
    ax.text(
        0.03,
        0.05,
        f"overall mean = {ood['mean_adaptive_minus_newton_seconds']:.1f} s",
        transform=ax.transAxes,
        va="bottom",
    )

    ax = axes[1]
    sorted_parents = sorted(
        heuristic["parent_mean_differences_seconds"].items(),
        key=lambda item: item[1],
    )
    values = np.asarray([value for _, value in sorted_parents])
    x = np.arange(len(values))
    colors = [GREEN if value < 0 else ORANGE for value in values]
    ax.bar(x, values, color=colors, width=0.75)
    ax.axhline(0, color="black", linewidth=1)
    mean = heuristic["mean_adaptive_minus_comparator_seconds"]
    ci = heuristic["parent_clustered_ci95_seconds"]
    ax.errorbar(
        len(values) - 1.2,
        mean,
        yerr=[[mean - ci[0]], [ci[1] - mean]],
        fmt="D",
        color=PURPLE,
        capsize=3,
        markersize=5,
        linewidth=1.5,
        label="overall 95% CI",
    )
    ax.set_xticks([])
    ax.set_xlabel("20 held-out parents")
    ax.set_ylabel("ML − heuristic wall time (s)")
    ax.set_title("b  ML versus scalar heuristic", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.14), ncol=2)
    fig.tight_layout()
    save_figure(fig, "figure2_generalization_and_heuristic")


def figure_ablations():
    report = load_json(WORK / "production_ablations_v1.json")
    order = [
        "full_random_forest",
        "trajectory_only",
        "static_only",
        "without_density",
        "without_gap",
        "without_energy",
        "without_gradient",
        "full_logistic_regression",
    ]
    labels = {
        "full_random_forest": "Full RF",
        "trajectory_only": "Trajectory only",
        "static_only": "Static only",
        "without_density": "No density",
        "without_gap": "No gap",
        "without_energy": "No energy",
        "without_gradient": "No gradient",
        "full_logistic_regression": "Full logistic",
    }
    rows = [
        {
            "variant": name,
            "balanced_accuracy": report["variants"][name]["test_balanced_accuracy"],
            "newton_recall": report["variants"][name]["test_newton_recall"],
            "late_fallbacks": report["variants"][name]["test_late_fallback"],
        }
        for name in order
    ]
    write_csv(DATA / "figure3_ablation_metrics.csv", rows)

    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9))
    y = np.arange(len(order))
    accuracy = [row["balanced_accuracy"] for row in rows]
    recall = [row["newton_recall"] for row in rows]
    ax = axes[0]
    width = 0.36
    ax.barh(
        y - width / 2, accuracy, height=width, color=BLUE, label="Balanced accuracy"
    )
    ax.barh(y + width / 2, recall, height=width, color=GREEN, label="Newton recall")
    wrapped = [_wrap_feature(labels[name]) for name in order]
    ax.set_yticks(y, wrapped)
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Held-out test score")
    ax.set_title("a  Predictive ablations", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.16), ncol=2)

    ax = axes[1]
    late = np.asarray([row["late_fallbacks"] for row in rows])
    colors = [ORANGE if value > 10 else PURPLE for value in late]
    ax.barh(y, late, color=colors)
    ax.set_yticks(y, wrapped)
    ax.invert_yaxis()
    ax.set_xlabel("Late Newton fallbacks (of 100)")
    ax.set_title("b  Reliability cost", loc="left", fontweight="bold")
    for yi, value in zip(y, late):
        ax.text(value + 0.35, yi, str(value), va="center", fontsize=7)
    ax.set_xlim(0, max(late) + 4)
    fig.tight_layout()
    save_figure(fig, "figure3_feature_model_ablations")


def main():
    configure_style()
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    figure_primary()
    figure_generalization()
    figure_ablations()
    print(f"Wrote manuscript figures to {OUT}")


if __name__ == "__main__":
    main()
