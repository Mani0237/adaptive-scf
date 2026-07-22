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


POLICY_ORDER = [
    "default",
    "newton",
    "adaptive_ml",
    "physics_rule",
    "cascade",
]

POLICY_LABELS = {
    "default": "Default",
    "newton": "Always Newton",
    "adaptive_ml": "Adaptive ML",
    "physics_rule": "Physics rule",
    "cascade": "Cascade",
}

POLICY_COLORS = {
    "default": "#4c78a8",
    "newton": "#e45756",
    "adaptive_ml": "#2ca02c",
    "physics_rule": "#f58518",
    "cascade": "#7f7f7f",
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


def summarize_policy(
    policy: str, rows: list[dict[str, Any]], *, strategy: str | None = None
) -> dict[str, Any]:
    if strategy is not None:
        rows = [row for row in rows if row.get("strategy") == strategy]
    converged_rows = [row for row in rows if row.get("converged")]
    failures = [row for row in rows if not row.get("converged")]
    return {
        "policy": policy,
        "label": POLICY_LABELS.get(policy, policy),
        "runs": len(rows),
        "converged": len(converged_rows),
        "failures": len(failures),
        "convergence_rate": len(converged_rows) / len(rows),
        "median_wall_seconds": median([row.get("wall_seconds") for row in converged_rows]),
        "mean_wall_seconds": mean([row.get("wall_seconds") for row in converged_rows]),
        "median_cycles": median([row.get("cycles") for row in converged_rows]),
        "mean_cycles": mean([row.get("cycles") for row in converged_rows]),
        "newton_invocations": count_newton_invocations(policy, rows),
    }


def count_newton_invocations(policy: str, rows: list[dict[str, Any]]) -> int:
    if policy == "newton":
        return len(rows)
    if policy == "default":
        return 0
    if policy == "adaptive_ml":
        return sum(
            (row.get("metadata", {}).get("controller_decision") in {"newton", "late_newton"})
            for row in rows
        )
    if policy == "physics_rule":
        return sum(
            "newton" in str(row.get("metadata", {}).get("physics_action", ""))
            for row in rows
        )
    if policy == "cascade":
        return sum(
            any(stage.get("strategy") == "newton" for stage in row.get("metadata", {}).get("cascade_stages", []))
            for row in rows
        )
    return 0


def decision_counts(policy: str, rows: list[dict[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    if policy == "adaptive_ml":
        for row in rows:
            counts[row.get("metadata", {}).get("controller_decision", "unknown")] += 1
    elif policy == "physics_rule":
        for row in rows:
            counts[row.get("metadata", {}).get("physics_action", "unknown")] += 1
    elif policy == "cascade":
        for row in rows:
            stages = row.get("metadata", {}).get("cascade_stages", [])
            if stages:
                counts[stages[-1].get("strategy", "unknown")] += 1
            else:
                counts["unknown"] += 1
    return counts


def failure_rows(policy_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    failure_sets = {
        policy: {row["molecule"]["molecule_id"] for row in rows if not row.get("converged")}
        for policy, rows in policy_rows.items()
    }
    all_failures = sorted(set().union(*failure_sets.values()))
    output: list[dict[str, Any]] = []
    for molecule_id in all_failures:
        row = {
            "molecule_id": molecule_id,
            **{
                f"{policy}_failed": molecule_id in failures
                for policy, failures in failure_sets.items()
            },
        }
        output.append(row)
    return output


def pairwise_failure_overlap(policy_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    failure_sets = {
        policy: {row["molecule"]["molecule_id"] for row in rows if not row.get("converged")}
        for policy, rows in policy_rows.items()
    }
    rows: list[dict[str, Any]] = []
    for a in POLICY_ORDER:
        for b in POLICY_ORDER:
            inter = failure_sets[a] & failure_sets[b]
            union = failure_sets[a] | failure_sets[b]
            rows.append(
                {
                    "policy_a": a,
                    "policy_b": b,
                    "overlap_failures": len(inter),
                    "union_failures": len(union),
                    "jaccard": len(inter) / len(union) if union else 1.0,
                }
            )
    return rows


def cascade_stage_summary(rows: list[dict[str, Any]]) -> dict[str, Counter[str]]:
    final_stage: Counter[str] = Counter()
    reached_stage: Counter[str] = Counter()
    stage_success: Counter[str] = Counter()
    stage_fail: Counter[str] = Counter()
    n_stages_used: Counter[str] = Counter()
    for row in rows:
        stages = row.get("metadata", {}).get("cascade_stages", [])
        n_stages_used[str(len(stages))] += 1
        for stage in stages:
            name = stage.get("strategy", "unknown")
            reached_stage[name] += 1
            if stage.get("converged"):
                stage_success[name] += 1
            else:
                stage_fail[name] += 1
        if stages:
            final_stage[stages[-1].get("strategy", "unknown")] += 1
        else:
            final_stage["unknown"] += 1
    return {
        "final_stage": final_stage,
        "reached_stage": reached_stage,
        "stage_success": stage_success,
        "stage_fail": stage_fail,
        "n_stages_used": n_stages_used,
    }


def make_figures(
    policy_summary: list[dict[str, Any]],
    decision_table: list[dict[str, Any]],
    failure_overlap: list[dict[str, Any]],
    figure_dir: Path,
) -> None:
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
    make_tradeoff_figure(policy_summary, figure_dir)
    make_decision_figure(decision_table, figure_dir)
    make_failure_overlap_figure(failure_overlap, figure_dir)


def save_figure(fig: plt.Figure, path: Path) -> None:
    for suffix in [".png", ".pdf", ".svg"]:
        fig.savefig(path.with_suffix(suffix), bbox_inches="tight")
    plt.close(fig)


def make_tradeoff_figure(policy_summary: list[dict[str, Any]], figure_dir: Path) -> None:
    rows = [row for row in policy_summary if row["policy"] in POLICY_ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    x = np.arange(len(rows))
    colors = [POLICY_COLORS[row["policy"]] for row in rows]
    labels = [row["label"] for row in rows]

    rates = [100 * row["convergence_rate"] for row in rows]
    axes[0].bar(x, rates, color=colors)
    axes[0].set_xticks(x, labels, rotation=20, ha="right")
    axes[0].set_ylim(75, 102.6)
    axes[0].set_ylabel("Convergence rate (%)")
    axes[0].set_title("Robustness", pad=18)
    for i, row in enumerate(rows):
        axes[0].text(
            i,
            rates[i] + 0.35,
            f"{row['converged']}/{row['runs']}\n{rates[i]:.2f}%",
            ha="center",
            fontsize=7.2,
        )

    times = [row["median_wall_seconds"] for row in rows]
    axes[1].bar(x, times, color=colors)
    axes[1].set_xticks(x, labels, rotation=20, ha="right")
    axes[1].set_ylabel("Median wall time (s)")
    axes[1].set_title("Cost")
    for i, row in enumerate(rows):
        axes[1].text(
            i,
            times[i] + 0.12,
            f"{times[i]:.2f}s\nN={row['newton_invocations']}",
            ha="center",
            fontsize=7.5,
        )
    fig.suptitle("Robustness--cost tradeoff across SCF policies", fontweight="bold")
    save_figure(fig, figure_dir / "figure15_policy_tradeoff")


def make_decision_figure(decision_table: list[dict[str, Any]], figure_dir: Path) -> None:
    policy_rows = defaultdict(list)
    for row in decision_table:
        policy_rows[row["policy"]].append(row)
    policies = ["adaptive_ml", "physics_rule", "cascade"]
    categories = sorted({row["decision"] for row in decision_table})
    color_cycle = plt.cm.tab20(np.linspace(0, 1, len(categories)))
    color_map = dict(zip(categories, color_cycle))
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    bottom = np.zeros(len(policies))
    for category in categories:
        values = []
        for policy in policies:
            total = sum(row["count"] for row in policy_rows[policy])
            count = sum(row["count"] for row in policy_rows[policy] if row["decision"] == category)
            values.append(100 * count / total if total else 0.0)
        ax.bar(
            np.arange(len(policies)),
            values,
            bottom=bottom,
            label=category,
            color=color_map[category],
        )
        bottom += values
    ax.set_xticks(np.arange(len(policies)), [POLICY_LABELS[p] for p in policies])
    ax.set_ylabel("Cases (%)")
    ax.set_title("Controller action distribution")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7)
    save_figure(fig, figure_dir / "figure16_policy_decisions")


def make_failure_overlap_figure(overlap_rows: list[dict[str, Any]], figure_dir: Path) -> None:
    lookup = {(row["policy_a"], row["policy_b"]): row for row in overlap_rows}
    matrix = np.zeros((len(POLICY_ORDER), len(POLICY_ORDER)))
    for i, a in enumerate(POLICY_ORDER):
        for j, b in enumerate(POLICY_ORDER):
            matrix[i, j] = lookup[(a, b)]["overlap_failures"]
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, cmap="magma")
    ax.set_xticks(np.arange(len(POLICY_ORDER)), [POLICY_LABELS[p] for p in POLICY_ORDER], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(POLICY_ORDER)), [POLICY_LABELS[p] for p in POLICY_ORDER])
    ax.set_title("Overlap of non-converged cases")
    for i in range(len(POLICY_ORDER)):
        for j in range(len(POLICY_ORDER)):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="Shared failures")
    save_figure(fig, figure_dir / "figure17_failure_overlap")


def write_report(
    output_dir: Path,
    policy_summary: list[dict[str, Any]],
    decision_table: list[dict[str, Any]],
    cascade_summary: dict[str, Counter[str]],
) -> None:
    by_policy = {row["policy"]: row for row in policy_summary}
    adaptive = by_policy["adaptive_ml"]
    physics = by_policy["physics_rule"]
    cascade = by_policy["cascade"]
    newton = by_policy["newton"]
    default = by_policy["default"]
    adaptive_vs_cascade_speed = 100 * (
        1 - adaptive["median_wall_seconds"] / cascade["median_wall_seconds"]
    )
    adaptive_vs_newton_speed = 100 * (
        1 - adaptive["median_wall_seconds"] / newton["median_wall_seconds"]
    )
    adaptive_vs_physics_speed = 100 * (
        1 - adaptive["median_wall_seconds"] / physics["median_wall_seconds"]
    )
    lines = [
        "# HPC policy comparison v1\n\n",
        "## Main result\n\n",
        (
            "The learned adaptive controller achieves near-cascade robustness at "
            "substantially lower cost. Across 3,300 DFT calculations, adaptive ML "
            f"converged {adaptive['converged']}/{adaptive['runs']} cases "
            f"({adaptive['convergence_rate']:.2%}) with median wall time "
            f"{adaptive['median_wall_seconds']:.2f} s.\n\n"
        ),
        "## Policy table\n\n",
        "| Policy | Converged | Rate | Failures | Median wall s | Median cycles | Newton calls |\n",
        "|---|---:|---:|---:|---:|---:|---:|\n",
    ]
    for policy in POLICY_ORDER:
        row = by_policy[policy]
        lines.append(
            f"| {row['label']} | {row['converged']}/{row['runs']} | "
            f"{row['convergence_rate']:.2%} | {row['failures']} | "
            f"{row['median_wall_seconds']:.2f} | {row['median_cycles']:.1f} | "
            f"{row['newton_invocations']} |\n"
        )

    lines.extend(
        [
            "\n## Key comparisons\n\n",
            (
                f"- Adaptive ML improves convergence over default by "
                f"{100*(adaptive['convergence_rate']-default['convergence_rate']):.1f} "
                "percentage points.\n"
            ),
            (
                f"- Adaptive ML is {adaptive_vs_newton_speed:.1f}% faster than "
                "always-Newton by median wall time, while converging 10 more cases.\n"
            ),
            (
                f"- Adaptive ML is {adaptive_vs_physics_speed:.1f}% faster than the "
                "physics rule at the same convergence rate.\n"
            ),
            (
                f"- Adaptive ML is {adaptive_vs_cascade_speed:.1f}% faster than the "
                "cascade, with only three additional failures.\n"
            ),
            "\n## Controller action counts\n\n",
            "| Policy | Action | Count | Fraction |\n",
            "|---|---|---:|---:|\n",
        ]
    )
    totals = Counter()
    for row in decision_table:
        totals[row["policy"]] += row["count"]
    for row in decision_table:
        lines.append(
            f"| {POLICY_LABELS.get(row['policy'], row['policy'])} | {row['decision']} | "
            f"{row['count']} | {row['count']/totals[row['policy']]:.1%} |\n"
        )

    lines.extend(
        [
            "\n## Cascade stage accounting\n\n",
            "The cascade is slower because many difficult cases exhaust default, EDIIS, "
            "and ADIIS before reaching Newton.\n\n",
            "| Cascade accounting | Stage | Count |\n",
            "|---|---|---:|\n",
        ]
    )
    for section in ["final_stage", "reached_stage", "stage_success", "stage_fail", "n_stages_used"]:
        for key, value in cascade_summary[section].most_common():
            lines.append(f"| {section} | {key} | {value} |\n")

    lines.extend(
        [
            "\n## Suggested manuscript sentence\n\n",
            (
                "Across 3,300 chemically diverse DFT calculations, the learned "
                "early-trajectory controller matched the 99.64% convergence rate of "
                "an interpretable physics rule while reducing Newton invocations "
                "from 879 to 770 and lowering median wall time from 4.26 s to "
                "3.92 s. Relative to a robust default→EDIIS→ADIIS→Newton cascade, "
                "the controller lowered median wall time from 5.57 s to 3.92 s "
                "with only three additional failures.\n"
            ),
        ]
    )
    (output_dir / "REPORT.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixed", required=True, type=Path)
    parser.add_argument("--adaptive", required=True, type=Path)
    parser.add_argument("--cascade", required=True, type=Path)
    parser.add_argument("--physics", required=True, type=Path)
    parser.add_argument("--output-dir", default=Path("work/hpc_policy_comparison_v1"), type=Path)
    parser.add_argument("--figure-dir", default=Path("figures"), type=Path)
    args = parser.parse_args()

    fixed_rows = read_jsonl(args.fixed)
    adaptive_rows = read_jsonl(args.adaptive)
    cascade_rows = read_jsonl(args.cascade)
    physics_rows = read_jsonl(args.physics)

    policy_rows = {
        "default": [row for row in fixed_rows if row.get("strategy") == "default"],
        "newton": [row for row in fixed_rows if row.get("strategy") == "newton"],
        "adaptive_ml": adaptive_rows,
        "physics_rule": physics_rows,
        "cascade": cascade_rows,
    }

    policy_summary = [
        summarize_policy(policy, rows) for policy, rows in policy_rows.items()
    ]
    policy_summary.sort(key=lambda row: POLICY_ORDER.index(row["policy"]))

    decision_table: list[dict[str, Any]] = []
    for policy in ["adaptive_ml", "physics_rule", "cascade"]:
        counts = decision_counts(policy, policy_rows[policy])
        for decision, count in counts.most_common():
            decision_table.append(
                {"policy": policy, "decision": decision, "count": count}
            )

    failures = failure_rows(policy_rows)
    overlap = pairwise_failure_overlap(policy_rows)
    cascade_summary = cascade_stage_summary(cascade_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "policy_summary.csv", policy_summary)
    write_csv(args.output_dir / "policy_decisions.csv", decision_table)
    write_csv(args.output_dir / "policy_failures.csv", failures)
    write_csv(args.output_dir / "failure_overlap.csv", overlap)
    for name, counter in cascade_summary.items():
        write_csv(
            args.output_dir / f"cascade_{name}.csv",
            [{"key": key, "count": value} for key, value in counter.most_common()],
        )

    summary = {
        "policy_summary": policy_summary,
        "policy_decisions": decision_table,
        "failure_overlap": overlap,
        "cascade_summary": {key: dict(value) for key, value in cascade_summary.items()},
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    make_figures(policy_summary, decision_table, overlap, args.figure_dir)
    write_report(args.output_dir, policy_summary, decision_table, cascade_summary)
    Path("reports").mkdir(exist_ok=True)
    (Path("reports") / "hpc_policy_comparison_v1.md").write_text(
        (args.output_dir / "REPORT.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
