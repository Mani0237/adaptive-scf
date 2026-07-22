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


def _set_matplotlib_cache() -> None:
    root = Path(__file__).resolve().parents[1]
    cache = root / "work" / ".mplconfig"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))


_set_matplotlib_cache()
import matplotlib  # noqa: E402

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
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(10.8, 4.4),
        sharey=True,
        gridspec_kw={"width_ratios": [1.15, 1.0, 1.0], "wspace": 0.12},
    )
    y = np.arange(len(rows))
    colors = [POLICY_COLORS[row["policy"]] for row in rows]
    labels = [row["label"] for row in rows]

    panels = [
        (
            axes[0],
            [row["failures"] for row in rows],
            "Non-converged cases",
            "log scale; lower is better",
            (7, 750),
            "log",
            "{:.0f}",
        ),
        (
            axes[1],
            [row["median_wall_seconds"] for row in rows],
            "Median wall time",
            "seconds; lower is better",
            (2.9, 5.9),
            "linear",
            "{:.2f}",
        ),
        (
            axes[2],
            [row["newton_invocations"] for row in rows],
            "Newton invocations",
            "out of 3,300 cases",
            (-80, 3500),
            "linear",
            "{:.0f}",
        ),
    ]
    for ax, values, title, subtitle, xlim, scale, fmt in panels:
        ax.hlines(y, [xlim[0] if scale == "linear" else xlim[0]] * len(y), values, color="#cfd8dc", linewidth=2)
        ax.scatter(values, y, s=95, color=colors, edgecolor="#263238", linewidth=0.7, zorder=3)
        ax.set_title(f"{title}\n{subtitle}", fontsize=9.5, pad=10)
        ax.set_xlim(*xlim)
        ax.set_xscale(scale)
        ax.grid(axis="x", color="#eceff1", linewidth=0.8)
        for yi, value in zip(y, values):
            if scale == "log":
                xpos = value * 1.12
            else:
                xpos = value + (xlim[1] - xlim[0]) * 0.035
            ax.text(xpos, yi, fmt.format(value), va="center", fontsize=8)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("SCF policy")
    for ax in axes[1:]:
        ax.tick_params(axis="y", left=False)
    fig.suptitle("SCF policy robustness-cost tradeoff", fontweight="bold", y=1.03)
    save_figure(fig, figure_dir / "figure15_policy_tradeoff")


def make_decision_figure(decision_table: list[dict[str, Any]], figure_dir: Path) -> None:
    raw = defaultdict(Counter)
    for row in decision_table:
        raw[row["policy"]][row["decision"]] = row["count"]
    grouped = {
        "adaptive_ml": {
            "No Newton": raw["adaptive_ml"]["default"]
            + raw["adaptive_ml"]["default_finished_before_decision"],
            "Early/direct Newton": raw["adaptive_ml"]["newton"],
            "Delayed/fallback Newton": raw["adaptive_ml"]["late_newton"],
            "Other non-Newton rescue": 0,
        },
        "physics_rule": {
            "No Newton": raw["physics_rule"]["default"]
            + raw["physics_rule"]["default_finished_before_decision"],
            "Early/direct Newton": raw["physics_rule"]["newton"],
            "Delayed/fallback Newton": raw["physics_rule"]["default_then_newton"]
            + raw["physics_rule"]["level_shift_then_newton"]
            + raw["physics_rule"]["ediis_then_newton"],
            "Other non-Newton rescue": raw["physics_rule"]["level_shift"],
        },
        "cascade": {
            "No Newton": raw["cascade"]["default"],
            "Early/direct Newton": 0,
            "Delayed/fallback Newton": raw["cascade"]["newton"],
            "Other non-Newton rescue": raw["cascade"]["adiis"],
        },
    }
    policies = ["adaptive_ml", "physics_rule", "cascade"]
    categories = [
        "No Newton",
        "Early/direct Newton",
        "Delayed/fallback Newton",
        "Other non-Newton rescue",
    ]
    colors = {
        "No Newton": "#4c78a8",
        "Early/direct Newton": "#2ca02c",
        "Delayed/fallback Newton": "#f58518",
        "Other non-Newton rescue": "#b279a2",
    }
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    y = np.arange(len(policies))
    left = np.zeros(len(policies))
    for category in categories:
        values = []
        labels = []
        for policy in policies:
            total = sum(grouped[policy].values())
            count = grouped[policy][category]
            values.append(100 * count / total)
            labels.append(count)
        bars = ax.barh(
            y,
            values,
            left=left,
            label=category,
            color=colors[category],
            edgecolor="white",
            linewidth=0.7,
        )
        for i, (bar, value, count) in enumerate(zip(bars, values, labels)):
            if value >= 4.0:
                ax.text(
                    left[i] + value / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{count}\n{value:.1f}%",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=7.8,
                )
            elif value >= 0.8:
                ax.text(
                    left[i] + value + 0.8,
                    bar.get_y() + bar.get_height() / 2,
                    f"{count}",
                    ha="left",
                    va="center",
                    fontsize=7.5,
                )
        left += values
    ax.set_yticks(y, [POLICY_LABELS[p] for p in policies])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Cases (%)")
    ax.set_title("How each adaptive policy uses robust solvers", pad=12)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=2,
        frameon=False,
        fontsize=8,
    )
    save_figure(fig, figure_dir / "figure16_policy_decisions")


def make_failure_overlap_figure(overlap_rows: list[dict[str, Any]], figure_dir: Path) -> None:
    lookup = {(row["policy_a"], row["policy_b"]): row for row in overlap_rows}
    robust_policies = ["newton", "adaptive_ml", "physics_rule", "cascade"]
    matrix = np.zeros((len(robust_policies), len(robust_policies)))
    failure_counts = []
    for i, a in enumerate(robust_policies):
        failure_counts.append(lookup[(a, a)]["overlap_failures"])
        for j, b in enumerate(robust_policies):
            matrix[i, j] = lookup[(a, b)]["overlap_failures"]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.4, 4.4),
        gridspec_kw={"width_ratios": [0.9, 1.15], "wspace": 0.35},
    )
    labels = [POLICY_LABELS[p] for p in robust_policies]
    colors = [POLICY_COLORS[p] for p in robust_policies]
    y = np.arange(len(robust_policies))
    axes[0].barh(y, failure_counts, color=colors, edgecolor="white", linewidth=0.7)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Non-converged cases")
    axes[0].set_title("Failure count", pad=10)
    axes[0].grid(axis="x", color="#eceff1", linewidth=0.8)
    axes[0].set_xlim(0, max(failure_counts) * 1.35)
    for yi, value in zip(y, failure_counts):
        axes[0].text(value + 0.8, yi, str(value), va="center", fontsize=8)

    image = axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=max(failure_counts))
    axes[1].set_xticks(np.arange(len(robust_policies)), labels, rotation=35, ha="right")
    axes[1].set_yticks(np.arange(len(robust_policies)), labels)
    axes[1].set_title("Shared failed molecules", pad=10)
    threshold = max(failure_counts) * 0.45
    for i in range(len(robust_policies)):
        for j in range(len(robust_policies)):
            value = int(matrix[i, j])
            axes[1].text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "#263238",
                fontsize=8.5,
            )
    fig.colorbar(image, ax=axes[1], label="Shared failures", fraction=0.046, pad=0.04)
    fig.suptitle("Failure overlap among robust SCF policies", fontweight="bold", y=1.02)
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
