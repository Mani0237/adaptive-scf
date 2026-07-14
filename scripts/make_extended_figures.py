from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"

ATOM_COLORS = {
    "H": "#f7f7f7",
    "C": "#424242",
    "N": "#1f77b4",
    "O": "#d62728",
    "F": "#2ca02c",
    "Cl": "#76b041",
    "Li": "#8e44ad",
    "Fe": "#d35400",
    "Cu": "#b87333",
}
ATOM_RADII = {
    "H": 0.28,
    "C": 0.42,
    "N": 0.40,
    "O": 0.39,
    "F": 0.37,
    "Cl": 0.58,
    "Li": 0.55,
    "Fe": 0.70,
    "Cu": 0.68,
}


def workflow_figure() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, width, height, text, color):
        patch = FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04,rounding_size=0.12",
            facecolor=color,
            edgecolor="#263238",
            linewidth=1.2,
        )
        ax.add_patch(patch)
        ax.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=9.2,
            weight="bold",
        )

    def arrow(x1, y1, x2, y2, label=None):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#37474f"},
        )
        if label:
            ax.text(
                (x1 + x2) / 2,
                (y1 + y2) / 2 + 0.18,
                label,
                ha="center",
                fontsize=9,
            )

    box(0.2, 2.1, 1.35, 1.0, "Start DFT\ncalculation", "#eceff1")
    box(2.05, 2.1, 1.35, 1.0, "Run 5\nDIIS cycles", "#bbdefb")
    box(
        3.9,
        1.82,
        1.95,
        1.5,
        "Extract trajectory\nenergy, gradient,\ndensity, gap",
        "#c8e6c9",
    )
    box(6.45, 2.1, 1.6, 1.0, "Frozen model\n$p_{Newton}$", "#ffe0b2")
    box(8.9, 3.45, 1.85, 1.0, "Fresh Newton\nintervention", "#ffcdd2")
    box(8.9, 0.82, 1.85, 1.0, "Continue DIIS", "#d1c4e9")
    box(11.05, 0.82, 0.75, 1.0, "Done", "#c8e6c9")

    arrow(1.55, 2.6, 2.05, 2.6)
    arrow(3.4, 2.6, 3.9, 2.6)
    arrow(5.85, 2.6, 6.45, 2.6)
    arrow(8.05, 2.75, 8.9, 3.95, "$p\\geq0.68$")
    arrow(8.05, 2.38, 8.9, 1.32, "$p<0.68$")
    arrow(10.75, 3.95, 11.42, 1.82)
    arrow(10.75, 1.32, 11.05, 1.32)
    ax.annotate(
        "",
        xy=(9.83, 3.45),
        xytext=(9.83, 1.82),
        arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#78909c"},
    )
    ax.text(
        10.45,
        2.55,
        "late fallback\nif DIIS fails",
        ha="center",
        fontsize=8.5,
        color="#455a64",
    )
    ax.text(
        0.2,
        4.95,
        "Frozen trajectory-based adaptive SCF workflow",
        fontsize=14,
        weight="bold",
    )
    _save(fig, "figure0_controller_workflow")


def atlas_molecule_figure() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "data" / "dft_scf_difficulty_atlas_v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_id = {row["molecule_id"]: row for row in rows}
    examples = [
        (
            "n2_stretch_4p00__pbe_def2-svp_grid3",
            r"N$_2$ bond breaking",
            "small gap / multireference",
        ),
        (
            "ethylene_twist_090__pbe0_def2-svp_grid3",
            r"C$_2$H$_4$ 90$^\circ$ twist",
            "competing SCF states",
        ),
        (
            "zundel_transfer_07__r2scan_def2-svp_grid3",
            r"H$_5$O$_2^+$ proton transfer",
            "density rearrangement",
        ),
        (
            "nh3_f2_separation_2p40__pbe0_def2-svp_grid3",
            r"NH$_3\cdots$F$_2$ charge transfer",
            "donor-acceptor separation",
        ),
        (
            "no2_bend_120__r2scan_def2-svp_grid3",
            r"NO$_2$ open-shell bend",
            "spin and quadrature sensitivity",
        ),
    ]
    fig = plt.figure(figsize=(12.0, 5.8))
    grid = fig.add_gridspec(2, 5, height_ratios=[3.0, 1.0], hspace=0.18, wspace=0.05)
    for index, (molecule_id, title, subtitle) in enumerate(examples):
        ax = fig.add_subplot(grid[0, index], projection="3d")
        _draw_molecule(ax, by_id[molecule_id]["atoms"])
        ax.set_title(title, fontsize=10, pad=3)
        ax.text2D(
            0.5,
            -0.06,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8.2,
            color="#37474f",
        )
    ax = fig.add_subplot(grid[1, :])
    ax.axis("off")
    boxes = [
        ("Chemical coordinates", "bond breaking, torsion,\nproton and charge transfer"),
        ("Electronic structure", "closed shell, doublet,\ntriplet, quintet"),
        ("DFA transfer", "LDA, PBE, B3LYP,\nPBE0, r$^2$SCAN"),
        ("Basis transfer", "def2-SVP\n$\\rightarrow$ def2-TZVP"),
        ("Outcomes", "failure mode, state\nagreement, CPU hours"),
    ]
    for index, (heading, text) in enumerate(boxes):
        x0 = 0.012 + index * 0.197
        patch = FancyBboxPatch(
            (x0, 0.18),
            0.178,
            0.60,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            facecolor="#f5f7fb",
            edgecolor="#90a4ae",
            linewidth=0.9,
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(
            x0 + 0.089,
            0.59,
            heading,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            x0 + 0.089,
            0.36,
            text,
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7.8,
        )
    fig.suptitle(
        "Prospective DFT-SCF difficulty atlas: chemical and physical transfer axes",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    _save(fig, "figure8_dft_difficulty_atlas")


def diagnostic_figure() -> None:
    report = json.loads(
        (ROOT / "work" / "production_model_diagnostics_v1.json").read_text(
            encoding="utf-8"
        )
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6))

    bins = [row for row in report["calibration_bins"] if row["count"]]
    predicted = [row["mean_predicted_probability"] for row in bins]
    observed = [row["observed_newton_fraction"] for row in bins]
    counts = np.asarray([row["count"] for row in bins])
    axes[0].plot([0, 1], [0, 1], "--", color="#607d8b", label="ideal")
    axes[0].plot(predicted, observed, "o-", color="#0072b2", lw=2)
    for x, y, count in zip(predicted, observed, counts):
        axes[0].annotate(
            str(count),
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    axes[0].set(
        xlabel="Mean predicted Newton probability",
        ylabel="Observed Newton-needed fraction",
        title="a  Held-out calibration",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    axes[0].text(
        0.03,
        0.95,
        f"Brier = {report['brier_score']:.3f}\n"
        f"ROC AUC = {report['roc_auc']:.3f}\n"
        f"ECE = {report['expected_calibration_error']:.3f}",
        transform=axes[0].transAxes,
        va="top",
        fontsize=9,
    )

    importance = report["permutation_importance"][:6][::-1]
    names = [_short_feature(row["feature"]) for row in importance]
    values = [row["mean_balanced_accuracy_decrease"] for row in importance]
    errors = [row["std"] for row in importance]
    axes[1].barh(names, values, xerr=errors, color="#009e73", alpha=0.9)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set(
        xlabel="Decrease in balanced accuracy",
        title="b  Permutation importance",
    )
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    _save(fig, "figure4_calibration_and_interpretability")


def hard_ood_figure() -> None:
    report = json.loads(
        (ROOT / "work" / "scfbench_ood_hard_analysis_pilot_v1.json").read_text(
            encoding="utf-8"
        )
    )
    rows = sorted(
        report["records_detail"],
        key=lambda row: (
            row["atom_count"],
            row["stretch_factor"],
        ),
    )
    labels = [f"{row['atom_count']}\n{row['stretch_factor']:.1f}x" for row in rows]
    probabilities = [row["newton_probability"] for row in rows]
    colors = ["#d55e00" if row["default_failed"] else "#0072b2" for row in rows]
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    positions = np.arange(len(rows))
    ax.scatter(
        positions,
        probabilities,
        c=colors,
        s=65,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.axhline(
        0.68,
        color="#009e73",
        linestyle="--",
        linewidth=1.6,
        label="frozen intervention threshold",
    )
    for parent_index in range(1, 5):
        ax.axvline(parent_index * 3 - 0.5, color="#cfd8dc", linewidth=0.8)
    ax.set(
        ylabel="Predicted Newton probability",
        xlabel="Independent OOD geometry (atoms / stretch)",
        ylim=(-0.03, 1.03),
        xticks=positions,
        xticklabels=labels,
        title="Difficult OOD rescue pilot",
    )
    ax.tick_params(axis="x", labelsize=8)
    ax.scatter([], [], c="#d55e00", s=55, label="default DIIS failed")
    ax.scatter([], [], c="#0072b2", s=55, label="default DIIS converged")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    ax.text(
        0.99,
        0.05,
        "7/7 failures caught early\n1/8 easy cases over-routed\n15/15 adaptive convergence",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#b0bec5",
        },
    )
    fig.tight_layout()
    _save(fig, "figure5_hard_ood_rescue")


def mechanistic_stability_figure() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "work" / "mechanistic_state_audit_v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    h4_default = next(
        row
        for row in rows
        if row["molecule"]["molecule_id"].startswith("h4_rectangle_1p00")
        and row["strategy"] == "default"
    )
    ethylene = {
        row["strategy"]: row
        for row in rows
        if row["molecule"]["molecule_id"].startswith("ethylene_torsion_090")
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8))
    cycles = np.arange(1, len(h4_default["steps"]) + 1)
    commutator = np.asarray(
        [step["commutator_norm"] for step in h4_default["steps"]], dtype=float
    )
    gap = np.asarray([step["gap"] for step in h4_default["steps"]], dtype=float)
    axes[0].plot(
        cycles,
        np.log10(np.maximum(commutator, 1e-12)),
        color="#d55e00",
        lw=1.8,
        label=r"$\log_{10}\|FDS-SDF\|$",
    )
    axes[0].plot(
        cycles,
        np.log10(np.maximum(np.abs(gap), 1e-12)),
        color="#0072b2",
        lw=1.5,
        label=r"$\log_{10}|\epsilon_L-\epsilon_H|$",
    )
    axes[0].set(
        xlabel="SCF cycle",
        ylabel="Logarithmic diagnostic (a.u.)",
        title=r"a  Square H$_4$: noncontractive fixed point",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].text(
        0.98,
        0.05,
        "DIIS: not converged in 50 cycles\n"
        "Newton: converged, but orbital-Hessian unstable",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#b0bec5"},
    )

    strategies = ["default", "newton"]
    energies = np.asarray(
        [ethylene[name]["final_energy"] for name in strategies], dtype=float
    )
    relative_kcal = (energies - energies.min()) * 627.509474
    dipoles = [
        ethylene[name]["diagnostics"]["dipole_magnitude_debye"] for name in strategies
    ]
    positions = np.arange(2)
    axes[1].bar(
        positions,
        relative_kcal,
        width=0.58,
        color=["#009e73", "#e69f00"],
        alpha=0.9,
    )
    axes[1].set(
        xticks=positions,
        xticklabels=["DIIS", "Newton"],
        ylabel=r"Relative energy (kcal mol$^{-1}$)",
        title=r"b  90$^\circ$ ethylene: different SCF states",
    )
    dipole_axis = axes[1].twinx()
    dipole_axis.plot(positions, dipoles, "ko", ms=6)
    dipole_axis.set_ylabel("Dipole magnitude (D)")
    axes[1].text(
        0.03,
        0.96,
        "DIIS: internally stable, externally unstable\n"
        "Newton: internally and externally unstable",
        transform=axes[1].transAxes,
        va="top",
        fontsize=8.5,
    )
    fig.tight_layout()
    _save(fig, "figure6_mechanistic_scf_stability")


def dft_grid_fidelity_figure() -> None:
    rows = [
        json.loads(line)
        for line in (ROOT / "work" / "dft_grid_curve_pilot_v1.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]

    def select(base_id, functional):
        selected = [
            row
            for row in rows
            if row["molecule"]["metadata"]["base_molecule_id"] == base_id
            and row["molecule"]["xc"] == functional
        ]
        return sorted(selected, key=lambda row: row["molecule"]["grid_level"])

    no2 = {
        functional: select("no2_bend_134", functional)
        for functional in ("pbe", "r2scan")
    }
    ethylene = {
        functional: select("ethylene_torsion_090", functional)
        for functional in ("pbe", "pbe0")
    }
    levels = np.asarray([1, 2, 3, 5])

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2))

    for functional, color, label in (
        ("pbe", "#0072b2", "PBE"),
        ("r2scan", "#d55e00", r"r$^2$SCAN"),
    ):
        energies = np.asarray(
            [row["final_energy"] for row in no2[functional]], dtype=float
        )
        errors = np.maximum(np.abs(energies - energies[-1]), 1e-9)
        axes[0].plot(levels, errors, "o-", color=color, label=label)
    axes[0].axhline(1e-5, color="#616161", linestyle="--", lw=1.1)
    axes[0].set_yscale("log")
    axes[0].set(
        xlabel="PySCF grid level",
        ylabel=r"$|E_g-E_5|$ (hartree)",
        title=r"a  NO$_2$: DFA-dependent quadrature",
        xticks=levels,
    )
    axes[0].legend(frameon=False, loc="lower left")

    pbe0 = ethylene["pbe0"]
    energies = np.asarray([row["final_energy"] for row in pbe0], dtype=float)
    energy_errors = np.maximum(np.abs(energies - energies[-1]), 1e-9)
    electron_errors = np.maximum(
        np.abs([row["diagnostics"]["grid_electron_count_error"] for row in pbe0]),
        1e-9,
    )
    axes[1].plot(
        levels,
        energy_errors,
        "o-",
        color="#009e73",
        label="energy error",
    )
    axes[1].axhline(1e-5, color="#616161", linestyle="--", lw=1.1)
    axes[1].set_yscale("log")
    axes[1].set(
        xlabel="PySCF grid level",
        ylabel=r"$|E_g-E_5|$ (hartree)",
        title=r"b  PBE0 C$_2$H$_4$: density fidelity",
        xticks=levels,
    )
    electron_axis = axes[1].twinx()
    electron_axis.plot(
        levels,
        electron_errors,
        "s:",
        color="#cc79a7",
        label="electron-count error",
    )
    electron_axis.axhline(1e-4, color="#cc79a7", linestyle="--", lw=0.9)
    electron_axis.set_yscale("log")
    electron_axis.set_ylabel(r"Grid $|\Delta N|$ (electrons)", color="#9c4f7c")
    axes[1].legend(frameon=False, loc="lower left", fontsize=7.5)
    electron_axis.legend(frameon=False, loc="upper right", fontsize=7.5)

    for functional, color, label, marker in (
        ("pbe", "#d55e00", "PBE (failed)", "x"),
        ("pbe0", "#009e73", "PBE0", "o"),
    ):
        cycles = [row["cycles"] for row in ethylene[functional]]
        axes[2].plot(
            levels,
            cycles,
            marker=marker,
            color=color,
            lw=1.7,
            ms=6,
            label=label,
        )
    axes[2].axhline(50, color="#616161", linestyle="--", lw=1.0)
    axes[2].set(
        xlabel="PySCF grid level",
        ylabel="SCF callbacks",
        title=r"c  90$^\circ$ C$_2$H$_4$: SCF vs grid",
        xticks=levels,
        ylim=(0, 55),
    )
    axes[2].legend(frameon=False, fontsize=8)

    fig.tight_layout()
    _save(fig, "figure7_dft_grid_fidelity")


def _parse_atoms(atom_string: str):
    atoms = []
    for record in atom_string.split(";"):
        fields = record.split()
        if fields:
            atoms.append(
                (fields[0], np.asarray([float(value) for value in fields[1:4]]))
            )
    return atoms


def _draw_molecule(ax, atom_string: str) -> None:
    atoms = _parse_atoms(atom_string)
    symbols = [symbol for symbol, _ in atoms]
    coords = np.asarray([coord for _, coord in atoms], dtype=float)
    coords = coords - coords.mean(axis=0)
    span = float(np.max(np.ptp(coords, axis=0)))
    limit = max(span * 0.70, 1.6)

    for index, (symbol_i, coord_i) in enumerate(zip(symbols, coords)):
        for symbol_j, coord_j in zip(symbols[index + 1 :], coords[index + 1 :]):
            distance = float(np.linalg.norm(coord_i - coord_j))
            threshold = (
                1.20 * (ATOM_RADII.get(symbol_i, 0.45) + ATOM_RADII.get(symbol_j, 0.45))
                + 0.35
            )
            if distance <= threshold:
                ax.plot(
                    [coord_i[0], coord_j[0]],
                    [coord_i[1], coord_j[1]],
                    [coord_i[2], coord_j[2]],
                    color="#9e9e9e",
                    lw=2.0,
                    zorder=1,
                )
    for symbol, coord in zip(symbols, coords):
        size = 2200 * ATOM_RADII.get(symbol, 0.45) ** 2
        ax.scatter(
            coord[0],
            coord[1],
            coord[2],
            s=size,
            color=ATOM_COLORS.get(symbol, "#9e9e9e"),
            edgecolor="black",
            linewidth=0.5,
            depthshade=True,
            zorder=3,
        )
    ax.view_init(elev=18, azim=-55)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_axis_off()
    try:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:
        pass


def _short_feature(name: str) -> str:
    return {
        "gap_scaled_commutator_log10": "gap-scaled\ncommutator",
        "last_abs_delta_energy_log10": "last |dE|",
        "last_density_change_log10": "last density\nchange",
        "density_change_log_reduction": "density-change\nreduction",
        "last_gradient_log10": "last gradient",
        "minimum_gap": "minimum gap",
        "last_gap": "last gap",
        "atom_count": "atom count",
    }.get(name, name.replace("_", "\n"))


def _save(fig, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        kwargs = {"dpi": 300} if suffix == "png" else {}
        fig.savefig(FIGURES / f"{stem}.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


if __name__ == "__main__":
    workflow_figure()
    atlas_molecule_figure()
    diagnostic_figure()
    hard_ood_figure()
    mechanistic_stability_figure()
    dft_grid_fidelity_figure()
