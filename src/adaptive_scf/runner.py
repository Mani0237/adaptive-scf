from __future__ import annotations

import platform
import time
import uuid
from typing import Any, Dict

import numpy as np

from .schema import MoleculeSpec, RunResult
from .strategies import Strategy
from .trace import TraceCollector


def _configure_solver(spec: MoleculeSpec, strategy: Strategy):
    try:
        import pyscf
        from pyscf import dft, gto, scf
    except ImportError as exc:
        raise RuntimeError(
            'PySCF is required for calculations; install with pip install -e ".[quantum]"'
        ) from exc

    molecule = gto.M(
        atom=spec.atoms,
        basis=spec.basis,
        charge=spec.charge,
        spin=spec.spin,
        verbose=0,
    )
    mean_field = dft.RKS(molecule) if spec.spin == 0 else dft.UKS(molecule)
    mean_field.xc = spec.xc
    mean_field.grids.level = spec.grid_level
    if spec.density_fit:
        mean_field = mean_field.density_fit(auxbasis=spec.density_fit_auxbasis)
    mean_field.damp = strategy.damping
    mean_field.level_shift = strategy.level_shift
    mean_field.diis_start_cycle = strategy.diis_start_cycle

    if strategy.diis_kind == "adiis":
        mean_field.DIIS = scf.diis.ADIIS
    if strategy.diis_kind == "ediis":
        mean_field.DIIS = scf.diis.EDIIS
    if strategy.newton:
        mean_field = mean_field.newton()
    return mean_field, pyscf


def run_calculation(
    spec: MoleculeSpec,
    strategy: Strategy,
    max_cycle: int = 80,
    *,
    stability_analysis: bool = False,
) -> RunResult:
    collector = TraceCollector()
    started = time.perf_counter()
    run_id = str(uuid.uuid4())
    settings: Dict[str, Any] = {
        **strategy.settings(),
        "max_cycle": max_cycle,
        "grid_level": spec.grid_level,
        "density_fit": spec.density_fit,
        "density_fit_auxbasis": spec.density_fit_auxbasis,
        "stability_analysis": stability_analysis,
    }

    try:
        mean_field, pyscf = _configure_solver(spec, strategy)
        mean_field.max_cycle = max_cycle
        mean_field.callback = collector
        energy = float(mean_field.kernel())
        elapsed = time.perf_counter() - started
        diagnostics = _final_diagnostics(
            mean_field,
            spec,
            collector,
            stability_analysis=stability_analysis,
        )
        return RunResult(
            run_id=run_id,
            molecule=spec,
            strategy=strategy.name,
            settings=settings,
            converged=bool(mean_field.converged),
            final_energy=energy,
            # Callback records are consistent across PySCF's conventional and
            # Newton solvers; ``mean_field.cycles`` is zero for Newton objects.
            cycles=len(collector.steps),
            wall_seconds=elapsed,
            steps=collector.steps,
            diagnostics=diagnostics,
            metadata={
                "pyscf_version": pyscf.__version__,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
        )
    except Exception as exc:
        return RunResult(
            run_id=run_id,
            molecule=spec,
            strategy=strategy.name,
            settings=settings,
            converged=False,
            final_energy=None,
            cycles=len(collector.steps),
            wall_seconds=time.perf_counter() - started,
            steps=collector.steps,
            error_type=type(exc).__name__,
            error_message=str(exc),
            metadata={
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
        )


def _final_diagnostics(
    mean_field,
    spec: MoleculeSpec,
    collector: TraceCollector,
    *,
    stability_analysis: bool = False,
):
    diagnostics: Dict[str, Any] = {}
    if collector.steps:
        final_step = collector.steps[-1]
        diagnostics.update(
            {
                "final_gradient_norm": final_step.gradient_norm,
                "final_density_change_norm": final_step.density_change_norm,
                "homo": final_step.homo,
                "lumo": final_step.lumo,
                "gap": final_step.gap,
                "final_commutator_norm": final_step.commutator_norm,
                "final_idempotency_error": final_step.idempotency_error,
                "final_xc_energy": final_step.xc_energy,
                "final_coulomb_energy": final_step.coulomb_energy,
                "final_exchange_matrix_norm": final_step.exchange_matrix_norm,
            }
        )
    try:
        density = np.asarray(mean_field.make_rdm1())
        overlap = np.asarray(mean_field.get_ovlp())
        density_parts = density[None, :, :] if density.ndim == 2 else density
        electron_count = sum(
            float(np.einsum("ij,ji->", part, overlap).real) for part in density_parts
        )
        diagnostics.update(
            {
                "integrated_electron_count": electron_count,
                "electron_count_error": float(
                    electron_count
                    - (int(np.sum(mean_field.mol.atom_charges())) - spec.charge)
                ),
                "density_frobenius_norm": float(np.linalg.norm(density)),
            }
        )
        if density.ndim == 3 and len(density) == 2:
            diagnostics["spin_density_frobenius_norm"] = float(
                np.linalg.norm(density[0] - density[1])
            )
        dipole = np.asarray(
            mean_field.dip_moment(dm=density, unit="Debye", verbose=0),
            dtype=float,
        )
        diagnostics.update(
            {
                "dipole_debye": dipole.tolist(),
                "dipole_magnitude_debye": float(np.linalg.norm(dipole)),
            }
        )
        _, charges = mean_field.mulliken_pop(
            mol=mean_field.mol, dm=density, s=overlap, verbose=0
        )
        diagnostics["mulliken_charges"] = np.asarray(charges, dtype=float).tolist()
        if density.ndim == 3 and hasattr(mean_field, "mulliken_spin_pop"):
            _, spin_populations = mean_field.mulliken_spin_pop(
                mol=mean_field.mol, dm=density, s=overlap, verbose=0
            )
            diagnostics["mulliken_spin_populations"] = np.asarray(
                spin_populations, dtype=float
            ).tolist()
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        diagnostics["dft_energy_components"] = {
            key: float(value)
            for key, value in mean_field.scf_summary.items()
            if np.isscalar(value)
        }
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        diagnostics["numerical_grid_points"] = int(len(mean_field.grids.weights))
    except (AttributeError, TypeError):
        pass
    try:
        # Unlike Tr(DS), this independently integrates the converged density on
        # the actual DFT quadrature grid and can therefore expose an inadequate
        # radial/angular grid even when the AO density matrix is normalized.
        total_density = density if density.ndim == 2 else np.sum(density, axis=0)
        grid_density = mean_field._numint.get_rho(
            mean_field.mol,
            total_density,
            mean_field.grids,
        )
        grid_electron_count = float(
            np.dot(
                np.asarray(grid_density, dtype=float),
                np.asarray(mean_field.grids.weights, dtype=float),
            )
        )
        expected_electrons = int(np.sum(mean_field.mol.atom_charges())) - spec.charge
        diagnostics.update(
            {
                "grid_integrated_electron_count": grid_electron_count,
                "grid_electron_count_error": (grid_electron_count - expected_electrons),
            }
        )
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        spin_square, multiplicity = mean_field.spin_square()
        expected_spin_square = (spec.spin / 2) * (spec.spin / 2 + 1)
        diagnostics.update(
            {
                "spin_square": float(spin_square),
                "multiplicity": float(multiplicity),
                "expected_spin_square": expected_spin_square,
                "spin_contamination": float(spin_square) - expected_spin_square,
            }
        )
    except (AttributeError, NotImplementedError):
        # Some generalized or wrapped solvers do not implement spin diagnostics.
        pass
    if stability_analysis and mean_field.converged:
        try:
            _, _, internally_stable, externally_stable = mean_field.stability(
                internal=True,
                external=True,
                return_status=True,
                verbose=0,
            )
            diagnostics.update(
                {
                    "internally_stable": bool(internally_stable),
                    "externally_stable": bool(externally_stable),
                }
            )
        except (AttributeError, NotImplementedError, TypeError, ValueError) as exc:
            diagnostics["stability_analysis_error"] = f"{type(exc).__name__}: {exc}"
    return diagnostics
