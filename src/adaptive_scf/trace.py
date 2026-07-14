from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from .schema import SCFStep


def _finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _frontier_orbitals(
    energies: Any, occupations: Any
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Return HOMO, LUMO, and gap for restricted or unrestricted arrays."""
    if energies is None or occupations is None:
        return None, None, None

    energy_parts = np.asarray(energies, dtype=float)
    occupation_parts = np.asarray(occupations, dtype=float)
    if energy_parts.ndim == 1:
        energy_parts = energy_parts[None, :]
        occupation_parts = occupation_parts[None, :]

    occupied: List[float] = []
    virtual: List[float] = []
    for eps, occ in zip(energy_parts, occupation_parts):
        occupied.extend(eps[occ > 1e-8].tolist())
        virtual.extend(eps[occ <= 1e-8].tolist())

    if not occupied or not virtual:
        return None, None, None
    homo = max(occupied)
    lumo = min(virtual)
    return homo, lumo, lumo - homo


def step_from_pyscf_env(envs: Mapping[str, Any]) -> SCFStep:
    """Convert PySCF's callback locals to a stable, serializable record.

    PySCF documents the callback argument as ``locals()``. Keys can therefore
    vary by solver and release; every lookup here is intentionally defensive.
    """
    energy = _finite_float(envs.get("e_tot"))
    previous = _finite_float(envs.get("last_hf_e"))
    delta = None if energy is None or previous is None else energy - previous
    homo, lumo, gap = _frontier_orbitals(envs.get("mo_energy"), envs.get("mo_occ"))
    density = _array(envs.get("dm"))
    fock = _array(envs.get("fock"))
    overlap = _array(envs.get("s1e"))
    effective_potential = envs.get("vhf")
    return SCFStep(
        cycle=int(envs.get("cycle", -1)),
        energy=energy,
        delta_energy=_finite_float(delta),
        gradient_norm=_finite_float(envs.get("norm_gorb")),
        density_change_norm=_finite_float(envs.get("norm_ddm")),
        homo=_finite_float(homo),
        lumo=_finite_float(lumo),
        gap=_finite_float(gap),
        commutator_norm=_commutator_norm(fock, density, overlap),
        idempotency_error=_idempotency_error(density, overlap),
        xc_energy=_finite_float(getattr(effective_potential, "exc", None)),
        coulomb_energy=_finite_float(getattr(effective_potential, "ecoul", None)),
        exchange_matrix_norm=_matrix_norm(getattr(effective_potential, "vk", None)),
    )


class TraceCollector:
    """Callable PySCF callback that retains one record per SCF iteration."""

    def __init__(self) -> None:
        self.steps: List[SCFStep] = []
        self._last_density: np.ndarray | None = None
        self._last_density_step: np.ndarray | None = None

    def __call__(self, envs: Mapping[str, Any]) -> None:
        step = step_from_pyscf_env(envs)
        density = _array(envs.get("dm"))
        if density is not None and self._last_density is not None:
            density_step = density - self._last_density
            cosine = _vector_cosine(density_step, self._last_density_step)
            step = replace(step, density_step_cosine=cosine)
            self._last_density_step = density_step
        elif density is not None:
            self._last_density_step = None
        if density is not None:
            self._last_density = np.array(density, copy=True)
        # Newton/AH callbacks do not expose the conventional ``cycle`` local.
        # Preserve ordering with a callback index instead of storing -1.
        if step.cycle < 0:
            step = replace(step, cycle=len(self.steps))
        self.steps.append(step)

    def extend(self, steps: Iterable[SCFStep]) -> None:
        self.steps.extend(steps)


def _array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return None
    return array if array.size else None


def _spin_parts(array: np.ndarray) -> np.ndarray:
    return array[None, :, :] if array.ndim == 2 else array


def _commutator_norm(
    fock: np.ndarray | None,
    density: np.ndarray | None,
    overlap: np.ndarray | None,
) -> Optional[float]:
    """Normalized AO DIIS residual ||FDS-SDF||_F."""
    if fock is None or density is None or overlap is None:
        return None
    try:
        residuals = []
        for fock_part, density_part in zip(_spin_parts(fock), _spin_parts(density)):
            residuals.append(
                fock_part @ density_part @ overlap - overlap @ density_part @ fock_part
            )
        numerator = math.sqrt(
            sum(float(np.vdot(value, value).real) for value in residuals)
        )
        dimension = residuals[0].shape[0]
        return numerator / math.sqrt(max(dimension, 1))
    except (TypeError, ValueError):
        return None


def _idempotency_error(
    density: np.ndarray | None, overlap: np.ndarray | None
) -> Optional[float]:
    """Relative generalized-density idempotency defect.

    Restricted densities satisfy D S D = 2D; unrestricted spin densities
    separately satisfy D_sigma S D_sigma = D_sigma.
    """
    if density is None or overlap is None:
        return None
    try:
        factor = 2.0 if density.ndim == 2 else 1.0
        defects = [
            part @ overlap @ part - factor * part for part in _spin_parts(density)
        ]
        numerator = math.sqrt(
            sum(float(np.vdot(value, value).real) for value in defects)
        )
        denominator = math.sqrt(
            sum(float(np.vdot(value, value).real) for value in _spin_parts(density))
        )
        return numerator / max(denominator, 1e-16)
    except (TypeError, ValueError):
        return None


def _vector_cosine(left: np.ndarray, right: np.ndarray | None) -> Optional[float]:
    if right is None or left.shape != right.shape:
        return None
    left_flat = left.ravel()
    right_flat = right.ravel()
    denominator = float(np.linalg.norm(left_flat) * np.linalg.norm(right_flat))
    if denominator <= 1e-16:
        return None
    cosine = float(np.vdot(left_flat, right_flat).real / denominator)
    return max(-1.0, min(1.0, cosine))


def _matrix_norm(value: Any) -> Optional[float]:
    array = _array(value)
    return float(np.linalg.norm(array)) if array is not None else None
