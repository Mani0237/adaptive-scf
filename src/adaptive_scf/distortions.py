from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

from .elements import symbol
from .schema import MoleculeSpec
from .scfbench import SCFBENCH_URL


COVALENT_RADIUS_ANGSTROM = {
    1: 0.31,
    6: 0.76,
    7: 0.71,
    8: 0.66,
    9: 0.57,
    15: 1.07,
    16: 1.05,
}


def infer_bonds(
    atomic_numbers: Sequence[int],
    coordinates: np.ndarray,
    *,
    tolerance: float = 1.25,
) -> List[Tuple[int, int]]:
    bonds = []
    for left in range(len(atomic_numbers)):
        for right in range(left + 1, len(atomic_numbers)):
            radius_left = COVALENT_RADIUS_ANGSTROM.get(int(atomic_numbers[left]))
            radius_right = COVALENT_RADIUS_ANGSTROM.get(int(atomic_numbers[right]))
            if radius_left is None or radius_right is None:
                continue
            distance = float(np.linalg.norm(coordinates[left] - coordinates[right]))
            cutoff = tolerance * (radius_left + radius_right)
            if 0.4 < distance <= cutoff:
                bonds.append((left, right))
    return bonds


def bridge_components(
    atom_count: int, bonds: Sequence[Tuple[int, int]]
) -> List[Tuple[Tuple[int, int], Tuple[List[int], List[int]]]]:
    """Return bonds whose removal separates the molecular graph."""
    bridges = []
    for removed in bonds:
        adjacency = [[] for _ in range(atom_count)]
        for left, right in bonds:
            if (left, right) == removed:
                continue
            adjacency[left].append(right)
            adjacency[right].append(left)
        first = _connected_component(removed[0], adjacency)
        if removed[1] not in first:
            second = sorted(set(range(atom_count)) - set(first))
            bridges.append((removed, (sorted(first), second)))
    return bridges


def choose_bridge(
    record: Mapping[str, Any], *, seed: int
) -> Tuple[Tuple[int, int], Tuple[List[int], List[int]]] | None:
    atomic_numbers = [int(value) for value in record["atom_number"]]
    coordinates = np.asarray(record["atom_coords"], dtype=float)
    candidates = bridge_components(
        len(atomic_numbers), infer_bonds(atomic_numbers, coordinates)
    )
    if not candidates:
        return None
    heavy = [
        candidate
        for candidate in candidates
        if atomic_numbers[candidate[0][0]] > 1 and atomic_numbers[candidate[0][1]] > 1
    ]
    pool = heavy or candidates
    # Prefer bonds that yield two nontrivial fragments, then use seeded
    # selection among equally balanced candidates.
    best_balance = max(min(len(parts[0]), len(parts[1])) for _, parts in pool)
    balanced = [
        candidate
        for candidate in pool
        if min(len(candidate[1][0]), len(candidate[1][1])) == best_balance
    ]
    return random.Random(seed).choice(balanced)


def select_distortable_parents(
    records: Iterable[Tuple[int, Mapping[str, Any]]],
    *,
    min_atoms: int,
    max_atoms: int,
    parents_per_size: int,
    seed: int,
) -> List[Tuple[int, Mapping[str, Any]]]:
    buckets: Dict[int, List[Tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for source_index, record in records:
        atom_count = len(record["atom_number"])
        if min_atoms <= atom_count <= max_atoms and choose_bridge(
            record, seed=seed + source_index
        ):
            buckets[atom_count].append((source_index, record))

    rng = random.Random(seed)
    selected = []
    for atom_count in range(min_atoms, max_atoms + 1):
        candidates = buckets[atom_count]
        if len(candidates) < parents_per_size:
            raise ValueError(
                f"Only {len(candidates)} distortable SCFbench parents have "
                f"{atom_count} atoms; requested {parents_per_size}"
            )
        selected.extend(rng.sample(candidates, parents_per_size))
    return selected


def generate_bridge_stretches(
    parents: Iterable[Tuple[int, Mapping[str, Any]]],
    *,
    stretch_factors: Sequence[float],
    seed: int,
    basis: str = "def2-svp",
    xc: str = "pbe",
    grid_level: int = 3,
    density_fit: bool = True,
    density_fit_auxbasis: str = "def2-universal-jfit",
    id_prefix: str = "scfbench_main",
    dataset_name: str = "scfbench_main_bridge_stretch_v1",
) -> Iterator[MoleculeSpec]:
    for source_index, record in parents:
        atomic_numbers = [int(value) for value in record["atom_number"]]
        original = np.asarray(record["atom_coords"], dtype=float)
        bridge = choose_bridge(record, seed=seed + source_index)
        if bridge is None:
            continue
        (left, right), components = bridge
        moving = min(components, key=lambda part: (len(part), part))
        bond_vector = original[right] - original[left]
        bond_length = float(np.linalg.norm(bond_vector))
        if bond_length <= 0:
            raise ValueError(f"Zero-length bond in SCFbench record {source_index}")
        direction = bond_vector / bond_length
        if right not in moving:
            direction = -direction

        for factor in stretch_factors:
            coordinates = original.copy()
            translation = direction * bond_length * (float(factor) - 1.0)
            coordinates[moving] += translation
            atom_lines = [
                f"{symbol(number)} {x:.10f} {y:.10f} {z:.10f}"
                for number, (x, y, z) in zip(atomic_numbers, coordinates)
            ]
            factor_label = f"{factor:.2f}".replace(".", "p")
            yield MoleculeSpec(
                molecule_id=f"{id_prefix}_{source_index:05d}_r{factor_label}",
                atoms="; ".join(atom_lines),
                charge=int(record["net_charge"]),
                spin=int(record["spin"]),
                basis=basis,
                xc=xc,
                family=f"{id_prefix}_parent_{source_index:05d}",
                grid_level=grid_level,
                density_fit=density_fit,
                density_fit_auxbasis=(density_fit_auxbasis if density_fit else None),
                metadata={
                    "dataset": dataset_name,
                    "source_index": source_index,
                    "atom_count": len(atomic_numbers),
                    "bridge_atoms": [left, right],
                    "moving_fragment_atoms": moving,
                    "original_bond_length_angstrom": bond_length,
                    "stretch_factor": float(factor),
                    "source_url": SCFBENCH_URL,
                    "dataset_license": "CC BY-SA 3.0",
                },
            )


def _connected_component(start: int, adjacency: Sequence[Sequence[int]]) -> List[int]:
    visited = set()
    stack = [start]
    while stack:
        atom = stack.pop()
        if atom in visited:
            continue
        visited.add(atom)
        stack.extend(adjacency[atom])
    return list(visited)
