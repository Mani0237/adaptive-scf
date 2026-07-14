from __future__ import annotations

import pickle
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Tuple

from .elements import symbol
from .schema import MoleculeSpec


SCFBENCH_URL = "https://huggingface.co/datasets/ByteDance-Seed/SCFbench"


def read_scfbench_lmdb(path: Path) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Read trusted official SCFbench base records from their LMDB."""
    try:
        import lmdb
    except ImportError as exc:
        raise RuntimeError(
            'LMDB support is required; install with pip install -e ".[data]"'
        ) from exc

    environment = lmdb.open(
        str(path),
        subdir=False,
        readonly=True,
        readahead=True,
        meminit=False,
        lock=False,
        max_readers=1,
    )
    try:
        entries = environment.stat()["entries"]
        with environment.begin(write=False) as transaction:
            for index in range(entries):
                payload = transaction.get(str(index).encode())
                if payload is None:
                    raise ValueError(f"Missing SCFbench LMDB record {index}")
                # The official format uses pickle. Never load an untrusted LMDB.
                yield index, pickle.loads(payload)  # noqa: S301
    finally:
        environment.close()


def select_size_stratified(
    records: Iterable[Tuple[int, Mapping[str, Any]]],
    *,
    min_atoms: int,
    max_atoms: int,
    per_size: int,
    seed: int,
) -> List[Tuple[int, Mapping[str, Any]]]:
    if min_atoms <= 0 or max_atoms < min_atoms or per_size <= 0:
        raise ValueError("Invalid atom-count sampling bounds")
    buckets: Dict[int, List[Tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for index, record in records:
        atom_count = len(record["atom_number"])
        if min_atoms <= atom_count <= max_atoms:
            buckets[atom_count].append((index, record))

    missing = [size for size in range(min_atoms, max_atoms + 1) if not buckets[size]]
    if missing:
        raise ValueError(f"SCFbench contains no records for atom counts {missing}")

    rng = random.Random(seed)
    selected = []
    for size in range(min_atoms, max_atoms + 1):
        candidates = buckets[size]
        if len(candidates) < per_size:
            raise ValueError(
                f"Requested {per_size} records with {size} atoms; "
                f"only {len(candidates)} available"
            )
        selected.extend(rng.sample(candidates, per_size))
    return selected


def convert_scfbench_records(
    records: Iterable[Tuple[int, Mapping[str, Any]]],
    *,
    basis: str = "def2-svp",
    xc: str = "pbe",
    grid_level: int = 3,
    density_fit: bool = False,
    density_fit_auxbasis: str = "def2-universal-jfit",
) -> Iterator[MoleculeSpec]:
    for source_index, record in records:
        atomic_numbers = [int(value) for value in record["atom_number"]]
        atom_lines = [
            f"{symbol(number)} {float(x):.10f} {float(y):.10f} {float(z):.10f}"
            for number, (x, y, z) in zip(atomic_numbers, record["atom_coords"])
        ]
        atom_count = len(atomic_numbers)
        yield MoleculeSpec(
            molecule_id=f"scfbench_ood_{source_index:04d}",
            atoms="; ".join(atom_lines),
            charge=int(record["net_charge"]),
            spin=int(record["spin"]),
            basis=basis,
            xc=xc,
            family=f"scfbench_ood_size_{atom_count}",
            grid_level=grid_level,
            density_fit=density_fit,
            density_fit_auxbasis=density_fit_auxbasis if density_fit else None,
            metadata={
                "dataset": "scfbench_ood",
                "source_index": source_index,
                "atom_count": atom_count,
                "source_url": SCFBENCH_URL,
                "dataset_license": "CC BY-SA 3.0",
            },
        )
