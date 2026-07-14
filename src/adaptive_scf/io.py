from __future__ import annotations

import json
import os
import fcntl
from pathlib import Path
from typing import Iterable, Iterator

from .schema import MoleculeSpec, RunResult


def read_molecules(path: Path) -> Iterator[MoleculeSpec]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                yield MoleculeSpec.from_dict(json.loads(line))
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_number}") from exc


def append_results(path: Path, results: Iterable[RunResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for result in results:
            stream.write(json.dumps(result.to_dict(), separators=(",", ":")) + "\n")


def read_completed_runs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    completed = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                completed.add((row["molecule"]["molecule_id"], row["strategy"]))
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid result at {path}:{line_number}") from exc
    return completed


def acquire_output_lock(path: Path):
    """Hold an exclusive nonblocking lock for one result writer process."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another writer holds {lock_path}") from exc
    return handle


def deduplicate_results(path: Path) -> dict[str, int]:
    """Atomically keep the first record for every molecule/strategy key."""
    seen = set()
    records = []
    original = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            original += 1
            try:
                row = json.loads(line)
                key = (row["molecule"]["molecule_id"], row["strategy"])
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"Invalid result at {path}:{line_number}") from exc
            if key not in seen:
                seen.add(key)
                records.append(row)

    temporary = path.with_suffix(path.suffix + ".repairing")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return {
        "original_records": original,
        "unique_records": len(records),
        "removed_duplicates": original - len(records),
    }
