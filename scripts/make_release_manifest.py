from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DEFAULT_PATHS = (
    "models/production_controller_v1.joblib",
    "models/density_change_heuristic_v1.joblib",
    "data/production_parent_splits_v1.json",
    "data/production_frozen_test_v1.jsonl",
    "data/diverse_challenge_matrix_v1.jsonl",
    "data/mechanistic_scf_stability_atlas_v1.jsonl",
    "data/publication_benchmark_matrix_v2.jsonl",
    "data/publication_family_splits_v2.json",
    "data/dft_scf_difficulty_atlas_v1.jsonl",
    "data/dft_scf_difficulty_transfer_splits_v1.json",
    "data/dft_grid_sensitivity_audit_v1.jsonl",
    "work/dft_scf_difficulty_atlas_v1_report.json",
    "work/dft_scf_difficulty_atlas_validation_v1.json",
    "work/production_model_diagnostics_v1.json",
    "work/scfbench_ood_hard_analysis_pilot_v1.json",
    "work/mechanistic_state_audit_v1.jsonl",
    "work/mechanistic_physics_policy_pilot_v2.jsonl",
    "work/dft_grid_curve_pilot_v1.jsonl",
    "work/dft_grid_curve_pilot_analysis_v1.json",
)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("release_manifest.json"))
    args = parser.parse_args()
    files = []
    for relative in DEFAULT_PATHS:
        path = args.root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    payload = {
        "schema_version": 1,
        "algorithm": "sha256",
        "files": files,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
