from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .analysis import read_result_dicts
from .benchmark import analyze_diverse_benchmark
from .io import read_molecules


STABILITY_POLICIES = ("default", "newton", "physics_rule", "adaptive")


def analyze_stability_audit(
    manifest_path: Path,
    result_paths: Sequence[Path],
    *,
    policies: Sequence[str] = STABILITY_POLICIES,
    threads: int = 4,
) -> dict[str, Any]:
    base = analyze_diverse_benchmark(
        manifest_path,
        result_paths,
        expected_policies=policies,
        threads=threads,
        bootstrap_samples=1000,
    )
    molecules = {
        molecule.molecule_id: molecule for molecule in read_molecules(manifest_path)
    }
    rows = [row for path in result_paths for row in read_result_dicts(path)]
    by_policy = {
        policy: _stability_summary([row for row in rows if row["strategy"] == policy])
        for policy in policies
    }
    strata = defaultdict(lambda: defaultdict(list))
    for row in rows:
        molecule = molecules.get(row["molecule"]["molecule_id"])
        if molecule is None:
            continue
        mechanism = str(molecule.metadata.get("physics_mechanism", "unspecified"))
        key = (
            mechanism,
            molecule.xc,
            molecule.basis,
            "open_shell" if molecule.spin else "closed_shell",
        )
        strata[key][row["strategy"]].append(row)
    stratified = {
        "|".join(key): {
            policy: _stability_summary(policy_rows)
            for policy, policy_rows in sorted(group.items())
        }
        for key, group in sorted(strata.items())
    }
    base.update(
        {
            "analysis_type": "orbital_hessian_stability_audit",
            "stability_policies": by_policy,
            "stability_strata": stratified,
            "state_valid_definition": (
                "SCF converged and every available internal/external "
                "orbital-Hessian stability flag is true"
            ),
        }
    )
    return base


def write_stability_analysis(path: Path, report: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _stability_summary(rows):
    converged = [row for row in rows if row.get("converged")]
    audited = []
    stable = []
    unstable = []
    for row in converged:
        diagnostics = row.get("diagnostics", {})
        flags = [
            diagnostics.get(name)
            for name in ("internally_stable", "externally_stable")
            if diagnostics.get(name) is not None
        ]
        if not flags:
            continue
        audited.append(row)
        (stable if all(flags) else unstable).append(row)
    return {
        "runs": len(rows),
        "converged": len(converged),
        "stability_audited": len(audited),
        "state_valid": len(stable),
        "unstable": len(unstable),
        "missing_stability_status": len(converged) - len(audited),
        "unstable_molecule_ids": [row["molecule"]["molecule_id"] for row in unstable],
    }
