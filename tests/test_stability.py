import json

from adaptive_scf.schema import MoleculeSpec
from adaptive_scf.stability import analyze_stability_audit


def test_stability_audit_distinguishes_convergence_from_state_validity(tmp_path):
    molecule = MoleculeSpec(
        "h4",
        "H 0 0 0; H 1 0 0; H 0 1 0; H 1 1 0",
        family="h4",
        metadata={"physics_mechanism": "orbital_degeneracy"},
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(molecule.__dict__) + "\n")
    results = tmp_path / "results.jsonl"
    rows = []
    for strategy, stable in (
        ("default", False),
        ("newton", True),
        ("physics_rule", True),
        ("adaptive", True),
    ):
        rows.append(
            {
                "molecule": molecule.__dict__,
                "strategy": strategy,
                "converged": True,
                "final_energy": -1.0,
                "cycles": 5,
                "wall_seconds": 1.0,
                "diagnostics": {
                    "internally_stable": stable,
                    "externally_stable": stable,
                },
            }
        )
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = analyze_stability_audit(manifest, [results])
    assert report["stability_policies"]["default"]["converged"] == 1
    assert report["stability_policies"]["default"]["state_valid"] == 0
    assert report["stability_policies"]["newton"]["state_valid"] == 1
