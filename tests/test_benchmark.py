import json

from adaptive_scf.benchmark import (
    analyze_diverse_benchmark,
    validate_family_splits,
    validate_diverse_manifest,
)
from adaptive_scf.schema import MoleculeSpec


def _molecule(molecule_id="h2__pbe_def2-svp"):
    return MoleculeSpec(
        molecule_id=molecule_id,
        atoms="H 0 0 0; H 0 0 0.7",
        family="h2",
        metadata={
            "base_molecule_id": "h2",
            "distortion_type": "bond_stretch",
        },
    )


def _row(molecule, strategy, wall, energy=-1.0, diagnostics=None):
    return {
        "molecule": molecule.__dict__,
        "strategy": strategy,
        "converged": True,
        "final_energy": energy,
        "cycles": 5,
        "wall_seconds": wall,
        "diagnostics": diagnostics or {},
    }


def test_validate_diverse_manifest_checks_parity():
    valid = _molecule()
    invalid = MoleculeSpec(
        molecule_id="bad",
        atoms="H 0 0 0",
        spin=0,
    )
    report = validate_diverse_manifest([valid, invalid])
    assert not report["valid"]
    assert report["invalid_electronic_states"][0]["molecule_id"] == "bad"


def test_analyze_diverse_benchmark_reports_coverage_and_difference(tmp_path):
    molecule = _molecule()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(molecule.__dict__) + "\n")
    results = tmp_path / "results.jsonl"
    rows = [
        _row(molecule, "newton", 3.0),
        _row(molecule, "adaptive", 2.0),
    ]
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = analyze_diverse_benchmark(
        manifest,
        [results],
        expected_policies=("newton", "adaptive"),
        bootstrap_samples=20,
    )
    assert report["analysis_complete"]
    assert report["coverage_fraction"] == 1.0
    comparison = report["adaptive_comparisons"]["newton"]
    assert comparison["mean_wall_seconds"] == -1.0
    assert comparison["comparable_calculations"] == 1


def test_family_split_validation_detects_complete_disjoint_assignment():
    molecules = [_molecule("a"), _molecule("b")]
    molecules = [
        MoleculeSpec(**{**molecule.__dict__, "family": family})
        for molecule, family in zip(molecules, ("family_a", "family_b"))
    ]
    report = validate_family_splits(
        molecules,
        {
            "splits": {
                "train": ["family_a"],
                "calibration": [],
                "test": ["family_b"],
            }
        },
    )
    assert report["valid"]


def test_state_disagreement_is_not_counted_as_timing_success(tmp_path):
    molecule = _molecule()
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(molecule.__dict__) + "\n")
    results = tmp_path / "results.jsonl"
    rows = [
        _row(
            molecule,
            "newton",
            3.0,
            diagnostics={"dipole_debye": [0.0, 0.0, 0.0]},
        ),
        _row(
            molecule,
            "adaptive",
            2.0,
            diagnostics={"dipole_debye": [0.0, 0.0, 1.0]},
        ),
    ]
    results.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = analyze_diverse_benchmark(
        manifest,
        [results],
        expected_policies=("newton", "adaptive"),
        bootstrap_samples=20,
    )
    comparison = report["adaptive_comparisons"]["newton"]
    assert comparison["comparable_calculations"] == 0
    assert comparison["excluded"]["electronic_state_disagreement"] == 1
    assert report["electronic_state_validation"]["disagreements"]
