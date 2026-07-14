import pytest

from adaptive_scf.grid_audit import (
    analyze_grid_sensitivity,
    generate_grid_sensitivity_audit,
)


def test_grid_audit_crosses_dfa_basis_and_grid():
    molecules = generate_grid_sensitivity_audit()
    assert len(molecules) == 320
    assert {molecule.xc for molecule in molecules} == {
        "pbe",
        "b3lyp",
        "pbe0",
        "r2scan",
    }
    assert {molecule.grid_level for molecule in molecules} == {1, 2, 3, 5}


def test_grid_analysis_flags_energy_sensitivity():
    def row(level, energy):
        return {
            "molecule": {
                "molecule_id": f"x_grid{level}",
                "xc": "r2scan",
                "basis": "def2-svp",
                "grid_level": level,
                "metadata": {"base_molecule_id": "x"},
            },
            "strategy": "default",
            "converged": True,
            "final_energy": energy,
            "diagnostics": {
                "dipole_debye": [0.0, 0.0, 0.0],
                "grid_electron_count_error": 0.0,
            },
        }

    report = analyze_grid_sensitivity([row(1, -1.0), row(5, -1.01)])
    assert report["grid_sensitive_count"] == 1
    assert report["comparisons"][0]["absolute_energy_error_hartree"] == pytest.approx(
        0.01
    )


def test_grid_analysis_flags_density_quadrature_error():
    def row(level, electron_error):
        return {
            "molecule": {
                "molecule_id": f"x_grid{level}",
                "xc": "r2scan",
                "basis": "def2-svp",
                "grid_level": level,
                "metadata": {"base_molecule_id": "x"},
            },
            "strategy": "default",
            "converged": True,
            "final_energy": -1.0,
            "diagnostics": {
                "dipole_debye": [0.0, 0.0, 0.0],
                "grid_electron_count_error": electron_error,
            },
        }

    report = analyze_grid_sensitivity(
        [row(1, 2e-4), row(5, 0.0)],
        grid_electron_tolerance=1e-4,
    )
    assert report["grid_sensitive_count"] == 1
    assert report["comparisons"][0][
        "absolute_grid_electron_count_error"
    ] == pytest.approx(2e-4)
