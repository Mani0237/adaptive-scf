from adaptive_scf.benchmark import validate_diverse_manifest
from adaptive_scf.mechanistic import (
    expand_mechanistic_conditions,
    generate_mechanistic_atlas,
)


def test_mechanistic_atlas_has_classical_instability_coordinates():
    base = list(generate_mechanistic_atlas())
    assert len(base) == 42
    families = {molecule.family for molecule in base}
    assert "h4_rectangular_degeneracy" in families
    assert "ethylene_torsional_diradical" in families
    assert "no2_open_shell_bending" in families
    assert any(molecule.spin == 1 for molecule in base)


def test_mechanistic_matrix_is_electronically_valid():
    expanded = list(expand_mechanistic_conditions(generate_mechanistic_atlas()))
    assert len(expanded) == 252
    report = validate_diverse_manifest(expanded)
    assert report["valid"]
    assert report["electronic_conditions_per_geometry"] == {"6": 42}
