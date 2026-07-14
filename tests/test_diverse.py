from adaptive_scf.diverse import (
    expand_electronic_conditions,
    generate_diverse_challenge,
)


def test_diverse_challenge_covers_requested_failure_modes():
    molecules = list(generate_diverse_challenge())
    modes = {molecule.metadata["distortion_type"] for molecule in molecules}
    assert {
        "torsion",
        "proton_transfer",
        "charge_transfer_separation",
        "transition_metal_bond_stretch",
    } <= modes
    assert any(molecule.spin > 0 for molecule in molecules)
    assert any(molecule.charge != 0 for molecule in molecules)


def test_electronic_condition_expansion_is_unique_and_parent_grouped():
    base = list(generate_diverse_challenge())[:2]
    expanded = list(
        expand_electronic_conditions(
            base,
            functionals=("pbe", "b3lyp"),
            bases=("def2-svp", "def2-tzvp"),
        )
    )
    assert len(expanded) == 8
    assert len({molecule.molecule_id for molecule in expanded}) == 8
    assert {molecule.family for molecule in expanded} == {base[0].family}
    assert {molecule.metadata["benchmark_functional"] for molecule in expanded} == {
        "pbe",
        "b3lyp",
    }
