from adaptive_scf.datasets import DIATOMIC_SERIES, generate_diatomic_pilot


def test_pilot_has_unique_ids_and_whole_families():
    molecules = list(generate_diatomic_pilot())
    assert len(molecules) == len(DIATOMIC_SERIES) * 6
    assert len({molecule.molecule_id for molecule in molecules}) == len(molecules)
    assert {molecule.family for molecule in molecules} == {
        series.name for series in DIATOMIC_SERIES
    }


def test_electron_number_and_spin_have_matching_parity():
    atomic_numbers = {
        "H": 1,
        "C": 6,
        "N": 7,
        "O": 8,
        "F": 9,
    }
    for series in DIATOMIC_SERIES:
        electrons = (
            atomic_numbers[series.atom_a]
            + atomic_numbers[series.atom_b]
            - series.charge
        )
        assert electrons % 2 == series.spin % 2
