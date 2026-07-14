import numpy as np

from adaptive_scf.scfbench import (
    convert_scfbench_records,
    select_size_stratified,
)


def _record(atom_count):
    return {
        "atom_number": np.array([6] + [1] * (atom_count - 1)),
        "atom_coords": np.zeros((atom_count, 3)),
        "net_charge": 0,
        "spin": 0,
    }


def test_stratified_selection_is_reproducible_and_complete():
    records = [(index, _record(2 + index // 3)) for index in range(9)]
    selected_a = select_size_stratified(
        records, min_atoms=2, max_atoms=4, per_size=2, seed=7
    )
    selected_b = select_size_stratified(
        records, min_atoms=2, max_atoms=4, per_size=2, seed=7
    )
    assert [index for index, _ in selected_a] == [index for index, _ in selected_b]
    assert [len(record["atom_number"]) for _, record in selected_a] == [
        2,
        2,
        3,
        3,
        4,
        4,
    ]


def test_conversion_preserves_source_and_electronic_state():
    record = _record(3)
    record["net_charge"] = 1
    record["spin"] = 1
    molecule = next(convert_scfbench_records([(42, record)], density_fit=True))
    assert molecule.molecule_id == "scfbench_ood_0042"
    assert molecule.charge == 1
    assert molecule.spin == 1
    assert molecule.metadata["source_index"] == 42
    assert molecule.metadata["dataset_license"] == "CC BY-SA 3.0"
    assert molecule.density_fit is True
    assert molecule.density_fit_auxbasis == "def2-universal-jfit"
