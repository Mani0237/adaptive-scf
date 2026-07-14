import numpy as np

from adaptive_scf.distortions import (
    bridge_components,
    generate_bridge_stretches,
    infer_bonds,
)


def _chain_record():
    return {
        "atom_number": np.array([6, 6, 8, 1]),
        "atom_coords": np.array(
            [[0.0, 0.0, 0.0], [1.50, 0.0, 0.0], [2.90, 0.0, 0.0], [3.85, 0.0, 0.0]]
        ),
        "net_charge": 0,
        "spin": 0,
    }


def test_chain_bonds_are_bridges():
    record = _chain_record()
    bonds = infer_bonds(record["atom_number"], record["atom_coords"])
    assert bonds == [(0, 1), (1, 2), (2, 3)]
    assert len(bridge_components(4, bonds)) == 3


def test_stretch_moves_a_rigid_fragment_and_preserves_parent_family():
    molecules = list(
        generate_bridge_stretches(
            [(12, _chain_record())], stretch_factors=[1.0, 2.0], seed=7
        )
    )
    assert len(molecules) == 2
    assert molecules[0].family == molecules[1].family
    assert molecules[0].metadata["stretch_factor"] == 1.0
    assert molecules[1].metadata["stretch_factor"] == 2.0
    assert molecules[1].density_fit is True


def test_stretch_supports_independent_dataset_namespace():
    molecule = next(
        generate_bridge_stretches(
            [(12, _chain_record())],
            stretch_factors=[2.0],
            seed=7,
            id_prefix="scfbench_ood_hard",
            dataset_name="scfbench_ood_hard_bridge_stretch_v1",
        )
    )
    assert molecule.molecule_id == "scfbench_ood_hard_00012_r2p00"
    assert molecule.family == "scfbench_ood_hard_parent_00012"
    assert molecule.metadata["dataset"] == "scfbench_ood_hard_bridge_stretch_v1"
