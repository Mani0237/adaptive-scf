import numpy as np

from adaptive_scf.trace import TraceCollector, step_from_pyscf_env


def test_restricted_step_extraction():
    step = step_from_pyscf_env(
        {
            "cycle": 2,
            "e_tot": -10.5,
            "last_hf_e": -10.4,
            "norm_gorb": 0.02,
            "norm_ddm": 0.1,
            "mo_energy": np.array([-0.8, -0.2, 0.3]),
            "mo_occ": np.array([2.0, 2.0, 0.0]),
            "dm": np.diag([2.0, 0.0, 0.0]),
            "fock": np.diag([-0.8, -0.2, 0.3]),
            "s1e": np.eye(3),
        }
    )
    assert step.cycle == 2
    assert np.isclose(step.delta_energy, -0.1)
    assert step.homo == -0.2
    assert step.lumo == 0.3
    assert step.gap == 0.5
    assert np.isclose(step.commutator_norm, 0.0)
    assert np.isclose(step.idempotency_error, 0.0)


def test_unrestricted_frontier_uses_both_spins():
    step = step_from_pyscf_env(
        {
            "mo_energy": np.array([[-0.9, -0.1, 0.4], [-0.8, 0.2, 0.5]]),
            "mo_occ": np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        }
    )
    assert step.homo == -0.1
    assert step.lumo == 0.2
    assert np.isclose(step.gap, 0.3)


def test_missing_callback_values_are_allowed():
    step = step_from_pyscf_env({"cycle": 0})
    assert step.energy is None
    assert step.gap is None


def test_collector_numbers_solver_callbacks_without_cycle_key():
    collector = TraceCollector()
    collector({"e_tot": -1.0})
    collector({"e_tot": -1.1})
    assert [step.cycle for step in collector.steps] == [0, 1]


def test_collector_records_density_step_antialignment():
    collector = TraceCollector()
    common = {"fock": np.eye(2), "s1e": np.eye(2)}
    collector({**common, "dm": np.diag([1.0, 0.0])})
    collector({**common, "dm": np.diag([1.2, 0.0])})
    collector({**common, "dm": np.diag([1.1, 0.0])})
    assert collector.steps[1].density_step_cosine is None
    assert np.isclose(collector.steps[2].density_step_cosine, -1.0)


def test_noncommuting_fock_density_has_residual():
    step = step_from_pyscf_env(
        {
            "dm": np.diag([2.0, 0.0]),
            "fock": np.array([[0.0, 1.0], [1.0, 0.0]]),
            "s1e": np.eye(2),
        }
    )
    assert step.commutator_norm > 0.0


def test_dft_energy_components_are_extracted_from_tagged_potential():
    class Potential:
        exc = -1.25
        ecoul = 2.5
        vk = np.eye(2)

    step = step_from_pyscf_env({"vhf": Potential()})
    assert step.xc_energy == -1.25
    assert step.coulomb_energy == 2.5
    assert np.isclose(step.exchange_matrix_norm, np.sqrt(2.0))
