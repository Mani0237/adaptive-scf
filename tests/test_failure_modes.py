from adaptive_scf.failure_modes import classify_failure_mode


def _row(**kwargs):
    row = {
        "molecule": {
            "molecule_id": "x",
            "family": "f",
            "xc": "pbe",
            "basis": "def2-svp",
            "spin": 0,
            "metadata": {"distortion_type": "bond_breaking"},
        },
        "strategy": "default",
        "converged": False,
        "cycles": 20,
        "steps": [],
        "diagnostics": {},
    }
    row.update(kwargs)
    return row


def test_failure_mode_prioritizes_small_gap():
    row = _row(steps=[{"gap": 1e-4}, {"gap": 2e-4}])
    assert classify_failure_mode(row) == "small_gap_or_near_degeneracy"


def test_failure_mode_detects_oscillation():
    row = _row(
        steps=[
            {"density_step_cosine": -0.6, "delta_energy": 1.0},
            {"density_step_cosine": 0.2, "delta_energy": -1.0},
            {"density_step_cosine": -0.7, "delta_energy": 1.0},
            {"density_step_cosine": 0.1, "delta_energy": -1.0},
        ]
    )
    assert classify_failure_mode(row) == "oscillatory_convergence"


def test_failure_mode_detects_spin_contamination_first():
    row = _row(diagnostics={"spin_contamination": 0.8}, steps=[{"gap": 1e-5}])
    assert classify_failure_mode(row) == "spin_contamination"
