from adaptive_scf.physics_policy import choose_physics_action


def test_physics_policy_routes_small_gap_to_level_shift():
    action, reasons = choose_physics_action(
        {
            "minimum_gap": 0.01,
            "gap_scaled_commutator_log10": 0.2,
            "commutator_contraction_factor": 1.1,
        }
    )
    assert action == "level_shift"
    assert reasons


def test_physics_policy_routes_oscillation_to_ediis():
    action, _ = choose_physics_action(
        {
            "minimum_gap": 0.2,
            "density_step_antialignment_fraction": 0.7,
            "commutator_contraction_factor": 1.1,
        }
    )
    assert action == "ediis"


def test_physics_policy_continues_contracting_fixed_point():
    action, _ = choose_physics_action(
        {
            "minimum_gap": 0.2,
            "density_step_antialignment_fraction": 0.0,
            "commutator_contraction_factor": 0.5,
            "energy_increase_fraction": 0.0,
        }
    )
    assert action == "default"


def test_physics_policy_sends_severe_scaled_residual_to_newton():
    action, _ = choose_physics_action(
        {
            "minimum_gap": 1e-8,
            "gap_scaled_commutator_log10": 0.6,
            "commutator_contraction_factor": 0.95,
            "last_commutator_log10": -0.9,
        }
    )
    assert action == "newton"


def test_strong_contraction_overrides_transient_energy_increase():
    action, _ = choose_physics_action(
        {
            "commutator_contraction_factor": 0.2,
            "energy_increase_fraction": 0.5,
        }
    )
    assert action == "default"
