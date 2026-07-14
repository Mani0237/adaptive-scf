import pytest

from adaptive_scf.modeling import (
    build_early_warning_dataset,
    train_and_evaluate,
    trajectory_features,
)


def _row(molecule_id, family, strategy, converged, energy, cycles, steps):
    return {
        "molecule": {
            "molecule_id": molecule_id,
            "family": family,
            "atoms": "H 0 0 0; F 0 0 1",
            "charge": 0,
            "spin": 0,
        },
        "strategy": strategy,
        "converged": converged,
        "final_energy": energy,
        "cycles": cycles,
        "steps": steps,
    }


def _steps(count):
    return [
        {
            "energy": -1 + 0.1 / (cycle + 1),
            "delta_energy": -0.01 / (cycle + 1),
            "gradient_norm": 0.1 / (cycle + 1),
            "density_change_norm": 0.2 / (cycle + 1),
            "gap": 0.5,
        }
        for cycle in range(count)
    ]


def test_training_data_excludes_already_finished_cases_and_labels_rescue():
    baseline = [
        _row("fast", "a", "default", True, -1.0, 3, _steps(3)),
        _row("failed", "b", "default", False, -2.0, 10, _steps(10)),
        _row("higher", "c", "default", True, -2.9, 8, _steps(8)),
    ]
    newton = [
        _row("fast", "a", "newton", True, -1.0, 3, _steps(3)),
        _row("failed", "b", "newton", True, -2.1, 4, _steps(4)),
        _row("higher", "c", "newton", True, -3.0, 4, _steps(4)),
    ]
    features, labels, groups, molecule_ids = build_early_warning_dataset(
        baseline, newton, prefix_cycles=5
    )
    assert molecule_ids == ["failed", "higher"]
    assert labels == [1, 1]
    assert groups == ["b", "c"]
    assert all(row["prefix_length"] == 5 for row in features)


def test_sample_id_length_is_validated_before_training():
    with pytest.raises(ValueError, match="sample_ids"):
        train_and_evaluate(
            [{"x": 0.0}, {"x": 1.0}],
            [0, 1],
            ["a", "b"],
            sample_ids=["too-short"],
        )


def test_physics_features_encode_contraction_and_oscillation():
    steps = _steps(5)
    for index, step in enumerate(steps):
        step["commutator_norm"] = 0.5**index
        step["idempotency_error"] = 0.2 / (index + 1)
        step["density_step_cosine"] = -0.5 if index >= 2 else 0.5
    features = trajectory_features(
        {
            "atoms": "H 0 0 0; F 0 0 1",
            "charge": 0,
            "spin": 0,
        },
        steps,
        prefix_cycles=5,
    )
    assert features["commutator_contraction_factor"] == 0.5
    assert features["density_step_antialignment_fraction"] == pytest.approx(0.6)
    assert features["gap_scaled_commutator_log10"] < 0.0


def test_dft_features_distinguish_hybrid_meta_gga_and_grid():
    steps = _steps(5)
    for index, step in enumerate(steps):
        step["xc_energy"] = -2.0 - 0.1 / (index + 1)
        step["coulomb_energy"] = 3.0 + 0.2 / (index + 1)
        step["exchange_matrix_norm"] = 0.5
    features = trajectory_features(
        {
            "atoms": "H 0 0 0; F 0 0 1",
            "charge": 0,
            "spin": 0,
            "xc": "pbe0",
            "grid_level": 5,
            "density_fit": True,
        },
        steps,
        prefix_cycles=5,
    )
    assert features["is_hybrid_functional"] == 1.0
    assert features["is_meta_gga_functional"] == 0.0
    assert features["exact_exchange_fraction"] == 0.25
    assert features["grid_level"] == 5.0
    assert features["xc_energy_span"] > 0.0
