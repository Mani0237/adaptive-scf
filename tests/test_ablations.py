from adaptive_scf.ablations import (
    DENSITY_FEATURES,
    DFT_FEATURES,
    FIXED_POINT_FEATURES,
    feature_ablation_sets,
)


def test_feature_ablation_sets_remove_only_requested_groups():
    names = [
        "atom_count",
        "charge",
        "last_density_change_log10",
        "density_change_log_reduction",
        "last_gap",
        "last_gradient_log10",
        "energy_span",
        "prefix_length",
        "last_commutator_log10",
        "xc_energy_span",
    ]
    variants = feature_ablation_sets(names)
    assert variants["full_random_forest"] == sorted(names)
    assert not (set(variants["without_density"]) & DENSITY_FEATURES)
    assert "atom_count" not in variants["trajectory_only"]
    assert "last_gap" not in variants["static_only"]
    assert not (set(variants["without_fixed_point_physics"]) & FIXED_POINT_FEATURES)
    assert not (set(variants["without_dft_features"]) & DFT_FEATURES)
