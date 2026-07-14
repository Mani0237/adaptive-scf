import numpy as np

from adaptive_scf.calibration import (
    evaluate_decisions,
    select_probability_threshold,
)


def test_cost_threshold_prefers_early_rescue_when_late_is_expensive():
    threshold, mean_cost = select_probability_threshold(
        [0.1, 0.9],
        early_cost=[5.0, 5.0],
        default_cost=[1.0, 20.0],
    )
    assert 0.1 < threshold <= 0.9
    assert mean_cost == 3.0


def test_decision_report_counts_late_and_unnecessary_calls():
    report = evaluate_decisions(
        [False, True, False],
        [False, False, True],
        {
            "early": np.array([5.0, 5.0, 5.0]),
            "default_then_fallback": np.array([1.0, 1.0, 20.0]),
        },
        ["a", "b", "c"],
    )
    assert report["unnecessary_early_newton"] == 1
    assert report["late_fallback"] == 1
    assert report["late_fallback_molecule_ids"] == ["c"]
