import numpy as np
import pytest

from adaptive_scf.controller import (
    AdaptiveDecisionCallback,
    NewtonIntervention,
    ThresholdHeuristicModel,
)
from adaptive_scf.schema import MoleculeSpec
from adaptive_scf.trace import TraceCollector


class _Classifier:
    classes_ = np.array([0, 1])


class _Model:
    feature_names_ = ["prefix_length"]
    named_steps = {"classifier": _Classifier()}

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, matrix):
        assert matrix[0, 0] == 5
        return np.array([[1 - self.probability, self.probability]])


def _env(cycle):
    return {
        "cycle": cycle,
        "e_tot": -1.0,
        "last_hf_e": -0.9,
        "norm_gorb": 0.1,
        "norm_ddm": 0.2,
        "mo_energy": np.array([-0.5, 0.2]),
        "mo_occ": np.array([2.0, 0.0]),
        "dm": np.eye(2) * cycle,
    }


def test_callback_requests_newton_and_copies_density():
    callback = AdaptiveDecisionCallback(
        TraceCollector(),
        MoleculeSpec("h2", "H 0 0 0; H 0 0 1", basis="sto-3g"),
        _Model(0.8),
        decision_cycle=5,
        threshold=0.5,
    )
    for cycle in range(4):
        callback(_env(cycle))
    with pytest.raises(NewtonIntervention) as raised:
        callback(_env(4))
    assert callback.decision == "newton"
    assert np.array_equal(raised.value.density_matrix, np.eye(2) * 4)


def test_callback_continues_default_below_threshold():
    callback = AdaptiveDecisionCallback(
        TraceCollector(),
        MoleculeSpec("h2", "H 0 0 0; H 0 0 1", basis="sto-3g"),
        _Model(0.2),
        decision_cycle=5,
        threshold=0.5,
    )
    for cycle in range(7):
        callback(_env(cycle))
    assert callback.decision == "default"
    assert callback.probability == pytest.approx(0.2)
    assert len(callback.collector.steps) == 7


def test_frozen_heuristic_model_applies_feature_threshold():
    model = ThresholdHeuristicModel("last_density_change_log10", score_threshold=0.3)
    probabilities = model.predict_proba(np.array([[0.2], [0.3], [0.4]]))
    assert probabilities[:, 1].tolist() == [0.0, 1.0, 1.0]
