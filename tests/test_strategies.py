import pytest

from adaptive_scf.strategies import get_strategy


def test_strategy_is_fully_serializable():
    settings = get_strategy("damped").settings()
    assert settings["damping"] > 0
    assert settings["diis_start_cycle"] > 1


def test_unknown_strategy_fails_clearly():
    with pytest.raises(ValueError, match="Unknown strategy"):
        get_strategy("magic")


def test_ediis_strategy_is_available():
    assert get_strategy("ediis").settings()["diis_kind"] == "ediis"
