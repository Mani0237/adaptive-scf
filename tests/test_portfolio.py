from adaptive_scf.portfolio import run_cascade_calculation
from adaptive_scf.schema import MoleculeSpec, RunResult


def _result(molecule, strategy, converged, seconds):
    return RunResult(
        run_id=strategy,
        molecule=molecule,
        strategy=strategy,
        settings={},
        converged=converged,
        final_energy=-1.0 if converged else None,
        cycles=0,
        wall_seconds=seconds,
    )


def test_cascade_stops_at_first_converged_stage(monkeypatch):
    molecule = MoleculeSpec("x", "H 0 0 0; H 0 0 0.74")
    calls = []

    def fake_run(spec, strategy, max_cycle):
        calls.append((strategy.name, max_cycle))
        return _result(spec, strategy.name, strategy.name == "adiis", 2.0)

    monkeypatch.setattr("adaptive_scf.portfolio.run_calculation", fake_run)
    result = run_cascade_calculation(molecule)
    assert calls == [("default", 12), ("ediis", 20), ("adiis", 20)]
    assert result.converged
    assert result.wall_seconds == 6.0
    assert result.strategy == "cascade_default_ediis_adiis_newton"


def test_cascade_validates_stage_lengths():
    molecule = MoleculeSpec("x", "H 0 0 0; H 0 0 0.74")
    try:
        run_cascade_calculation(molecule, stages=("default",), stage_cycles=(20, 30))
    except ValueError as exc:
        assert "equal" in str(exc)
    else:
        raise AssertionError("Expected unequal cascade lengths to fail")
