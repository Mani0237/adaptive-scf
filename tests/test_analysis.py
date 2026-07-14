from adaptive_scf.analysis import summarize_results


def _row(molecule, strategy, converged, energy, cycles=5, seconds=1.0):
    return {
        "molecule": {"molecule_id": molecule},
        "strategy": strategy,
        "converged": converged,
        "final_energy": energy,
        "cycles": cycles,
        "wall_seconds": seconds,
    }


def test_summary_tracks_failures_and_energy_disagreements():
    rows = [
        _row("a", "default", True, -1.0),
        _row("a", "damped", True, -1.01),
        _row("b", "default", False, None),
        _row("b", "damped", True, -2.0),
    ]
    summary = summarize_results(rows, energy_tolerance=1e-4)
    assert summary["strategies"]["default"]["convergence_rate"] == 0.5
    assert summary["oracle"]["converged"] == 2
    assert len(summary["electronic_solution_disagreements"]) == 1
