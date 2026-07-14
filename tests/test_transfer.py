import json

from adaptive_scf.transfer import analyze_frozen_transfer


def _row(molecule_id, family, converged, *, decision=None, probability=None):
    metadata = {"atom_count": 20, "stretch_factor": 2.0}
    return {
        "molecule": {
            "molecule_id": molecule_id,
            "family": family,
            "metadata": metadata,
        },
        "converged": converged,
        "wall_seconds": 10.0,
        "metadata": {
            "controller_decision": decision,
            "newton_probability": probability,
        },
    }


def test_transfer_analysis_reports_rescue_and_false_positive(tmp_path):
    default_path = tmp_path / "default.jsonl"
    adaptive_path = tmp_path / "adaptive.jsonl"
    default_rows = [
        _row("hard", "p1", False),
        _row("easy", "p2", True),
    ]
    adaptive_rows = [
        _row("hard", "p1", True, decision="newton", probability=0.9),
        _row("easy", "p2", True, decision="newton", probability=0.7),
    ]
    default_path.write_text(
        "\n".join(json.dumps(row) for row in default_rows), encoding="utf-8"
    )
    adaptive_path.write_text(
        "\n".join(json.dumps(row) for row in adaptive_rows), encoding="utf-8"
    )
    report = analyze_frozen_transfer(default_path, adaptive_path)
    assert report["failure_recall"] == 1.0
    assert report["easy_case_specificity"] == 0.0
    assert report["adaptive_converged"] == 2
    assert len(report["incorrect_predictions"]) == 1
