from adaptive_scf.diagnostics import write_model_diagnostics


def test_write_model_diagnostics(tmp_path):
    path = tmp_path / "diagnostics.json"
    write_model_diagnostics(path, {"schema_version": 1, "brier_score": 0.1})
    assert '"brier_score": 0.1' in path.read_text(encoding="utf-8")
