import json

from adaptive_scf.io import (
    acquire_output_lock,
    deduplicate_results,
    read_completed_runs,
)


def test_completed_run_keys_are_recovered(tmp_path):
    path = tmp_path / "results.jsonl"
    rows = [
        {"molecule": {"molecule_id": "a"}, "strategy": "default"},
        {"molecule": {"molecule_id": "a"}, "strategy": "newton"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert read_completed_runs(path) == {("a", "default"), ("a", "newton")}


def test_missing_result_file_has_no_completed_runs(tmp_path):
    assert read_completed_runs(tmp_path / "missing.jsonl") == set()


def test_result_repair_keeps_first_record_atomically(tmp_path):
    path = tmp_path / "results.jsonl"
    rows = [
        {"molecule": {"molecule_id": "a"}, "strategy": "default", "value": 1},
        {"molecule": {"molecule_id": "a"}, "strategy": "default", "value": 2},
        {"molecule": {"molecule_id": "b"}, "strategy": "default", "value": 3},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = deduplicate_results(path)
    repaired = [json.loads(line) for line in path.read_text().splitlines()]
    assert report["removed_duplicates"] == 1
    assert [row["value"] for row in repaired] == [1, 3]


def test_second_writer_lock_is_rejected(tmp_path):
    path = tmp_path / "results.jsonl"
    first = acquire_output_lock(path)
    try:
        try:
            acquire_output_lock(path)
        except RuntimeError as exc:
            assert "Another writer" in str(exc)
        else:
            raise AssertionError("Second writer unexpectedly acquired lock")
    finally:
        first.close()
