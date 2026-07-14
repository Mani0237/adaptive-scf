from adaptive_scf.production import freeze_parent_splits


def _row(family, size):
    return {
        "molecule": {
            "family": family,
            "metadata": {"atom_count": size},
        }
    }


def test_frozen_parent_splits_are_stratified_and_disjoint():
    rows = [
        _row(f"size{size}_parent{parent}", size)
        for size in (8, 9)
        for parent in range(10)
        for _ in range(5)
    ]
    manifest = freeze_parent_splits(rows, seed=3)
    splits = {name: set(values) for name, values in manifest["splits"].items()}
    assert len(splits["train"]) == 12
    assert len(splits["calibration"]) == 4
    assert len(splits["test"]) == 4
    assert splits["train"].isdisjoint(splits["calibration"])
    assert splits["train"].isdisjoint(splits["test"])
    assert splits["calibration"].isdisjoint(splits["test"])
    assert manifest["strata"]["8"] == {
        "parents": 10,
        "train": 6,
        "calibration": 2,
        "test": 2,
    }


def test_frozen_parent_splits_are_reproducible():
    rows = [_row(f"parent{parent}", 8) for parent in range(10)]
    assert freeze_parent_splits(rows, seed=9) == freeze_parent_splits(rows, seed=9)
