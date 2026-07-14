import json

from adaptive_scf.paired import (
    analyze_paired_benchmark,
    paired_schedule,
    project_discordant_pairs_to_population,
)


def test_schedule_contains_adjacent_balanced_pairs_and_is_reproducible():
    first = paired_schedule(["a", "b", "c"], repeats=2, seed=11)
    second = paired_schedule(["a", "b", "c"], repeats=2, seed=11)
    assert first == second
    assert len(first) == 12
    for index in range(0, len(first), 2):
        left, right = first[index : index + 2]
        assert left[:2] == right[:2]
        assert {left[2], right[2]} == {"adaptive", "newton"}
        assert {left[3], right[3]} == {1, 2}
    expected = {1: (1, 2), 2: (2, 1)}
    for repeat in (1, 2):
        first_methods = [
            method
            for block, _, method, position in first
            if block == repeat and position == 1
        ]
        assert first_methods.count("adaptive") == expected[repeat][0]
        assert first_methods.count("newton") == expected[repeat][1]


def test_schedule_supports_heuristic_comparator():
    schedule = paired_schedule(
        ["a", "b"], repeats=1, seed=4, methods=("adaptive", "heuristic")
    )
    assert {entry[2] for entry in schedule} == {"adaptive", "heuristic"}


def test_schedule_supports_density_reuse_comparator():
    schedule = paired_schedule(
        ["a", "b"], repeats=1, seed=4, methods=("adaptive", "density_reuse")
    )
    assert {entry[2] for entry in schedule} == {"adaptive", "density_reuse"}


def _result(molecule_id, family, repeat, method, seconds, position):
    return {
        "molecule": {"molecule_id": molecule_id, "family": family},
        "wall_seconds": seconds,
        "converged": True,
        "metadata": {
            "paired_benchmark": {
                "repeat": repeat,
                "method": method,
                "position_within_pair": position,
            }
        },
    }


def test_paired_analysis_uses_within_pair_differences(tmp_path):
    rows = [
        _result("a", "p1", 1, "adaptive", 8.0, 1),
        _result("a", "p1", 1, "newton", 10.0, 2),
        _result("b", "p2", 1, "newton", 20.0, 1),
        _result("b", "p2", 1, "adaptive", 25.0, 2),
    ]
    path = tmp_path / "paired.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    report = analyze_paired_benchmark(path, bootstrap_samples=100, seed=1)
    assert report["complete_pairs"] == 2
    assert report["mean_adaptive_minus_newton_seconds"] == 1.5
    assert report["adaptive_converged"] == 2
    assert report["order_effect"]["adaptive_first"]["pairs"] == 1


def test_discordant_projection_assigns_zero_to_concordant_parents(tmp_path):
    paired = tmp_path / "paired.jsonl"
    rows = [
        _result("a1", "p1", 1, "adaptive", 8.0, 1),
        _result("a1", "p1", 1, "heuristic", 10.0, 2),
    ]
    paired.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    population = tmp_path / "population.jsonl"
    population.write_text(
        "\n".join(
            json.dumps({"molecule_id": molecule_id, "family": family})
            for molecule_id, family in (
                ("a1", "p1"),
                ("a2", "p1"),
                ("b1", "p2"),
                ("b2", "p2"),
            )
        ),
        encoding="utf-8",
    )
    report = project_discordant_pairs_to_population(
        paired, population, right_method="heuristic", bootstrap_samples=100, seed=1
    )
    assert report["discordant_geometries"] == 1
    assert report["parent_mean_differences_seconds"] == {"p1": -1.0, "p2": 0.0}
    assert report["mean_adaptive_minus_comparator_seconds"] == -0.5
