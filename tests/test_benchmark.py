from aequisat.benchmark import compute_gini, run_benchmark


def test_gini_edge_cases():
    assert compute_gini([14, 14, 14, 14]) == 0.0
    assert compute_gini([0, 0, 0, 56]) == 0.75


def test_ab_benchmark_runs_and_exports(tmp_path):
    summary = run_benchmark(num_games_per_condition=5, base_seed=42, output_dir=tmp_path)

    assert (tmp_path / "benchmark_games.csv").exists()
    assert (tmp_path / "benchmark_summary.json").exists()

    a = summary["A_baseline"]
    b = summary["B_aequisat"]
    assert a["pot_conservation_rate"] == 1.0
    assert b["pot_conservation_rate"] == 1.0
    assert a["broker_adoption_rate"] == 0.0
    assert b["broker_adoption_rate"] > 0.0
    assert b["oracle_utilization_rate"] > 0.0
    assert b["betrayal_rate"] < a["betrayal_rate"]