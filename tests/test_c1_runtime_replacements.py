import math

from scripts.analyze_c1_runtime_replacements import summarize_replacement


def test_runtime_replacement_summary_matches_six_pair_fixture():
    bl = [10.0, 11.0, 9.0, 10.5, 10.2, 9.8]
    gpu = [1.0, 1.1, 0.92, 1.05, 1.02, 0.98]

    result = summarize_replacement(bl, gpu, unit="ms")

    assert result["n"] == 6
    assert math.isclose(result["bl_mean"], sum(bl) / 6, rel_tol=1e-12)
    assert math.isclose(result["gpu_mean"], sum(gpu) / 6, rel_tol=1e-12)
    assert result["geometric_mean_ratio"] > 1.0
    assert result["ci95_low"] < result["geometric_mean_ratio"] < result["ci95_high"]
