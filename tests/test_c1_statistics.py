import math

from src.py.experiments.c1_statistics import (
    exact_sign_flip_pvalue,
    holm_adjust,
    one_sided_noninferiority_test,
    paired_log_ratio_summary,
    one_sided_log_lower_bound,
)


def test_paired_log_ratio_summary_reports_geometric_mean_and_ci():
    result = paired_log_ratio_summary([2.0, 4.0], [1.0, 1.0])

    assert math.isclose(result["geometric_mean"], math.sqrt(8.0), rel_tol=1e-12)
    assert result["n"] == 2
    assert result["ci95_low"] < result["geometric_mean"] < result["ci95_high"]
    assert result["ratios"] == [2.0, 4.0]


def test_one_sided_lower_bound_uses_noninferiority_margin_on_log_scale():
    result = one_sided_log_lower_bound([1.0, 1.0, 1.0], margin=0.95)

    assert result["margin"] == 0.95
    assert result["lower_bound"] == 1.0
    assert result["passes"] is True


def test_holm_adjust_controls_three_secondary_p_values():
    adjusted = holm_adjust([0.01, 0.04, 0.20])

    assert adjusted == [0.03, 0.08, 0.20]


def test_sign_flip_and_noninferiority_tests_are_directional():
    assert one_sided_noninferiority_test([1.1, 1.2, 1.15], margin=0.95)["p_value"] < 0.05
    assert exact_sign_flip_pvalue([1.1, 1.2, 1.15], margin=0.95) <= 0.125
