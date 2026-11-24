from src.py.experiments.c1_q1_quality import quality_verdict


def test_quality_verdict_requires_all_jobs_and_primary_noninferiority():
    assert quality_verdict(
        complete_jobs=12,
        converged_jobs=12,
        primary_lower_bound=0.951,
        primary_upper_bound=1.1,
    ) == "NON_INFERIOR"


def test_quality_verdict_distinguishes_detected_loss_from_inconclusive():
    assert quality_verdict(12, 12, 0.7, 0.9) == "QUALITY_LOSS_DETECTED"
    assert quality_verdict(12, 11, 0.98, 1.1) == "INCONCLUSIVE"
