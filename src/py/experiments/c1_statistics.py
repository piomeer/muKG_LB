"""Small, dependency-free statistics helpers for C1 replacement claims."""

from __future__ import annotations

import math
import statistics
import itertools
from typing import Iterable, Sequence


# Two-sided Student-t critical values for alpha=.05.  C1 uses six paired
# seeds (df=5); the short table also makes fixtures and diagnostics explicit.
_T95 = {
    1: 12.7062047364, 2: 4.30265272975, 3: 3.18244630528,
    4: 2.7764451052, 5: 2.57058183564, 6: 2.44691185114,
    7: 2.364624251, 8: 2.306004135, 9: 2.262157163,
    10: 2.228138852, 11: 2.20098516, 12: 2.17881283,
    13: 2.160368656, 14: 2.144786688, 15: 2.131449546,
    16: 2.119905299, 17: 2.109815578, 18: 2.10092204,
    19: 2.093024054, 20: 2.085963447, 21: 2.079613845,
    22: 2.073873068, 23: 2.06865761, 24: 2.063898562,
    25: 2.059538553, 26: 2.055529439, 27: 2.051830516,
    28: 2.048407142, 29: 2.045229642, 30: 2.042272456,
}


def _materialize(values: Iterable[float]) -> list[float]:
    result = [float(value) for value in values]
    if len(result) < 2:
        raise ValueError("at least two observations are required")
    if not all(math.isfinite(value) for value in result):
        raise ValueError("observations must be finite")
    return result


def _t95(df: int) -> float:
    return _T95.get(df, 1.95996398454)


def _geometric_ci(ratios: Sequence[float]) -> tuple[float, float, float]:
    logs = [math.log(value) for value in ratios]
    center = statistics.mean(logs)
    margin = _t95(len(logs) - 1) * statistics.stdev(logs) / math.sqrt(len(logs))
    return math.exp(center), math.exp(center - margin), math.exp(center + margin)


def paired_log_ratio_summary(
    numerator: Iterable[float], denominator: Iterable[float],
) -> dict[str, object]:
    """Summarize paired positive ratios with a log-scale two-sided 95% CI."""
    left = _materialize(numerator)
    right = _materialize(denominator)
    if len(left) != len(right):
        raise ValueError("paired samples must have equal length")
    if any(value <= 0 for value in left + right):
        raise ValueError("ratio observations must be positive")
    ratios = [a / b for a, b in zip(left, right)]
    geometric_mean, low, high = _geometric_ci(ratios)
    return {
        "n": len(ratios),
        "ratios": ratios,
        "arithmetic_mean_numerator": statistics.mean(left),
        "arithmetic_mean_denominator": statistics.mean(right),
        "geometric_mean": geometric_mean,
        "ci95_low": low,
        "ci95_high": high,
    }


def one_sided_log_lower_bound(
    ratios: Iterable[float], margin: float = 0.95,
) -> dict[str, object]:
    """Return a one-sided 95% lower bound for a paired ratio."""
    values = _materialize(ratios)
    if any(value <= 0 for value in values) or margin <= 0:
        raise ValueError("ratios and margin must be positive")
    logs = [math.log(value) for value in values]
    center = statistics.mean(logs)
    # One-sided 95% t critical values are tabulated separately for the C1
    # sample size.  The df=5 value is 2.015048; normal approximation is used
    # only for larger diagnostics.
    one_sided_t = {1: 6.313752, 2: 2.919986, 3: 2.353363,
                   4: 2.131847, 5: 2.015048, 6: 1.94318,
                   7: 1.894579, 8: 1.859548, 9: 1.833113,
                   10: 1.812461}.get(len(values) - 1, 1.644854)
    lower = math.exp(center - one_sided_t * statistics.stdev(logs) / math.sqrt(len(logs)))
    return {
        "n": len(values),
        "margin": float(margin),
        "lower_bound": lower,
        "passes": bool(lower >= margin),
    }


def holm_adjust(p_values: Iterable[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in input order."""
    values = [float(value) for value in p_values]
    if not all(0 <= value <= 1 for value in values):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [0.0] * len(values)
    running = 0.0
    n = len(values)
    for rank, index in enumerate(order):
        candidate = (n - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


def one_sided_noninferiority_test(
    ratios: Iterable[float], margin: float = 0.95,
) -> dict[str, float]:
    """Test H0: mean(log(ratio)) <= log(margin), one-sided."""
    values = _materialize(ratios)
    if any(value <= 0 for value in values) or margin <= 0:
        raise ValueError("ratios and margin must be positive")
    centered = [math.log(value / margin) for value in values]
    center = statistics.mean(centered)
    sd = statistics.stdev(centered)
    if sd == 0:
        p_value = 0.0 if center > 0 else 1.0
        t_stat = math.inf if center > 0 else -math.inf
    else:
        t_stat = center / (sd / math.sqrt(len(centered)))
        try:
            from scipy.stats import t as student_t  # type: ignore
            p_value = float(student_t.sf(t_stat, len(centered) - 1))
        except ImportError:
            # Dependency-free fallback; only used in minimal audit environments.
            p_value = 0.5 * math.erfc(t_stat / math.sqrt(2.0))
    return {"t_stat": float(t_stat), "p_value": p_value, "margin": float(margin)}


def exact_sign_flip_pvalue(
    ratios: Iterable[float], margin: float = 0.95,
) -> float:
    """Exact one-sided sign-flip p-value for paired log-ratio differences."""
    values = _materialize(ratios)
    if any(value <= 0 for value in values) or margin <= 0:
        raise ValueError("ratios and margin must be positive")
    centered = [math.log(value / margin) for value in values]
    observed = sum(centered)
    totals = [
        sum(sign * value for sign, value in zip(signs, centered))
        for signs in itertools.product((-1.0, 1.0), repeat=len(centered))
    ]
    return sum(total >= observed - 1e-15 for total in totals) / len(totals)
