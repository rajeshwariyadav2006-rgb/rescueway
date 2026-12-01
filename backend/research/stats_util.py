"""
Thin wrapper over evaluation/statistical_analysis.py so every study in
this package reports the same battery: Shapiro-Wilk-gated primary test,
Cohen's d, achieved power, and Holm-Bonferroni family-wise correction
within each confirmatory family.
"""

import os
import sys

import numpy as np

_BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from evaluation.statistical_analysis import (  # noqa: E402
    apply_multiple_comparison_correction,
    paired_comparison,
)


def summarise(values):
    v = np.array([x for x in values if not np.isnan(x)], dtype=float)
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "n": int(v.size),
    }


def family(comparisons, method="holm", alpha=0.05):
    """Apply multiple-comparison correction to one confirmatory family."""
    return apply_multiple_comparison_correction(comparisons, alpha=alpha, method=method)


def compare(name_a, a, name_b, b, metric):
    """
    Paired comparison over a seed-aligned pair of vectors, dropping any
    seed where either side is undefined (NaN) so the pairing stays valid.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    keep = ~(np.isnan(a) | np.isnan(b))
    if keep.sum() < 3:
        return None
    return paired_comparison(name_a, a[keep], name_b, b[keep], metric)


def table_row(label, stats_by_metric):
    return {"controller": label, **{m: s for m, s in stats_by_metric.items()}}
