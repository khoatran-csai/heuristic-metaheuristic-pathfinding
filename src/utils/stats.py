import math
from typing import Dict, Sequence, Tuple

import numpy as np


def summarize_runs(values: Sequence[float]) -> Dict[str, float]:
    """Return summary statistics (mean, std, ci_95, median, iqr) for >= 30 runs."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("Cannot summarize empty sample array.")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    ci_95 = 1.96 * std / math.sqrt(arr.size) if arr.size > 1 else 0.0
    q25, median, q75 = np.percentile(arr, [25.0, 50.0, 75.0])

    return {
        "n": float(arr.size),
        "mean": mean,
        "std": std,
        "ci_95": float(ci_95),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
    }


def run_wilcoxon_test(
    sample_a: Sequence[float],
    sample_b: Sequence[float],
    paired: bool = True,
) -> Tuple[float, float]:
    """Run non-parametric Wilcoxon signed-rank or Mann-Whitney U test."""
    # TODO (Member 4 - Statistics): Call scipy.stats.wilcoxon(sample_a, sample_b)
    #   when paired=True (same instances/seeds) or scipy.stats.mannwhitneyu(...)
    #   when paired=False, and return (statistic, p_value).
    del sample_a, sample_b, paired
    raise NotImplementedError("TODO (Member 4): Implement run_wilcoxon_test().")
