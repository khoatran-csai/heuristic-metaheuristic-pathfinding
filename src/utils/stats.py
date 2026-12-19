"""Finite-sample summaries and nonparametric comparisons."""
import numpy as np
from scipy import stats


def summarize(sample):
    """Exclude nonfinite values explicitly; report their count in n_failed."""
    raw = np.asarray(sample, dtype=float)
    x = raw[np.isfinite(raw)]
    out = dict.fromkeys(("mean", "std", "median", "q1", "q3", "iqr", "ci95_low", "ci95_high"), float("nan"))
    out.update(n=int(x.size), n_failed=int(raw.size-x.size))
    if not x.size:
        return out
    q1, median, q3 = np.percentile(x, [25, 50, 75])
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if x.size > 1 else 0.0
    low, high = (float("nan"), float("nan"))
    if x.size > 1:
        low, high = (mean, mean) if std == 0 else stats.t.interval(
            .95, x.size-1, loc=mean, scale=stats.sem(x))
    out.update(mean=mean, std=std, median=float(median), q1=float(q1),
               q3=float(q3), iqr=float(q3-q1), ci95_low=float(low), ci95_high=float(high))
    return out


def summarize_runs(values):
    """Backward compatible aliases for the original summary utility."""
    s = summarize(values)
    return dict(s, ci_95=(s["ci95_high"]-s["ci95_low"])/2, q25=s["q1"], q75=s["q3"])


def run_wilcoxon_test(sample_a, sample_b, paired=True):
    """Return a named result, dropping paired nonfinite observations together."""
    a, b = np.asarray(sample_a, float), np.asarray(sample_b, float)
    if paired and len(a) != len(b):
        raise ValueError("Paired samples must have equal lengths.")
    if paired:
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
    else:
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    out = dict(statistic=0.0, p_value=1.0, test="wilcoxon" if paired else "mannwhitneyu",
               n=len(a) if paired else (len(a), len(b)), note="")
    if min(len(a), len(b)) < 2:
        out["note"] = "Too few finite observations; no evidence claimed."
    elif len(a) == len(b) and np.array_equal(a, b):
        out["note"] = "Identical samples; all paired differences zero."
    else:
        result = stats.wilcoxon(a, b, alternative="two-sided") if paired else stats.mannwhitneyu(a, b, alternative="two-sided")
        out.update(statistic=float(result.statistic), p_value=float(result.pvalue))
    return out


def format_mean_ci(summary):
    return f'{summary["mean"]:.2f} ± {(summary["ci95_high"]-summary["ci95_low"])/2:.2f}'


def format_median_iqr(summary):
    return f'{summary["median"]:.2f} [{summary["q1"]:.2f}, {summary["q3"]:.2f}]'


def holm_correction(p_values):
    """Return Holm adjusted p-values in original order; preserve NaNs."""
    p = np.asarray(p_values, float)
    valid = np.flatnonzero(np.isfinite(p))
    order = valid[np.argsort(p[valid])]
    adjusted = np.full(len(p), np.nan)
    if len(order):
        adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(order), 0, -1)))
    return adjusted.tolist()
