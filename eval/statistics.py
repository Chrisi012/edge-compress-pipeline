"""Statistical aggregation, Student-t confidence intervals, and paired tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def summarize_metric(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute sample mean, sample std (``ddof=1``), and Student-t confidence interval.

    For ``n == 1``, ``std`` is ``0.0`` and CI bounds are ``None`` (insufficient degrees
    of freedom for interval estimation).
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must lie in (0, 1), got {confidence}")
    arr = np.asarray([float(v) for v in values], dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize an empty sequence of metric values.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Metric values must be finite.")

    n = int(arr.size)
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "n": 1,
            "mean": round(mean, 4),
            "std": 0.0,
            "ci_level": confidence,
            "ci_low": None,
            "ci_high": None,
            "ci_half_width": None,
            "min": round(mean, 4),
            "max": round(mean, 4),
        }

    std = float(np.std(arr, ddof=1))
    sem = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
    half_width = t_crit * sem
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_level": confidence,
        "ci_low": round(mean - half_width, 4),
        "ci_high": round(mean + half_width, 4),
        "ci_half_width": round(half_width, 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def paired_comparison(
    candidate: Sequence[float],
    reference: Sequence[float],
    *,
    confidence: float = 0.95,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired differences (``candidate - reference``), 95% Student-t CI, and p-values.

    Follows conservative reporting discipline: never claims statistical superiority
    when ``n < 5``, when the confidence interval includes zero, or when ``p >= alpha``.
    """
    cand = np.asarray([float(v) for v in candidate], dtype=np.float64)
    ref = np.asarray([float(v) for v in reference], dtype=np.float64)
    if cand.ndim != 1 or ref.ndim != 1 or cand.shape != ref.shape or cand.size == 0:
        raise ValueError(
            f"Paired comparison requires non-empty 1D arrays of equal length; "
            f"got {cand.shape} and {ref.shape}"
        )
    if not (np.all(np.isfinite(cand)) and np.all(np.isfinite(ref))):
        raise ValueError("Paired comparison inputs must contain finite values.")

    deltas = cand - ref
    n = int(deltas.size)
    summary = summarize_metric(deltas.tolist(), confidence=confidence)

    t_stat: float | None = None
    t_pvalue: float | None = None
    wilcoxon_pvalue: float | None = None
    ci_excludes_zero: bool | None = None

    if n >= 2:
        ci_low = float(summary["ci_low"])
        ci_high = float(summary["ci_high"])
        ci_excludes_zero = (ci_low > 0.0) or (ci_high < 0.0)
        # Constant differences have no estimable standard error. Allow only
        # subtraction roundoff so small, real between-seed variation survives.
        scale = max(float(np.max(np.abs(cand))), float(np.max(np.abs(ref))))
        if np.ptp(deltas) > 4 * np.finfo(float).eps * scale:
            res = stats.ttest_rel(cand, ref, alternative="two-sided")
            t_stat = round(float(res.statistic), 6) if math.isfinite(float(res.statistic)) else None
            t_pvalue = round(float(res.pvalue), 6) if math.isfinite(float(res.pvalue)) else None

        non_zero = deltas[np.abs(deltas) > 1e-12]
        if n >= 5 and non_zero.size > 0:
            try:
                w_res = stats.wilcoxon(deltas, zero_method="wilcox", alternative="two-sided")
                if math.isfinite(float(w_res.pvalue)):
                    wilcoxon_pvalue = round(float(w_res.pvalue), 6)
            except ValueError:
                wilcoxon_pvalue = None

    if n < 5:
        evidence = "insufficient_seeds_for_inference"
    elif t_pvalue is None:
        evidence = "inconclusive_undefined_paired_t"
    elif ci_excludes_zero and t_pvalue < alpha:
        evidence = "paired_difference_detected"
    else:
        evidence = "inconclusive_ci_crosses_zero_or_p_ge_alpha"

    return {
        "n": n,
        "deltas": [round(float(d), 4) for d in deltas.tolist()],
        "mean_delta": summary["mean"],
        "std_delta": summary["std"],
        "ci_level": confidence,
        "ci_low": summary["ci_low"],
        "ci_high": summary["ci_high"],
        "ci_half_width": summary["ci_half_width"],
        "t_stat": t_stat,
        "t_pvalue": t_pvalue,
        "wilcoxon_pvalue": wilcoxon_pvalue,
        "ci_excludes_zero": ci_excludes_zero,
        "evidence": evidence,
    }


def aggregate_confusion_matrices(
    matrices: Sequence[Sequence[Sequence[int]]],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Sum ``K x K`` confusion matrices across seeds and compute pooled per-class scores."""
    if not matrices:
        raise ValueError("Cannot aggregate empty list of confusion matrices.")
    summed = np.sum(np.asarray(matrices, dtype=np.int64), axis=0)
    k = int(summed.shape[0])
    if summed.ndim != 2 or summed.shape != (k, k):
        raise ValueError(f"Expected square confusion matrices, got shape {summed.shape}")

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for c in range(k):
        tp = int(summed[c, c])
        fp = int(summed[:, c].sum() - tp)
        fn = int(summed[c, :].sum() - tp)
        support = int(summed[c, :].sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        f1s.append(f1)
        label = str(class_names[c]) if c < len(class_names) else f"class_{c}"
        per_class[label] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support": support,
        }

    total = int(summed.sum())
    pooled_acc = float(np.trace(summed) / total) if total > 0 else 0.0
    pooled_macro_f1 = float(sum(f1s) / k) if k > 0 else 0.0
    return {
        "summed_confusion_matrix": summed.tolist(),
        "total_samples": total,
        "pooled_accuracy_pct": round(100.0 * pooled_acc, 4),
        "pooled_macro_f1_pct": round(100.0 * pooled_macro_f1, 4),
        "per_class": per_class,
    }
