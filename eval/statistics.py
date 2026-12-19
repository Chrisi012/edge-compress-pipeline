"""Statistical aggregation, Student-t confidence intervals, and paired tests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats


def summarize_metric(values: Sequence[float], *, confidence: float = 0.95) -> dict[str, Any]:
    """Describe seed variability, without inventing precision for a singleton."""
    arr = np.asarray(values, dtype=float)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie in (0, 1)")
    if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
        raise ValueError("Expected a non-empty vector of finite metrics")
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else None
    half = None
    if sd and np.ptp(arr) > 0:
        half = float(stats.t.ppf((1 + confidence) / 2, n - 1) * sd / math.sqrt(n))
    return dict(
        n=n,
        mean=mean,
        std=sd,
        ci_level=confidence,
        ci_low=mean - half if half is not None else None,
        ci_high=mean + half if half is not None else None,
        ci_half_width=half,
        min=float(arr.min()),
        max=float(arr.max()),
    )


def holm_adjust(pvalues: Sequence[float | None]) -> list[float | None]:
    """Step down over the full planned family, retaining undefined slots."""
    adjusted = [None] * len(pvalues)
    ordered = []
    for i, p in enumerate(pvalues):
        if p is not None:
            if not 0 <= p <= 1:
                raise ValueError("Invalid p-value")
            ordered.append((p, i))
    previous = 0.0
    for rank, (p, i) in enumerate(sorted(ordered)):
        previous = max(previous, min(1.0, float(p) * (len(pvalues) - rank)))
        adjusted[i] = previous
    return adjusted


def _dz_interval(t, n, confidence):
    """Invert the noncentral t CDF for the paired standardized mean."""
    from scipy.optimize import brentq

    # Reflect negative statistics to avoid cancellation in the lower tail.
    if t < 0:
        low, high = _dz_interval(-t, n, confidence)
        return (-high, -low) if low is not None else (None, None)
    tail = (1 - confidence) / 2
    limit = 10 * (1 + abs(t))
    bounds = []
    for q in (1 - tail, tail):
        try:
            nc = brentq(lambda x, q=q: stats.nct.cdf(t, n - 1, x) - q, -limit, limit)
        except (ValueError, RuntimeError):
            return None, None
        bounds.append(nc / math.sqrt(n))
    return tuple(bounds)


def _decision(result, alpha):
    if result["n"] < 5:
        return "insufficient_seeds_for_inference"
    if result["t_pvalue_adjusted"] is None:
        return "inconclusive_undefined_paired_t"
    if result["ci_excludes_zero"] and result["t_pvalue_adjusted"] < alpha:
        return "paired_difference_detected"
    return "inconclusive_ci_crosses_zero_or_p_ge_alpha"


def paired_comparison(
    candidate: Sequence[float],
    reference: Sequence[float],
    *,
    confidence: float = 0.95,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """One prespecified comparison. Apply family corrections before reporting a study."""
    cand, ref = (np.asarray(x, dtype=float) for x in (candidate, reference))
    if cand.ndim != 1 or cand.shape != ref.shape or not cand.size:
        raise ValueError("Expected aligned, non-empty paired observations")
    if not 0 < alpha <= 0.05 or not 0.95 <= confidence < 1:
        raise ValueError("Require alpha <= 0.05 and confidence >= 0.95")
    # Use one subtraction tolerance for the t statistic, signed ranks and margins.
    # An absolute floor of four ulps at unity also covers scores close to zero.
    if not np.isfinite(cand).all() or not np.isfinite(ref).all():
        raise ValueError("Expected finite paired metrics")
    scale = max(1.0, np.abs(cand).max(), np.abs(ref).max())
    tolerance = float(4 * np.finfo(float).eps * scale)
    deltas = cand - ref
    deltas[np.abs(deltas) <= tolerance] = 0.0
    varied = np.ptp(deltas) > tolerance
    if not varied:
        deltas.fill(float(f"{deltas.mean():.12g}"))
    summary = summarize_metric(deltas, confidence=confidence)
    n = len(deltas)
    t = p = dz = dz_lo = dz_hi = excludes = wilcoxon = None
    if varied and summary["std"]:
        dz = summary["mean"] / summary["std"]
        t = dz * math.sqrt(n)
        p = float(2 * stats.t.sf(abs(t), n - 1))
        dz_lo, dz_hi = _dz_interval(t, n, confidence)
        excludes = summary["ci_low"] > 0 or summary["ci_high"] < 0
    else:
        summary.update(ci_low=None, ci_high=None, ci_half_width=None)
        if n > 1:
            summary.update(std=0.0, mean=float(deltas[0]))
    if n >= 5 and np.count_nonzero(deltas) >= 5:
        wilcoxon = float(stats.wilcoxon(deltas, zero_method="wilcox").pvalue)
    result = dict(
        n=n,
        alpha=alpha,
        zero_tolerance=tolerance,
        deltas=deltas.tolist(),
        mean_delta=summary["mean"],
        std_delta=summary["std"],
        ci_level=confidence,
        ci_low=summary["ci_low"],
        ci_high=summary["ci_high"],
        ci_half_width=summary["ci_half_width"],
        ci_excludes_zero=excludes,
        cohen_dz=dz,
        cohen_dz_ci_low=dz_lo,
        cohen_dz_ci_high=dz_hi,
        t_stat=t,
        t_pvalue=p,
        t_pvalue_adjusted=p,
        wilcoxon_pvalue=wilcoxon,
        wilcoxon_pvalue_adjusted=wilcoxon,
    )
    result["evidence"] = _decision(result, alpha)
    return result


def adjust_comparisons(family):
    """Correct t tests and sensitivity tests separately, then update decisions."""
    if len({r["alpha"] for r in family}) > 1:
        raise ValueError("Mixed alpha within a Holm family")
    for key in ("t_pvalue", "wilcoxon_pvalue"):
        adjusted = holm_adjust([r[key] for r in family])
        for r, p in zip(family, adjusted, strict=True):
            r[key + "_adjusted"] = p
    for r in family:
        r["evidence"] = _decision(r, r["alpha"])


def validate_margin(margin_pp):
    if type(margin_pp) not in (int, float) or not 0 < margin_pp <= 100:
        raise ValueError("A predefined practical margin in (0, 100] pp is required")


def paired_margin_test(comparison, *, kind, margin_pp):
    """Higher is better. Report the pointwise interval dual to the planned test."""
    alpha = comparison["alpha"]
    validate_margin(margin_pp)
    if kind not in ("equivalence", "non_inferiority"):
        raise ValueError("Unknown margin test")
    n, sd = comparison["n"], comparison["std_delta"]
    result = dict(
        kind=kind,
        margin_pp=margin_pp,
        n=n,
        alpha=alpha,
        ci_level=1 - (2 * alpha if kind == "equivalence" else alpha),
        interval_type="two-sided" if kind == "equivalence" else "one-sided lower",
        ci_low=None,
        ci_high=None,
        p_lower=None,
        p_upper=None,
        pvalue=None,
        pvalue_adjusted=None,
        established=False,
    )
    if not sd:
        return result
    mean = comparison["mean_delta"]
    se = sd / math.sqrt(n)
    half = float(stats.t.isf(alpha, n - 1) * se)
    p = float(stats.t.sf((mean + margin_pp) / se, n - 1))
    result.update(p_lower=p, ci_low=mean - half)
    if kind == "equivalence":
        upper = float(stats.t.cdf((mean - margin_pp) / se, n - 1))
        result.update(p_upper=upper, ci_high=mean + half)
        p = max(p, upper)
    result["pvalue"] = p
    adjust_margin_tests([result])
    return result


def adjust_margin_tests(tests):
    if len({r["alpha"] for r in tests}) > 1:
        raise ValueError("Mixed alpha within a Holm family")
    adjusted = holm_adjust([r["pvalue"] for r in tests])
    for r, p in zip(tests, adjusted, strict=True):
        r["pvalue_adjusted"] = p
        r["established"] = (
            r["n"] >= 5
            and p is not None
            and p < r["alpha"]
            and r["ci_low"] > -r["margin_pp"]
            and (r["ci_high"] is None or r["ci_high"] < r["margin_pp"])
        )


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
