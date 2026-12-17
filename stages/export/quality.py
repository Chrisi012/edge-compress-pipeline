"""Paired validation metrics shared by the graph exporters and host benchmarks."""

import numpy as np


class ExportQualityError(ValueError):
    """An evaluated graph failed an acceptance threshold."""


def paired_quality(reference, candidate, labels, *, step=None):
    """Report unrounded drift. Relative L1 uses total reference magnitude."""
    ref, got = (np.asarray(x, dtype=np.float64) for x in (reference, candidate))
    labels = np.asarray(labels)
    if (
        ref.ndim != 2
        or not len(ref)
        or ref.shape != got.shape
        or not np.isfinite(ref).all()
        or not np.isfinite(got).all()
        or labels.shape != (len(ref),)
        or labels.dtype.kind not in "iu"
        or labels.min() < 0
        or labels.max() >= ref.shape[1]
    ):
        raise ValueError("Invalid paired logits or labels")
    n = ref.shape[1]
    error = np.abs(got - ref)
    a, b = ref.argmax(1), got.argmax(1)

    def scores(pred):
        cm = np.bincount(n * labels + pred, minlength=n * n).reshape(n, n)
        f1 = 2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)
        return dict(
            accuracy_pct=float(100 * np.mean(pred == labels)), macro_f1_pct=float(100 * f1.mean())
        )

    before, after = scores(a), scores(b)
    magnitude = np.abs(ref).sum()
    result = dict(
        samples=len(labels),
        max_abs_diff=float(error.max()),
        mean_abs_diff=float(error.mean()),
        p95_abs_diff=float(np.percentile(error, 95)),
        p99_abs_diff=float(np.percentile(error, 99)),
        relative_l1=float(error.sum() / magnitude) if magnitude else None,
        top1_agreement_pct=float(100 * np.mean(a == b)),
        disagreements=int(np.count_nonzero(a != b)),
        per_class_disagreements=np.bincount(labels[a != b], minlength=n).tolist(),
        per_class_samples=np.bincount(labels, minlength=n).tolist(),
        reference_only_correct=int(np.sum((a == labels) & (b != labels))),
        candidate_only_correct=int(np.sum((b == labels) & (a != labels))),
        reference=before,
        candidate=after,
        accuracy_drop_pp=before["accuracy_pct"] - after["accuracy_pct"],
        macro_f1_drop_pp=before["macro_f1_pct"] - after["macro_f1_pct"],
    )
    if step is not None:
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Invalid quantization step")
        result["output_step"] = step
        for key in ("max", "mean", "p95", "p99"):
            result[key + "_diff_steps"] = result[key + "_abs_diff"] / step
    return result


def enforce_quality(result, thresholds, *, floating=False):
    minimum = thresholds.min_top1_agreement_pct
    if floating:
        minimum = max(minimum, thresholds.min_fp_top1_agreement_pct)
    loss = max(result["accuracy_drop_pp"], result["macro_f1_drop_pp"])
    if result["top1_agreement_pct"] < minimum or loss > thresholds.max_metric_drop_pp:
        raise ExportQualityError(
            f"Classification parity failure: top-1 {result['top1_agreement_pct']:.4f}% "
            f"(minimum {minimum}%), worst metric drop {loss:.4f} pp "
            f"(limit {thresholds.max_metric_drop_pp} pp)"
        )
