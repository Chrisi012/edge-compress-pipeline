"""Paired validation metrics shared by the graph exporters and host benchmarks."""

import math

import numpy as np


class ExportQualityError(ValueError):
    """An evaluated graph failed an acceptance threshold."""

    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics


class ParityAudit:
    """Collect numerical rejections across a private staging transaction."""

    def __init__(self, staging_dir=None):
        if staging_dir is not None and not staging_dir.name.startswith(".tmp_export_"):
            raise ValueError("Only private Stage 4 staging directories may defer parity rejection")
        self.staging_dir = staging_dir
        self.comparisons = {}
        self.failures = []

    def compare(self, filename, leg, result, thresholds, *, floating=False, conversion=False):
        self.comparisons.setdefault(filename, {})[leg] = dict(result)
        try:
            if conversion:
                enforce_conversion(result, thresholds, leg)
            else:
                enforce_quality(result, thresholds, floating=floating, leg=leg)
        except ExportQualityError as exc:
            self.failures.append(f"{filename} {exc}")

    def limit(self, filename, leg, field, value, limit):
        if not math.isfinite(value):
            raise ValueError(f"{filename} {leg} nonfinite {field}")
        self.comparisons[filename][leg][field] = value
        if value > limit:
            self.failures.append(
                f"{filename} {leg} parity failure: {field}={value:.6g} exceeds limit {limit:.6g}"
            )

    def finish_artifact(self, destination=None):
        if self.staging_dir is not None:
            if destination is not None and destination.parent != self.staging_dir:
                raise ValueError("Cannot defer parity outside the staging transaction")
            return
        if self.failures:
            raise ExportQualityError(
                " | ".join(self.failures),
                diagnostics={"comparisons": self.comparisons, "failures": self.failures},
            )


def validate_probes(inputs, labels, classes, limit):
    if (
        not hasattr(inputs, "is_floating_point")
        or not inputs.is_floating_point()
        or inputs.ndim not in (3, 4)
        or type(limit) is not int
        or not 0 < len(inputs) <= limit
        or not inputs.numel()
        or not inputs.float().isfinite().all()
    ):
        raise ValueError("Invalid or missing validation probes")
    y = np.asarray(labels)
    if y.shape != (len(inputs),) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= classes:
        raise ValueError("Invalid or missing validation labels")


def enforce_conversion(result, thresholds, leg):
    enforce_quality(result, thresholds, leg=leg)
    for field in ("max_diff_steps", "mean_diff_steps"):
        value = result.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Missing or non-finite {leg} step error")
    if (
        result["max_diff_steps"] > thresholds.conversion_max_eager_steps
        or result["mean_diff_steps"] > thresholds.conversion_mean_eager_steps
    ):
        raise ExportQualityError(
            f"{leg} parity failure in eager steps: max={result['max_diff_steps']:.5g}, "
            f"mean={result['mean_diff_steps']:.5g}"
        )


def paired_quality(reference, candidate, labels, *, step=None):
    """Report unrounded drift. Relative L1 uses total reference magnitude."""
    ref, got = (np.asarray(x, dtype=np.float64) for x in (reference, candidate))
    labels = np.asarray(labels)
    if (
        ref.ndim != 2
        or not len(ref)
        or ref.shape[1] < 2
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
    labels = labels.astype(np.int64)
    with np.errstate(over="ignore"):
        error = np.abs(got - ref)
        if not np.isfinite(error.sum()) or not np.isfinite(np.abs(ref).sum()):
            raise ValueError("Overflow computing logit errors")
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
        if (
            not isinstance(step, (int, float, np.floating))
            or isinstance(step, bool)
            or not math.isfinite(step)
            or step <= 0
        ):
            raise ValueError("Invalid quantization step")
        step = float(step)
        result["output_step"] = step
        for key in ("max", "mean", "p95", "p99"):
            result[key + "_diff_steps"] = result[key + "_abs_diff"] / step
    if any(isinstance(v, float) and not math.isfinite(v) for v in result.values()):
        raise ValueError("Non-finite parity metric")
    return result


def enforce_quality(result, thresholds, *, floating=False, leg="wrapper_to_graph"):
    for key in ("top1_agreement_pct", "accuracy_drop_pp", "macro_f1_drop_pp"):
        v = result.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or not -100 <= v <= 100:
            raise ValueError(f"Missing or invalid parity metric {key}")
    minimum = thresholds.min_top1_agreement_pct
    if floating:
        minimum = max(minimum, thresholds.min_fp_top1_agreement_pct)
    loss = max(result["accuracy_drop_pp"], result["macro_f1_drop_pp"])
    if result["top1_agreement_pct"] < minimum or loss > thresholds.max_metric_drop_pp:
        raise ExportQualityError(
            f"{leg} Classification parity failure: top-1 {result['top1_agreement_pct']:.4f}% "
            f"(minimum {minimum}%), worst metric drop {loss:.4f} pp "
            f"(limit {thresholds.max_metric_drop_pp} pp)"
        )


def validation_probes(bundle, limit):
    """Cover every available class, starting with its low/high-amplitude examples."""
    dataset = bundle.datasets["val"]
    if not len(dataset):
        raise ValueError("Export requires validation data")
    validate_probes(dataset.x, dataset.y.cpu().numpy(), len(bundle.class_names), len(dataset))
    groups = {}
    for i, (x, y) in enumerate(zip(dataset.x, dataset.y, strict=True)):
        groups.setdefault(int(y), []).append((float(x.abs().max()), i))
    if type(limit) is not int or limit < len(groups):
        raise ValueError("eval_samples must cover every validation class")
    if limit >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        counts = dict.fromkeys(groups, 0)
        remaining = limit
        while remaining:
            for label, group in groups.items():
                if remaining and counts[label] < len(group):
                    counts[label] += 1
                    remaining -= 1
        indices = []
        for label, group in groups.items():
            ordered = sorted(group)
            for position in np.linspace(0, len(group) - 1, counts[label], dtype=int):
                indices.append(ordered[position][1])
    return dataset.x[indices].float().cpu(), dataset.y[indices].cpu().numpy(), indices
