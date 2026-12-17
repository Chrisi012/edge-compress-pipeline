"""UCI-HAR uncertainty conditional on fixed fitted models and held-out subjects."""

import numpy as np


def subject_confusions(labels, predictions, subject_ids, num_classes):
    """Sufficient statistics for resampling subjects without exporting their IDs."""
    y, pred, ids = map(np.asarray, (labels, predictions, subject_ids))
    if (
        y.ndim != 1
        or not y.size
        or y.shape != pred.shape
        or y.shape != ids.shape
        or ids.dtype.kind not in "iuUS"
        or any(x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= num_classes for x in (y, pred))
    ):
        raise ValueError("Invalid or unaligned subject-level predictions")
    subjects, inverse = np.unique(ids, return_inverse=True)
    counts = np.zeros((len(subjects), num_classes, num_classes), dtype=np.int64)
    np.add.at(counts, (inverse, y, pred), 1)
    return counts.tolist()


def _scores(cm):
    # Shape [draw, seed, truth, prediction]. Average metrics after scoring each seed.
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    f1 = 2 * tp / np.maximum(cm.sum(-1) + cm.sum(-2), 1)
    accuracy = tp.sum(-1) / cm.sum((-1, -2))
    return np.stack((accuracy, f1.mean(-1)), axis=-1).mean(axis=1) * 100


def _intervals(scores):
    # Row zero uses all observed subjects once.
    result = {}
    for name, column in zip(("accuracy", "macro_f1"), scores.T, strict=True):
        draws = column[1:]
        low = high = None
        if np.ptp(draws) > 1e-12:
            low, high = map(float, np.quantile(draws, (0.025, 0.975)))
        result[name] = dict(estimate=float(column[0]), ci_low=low, ci_high=high)
    return result


def subject_bootstrap(results, plan):
    """Draw whole subjects with replacement, paired across every arm and seed."""
    panels = [s.get("subject_confusions") for s in results]
    if not all(panels):
        return dict(status="pending", reason="missing_subject_predictions")
    if any(panel.keys() != panels[0].keys() for panel in panels):
        raise ValueError("Unaligned subject panels")
    names = list(panels[0])
    cfg = plan["bootstrap"]
    k = len(panels[0][names[0]])
    if k < 2:
        return dict(status="pending", reason="insufficient_subjects", subjects=k)
    weights = np.random.default_rng(cfg["seed"]).multinomial(k, np.full(k, 1 / k), cfg["resamples"])
    weights = np.vstack([np.ones(k, dtype=int), weights])
    scores = {}
    support = None
    for name in names:
        counts = np.asarray([panel[name] for panel in panels])
        if (
            counts.ndim != 4
            or counts.shape[1] != k
            or counts.shape[2] != counts.shape[3]
            or counts.dtype.kind not in "iu"
            or counts.min() < 0
        ):
            raise ValueError("Invalid subject confusion matrices")
        if support is None:
            support = counts[0].sum(-1)
        if np.any(support.sum(-1) == 0) or not np.all(counts.sum(-1) == support):
            raise ValueError("Mismatched subject support across arms or seeds")
        scores[name] = _scores(np.einsum("bs,nstp->bntp", weights, counts))
    return dict(
        status="computed",
        subjects=k,
        training_seeds=len(results),
        **cfg,
        method="paired_subject_percentile",
        ci_level=0.95,
        arms_pct={name: _intervals(values) for name, values in scores.items()},
        comparisons_pp={
            key: _intervals(scores[a] - scores[b]) for key, (a, b) in plan["pairs"].items()
        },
    )
