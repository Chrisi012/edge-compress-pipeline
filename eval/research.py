"""Prospective ablation hypotheses and family-wise inference."""

from eval.statistics import (
    adjust_comparisons,
    adjust_margin_tests,
    paired_comparison,
    paired_margin_test,
    validate_margin,
)

METRICS = {"accuracy_pp": "accuracy_pct", "macro_f1_pp": "macro_f1_pct"}
PRIMARY = {"kd_vs_ce.accuracy_pp", "qat_vs_ptq_configured.accuracy_pp"}


def analysis_plan(observer_label, include_scratch, seeds, margins):
    """Build the complete endpoint registry without consulting any scores."""
    kd = "+ Retrain (CE + KD)"
    ce = "+ Retrain (CE only, KD disabled)"
    qat = "+ QAT INT8"
    scratch = "Compact From Scratch (FP32)"
    pairs = {
        "kd_vs_ce": [kd, ce],
        "qat_vs_ptq_configured": [qat, observer_label],
        "ptq_configured_vs_ptq_minmax": [observer_label, "+ PTQ INT8 (MinMax)"],
        "qat_vs_baseline_fp32": [qat, "Baseline FP32"],
    }
    if include_scratch:
        pairs.update(
            prune_kd_vs_compact_scratch=[kd, scratch],
            prune_ce_vs_compact_scratch=[ce, scratch],
            qat_vs_compact_scratch=[qat, scratch],
        )
    endpoints = [f"{k}.{metric}" for k in pairs for metric in METRICS]
    if not isinstance(margins, dict) or set(margins) - {"equivalence", "non_inferiority"}:
        raise ValueError("Invalid research.margins_pp test type")
    for tests in margins.values():
        if not isinstance(tests, dict) or not tests or set(tests) - set(endpoints):
            raise ValueError("Unknown or unavailable margin endpoint")
        for value in tests.values():
            validate_margin(value)
    return dict(
        protocol="paired-v1",
        seeds=seeds,
        pairs=pairs,
        alpha=0.05,
        correction="Holm",
        families=dict(primary=sorted(PRIMARY), exploratory=sorted(set(endpoints) - PRIMARY)),
        margins_pp=margins,
        bootstrap=dict(resamples=5000, seed=1729),
    )


def compare_arms(results, plan):
    if [r["seed"] for r in results] != plan["seeds"]:
        raise ValueError("Incomplete or reordered seed panel")
    rows = [{row["configuration"]: row for row in r["rows"]} for r in results]
    comparisons = {}
    endpoints = {}
    for key, (candidate, reference) in plan["pairs"].items():
        comparison = dict(candidate=candidate, reference=reference)
        for metric, field in METRICS.items():
            paired = paired_comparison(
                [r[candidate][field] for r in rows], [r[reference][field] for r in rows]
            )
            endpoints[f"{key}.{metric}"] = comparison[metric] = paired
        comparisons[key] = comparison
    for family, members in plan["families"].items():
        for key in members:
            endpoints[key].update(family=family, family_size=len(members))
        adjust_comparisons([endpoints[key] for key in members])
    for kind, tests in plan["margins_pp"].items():
        family = []
        for key, margin in tests.items():
            result = paired_margin_test(endpoints[key], kind=kind, margin_pp=margin)
            endpoints[key][kind] = result
            family.append(result)
        adjust_margin_tests(family)
    return comparisons
