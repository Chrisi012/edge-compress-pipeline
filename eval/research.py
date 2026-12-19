"""Prospective ablation hypotheses and family-wise inference."""

import numpy as np

from eval.statistics import (
    adjust_comparisons,
    adjust_margin_tests,
    paired_comparison,
    paired_margin_test,
    validate_margin,
)

METRICS = {"accuracy_pp": "accuracy_pct", "macro_f1_pp": "macro_f1_pct"}
PRIMARY = {"kd_vs_ce.accuracy_pp", "qat_vs_ptq_configured.accuracy_pp"}


def analysis_plan(
    observer_label, include_scratch, seeds, margins, *, alpha=0.05, configured_minmax=False
):
    """Build the complete endpoint registry without consulting any scores."""
    kd = "+ Retrain (CE + KD)"
    ce = "+ Retrain (CE only, KD disabled)"
    qat = "+ QAT INT8"
    scratch = "Compact From Scratch (FP32)"
    pairs = {
        "kd_vs_ce": [kd, ce],
        "qat_vs_ptq_configured": [
            qat,
            "+ PTQ INT8 (MinMax)" if configured_minmax else observer_label,
        ],
        "ptq_configured_vs_ptq_minmax": [observer_label, "+ PTQ INT8 (MinMax)"],
        "qat_vs_baseline_fp32": [qat, "Baseline FP32"],
    }
    if type(alpha) not in (int, float) or not 0 < alpha <= 0.05:
        raise ValueError("Invalid study alpha")
    if configured_minmax:
        pairs["ptq_histogram_vs_ptq_minmax"] = pairs.pop("ptq_configured_vs_ptq_minmax")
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
        protocol="paired-v2",
        claim_eligible=False,
        claim_scope="descriptive only; test-informed hypotheses require untouched confirmation data",
        seed_ci_level=0.95,
        seeds=seeds,
        pairs=pairs,
        alpha=alpha,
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
                [r[candidate][field] for r in rows],
                [r[reference][field] for r in rows],
                alpha=plan["alpha"],
                confidence=plan["seed_ci_level"],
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


def research_summary(report, identity, inventories, bundle, cfg):
    """Portable study evidence without paths, examples or per-subject counts."""
    fields = (
        "val_accuracy_pct",
        "val_macro_f1_pct",
        "accuracy_pct",
        "macro_f1_pct",
        "train_epochs",
        "train_time_sec",
        "estimated_train_gflops",
        "cumulative_train_epochs",
        "cumulative_time_sec",
        "cumulative_train_gflops",
    )
    per_seed = {}
    for key, result in report["per_seed"].items():
        selection = result["validation_selection"]
        rows = {}
        for row in result["rows"]:
            val = row.get("validation_runtime", {})
            rows[row["configuration"]] = {
                **{field: row.get(field) for field in fields},
                "validation_runtime": val.get("runtime", "pytorch_cpu"),
                "feasibility": row["hardware"]["compliance"]["status"],
            }
        per_seed[key] = dict(
            order_seed=result["order_seed"],
            validation_search_seconds=result["validation_search_seconds"],
            arms=rows,
            artifact_sha256=inventories[key],
            selection={
                k: v for k, v in selection.items() if k not in ("validation_ranking", "rejected")
            },
        )
    run = identity["run"]
    splits = {}
    for name, info in run["splits"].items():
        counts = None
        if name != "test" or report["outcome"] == "selected":
            counts = np.bincount(
                bundle.datasets[name].y.numpy(), minlength=len(bundle.class_names)
            ).tolist()
        splits[name] = {**info, "class_counts": counts}
    return dict(
        schema="research-summary-v1",
        total_validation_search_seconds=sum(
            result["validation_search_seconds"] for result in report["per_seed"].values()
        ),
        total_incremental_train_gflops=sum(
            row["estimated_train_gflops"]
            for result in report["per_seed"].values()
            for row in result["rows"]
        ),
        experiment=cfg["experiment"]["name"],
        outcome=report["outcome"],
        target=cfg["target"]["name"],
        intended_runtime=cfg["target"]["runtime"],
        device_id=cfg.get("optimization", {}).get("device_id"),
        dataset=run["dataset"],
        split_seed=run["split_seed"],
        ordered_indices_sha256=run["ordered_indices_sha256"],
        preprocessing=run["standardizer"],
        implementation=run["implementation"],
        samplers=run["samplers"],
        validation_freeze_sha256=report.get("validation_freeze_sha256"),
        split_policy=cfg["dataset"].get("split_policy"),
        class_names=run["class_names"],
        splits=splits,
        test_arm_runtime="pytorch_cpu",
        analysis_plan=report["analysis_plan"],
        analysis_plan_sha256=identity["analysis_plan_sha256"],
        configuration_sha256=identity["configuration_sha256"],
        cache_schema=identity["schema"],
        environment={
            key: identity[key]
            for key in (
                "os",
                "versions",
                "quantization_backend",
                "training_device",
                "machine",
                "cuda",
                "gpu",
            )
        },
        per_seed=per_seed,
        paired_comparisons=report.get("paired_comparisons"),
        subject_bootstrap=report.get("subject_bootstrap"),
    )
