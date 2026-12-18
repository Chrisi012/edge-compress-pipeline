"""Single CLI entry point orchestrating the end-to-end compression pipeline.

Example:
    python run_pipeline.py --config configs/imu_esp32.yaml
    python run_pipeline.py --config configs/imu_esp32.yaml --dry-run
"""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path
from typing import Any

from data import build_dataloaders
from stages import STAGE_MODULES, STAGE_ORDER
from stages.export import has_any_export_artifacts_on_disk
from utils.artifacts import StageArtifactManager
from utils.config import load_config, validate_config
from utils.reproducibility import set_deterministic_seed

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("edge_compress.pipeline")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for running or dry-running the compression pipeline."""
    parser = argparse.ArgumentParser(
        description="End-to-end Edge AI model compression and deployment pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the target YAML configuration file (e.g., configs/imu_esp32.yaml).",
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="Optional override for experiment.name in the YAML config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print the resolved execution plan without running stages.",
    )
    parser.add_argument("--final-test",action="store_true",
                        help="Verify and score a frozen single-seed deployment without retraining")
    return parser.parse_args(argv)


def run_pipeline(cfg: dict[str, Any], dry_run: bool = False, *, final_test: bool = False) -> dict[str, Any]:
    """Execute enabled stages in order while loading checkpoints for skipped stages.

    Args:
        cfg: Validated pipeline configuration dictionary.
        dry_run: If True, resolve stage gating and checkpoint paths without executing.

    Returns:
        Summary dictionary mapping each stage to its execution status and outputs.
    """
    exp_cfg = cfg["experiment"]
    seed = int(exp_cfg["seed"])
    deterministic = bool(exp_cfg.get("deterministic", True))
    set_deterministic_seed(seed=seed, deterministic=deterministic)

    artifact_mgr = StageArtifactManager(
        experiment_name=exp_cfg["name"],
        artifacts_root=exp_cfg.get("artifacts_dir", "artifacts"),
    )

    logger.info(
        "Experiment '%s' | target=%s (%s) | seed=%d | artifacts=%s",
        exp_cfg["name"],
        cfg["target"]["name"],
        cfg["target"]["runtime"],
        seed,
        artifact_mgr.experiment_dir,
    )

    summary: dict[str, Any] = {
        "experiment": exp_cfg["name"],
        "target": cfg["target"]["name"],
        "dry_run": dry_run,
        "stages": {},
    }

    stages_cfg = cfg["stages"]
    if final_test:
        if not cfg.get("benchmark",{}).get("enabled",False):
            raise ValueError("Final scoring requires an enabled benchmark")
        if not dry_run:
            benchmark = importlib.import_module("eval.benchmark")
            result = benchmark.run(cfg,artifact_mgr,split="test")
            summary["benchmark"] = dict(status="completed",result=result)
            return summary
    if not dry_run and any(s["enabled"] for s in stages_cfg.values()):
        root = artifact_mgr.experiment_dir
        if any((root/name).exists() for name in (
            "validation_freeze.json","ablation_runs","ablation_table.md","robustness_report.json"
        )) or any(
            stage["enabled"] and (
                (root/stage["metrics_name"]).exists()
                or (key != "export_edge" and (root/stage["checkpoint_name"]).exists())
            ) for key,stage in stages_cfg.items()
        ):
            raise FileExistsError("Refusing to overwrite an existing run. Use a fresh experiment name.")
    bundle = None if dry_run else build_dataloaders(cfg)
    for stage_name in STAGE_ORDER:
        stage_cfg = stages_cfg[stage_name]
        enabled = bool(stage_cfg.get("enabled", False))
        ckpt_name = stage_cfg.get("checkpoint_name")

        if not enabled:
            # Disabled/resumed stages reuse an existing stage checkpoint or fall back
            # to the latest upstream checkpoint so earlier work is never recomputed.
            own_ckpt = (
                artifact_mgr.checkpoint_path(ckpt_name)
                if ckpt_name and artifact_mgr.checkpoint_exists(ckpt_name)
                else None
            )
            upstream_ckpt = artifact_mgr.resolve_previous_checkpoint(stage_name, cfg)
            resolved_ckpt = own_ckpt or upstream_ckpt
            if not dry_run:
                if resolved_ckpt is None:
                    raise FileNotFoundError(
                        f"Stage '{stage_name}' is disabled and no checkpoint exists to resume from "
                        f"in {artifact_mgr.experiment_dir}."
                    )
                artifact_mgr.bind_run(cfg, bundle)
                ckpt_payload = artifact_mgr.load_checkpoint(resolved_ckpt.name)
                metrics_name = str(stage_cfg["metrics_name"])
                if stage_name != "export_edge":
                    if own_ckpt is not None:
                        if not artifact_mgr.metrics_exists(metrics_name):
                            raise FileNotFoundError(
                                f"Stage '{stage_name}' is disabled with checkpoint '{own_ckpt.name}', "
                                f"but metrics '{metrics_name}' are missing."
                            )
                        artifact_mgr.load_verified_stage_metrics(
                            metrics_name,
                            stage=stage_name,
                            checkpoint_filename=own_ckpt.name,
                            checkpoint_payload=ckpt_payload,
                        )
                    elif artifact_mgr.metrics_exists(metrics_name):
                        raise ValueError(
                            f"Stale orphaned metrics '{metrics_name}' found without checkpoint "
                            f"'{ckpt_name}'. Rerun or clean stage '{stage_name}'."
                        )
            logger.info(
                "[SKIP] Stage '%s' disabled | resolved checkpoint: %s",
                stage_name,
                resolved_ckpt if resolved_ckpt else "none",
            )
            summary["stages"][stage_name] = {
                "status": "skipped",
                "resolved_checkpoint": str(resolved_ckpt) if resolved_ckpt else None,
            }
            if (not dry_run and stage_name == "export_edge"
                    and has_any_export_artifacts_on_disk(cfg, artifact_mgr)):
                module = importlib.import_module(STAGE_MODULES[stage_name])
                summary["stages"][stage_name]["result"] = module.run(cfg, artifact_mgr, bundle)
            continue

        if dry_run:
            logger.info(
                "[DRY-RUN] Stage '%s' enabled -> module=%s, checkpoint=%s",
                stage_name,
                STAGE_MODULES[stage_name],
                ckpt_name,
            )
            summary["stages"][stage_name] = {
                "status": "planned",
                "module": STAGE_MODULES[stage_name],
                "checkpoint": ckpt_name,
            }
            continue

        logger.info("[RUN] Executing stage '%s' (%s)", stage_name, STAGE_MODULES[stage_name])
        # Dynamic import is required because stage filenames start with digits (0_train_base, etc.).
        module = importlib.import_module(STAGE_MODULES[stage_name])
        stage_result = module.run(
            cfg, artifact_mgr, data_bundle=bundle, validation_only=stage_name != "export_edge"
        )
        summary["stages"][stage_name] = {
            "status": "completed",
            "result": stage_result,
        }

    deployment = summary["stages"]["export_edge"].get("result", {}).get("hardware")
    if deployment:
        summary["hardware"] = deployment["compliance"]
        logger.info("Hardware compliance: %s", summary["hardware"]["status"])

    if deployment and deployment["compliance"]["feasible"] and not dry_run:
        from eval.study import single_panel

        if all(s.get("enabled", True) for s in stages_cfg.values()):
            try:
                summary["validation_freeze_sha256"] = single_panel(
                    cfg,artifact_mgr,bundle,summary["stages"]["export_edge"]["result"],create=True)
            except ValueError as exc:
                summary["final_test_blocked"] = str(exc)
                logger.warning("Final scoring blocked: %s", exc)
    benchmark_cfg = cfg.get("benchmark", {})
    if benchmark_cfg.get("enabled", False):
        if dry_run:
            logger.info("[DRY-RUN] Benchmark enabled -> module=eval.benchmark")
            summary["benchmark"] = {"status": "planned", "module": "eval.benchmark"}
        else:
            logger.info("[RUN] Executing automated benchmark (eval.benchmark)")
            bench_module = importlib.import_module("eval.benchmark")
            summary["benchmark"] = {
                "status": "completed",
                "result": bench_module.run(cfg, artifact_mgr, data_bundle=bundle),
            }
    else:
        logger.info("[SKIP] Automated benchmark disabled")
        summary["benchmark"] = {"status": "skipped"}

    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.experiment_name:
        cfg["experiment"]["name"] = args.experiment_name
    reuse = all(not stage.get("enabled", True) for stage in cfg["stages"].values())
    validate_config(cfg, search=reuse)
    summary = run_pipeline(cfg, dry_run=args.dry_run,final_test=args.final_test)
    return 0 if summary.get("hardware", {}).get("feasible", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())
