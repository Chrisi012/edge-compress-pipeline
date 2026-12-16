"""Stage registry defining canonical pipeline execution order and module paths."""

from __future__ import annotations

STAGE_ORDER: tuple[str, ...] = (
    "train_base",
    "prune",
    "retrain",
    "quantize_qat",
    "export_edge",
)

STAGE_MODULES: dict[str, str] = {
    "train_base": "stages.0_train_base",
    "prune": "stages.1_prune",
    "retrain": "stages.2_retrain",
    "quantize_qat": "stages.3_quantize_qat",
    "export_edge": "stages.4_export_edge",
}

__all__ = ["STAGE_ORDER", "STAGE_MODULES"]
