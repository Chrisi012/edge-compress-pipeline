"""Artifact directory, checkpoint, and JSON metric persistence helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from stages import STAGE_ORDER


class StageArtifactManager:
    """Manages checkpoints and JSON metrics under ``artifacts/<experiment_name>/``.

    Provides checkpoint save/load and upstream checkpoint resolution so disabled
    or resumed pipeline stages can load prior checkpoints without recomputing
    earlier stages.
    """

    def __init__(
        self,
        experiment_name: str,
        artifacts_root: str | Path = "artifacts",
    ) -> None:
        """Initialize the artifact manager and ensure the experiment directory exists.

        Args:
            experiment_name: Name of the experiment subdirectory.
            artifacts_root: Root directory storing all experiment outputs.
        """
        if not experiment_name or not str(experiment_name).strip():
            raise ValueError("experiment_name must be a non-empty string")
        self.experiment_name = str(experiment_name)
        self.artifacts_root = Path(artifacts_root)
        self.experiment_dir = self.artifacts_root / self.experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(self, filename: str) -> Path:
        """Return the resolved checkpoint path inside the experiment directory."""
        return self.experiment_dir / filename

    def metrics_path(self, filename: str) -> Path:
        """Return the resolved JSON metrics path inside the experiment directory."""
        return self.experiment_dir / filename

    def checkpoint_exists(self, filename: str) -> bool:
        """Check whether a checkpoint file exists in the experiment directory."""
        return self.checkpoint_path(filename).is_file()

    def metrics_exists(self, filename: str) -> bool:
        """Check whether a metrics JSON file exists in the experiment directory."""
        return self.metrics_path(filename).is_file()

    def save_checkpoint(
        self,
        filename: str,
        model_state_dict: dict[str, Any],
        model_config: dict[str, Any],
        stage: str,
        metrics: dict[str, Any] | None = None,
        seed: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Persist a stage checkpoint containing weights, architecture metadata, and metrics.

        Args:
            filename: Checkpoint filename (e.g., ``base_model.pth``).
            model_state_dict: PyTorch ``state_dict`` mapping parameter names to tensors.
            model_config: Architecture config dictionary (enables rebuilding pruned shapes).
            stage: Name of the producing pipeline stage.
            metrics: Optional dictionary of stage evaluation/profiling metrics.
            seed: Optional experiment random seed recorded for provenance.
            extra: Optional additional metadata (e.g., standardizer stats, qconfig).

        Returns:
            Path to the written checkpoint file.
        """
        out_path = self.checkpoint_path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "stage": stage,
            "model_state_dict": model_state_dict,
            "arch_config": model_config,
            "model_config": model_config,
            "metrics": metrics or {},
            "seed": seed,
        }
        if extra is not None:
            payload["extra"] = extra
        torch.save(payload, out_path)
        return out_path

    def load_checkpoint(
        self,
        filename: str,
        map_location: str | torch.device = "cpu",
    ) -> dict[str, Any]:
        """Load a saved stage checkpoint payload.

        Args:
            filename: Checkpoint filename relative to ``self.experiment_dir``.
            map_location: Target device passed to ``torch.load``.

        Returns:
            Loaded checkpoint dictionary.
        """
        ckpt_path = self.checkpoint_path(filename)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        # Checkpoints store structured architecture/metric dicts alongside tensors.
        return torch.load(ckpt_path, map_location=map_location, weights_only=False)

    def save_metrics(self, filename: str, metrics: dict[str, Any]) -> Path:
        """Serialize stage metrics to formatted JSON.

        Args:
            filename: Metrics JSON filename relative to ``self.experiment_dir``.
            metrics: JSON-serializable dictionary of metrics.

        Returns:
            Path to the written JSON file.
        """
        out_path = self.metrics_path(filename)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=2, sort_keys=False)
            handle.write("\n")
        return out_path

    def load_metrics(self, filename: str) -> dict[str, Any]:
        """Load stage metrics from JSON.

        Args:
            filename: Metrics JSON filename relative to ``self.experiment_dir``.

        Returns:
            Parsed JSON dictionary.
        """
        path = self.metrics_path(filename)
        if not path.is_file():
            raise FileNotFoundError(f"Metrics file not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def resolve_previous_checkpoint(
        self,
        stage_name: str,
        cfg: dict[str, Any],
    ) -> Path | None:
        """Find the latest existing checkpoint produced by any stage prior to ``stage_name``.

        Args:
            stage_name: Target stage name from ``STAGE_ORDER``.
            cfg: Validated pipeline configuration dictionary.

        Returns:
            Path to the most recent existing upstream checkpoint, or ``None`` if no
            upstream checkpoint exists yet on disk.
        """
        if stage_name not in STAGE_ORDER:
            raise ValueError(
                f"Unknown stage '{stage_name}'. Expected one of {STAGE_ORDER}."
            )

        stage_idx = STAGE_ORDER.index(stage_name)
        stages_cfg = cfg.get("stages", {})
        for prev_stage in reversed(STAGE_ORDER[:stage_idx]):
            prev_cfg = stages_cfg.get(prev_stage, {})
            ckpt_name = prev_cfg.get("checkpoint_name")
            if ckpt_name and self.checkpoint_exists(ckpt_name):
                return self.checkpoint_path(ckpt_name)
        return None
