"""Artifact directory, checkpoint, and JSON metric persistence helpers."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch

from stages import STAGE_ORDER

CHECKPOINT_SCHEMA_VERSION = "1.0"
SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS: frozenset[str] = frozenset({"1.0"})
_BLOCK_WEIGHT_RE = re.compile(r"^blocks\.(\d+)\.conv\.weight$")


def validate_checkpoint_contract(checkpoint: dict[str, Any]) -> dict[str, Any]:
    """Validate checkpoint schema version, ``arch_config`` keys, and tensor shapes.

    Raises:
        KeyError: When required checkpoint containers are missing.
        ValueError: When ``schema_version`` is unsupported or tensor shapes in
            ``model_state_dict`` do not match ``arch_config`` channel geometry.
    """
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Checkpoint payload must be a dict, got {type(checkpoint).__name__}")

    if "schema_version" not in checkpoint:
        raise ValueError("Missing checkpoint schema_version")
    version = str(checkpoint["schema_version"])
    if version not in SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported checkpoint schema_version '{version}'; "
            f"expected one of {sorted(SUPPORTED_CHECKPOINT_SCHEMA_VERSIONS)}."
        )

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint is missing a valid 'model_state_dict' mapping.")

    arch_config = checkpoint.get("arch_config")
    if not isinstance(arch_config, dict):
        raise KeyError("Checkpoint is missing required 'arch_config' metadata.")

    required_keys = (
        "architecture",
        "in_channels",
        "num_classes",
        "conv_channels",
        "kernel_sizes",
        "strides",
    )
    missing = [k for k in required_keys if k not in arch_config]
    if missing:
        raise ValueError(f"Checkpoint arch_config missing required key(s): {missing}")

    arch = str(arch_config["architecture"])
    if arch == "imu_1d_cnn":
        expected_weight_ndim = 3
        if int(arch_config.get("window_length", 0)) <= 0:
            raise ValueError("Checkpoint arch_config requires positive 'window_length'.")
    elif arch == "edge_vision_2d_cnn":
        expected_weight_ndim = 4
        if int(arch_config.get("image_size", 0)) <= 0:
            raise ValueError("Checkpoint arch_config requires positive 'image_size'.")
    else:
        raise ValueError(f"Unsupported architecture in checkpoint arch_config: '{arch}'")

    in_channels = int(arch_config["in_channels"])
    num_classes = int(arch_config["num_classes"])
    conv_channels = [int(c) for c in arch_config["conv_channels"]]
    kernel_sizes = [int(k) for k in arch_config["kernel_sizes"]]
    strides = [int(s) for s in arch_config["strides"]]
    if in_channels <= 0 or num_classes < 2:
        raise ValueError(
            f"Invalid checkpoint dimensions: in_channels={in_channels}, num_classes={num_classes}"
        )
    if not (len(conv_channels) == len(kernel_sizes) == len(strides) > 0):
        raise ValueError(
            "Checkpoint arch_config conv_channels, kernel_sizes, and strides must have equal non-zero lengths."
        )
    if any(c <= 0 for c in conv_channels):
        raise ValueError(f"Checkpoint arch_config conv_channels must be positive, got {conv_channels}")

    found_block_indices = {
        int(m.group(1))
        for key in state_dict
        if (m := _BLOCK_WEIGHT_RE.match(key)) is not None
    }
    expected_indices = set(range(len(conv_channels)))
    if found_block_indices != expected_indices:
        raise ValueError(
            f"Checkpoint block count mismatch: state_dict has block indices "
            f"{sorted(found_block_indices)} vs arch_config {sorted(expected_indices)}."
        )

    expected_in = in_channels
    for idx, (c_out, k_size) in enumerate(zip(conv_channels, kernel_sizes)):
        w_key = f"blocks.{idx}.conv.weight"
        weight = state_dict[w_key]
        if weight.ndim != expected_weight_ndim:
            raise ValueError(
                f"Checkpoint weight '{w_key}' has {weight.ndim} dims, expected {expected_weight_ndim} for '{arch}'."
            )
        actual_out, actual_in = int(weight.shape[0]), int(weight.shape[1])
        if actual_out != c_out or actual_in != expected_in:
            raise ValueError(
                f"Checkpoint channel geometry mismatch at '{w_key}': state_dict shape "
                f"{tuple(weight.shape)} does not match expected (out={c_out}, in={expected_in})."
            )
        if any(int(weight.shape[dim]) != k_size for dim in range(2, expected_weight_ndim)):
            raise ValueError(
                f"Checkpoint kernel mismatch at '{w_key}': shape {tuple(weight.shape)} "
                f"does not match arch_config kernel_size={k_size}."
            )
        expected_in = c_out

    if "classifier.weight" in state_dict:
        cls_shape = tuple(int(d) for d in state_dict["classifier.weight"].shape)
    elif "classifier._packed_params._packed_params" in state_dict:
        packed = state_dict["classifier._packed_params._packed_params"]
        if not isinstance(packed, tuple) or not packed or not hasattr(packed[0], "shape"):
            raise ValueError("Invalid packed classifier tensor tuple in quantized checkpoint.")
        cls_shape = tuple(int(d) for d in packed[0].shape)
    else:
        raise ValueError("Checkpoint state_dict is missing classifier weight tensor.")

    expected_cls_shape = (num_classes, conv_channels[-1])
    if cls_shape != expected_cls_shape:
        raise ValueError(
            f"Checkpoint classifier geometry mismatch: state_dict shape {cls_shape} "
            f"does not match expected {expected_cls_shape}."
        )

    return arch_config


def file_sha256(path: Path) -> str:
    """Hash the exact serialized artifact, independent of its directory."""
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _run_manifest(cfg: dict[str, Any], bundle: Any) -> dict[str, Any]:
    """Bind the actual ordered data seen by the model, including labels and subjects."""
    splits = {}
    for name, dataset in bundle.datasets.items():
        digest = hashlib.sha256()
        for tensor in (dataset.x, dataset.y):
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(memoryview(array).cast("B"))
        subjects = getattr(dataset, "subject_ids", None)
        if subjects is not None:
            digest.update(_digest(subjects.tolist()).encode())
        splits[name] = {"samples": len(dataset), "sha256": digest.hexdigest()}
    return {
        "seed": cfg["experiment"]["seed"],
        "order_seed": cfg["experiment"].get("order_seed", cfg["experiment"]["seed"]),
        "split_seed": cfg["dataset"].get("split_seed", cfg["experiment"]["seed"]),
        "dataset": cfg["dataset"]["type"],
        "source": cfg.get("data", {}).get("source", "synthetic"),
        "target": cfg["target"]["name"],
        "model_sha256": _digest(cfg["model"]),
        "dataset_config_sha256": _digest(cfg["dataset"]),
        "class_names": list(bundle.class_names),
        "standardizer": bundle.standardizer.to_dict() if bundle.standardizer else None,
        "splits": splits,
    }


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

        self._manifest: dict[str, Any] | None = None
        self._stage_hashes: dict[str, str] = {}
        self._filenames: dict[str, str] = {}
        self._parents: dict[str, str] = {}

    def bind_run(self, cfg: dict[str, Any], bundle: Any) -> None:
        """Start a stage with fresh provenance, including when reusing an existing manager."""
        self._manifest = _run_manifest(cfg, bundle)
        self._parents = {}
        self._stage_hashes = {
            stage: _digest({k: v for k, v in settings.items()
                            if k not in {"enabled", "checkpoint_name", "metrics_name"}})
            for stage, settings in cfg["stages"].items()
        }
        self._filenames = {cfg["stages"][key]["checkpoint_name"]: key for key in STAGE_ORDER[:-1]}

    def _verify_provenance(self, payload: dict[str, Any], filename: str) -> None:
        assert self._manifest is not None
        stage = payload.get("stage")
        provenance = payload.get("provenance", {})
        if (stage not in self._stage_hashes or stage != self._filenames.get(filename)
                or provenance.get("run") != self._manifest
                or provenance.get("stage_sha256") != self._stage_hashes.get(stage)
                or payload.get("seed") != self._manifest["seed"]
                or payload.get("extra", {}).get("standardizer") != self._manifest["standardizer"]):
            raise ValueError(f"Checkpoint provenance mismatch for {filename}. "
                             "Use the original data and configuration or rerun the producing stage.")
        for name, expected in provenance["parents"].items():
            # Isolated deployment bundles need not contain training checkpoints.
            if self.checkpoint_exists(name) and file_sha256(self.checkpoint_path(name)) != expected:
                raise ValueError(f"Upstream checkpoint changed: {name}")
        self._parents.update(provenance["parents"])
        self._parents[filename] = file_sha256(self.checkpoint_path(filename))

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
        """Persist a stage checkpoint containing schema version, weights, and metadata.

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
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "stage": stage,
            "model_state_dict": model_state_dict,
            "arch_config": model_config,
            "model_config": model_config,
            "metrics": metrics or {},
            "seed": seed,
        }
        if extra is not None:
            payload["extra"] = extra
        if self._manifest is not None:
            payload["provenance"] = {
                "run": self._manifest,
                "parents": dict(self._parents),
                "stage_sha256": self._stage_hashes[stage],
            }
            validate_checkpoint_contract(payload)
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
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=True)
        if self._manifest is not None:
            validate_checkpoint_contract(payload)
            self._verify_provenance(payload, filename)
        return payload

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
