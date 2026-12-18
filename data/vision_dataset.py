"""Synthetic 2D RGB vision dataset generator and swappable PyTorch DataLoaders.

Tensor Conventions:
    - Image tensor shape: ``(B, C, H, W)`` float32 where ``C = 3`` RGB channels
      and default spatial resolution ``H = W = 32`` (CIFAR-10 compatible).
    - Target label tensor shape: ``(B,)`` int64 class indices in ``[0, 9]``.

Design Note:
    Synthesizes 10 spatially distinct geometric pattern classes with randomized
    translation, spatial frequency, color scaling, additive Gaussian sensor noise,
    and rare hot-pixel outlier spikes so quantization calibration observers
    (``percentile`` / ``histogram`` vs. ``minmax``) remain meaningful. Easily
    swapped for CIFAR-10 or custom image arrays via :meth:`VisionTensorDataset.from_numpy`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from utils.reproducibility import make_torch_generator, make_worker_init_fn

logger = logging.getLogger("edge_compress.vision_dataset")

IMAGE_CHANNEL_NAMES: tuple[str, ...] = ("R", "G", "B")
IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
DEFAULT_VISION_CLASS_NAMES: tuple[str, ...] = (
    "h_stripes",
    "v_stripes",
    "diag_pos",
    "diag_neg",
    "checkerboard",
    "rings",
    "circle",
    "square",
    "cross",
    "gradient",
)
EUROSAT_CLASS_NAMES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
VISION_SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 100_000,
    "val": 110_000,
    "calibration": 120_000,
    "test": 130_000,
}


@dataclass
class ImageChannelStandardizer:
    """Per-channel z-score standardizer fit strictly on ``(N, C, H, W)`` train split.

    For channel ``c``:
        ``mu_c = mean(X_train[:, c, :, :])``
        ``sigma_c = max(std(X_train[:, c, :, :]), eps)``
        ``X_norm[:, c, :, :] = (X[:, c, :, :] - mu_c) / sigma_c``
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-6) -> ImageChannelStandardizer:
        """Compute per-channel mean and clamped std from ``(N, C, H, W)`` tensor."""
        if x.ndim != 4:
            raise ValueError(f"Expected (N, C, H, W) array for fit(), got {x.shape}")
        mean = x.mean(axis=(0, 2, 3)).astype(np.float32).reshape(-1, 1, 1)
        std = np.maximum(x.std(axis=(0, 2, 3)), eps).astype(np.float32).reshape(-1, 1, 1)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Standardize ``(N, C, H, W)`` or ``(C, H, W)`` image arrays."""
        if x.ndim not in (3, 4):
            raise ValueError(f"Expected 3D or 4D array for transform(), got {x.shape}")
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize channel statistics to JSON-friendly lists."""
        return {
            "mean": [float(v) for v in self.mean.reshape(-1)],
            "std": [float(v) for v in self.std.reshape(-1)],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ImageChannelStandardizer:
        """Reconstruct standardizer from serialized channel statistics."""
        mean = np.asarray(payload["mean"], dtype=np.float32).reshape(-1, 1, 1)
        std = np.asarray(payload["std"], dtype=np.float32).reshape(-1, 1, 1)
        return cls(mean=mean, std=std)


class VisionTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping ``(N, C, H, W)`` image tensors and labels."""

    def __init__(
        self,
        images: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
        standardizer: ImageChannelStandardizer | None = None,
    ) -> None:
        x_np = (
            images.detach().cpu().numpy()
            if isinstance(images, torch.Tensor)
            else np.asarray(images)
        ).astype(np.float32)
        y_np = (
            labels.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor)
            else np.asarray(labels)
        ).astype(np.int64)

        if x_np.ndim != 4:
            raise ValueError(f"Expected images shape (N, C, H, W), got {x_np.shape}")
        if y_np.ndim != 1 or y_np.shape[0] != x_np.shape[0]:
            raise ValueError(
                f"Labels shape {y_np.shape} incompatible with images shape {x_np.shape}"
            )

        if standardizer is not None:
            x_np = standardizer.transform(x_np)

        self.x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y_np, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]

    @classmethod
    def from_numpy(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        standardizer: ImageChannelStandardizer | None = None,
    ) -> VisionTensorDataset:
        """Create dataset directly from ``(N, C, H, W)`` arrays (e.g., CIFAR-10)."""
        return cls(images=x, labels=y, standardizer=standardizer)

    @classmethod
    def from_npz(
        cls,
        npz_path: str | Path,
        images_key: str = "images",
        labels_key: str = "labels",
        standardizer: ImageChannelStandardizer | None = None,
    ) -> VisionTensorDataset:
        """Load pre-saved ``(N, C, H, W)`` vision dataset from a ``.npz`` archive."""
        path = Path(npz_path)
        if not path.is_file():
            raise FileNotFoundError(f"NPZ archive not found: {path}")
        with np.load(path) as data:
            return cls(
                images=data[images_key],
                labels=data[labels_key],
                standardizer=standardizer,
            )


class SyntheticVisionGenerator:
    """Deterministic generator of 10-class ``(N, 3, H, W)`` geometric RGB images."""

    def __init__(
        self,
        num_channels: int = 3,
        image_size: int = 32,
        class_names: Sequence[str] = DEFAULT_VISION_CLASS_NAMES,
        noise_cfg: dict[str, Any] | None = None,
    ) -> None:
        if num_channels != 3:
            raise ValueError(f"SyntheticVisionGenerator expects 3 RGB channels, got {num_channels}")
        if len(class_names) != 10:
            raise ValueError(f"SyntheticVisionGenerator expects 10 classes, got {len(class_names)}")
        if image_size < 16:
            raise ValueError(f"image_size must be >= 16, got {image_size}")

        self.num_channels = int(num_channels)
        self.image_size = int(image_size)
        self.class_names = tuple(class_names)

        cfg = noise_cfg or {}
        self.pixel_noise_std = float(cfg.get("pixel_noise_std", 0.12))
        self.spike_prob = float(cfg.get("spike_prob", 0.15))
        self.spike_magnitude = float(cfg.get("spike_magnitude", 4.5))
        self.max_spikes_per_image = int(cfg.get("max_spikes_per_image", 6))

        coords = np.linspace(-1.0, 1.0, self.image_size, dtype=np.float32)
        self.grid_y, self.grid_x = np.meshgrid(coords, coords, indexing="ij")

    def _synthesize_pattern(
        self,
        class_id: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Generate one clean ``(3, H, W)`` RGB image before noise/spikes."""
        dx = float(rng.uniform(-0.18, 0.18))
        dy = float(rng.uniform(-0.18, 0.18))
        gx = self.grid_x - dx
        gy = self.grid_y - dy
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        freq = float(rng.uniform(2.0, 3.2))

        if class_id == 0:
            # Horizontal stripes
            base = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq * gy + phase)
        elif class_id == 1:
            # Vertical stripes
            base = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq * gx + phase)
        elif class_id == 2:
            # +45 degree diagonal stripes
            base = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq * (gx + gy) * 0.7071 + phase)
        elif class_id == 3:
            # -45 degree diagonal stripes
            base = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq * (gx - gy) * 0.7071 + phase)
        elif class_id == 4:
            # 2D checkerboard / grid
            base = 0.5 + 0.5 * np.sin(2.0 * np.pi * freq * gx) * np.sin(
                2.0 * np.pi * freq * gy
            )
        elif class_id == 5:
            # Concentric rings
            r = np.sqrt(gx**2 + gy**2)
            base = 0.5 + 0.5 * np.cos(2.0 * np.pi * freq * r + phase)
        elif class_id == 6:
            # Filled solid disc
            radius = float(rng.uniform(0.32, 0.56))
            r2 = (gx**2 + gy**2) / (radius**2)
            base = np.exp(-(r2**4))
        elif class_id == 7:
            # Filled axis-aligned square
            half_w = float(rng.uniform(0.30, 0.52))
            box_dist = np.maximum(np.abs(gx), np.abs(gy)) / half_w
            base = np.exp(-(box_dist**8))
        elif class_id == 8:
            # Plus-shaped cross
            bar_w = float(rng.uniform(0.11, 0.18))
            span = float(rng.uniform(0.55, 0.78))
            in_h = (np.abs(gy) < bar_w) & (np.abs(gx) < span)
            in_v = (np.abs(gx) < bar_w) & (np.abs(gy) < span)
            base = (in_h | in_v).astype(np.float32)
        elif class_id == 9:
            # Smooth diagonal corner-to-corner ramp
            angle = float(rng.uniform(-0.35, 0.35))
            ramp = np.cos(angle) * gx + np.sin(angle) * gy
            base = np.clip(0.5 + 0.45 * ramp, 0.0, 1.0)
        else:
            raise ValueError(f"Unsupported class_id={class_id}")

        # Randomize RGB channel gains so model relies on spatial geometry, not color
        gains = rng.uniform(0.45, 1.15, size=(3, 1, 1)).astype(np.float32)
        offsets = rng.uniform(-0.10, 0.10, size=(3, 1, 1)).astype(np.float32)
        img = gains * base[None, :, :] + offsets
        return img.astype(np.float32)

    def _apply_sensor_artifacts(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Add pixel Gaussian noise and class-independent hot-pixel outlier spikes."""
        out = image.copy()
        if self.pixel_noise_std > 0.0:
            out += rng.normal(
                0.0, self.pixel_noise_std, size=out.shape
            ).astype(np.float32)

        if self.spike_prob > 0.0 and self.max_spikes_per_image > 0:
            if float(rng.random()) < self.spike_prob:
                n_spikes = int(rng.integers(1, self.max_spikes_per_image + 1))
                for _ in range(n_spikes):
                    ch = int(rng.integers(0, self.num_channels))
                    y_idx = int(rng.integers(0, self.image_size))
                    x_idx = int(rng.integers(0, self.image_size))
                    sign = float(rng.choice([-1.0, 1.0]))
                    out[ch, y_idx, x_idx] += sign * float(
                        rng.uniform(0.65, 1.0) * self.spike_magnitude
                    )
        return out

    def generate_split(self, num_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Generate a balanced, deterministically shuffled ``(N, 3, H, W)`` split."""
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")

        rng = np.random.Generator(np.random.PCG64(seed))
        num_classes = len(self.class_names)
        base_count = num_samples // num_classes
        remainder = num_samples % num_classes

        labels_list: list[int] = []
        for cls_id in range(num_classes):
            count = base_count + (1 if cls_id < remainder else 0)
            labels_list.extend([cls_id] * count)

        x = np.empty(
            (num_samples, self.num_channels, self.image_size, self.image_size),
            dtype=np.float32,
        )
        y = np.asarray(labels_list, dtype=np.int64)
        perm = rng.permutation(num_samples)

        for idx, cls_id in enumerate(labels_list):
            clean = self._synthesize_pattern(cls_id, rng)
            x[idx] = self._apply_sensor_artifacts(clean, rng)

        return x[perm], y[perm]


@dataclass
class VisionDataBundle:
    """Container holding 2D vision Datasets, DataLoaders, standardizer, and leakage audit."""

    datasets: dict[str, VisionTensorDataset]
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]
    standardizer: ImageChannelStandardizer | None
    class_names: tuple[str, ...]
    input_shape: tuple[int, int, int, int]
    split_audit: dict[str, Any] = field(default_factory=dict)

    @property
    def train_loader(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        return self.loaders["train"]

    @property
    def val_loader(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        return self.loaders["val"]

    @property
    def calibration_loader(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        return self.loaders["calibration"]

    @property
    def test_loader(self) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
        return self.loaders["test"]


def _largest_remainder_allocation(total: int, weights: Sequence[float]) -> list[int]:
    """Allocate integer counts summing to ``total`` proportionally to ``weights``."""
    weight_sum = float(sum(weights))
    if total < 0:
        raise ValueError(f"total must be non-negative, got {total}")
    if weight_sum <= 0.0:
        raise ValueError("weights sum must be positive")
    raw = [total * (float(w) / weight_sum) for w in weights]
    floors = [int(np.floor(v)) for v in raw]
    remainder = total - sum(floors)
    if remainder > 0:
        order = sorted(
            range(len(weights)),
            key=lambda i: (raw[i] - floors[i], weights[i]),
            reverse=True,
        )
        for idx in order[:remainder]:
            floors[idx] += 1
    return floors


def stratified_vision_split(
    x: np.ndarray,
    y: np.ndarray,
    split_counts: dict[str, int] | None = None,
    split_ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Deterministically partition ``(N, C, H, W)`` arrays with class stratification.

    Guarantees disjoint ``train``, ``val``, ``calibration``, and ``test`` splits
    with balanced per-class proportions across every split (and at least 1 sample
    per split for any class having >= 4 samples).
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D image tensor (N, C, H, W), got shape {x.shape}")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"Labels shape {y.shape} incompatible with images shape {x.shape}")

    total_available = int(x.shape[0])
    split_order = ("train", "val", "calibration", "test")

    if split_counts is not None:
        weights = [int(split_counts[k]) for k in split_order]
        if any(w <= 0 for w in weights):
            raise ValueError(f"All split counts must be positive, got {split_counts}")
        requested_total = sum(weights)
        target_total = min(requested_total, total_available)
    elif split_ratios is not None:
        weights = [float(split_ratios[k]) for k in split_order]
        if any(w <= 0.0 for w in weights):
            raise ValueError(f"All split ratios must be positive, got {split_ratios}")
        target_total = total_available
    else:
        weights = [0.70, 0.10, 0.05, 0.15]
        target_total = total_available

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    unique_classes = sorted(int(c) for c in np.unique(y).tolist())
    if len(unique_classes) < 2:
        raise ValueError(f"Expected >= 2 classes for stratified split, got {unique_classes}")

    class_pools = {
        cls_id: np.flatnonzero(y == cls_id)[rng.permutation(int(np.sum(y == cls_id)))]
        for cls_id in unique_classes
    }
    class_sizes = [len(class_pools[cls_id]) for cls_id in unique_classes]
    if target_total == total_available:
        class_budgets = class_sizes
    else:
        class_budgets = _largest_remainder_allocation(target_total, class_sizes)

    split_index_lists: dict[str, list[int]] = {name: [] for name in split_order}
    for cls_id, cls_budget in zip(unique_classes, class_budgets):
        pool = class_pools[cls_id][:cls_budget]
        per_split = _largest_remainder_allocation(cls_budget, weights)
        if cls_budget >= len(split_order):
            # Ensure even small test fixtures leave no split empty for any class
            for s_idx in range(len(split_order)):
                if per_split[s_idx] == 0:
                    donor = max(range(len(split_order)), key=lambda j: per_split[j])
                    per_split[donor] -= 1
                    per_split[s_idx] += 1

        offset = 0
        for s_name, count in zip(split_order, per_split):
            if count > 0:
                split_index_lists[s_name].extend(pool[offset : offset + count].tolist())
                offset += count

    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name in split_order:
        idx_arr = np.asarray(split_index_lists[split_name], dtype=np.int64)
        if idx_arr.size == 0:
            raise ValueError(f"Stratified split '{split_name}' ended up empty.")
        split_rng = np.random.Generator(
            np.random.PCG64(int(seed) + VISION_SPLIT_SEED_OFFSETS[split_name])
        )
        perm_idx = idx_arr[split_rng.permutation(len(idx_arr))]
        splits[split_name] = (
            np.ascontiguousarray(x[perm_idx]),
            np.ascontiguousarray(y[perm_idx]),
        )
    return splits


def load_vision_from_npz_or_folder(
    dataset_path: str | Path,
    expected_channels: int = 3,
    expected_image_size: int | None = None,
    expected_class_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Load real 2D RGB dataset from a ``.npz`` archive or class-folder tree.

    Converts ``uint8`` pixel values cleanly to ``float32`` in ``[0.0, 1.0]`` and
    normalizes array layout to ``(N, C, H, W)``.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Vision dataset path not found: {path}")

    if path.is_file():
        if path.suffix.lower() != ".npz":
            raise ValueError(
                f"Expected '.npz' archive or directory of class folders, got '{path}'"
            )
        with np.load(path, allow_pickle=False) as archive:
            if "X" in archive and "y" in archive:
                x_raw = archive["X"]
                y_raw = archive["y"]
            elif "images" in archive and "labels" in archive:
                x_raw = archive["images"]
                y_raw = archive["labels"]
            else:
                raise KeyError(
                    f"NPZ archive '{path}' must contain ('X', 'y') or ('images', 'labels'); "
                    f"found keys={list(archive.files)}"
                )

            if "class_names" in archive:
                loaded_classes = tuple(str(v) for v in archive["class_names"].tolist())
            elif expected_class_names is not None:
                loaded_classes = tuple(str(v) for v in expected_class_names)
            else:
                num_cls = int(np.max(y_raw)) + 1
                loaded_classes = (
                    EUROSAT_CLASS_NAMES
                    if num_cls == len(EUROSAT_CLASS_NAMES)
                    else tuple(f"class_{i}" for i in range(num_cls))
                )

        if x_raw.ndim != 4:
            raise ValueError(f"Expected 4D tensor in '{path}', got shape {x_raw.shape}")
        if x_raw.shape[1] != expected_channels and x_raw.shape[-1] == expected_channels:
            x_raw = np.transpose(x_raw, (0, 3, 1, 2))
        if x_raw.shape[1] != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} channels in '{path}', got shape {x_raw.shape}"
            )
        if expected_image_size is not None and (
            x_raw.shape[2] != expected_image_size or x_raw.shape[3] != expected_image_size
        ):
            raise ValueError(
                f"Expected spatial shape ({expected_image_size}, {expected_image_size}) "
                f"in '{path}', got {tuple(x_raw.shape[2:])}"
            )

        if np.issubdtype(x_raw.dtype, np.integer):
            x_float = (x_raw.astype(np.float32) / 255.0).astype(np.float32)
        else:
            x_float = x_raw.astype(np.float32)
        y_int = np.asarray(y_raw, dtype=np.int64).reshape(-1)
        return np.ascontiguousarray(x_float), y_int, loaded_classes

    # Directory containing class folders (supports direct, EuroSAT_RGB/, or 2750/)
    candidate_roots = (path, path / "EuroSAT_RGB", path / "2750")
    class_root: Path | None = None
    if expected_class_names is not None:
        req = tuple(str(c) for c in expected_class_names)
        for cand in candidate_roots:
            if cand.is_dir() and all((cand / c).is_dir() for c in req):
                class_root = cand
                loaded_classes = req
                break
        if class_root is None:
            raise FileNotFoundError(
                f"Could not find expected class directories {req} under {path}"
            )
    else:
        for cand in candidate_roots:
            if cand.is_dir():
                subdirs = sorted(p.name for p in cand.iterdir() if p.is_dir())
                if len(subdirs) >= 2 and all(
                    any(f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES for f in (cand / d).iterdir())
                    for d in subdirs
                ):
                    class_root = cand
                    loaded_classes = tuple(subdirs)
                    break
        if class_root is None:
            raise FileNotFoundError(
                f"Could not find class image directories under {path}"
            )

    records: list[tuple[Path, int]] = []
    for cls_idx, cls_name in enumerate(loaded_classes):
        cls_dir = class_root / cls_name
        img_paths = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not img_paths:
            raise ValueError(f"Class directory '{cls_dir}' contains no valid images.")
        for img_path in img_paths:
            records.append((img_path, cls_idx))

    first_hw: int | None = expected_image_size
    if first_hw is None:
        with Image.open(records[0][0]) as im0:
            first_hw = int(im0.size[0])

    x_float = np.empty(
        (len(records), expected_channels, int(first_hw), int(first_hw)), dtype=np.float32
    )
    y_int = np.empty(len(records), dtype=np.int64)
    for idx, (img_path, cls_idx) in enumerate(records):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (first_hw, first_hw):
                rgb = rgb.resize((first_hw, first_hw), Image.Resampling.BILINEAR)
            arr_hwc = np.asarray(rgb, dtype=np.float32) / 255.0
        x_float[idx] = np.transpose(arr_hwc, (2, 0, 1))
        y_int[idx] = cls_idx

    return np.ascontiguousarray(x_float), y_int, loaded_classes


class RealVisionDatasetLoader:
    """Clean loader wrapper for real 2D RGB vision datasets (``.npz`` or folders)."""

    def __init__(
        self,
        dataset_path: str | Path,
        num_channels: int = 3,
        image_size: int = 64,
        class_names: Sequence[str] | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.num_channels = int(num_channels)
        self.image_size = int(image_size)
        self.class_names = None if class_names is None else tuple(class_names)

    def load(self) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        """Load full image tensor ``(N, C, H, W)`` float32 in ``[0, 1]`` and labels."""
        return load_vision_from_npz_or_folder(
            dataset_path=self.dataset_path,
            expected_channels=self.num_channels,
            expected_image_size=self.image_size,
            expected_class_names=self.class_names,
        )


class _UnionFind:
    """Disjoint-set structure with path compression for grouping duplicates and spatial tiles."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb

    def normalized_labels(self) -> np.ndarray:
        """Return contiguous integer group IDs in ``[0, G-1]``."""
        mapping: dict[int, int] = {}
        out = np.empty(len(self.parent), dtype=np.int64)
        for idx in range(len(self.parent)):
            root = self.find(idx)
            if root not in mapping:
                mapping[root] = len(mapping)
            out[idx] = mapping[root]
        return out


def compute_dhash64(x: np.ndarray) -> np.ndarray:
    """Compute a 64-bit horizontal difference hash (``uint64``) per ``(N, C, H, W)`` image."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D array (N, C, H, W) for compute_dhash64, got {x.shape}")
    n, _, h, w = x.shape
    gray = x.mean(axis=1, dtype=np.float32)  # (N, H, W)

    h_edges = np.linspace(0, h, 9, dtype=np.int64)
    w_edges = np.linspace(0, w, 10, dtype=np.int64)
    small_h = np.stack(
        [gray[:, h_edges[i] : max(h_edges[i] + 1, h_edges[i + 1]), :].mean(axis=1) for i in range(8)],
        axis=1,
    )  # (N, 8, W)
    small = np.stack(
        [
            small_h[:, :, w_edges[j] : max(w_edges[j] + 1, w_edges[j + 1])].mean(axis=2)
            for j in range(9)
        ],
        axis=2,
    )  # (N, 8, 9)

    bits = (small[:, :, 1:] > small[:, :, :-1]).reshape(n, 64)
    weights = (np.uint64(1) << np.arange(64, dtype=np.uint64)).reshape(1, 64)
    return np.bitwise_or.reduce(np.where(bits, weights, np.uint64(0)), axis=1)


def detect_vision_duplicates(
    x: np.ndarray,
    *,
    max_hamming: int = 2,
) -> dict[str, Any]:
    """Detect exact (SHA-256) and perceptual near-duplicates (64-bit dHash) in ``(N, C, H, W)``.

    Uses exact-recall multi-band LSH over unique 64-bit dHash representatives so every
    pair within Hamming distance ``<= max_hamming`` is grouped into the same connected
    component without quadratic scanning.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected 4D image tensor (N, C, H, W), got {x.shape}")
    if max_hamming < 0 or max_hamming > 7:
        raise ValueError(f"max_hamming must be in [0, 7], got {max_hamming}")

    n = int(x.shape[0])
    uf = _UnionFind(n)

    # 1. Exact pixel-hash grouping (quantize float32 [0, 1] cleanly to uint8 for stable hashes)
    if np.issubdtype(x.dtype, np.integer):
        x_u8 = np.ascontiguousarray(x, dtype=np.uint8)
    else:
        max_val = float(np.max(x)) if n > 0 else 1.0
        min_val = float(np.min(x)) if n > 0 else 0.0
        if min_val >= -1e-4 and max_val <= 1.0 + 1e-4:
            x_u8 = np.ascontiguousarray(np.clip(np.rint(x * 255.0), 0, 255), dtype=np.uint8)
        else:
            x_u8 = np.ascontiguousarray(x, dtype=np.float32)

    exact_buckets: dict[bytes, int] = {}
    exact_dup_samples = 0
    exact_groups_seen: set[int] = set()
    for idx in range(n):
        digest = hashlib.sha256(x_u8[idx].tobytes()).digest()
        first = exact_buckets.get(digest)
        if first is None:
            exact_buckets[digest] = idx
        else:
            uf.union(first, idx)
            exact_dup_samples += 1
            exact_groups_seen.add(first)

    # 2. Perceptual near-duplicate grouping on unique dHash64 representatives
    dhashes = compute_dhash64(x)
    dhash_rep: dict[int, int] = {}
    unique_hashes: list[int] = []
    unique_reps: list[int] = []
    for idx in range(n):
        hv = int(dhashes[idx])
        rep = dhash_rep.get(hv)
        if rep is None:
            dhash_rep[hv] = idx
            unique_hashes.append(hv)
            unique_reps.append(idx)
        else:
            uf.union(rep, idx)

    if max_hamming > 0 and len(unique_hashes) > 1:
        num_bands = 4 if max_hamming <= 3 else 8
        band_bits = 64 // num_bands
        band_mask = (1 << band_bits) - 1
        for band in range(num_bands):
            shift = band * band_bits
            buckets: dict[int, list[int]] = {}
            for u_idx, hv in enumerate(unique_hashes):
                key = (hv >> shift) & band_mask
                buckets.setdefault(key, []).append(u_idx)
            for members in buckets.values():
                if len(members) < 2:
                    continue
                for i_pos, u_a in enumerate(members):
                    ha = unique_hashes[u_a]
                    rep_a = unique_reps[u_a]
                    for u_b in members[i_pos + 1 :]:
                        if (ha ^ unique_hashes[u_b]).bit_count() <= max_hamming:
                            uf.union(rep_a, unique_reps[u_b])

    group_ids = uf.normalized_labels()
    counts = np.bincount(group_ids)
    multi_groups = int(np.sum(counts > 1))
    dup_total_members = int(np.sum(counts[counts > 1] - 1))

    return {
        "group_ids": group_ids,
        "total_samples": n,
        "unique_groups": int(len(counts)),
        "exact_duplicate_groups": len(exact_groups_seen),
        "exact_duplicate_samples": exact_dup_samples,
        "near_or_exact_duplicate_groups": multi_groups,
        "near_or_exact_duplicate_extra_samples": dup_total_members,
        "max_hamming": int(max_hamming),
    }


def _quantize_lat_lon_groups(
    lats: np.ndarray,
    lons: np.ndarray,
    grid_deg: float,
) -> np.ndarray:
    """Assign spatial grid-cell group IDs from latitude/longitude coordinates."""
    if not (np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))):
        raise ValueError("Geographic latitude/longitude metadata contains non-finite values.")
    if grid_deg <= 0.0:
        raise ValueError(f"geo_grid_deg must be > 0.0, got {grid_deg}")
    if lats.ndim != 1 or lats.shape != lons.shape or np.any(abs(lats)>90) or np.any(abs(lons)>180):
        raise ValueError("Invalid geographic coordinates")
    lat_cell = np.floor(lats / float(grid_deg)).astype(np.int64)
    lon_cell = np.floor(lons / float(grid_deg)).astype(np.int64)
    cell_map: dict[tuple[int, int], int] = {}
    out = np.empty(len(lats), dtype=np.int64)
    for idx, pair in enumerate(zip(lat_cell.tolist(), lon_cell.tolist())):
        if pair not in cell_map:
            cell_map[pair] = len(cell_map)
        out[idx] = cell_map[pair]
    return out


def _encode_group_array(raw_values: Sequence[Any]) -> np.ndarray:
    """Map arbitrary hashable group identifiers to contiguous integers ``[0, G-1]``."""
    mapping: dict[Any, int] = {}
    out = np.empty(len(raw_values), dtype=np.int64)
    for idx, val in enumerate(raw_values):
        key = val.item() if hasattr(val, "item") else val
        if key is None or not str(key).strip() or (isinstance(key, float) and not np.isfinite(key)):
            raise ValueError(f"Empty geographic group identifier at sample index {idx}.")
        if key not in mapping:
            mapping[key] = len(mapping)
        out[idx] = mapping[key]
    return out


def _footprint_groups(payload, dataset_path, n):
    """Union touching or nearby axis-aligned patch bounds in one WGS84 UTM zone."""
    from utils.artifacts import file_sha256

    if not Path(dataset_path).is_file() or file_sha256(Path(dataset_path)) != payload.get("dataset_sha256"):
        raise ValueError("Footprint order requires a matching dataset_sha256")
    crs = payload.get("epsg")
    gap = payload.get("separation_m")
    boxes = np.asarray(payload["footprints_m"], dtype=float)
    if (type(crs) is not int or crs//100 not in (326,327) or not 1 <= crs%100 <= 60
            or type(gap) not in (int,float) or not np.isfinite(gap) or gap < 0
            or boxes.shape != (n,4) or not np.isfinite(boxes).all()
            or np.any(boxes[:, :2] >= boxes[:, 2:])):
        raise ValueError("Invalid projected footprints, UTM EPSG or separation_m")
    uf = _UnionFind(n)
    active = []
    for i in np.argsort(boxes[:,0]).tolist():
        x, y, _, top = boxes[i]
        active = [j for j in active if boxes[j,2] + gap >= x]
        for j in active:
            dx = max(0, x-boxes[j,2])
            dy = max(0, y-boxes[j,3], boxes[j,1]-top)
            if np.hypot(dx,dy) <= gap:
                uf.union(i,j)
        active.append(i)
    groups = uf.normalized_labels()
    for key in ("tile_ids","region_ids","geo_groups"):
        if key in payload:
            if len(payload[key]) != n:
                raise ValueError("Unaligned geographic groups")
            groups = merge_group_labels(groups, _encode_group_array(payload[key]))
    count = int(len(np.unique(groups)))
    return groups, dict(geo_metadata_available=True, field="footprints_m", epsg=crs,
                        separation_m=gap, unique_geo_groups=count, dataset_sha256=payload["dataset_sha256"])


def load_vision_geo_groups(
    dataset_path: str | Path,
    num_samples: int,
    *,
    geo_metadata_path: str | Path | None = None,
    geo_grid_deg: float = 0.05,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Load verified geographic/spatial group IDs from sidecar CSV/JSON or NPZ metadata.

    Returns ``(group_ids, meta)`` when reliable spatial metadata covers every sample with
    at least 4 distinct spatial groups; otherwise returns ``(None, meta)`` with an explicit
    ``reason`` explaining why geographic splitting was unavailable.
    """
    if geo_metadata_path is not None:
        meta_p = Path(geo_metadata_path)
        if not meta_p.is_file():
            raise FileNotFoundError(f"Geographic metadata file not found: {meta_p}")
        suffix = meta_p.suffix.lower()
        if suffix == ".json":
            payload = json.loads(meta_p.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"Geographic metadata JSON must be an object: {meta_p}")
            if "footprints_m" in payload:
                return _footprint_groups(payload, dataset_path, num_samples)
            for g_key in ("geo_groups", "geo_group", "tile_ids", "tile_id", "region_ids", "region_id"):
                if g_key in payload:
                    vals = payload[g_key]
                    if len(vals) != num_samples:
                        raise ValueError(
                            f"Geographic metadata '{g_key}' length {len(vals)} != {num_samples}"
                        )
                    groups = _encode_group_array(vals)
                    return groups, {
                        "geo_metadata_available": True,
                        "source": str(meta_p),
                        "field": g_key,
                        "unique_geo_groups": int(len(np.unique(groups))),
                    }
            lat_key = next((k for k in ("lat", "latitude") if k in payload), None)
            lon_key = next((k for k in ("lon", "longitude") if k in payload), None)
            if lat_key and lon_key:
                lats = np.asarray(payload[lat_key], dtype=np.float64)
                lons = np.asarray(payload[lon_key], dtype=np.float64)
                if len(lats) != num_samples or len(lons) != num_samples:
                    raise ValueError("Geographic lat/lon lengths do not match dataset size.")
                groups = _quantize_lat_lon_groups(lats, lons, geo_grid_deg)
                return groups, {
                    "geo_metadata_available": True,
                    "source": str(meta_p),
                    "field": f"{lat_key},{lon_key}@{geo_grid_deg}deg",
                    "unique_geo_groups": int(len(np.unique(groups))),
                }
            raise ValueError(
                f"Geographic metadata JSON '{meta_p}' lacks group/tile/lat-lon keys."
            )
        if suffix == ".csv":
            with meta_p.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) != num_samples:
                raise ValueError(
                    f"Geographic metadata CSV row count {len(rows)} != dataset size {num_samples}"
                )
            cols = set(rows[0].keys()) if rows else set()
            for g_key in ("geo_group", "tile_id", "region_id", "utm_zone"):
                if g_key in cols:
                    groups = _encode_group_array([r[g_key].strip() for r in rows])
                    return groups, {
                        "geo_metadata_available": True,
                        "source": str(meta_p),
                        "field": g_key,
                        "unique_geo_groups": int(len(np.unique(groups))),
                    }
            lat_key = next((k for k in ("lat", "latitude") if k in cols), None)
            lon_key = next((k for k in ("lon", "longitude") if k in cols), None)
            if lat_key and lon_key:
                lats = np.asarray([float(r[lat_key]) for r in rows], dtype=np.float64)
                lons = np.asarray([float(r[lon_key]) for r in rows], dtype=np.float64)
                groups = _quantize_lat_lon_groups(lats, lons, geo_grid_deg)
                return groups, {
                    "geo_metadata_available": True,
                    "source": str(meta_p),
                    "field": f"{lat_key},{lon_key}@{geo_grid_deg}deg",
                    "unique_geo_groups": int(len(np.unique(groups))),
                }
            raise ValueError(
                f"Geographic metadata CSV '{meta_p}' lacks geo_group/tile_id/lat,lon columns."
            )
        raise ValueError(f"Unsupported geographic metadata format '{meta_p.suffix}'; use .csv or .json")

    ds_path = Path(dataset_path)
    if ds_path.is_file() and ds_path.suffix.lower() == ".npz":
        with np.load(ds_path, allow_pickle=False) as archive:
            for g_key in ("geo_groups", "geo_group", "tile_ids", "tile_id", "region_ids", "utm_zone"):
                if g_key in archive:
                    arr = archive[g_key].reshape(-1)
                    if len(arr) != num_samples:
                        raise ValueError(
                            f"NPZ geographic array '{g_key}' length {len(arr)} != {num_samples}"
                        )
                    groups = _encode_group_array(arr.tolist())
                    return groups, {
                        "geo_metadata_available": True,
                        "source": str(ds_path),
                        "field": g_key,
                        "unique_geo_groups": int(len(np.unique(groups))),
                    }
            lat_key = next((k for k in ("lat", "latitude") if k in archive), None)
            lon_key = next((k for k in ("lon", "longitude") if k in archive), None)
            if lat_key and lon_key:
                lats = np.asarray(archive[lat_key], dtype=np.float64).reshape(-1)
                lons = np.asarray(archive[lon_key], dtype=np.float64).reshape(-1)
                if len(lats) != num_samples or len(lons) != num_samples:
                    raise ValueError("NPZ lat/lon lengths do not match dataset size.")
                groups = _quantize_lat_lon_groups(lats, lons, geo_grid_deg)
                return groups, {
                    "geo_metadata_available": True,
                    "source": str(ds_path),
                    "field": f"{lat_key},{lon_key}@{geo_grid_deg}deg",
                    "unique_geo_groups": int(len(np.unique(groups))),
                }

    return None, {
        "geo_metadata_available": False,
        "source": str(ds_path),
        "reason": (
            "No spatial/GeoTIFF coordinate or tile metadata found in dataset or "
            "data.geo_metadata_path (standard EuroSAT_RGB.zip JPEG patches omit CRS/coordinates)."
        ),
    }


def merge_group_labels(group_a: np.ndarray, group_b: np.ndarray) -> np.ndarray:
    """Merge two integer group labelings via Union-Find so linked samples stay together."""
    if group_a.shape != group_b.shape or group_a.ndim != 1:
        raise ValueError(f"Group label arrays must be 1D with equal shape; got {group_a.shape} vs {group_b.shape}")
    n = int(group_a.shape[0])
    uf = _UnionFind(n)
    for arr in (group_a, group_b):
        first_seen: dict[int, int] = {}
        for idx, g in enumerate(arr.tolist()):
            prev = first_seen.get(g)
            if prev is None:
                first_seen[g] = idx
            else:
                uf.union(prev, idx)
    return uf.normalized_labels()


def group_stratified_vision_split(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    split_counts: dict[str, int] | None = None,
    split_ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, np.ndarray]]:
    """Partition ``(N, C, H, W)`` images keeping every group intact across all four splits."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D image tensor (N, C, H, W), got shape {x.shape}")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"Labels shape {y.shape} incompatible with images shape {x.shape}")
    if groups.ndim != 1 or groups.shape[0] != x.shape[0]:
        raise ValueError(f"Groups shape {groups.shape} incompatible with images shape {x.shape}")

    split_order = ("train", "val", "calibration", "test")
    if split_counts is not None:
        weights = np.asarray([float(split_counts[k]) for k in split_order], dtype=np.float64)
    elif split_ratios is not None:
        weights = np.asarray([float(split_ratios[k]) for k in split_order], dtype=np.float64)
    else:
        weights = np.asarray([0.70, 0.10, 0.05, 0.15], dtype=np.float64)
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("All split weights/counts must be positive.")
    if split_counts is not None and (split_ratios is not None or not np.all(weights == weights.astype(int))):
        raise ValueError("Specify integer split counts or ratios, not both")
    proportions = weights / weights.sum()

    unique_classes = sorted(int(c) for c in np.unique(y).tolist())
    num_classes = max(unique_classes) + 1
    unique_groups = np.unique(groups)
    if len(unique_groups) < len(split_order):
        raise ValueError(
            f"Need at least {len(split_order)} distinct groups for group-stratified splitting, "
            f"got {len(unique_groups)}"
        )

    # Fast path when every sample is a singleton group (no duplicates & no multi-sample geo groups)
    if len(unique_groups) == len(groups):
        keyed = stratified_vision_split(
            np.arange(len(y)).reshape(-1, 1, 1, 1), y,
            split_counts=split_counts, split_ratios=split_ratios, seed=seed,
        )
        indices = {k: v[0].ravel() for k, v in keyed.items()}
        return ({k: (x[idx], y[idx]) for k, idx in indices.items()},
                {k: groups[idx] for k, idx in indices.items()})

    # Group indices and class histograms
    group_to_indices: dict[int, list[int]] = {}
    for idx, g in enumerate(groups.tolist()):
        group_to_indices.setdefault(int(g), []).append(idx)

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    tie_noise = {int(g): float(rng.random()) for g in group_to_indices}
    ordered_groups = sorted(
        group_to_indices.keys(),
        key=lambda g: (-len(group_to_indices[g]), tie_noise[g]),
    )

    # Match the singleton contract. Select an exact total of whole groups.
    # Bit j means that a subset of the groups processed so far contains j samples.
    cap = min(len(y), int(weights.sum())) if split_counts else len(y)
    if cap < len(y):
        reachable = 1
        parent = {}
        mask = (1 << (cap + 1)) - 1
        for g in rng.permutation(ordered_groups):
            size = len(group_to_indices[g])
            new = ((reachable << size) & mask) & ~reachable
            reachable |= new
            while new:
                low = new & -new
                parent[low.bit_length() - 1] = int(g)
                new ^= low
            if cap in parent:
                break
        if cap not in parent:
            raise ValueError("Requested split total cannot preserve whole groups")
        remaining, selected = cap, set()
        while remaining:
            g = parent[remaining]
            selected.add(g)
            remaining -= len(group_to_indices[g])
        ordered_groups = [g for g in ordered_groups if g in selected]
        if len(ordered_groups) < 4:
            raise ValueError("Requested split total needs four independent groups")
    used = [i for g in ordered_groups for i in group_to_indices[g]]
    total_class_counts = np.bincount(y[used], minlength=num_classes).astype(np.float64)
    target_totals = proportions * float(cap)
    target_class_matrix = np.outer(proportions, total_class_counts)  # (4, K)
    total_denoms = np.maximum(target_totals, 1.0)
    class_denoms = np.maximum(target_class_matrix, 1.0)

    assigned_totals = np.zeros(len(split_order), dtype=np.float64)
    assigned_class_matrix = np.zeros((len(split_order), num_classes), dtype=np.float64)
    split_indices: dict[str, list[int]] = {s: [] for s in split_order}
    split_group_ids: dict[str, list[int]] = {s: [] for s in split_order}

    for g in ordered_groups:
        idxs = group_to_indices[g]
        g_size = float(len(idxs))
        g_cls = np.bincount(y[idxs], minlength=num_classes).astype(np.float64)

        # Ensure every split receives at least one group first when empty splits remain
        empty_splits = [s_i for s_i in range(len(split_order)) if assigned_totals[s_i] == 0]
        candidates = empty_splits if empty_splits else list(range(len(split_order)))

        best_split = candidates[0]
        best_score = float("inf")
        for s_i in candidates:
            # Compare changes in error so larger targets aren't penalized for their size.
            total_diff = assigned_totals[s_i] - target_totals[s_i]
            old_tot_err = total_diff**2 / total_denoms[s_i]
            new_tot_err = (total_diff + g_size) ** 2 / total_denoms[s_i]
            delta_tot = new_tot_err - old_tot_err

            class_diff = assigned_class_matrix[s_i] - target_class_matrix[s_i]
            old_cls_err = np.sum(np.square(class_diff) / class_denoms[s_i])
            new_cls_err = np.sum(np.square(class_diff + g_cls) / class_denoms[s_i])
            delta_cls = new_cls_err - old_cls_err
            score = float(delta_cls + 2.0 * delta_tot)
            if score < best_score:
                best_score = score
                best_split = s_i

        s_name = split_order[best_split]
        split_indices[s_name].extend(idxs)
        split_group_ids[s_name].extend([g] * len(idxs))
        assigned_totals[best_split] += g_size
        assigned_class_matrix[best_split] += g_cls

    splits = {}
    group_splits = {}
    for split_name in split_order:
        idx_arr = np.asarray(split_indices[split_name], dtype=np.int64)
        grp_arr = np.asarray(split_group_ids[split_name], dtype=np.int64)
        if idx_arr.size == 0:
            raise ValueError(f"Group-stratified split '{split_name}' ended up empty.")
        split_rng = np.random.Generator(
            np.random.PCG64(int(seed) + VISION_SPLIT_SEED_OFFSETS[split_name])
        )
        perm = split_rng.permutation(len(idx_arr))
        idx_perm = idx_arr[perm]
        splits[split_name] = (
            np.ascontiguousarray(x[idx_perm]),
            np.ascontiguousarray(y[idx_perm]),
        )
        group_splits[split_name] = grp_arr[perm]

    # Verify zero group overlap across all pairs of splits
    for i, name_a in enumerate(split_order):
        set_a = set(group_splits[name_a].tolist())
        for name_b in split_order[i + 1 :]:
            overlap = set_a & set(group_splits[name_b].tolist())
            if overlap:
                raise ValueError(
                    f"Group leakage detected between '{name_a}' and '{name_b}': {len(overlap)} shared groups."
                )

    return splits, group_splits


def build_vision_dataloaders(cfg: dict[str, Any]) -> VisionDataBundle:
    """Build deterministic ``train``, ``val``, ``calibration``, and ``test`` DataLoaders."""
    seed = int(cfg["dataset"].get("split_seed", cfg["experiment"]["seed"]))
    order_seed = int(cfg["experiment"].get("order_seed", cfg["experiment"]["seed"]))
    data_cfg = cfg.get("data", {})
    source = str(data_cfg.get("source", "synthetic")).lower()
    ds_cfg = cfg["dataset"]
    num_channels = int(ds_cfg["num_channels"])
    image_size = int(ds_cfg["image_size"])
    splits_cfg: dict[str, int] = ds_cfg["splits"]
    normalize = bool(ds_cfg.get("normalize", True))
    split_policy = str(ds_cfg.get("split_policy", "stratified")).lower()
    near_dup_hamming = int(ds_cfg.get("near_duplicate_hamming", 2))
    geo_grid_deg = float(ds_cfg.get("geo_grid_deg", 0.05))
    geo_metadata_path = data_cfg.get("geo_metadata_path")

    dl_cfg = ds_cfg.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 64))
    num_workers = int(dl_cfg.get("num_workers", 0))

    from utils.config import validate_real_profile
    validate_real_profile(cfg)
    indices_by_split = {}
    split_audit: dict[str, Any]
    if source == "file":
        dataset_path = data_cfg.get("dataset_path")
        if not dataset_path:
            raise ValueError("data.dataset_path must be specified when data.source is 'file'")
        expected_names = ds_cfg.get("class_names")
        loader = RealVisionDatasetLoader(
            dataset_path=dataset_path,
            num_channels=num_channels,
            image_size=image_size,
            class_names=expected_names,
        )
        x_all, y_all, loaded_names = loader.load()
        if expected_names is not None and tuple(expected_names) != loaded_names:
            raise ValueError("Dataset class_names do not match the configured label order")
        class_names = loaded_names
        split_counts = {k: int(splits_cfg[k]) for k in ("train", "val", "calibration", "test")}

        if (len(x_all) != len(y_all) or not np.isfinite(x_all).all()
                or x_all.min() < 0 or x_all.max() > 1
                or set(y_all) != set(range(len(class_names)))):
            raise ValueError("Invalid image scale, labels or missing classes")
        if ds_cfg["type"] == "eurosat" and (len(y_all) == 27000 or sum(split_counts.values()) == 27000):
            if len(y_all) != 27000 or split_counts != dict(train=18900,val=2700,calibration=1350,test=4050):
                raise ValueError("Unexpected EuroSAT dataset size or split targets")
        if split_policy in {"stratified", "geographic_or_deduplicated", "geographic_strict"}:
            dup_info = detect_vision_duplicates(x_all, max_hamming=near_dup_hamming)
            dup_groups = dup_info["group_ids"]
            geo_groups, geo_info = load_vision_geo_groups(
                dataset_path,
                num_samples=len(y_all),
                geo_metadata_path=geo_metadata_path,
                geo_grid_deg=geo_grid_deg,
            )
            merged_groups = merge_group_labels(dup_groups, geo_groups) if geo_groups is not None else dup_groups
            if geo_groups is not None and len(np.unique(merged_groups)) >= 4:
                geo_split_status = "geographic_group"
            else:
                if geo_groups is not None:
                    geo_info["reason"] = "fewer than four independent groups after duplicate union"
                if split_policy == "geographic_strict":
                    raise ValueError(
                        "dataset.split_policy='geographic_strict' requires reliable spatial metadata "
                        f"with >= 4 geographic groups: {geo_info.get('reason', 'insufficient groups')}"
                    )
                if split_policy == "geographic_or_deduplicated":
                    logger.warning(
                        "[VisionDataset] Geographic metadata unavailable (%s); falling back to "
                        "exact+dHash deduplicated group-stratified split.",
                        geo_info.get("reason", "no metadata"),
                    )
                merged_groups = dup_groups
                geo_split_status = "deduplicated_stratified_fallback"

            indexed, group_splits = group_stratified_vision_split(
                np.arange(len(y_all)).reshape(-1, 1, 1, 1),
                y_all,
                groups=merged_groups,
                split_counts=split_counts,
                seed=seed,
            )
            indices_by_split = {k: pair[0].ravel() for k,pair in indexed.items()}
            raw_splits = {k:(x_all[idx], y_all[idx]) for k,idx in indices_by_split.items()}
            if len(y_all) == 27000 and any(len(np.unique(y)) != len(class_names) for _, y in raw_splits.values()):
                raise ValueError("Missing class coverage in EuroSAT partition")
            split_audit = {
                "split_policy": split_policy,
                "geographic_independence": "unverified",
                "classes_per_split": {k: np.unique(y).tolist() for k, (_,y) in raw_splits.items()},
                "geo_metadata_available": bool(geo_info.get("geo_metadata_available", False)),
                "geo_split_status": geo_split_status,
                "geo_metadata": geo_info,
                "footprint_separation": "verified" if geo_split_status == "geographic_group" and geo_info.get("field") == "footprints_m" else "unavailable",
                "exact_duplicate_groups": int(dup_info["exact_duplicate_groups"]),
                "exact_duplicate_samples": int(dup_info["exact_duplicate_samples"]),
                "near_or_exact_duplicate_groups": int(dup_info["near_or_exact_duplicate_groups"]),
                "near_or_exact_duplicate_extra_samples": int(
                    dup_info["near_or_exact_duplicate_extra_samples"]
                ),
                "near_duplicate_hamming": near_dup_hamming,
                "cross_split_group_overlaps": 0,
                "unique_groups_per_split": {
                    k: int(len(np.unique(v))) for k, v in group_splits.items()
                },
                "standardizer_fit_split": "train" if normalize else None,
                "samples_per_split": {k: int(len(v[1])) for k, v in raw_splits.items()},
            }
        else:
            raise ValueError(
                f"Unsupported vision dataset.split_policy '{split_policy}'; expected "
                "'stratified', 'geographic_or_deduplicated', or 'geographic_strict'"
            )
        del x_all, y_all
    elif source == "synthetic":
        class_names = tuple(ds_cfg.get("class_names", DEFAULT_VISION_CLASS_NAMES))
        generator = SyntheticVisionGenerator(
            num_channels=num_channels,
            image_size=image_size,
            class_names=class_names,
            noise_cfg=ds_cfg.get("noise"),
        )
        raw_splits = {}
        for split_name in ("train", "val", "calibration", "test"):
            split_seed = seed + VISION_SPLIT_SEED_OFFSETS[split_name]
            raw_splits[split_name] = generator.generate_split(
                num_samples=int(splits_cfg[split_name]),
                seed=split_seed,
            )
        split_audit = {
            "split_policy": "synthetic_independent_seeds",
            "geo_metadata_available": False,
            "geo_split_status": "synthetic",
            "standardizer_fit_split": "train" if normalize else None,
            "samples_per_split": {k: int(len(v[1])) for k, v in raw_splits.items()},
        }
    else:
        raise ValueError(f"Unsupported data.source '{source}'; expected 'synthetic' or 'file'.")

    # Fit per-channel normalization strictly on the training split (zero data leakage)
    standardizer = (
        ImageChannelStandardizer.fit(raw_splits["train"][0]) if normalize else None
    )

    datasets: dict[str, VisionTensorDataset] = {}
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]] = {}
    for split_name, (x_arr, y_arr) in raw_splits.items():
        dataset = VisionTensorDataset(x_arr, y_arr, standardizer=standardizer)
        dataset.source_indices = indices_by_split.get(split_name, np.arange(len(dataset)))
        datasets[split_name] = dataset
        is_train = split_name == "train"
        split_seed = order_seed + VISION_SPLIT_SEED_OFFSETS[split_name]
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            generator=make_torch_generator(split_seed) if is_train else None,
            worker_init_fn=make_worker_init_fn(split_seed) if num_workers > 0 else None,
            drop_last=False,
        )

    return VisionDataBundle(
        datasets=datasets,
        loaders=loaders,
        standardizer=standardizer,
        class_names=class_names,
        input_shape=(1, num_channels, image_size, image_size),
        split_audit=split_audit,
    )
