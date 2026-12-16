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

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from utils.reproducibility import make_torch_generator, make_worker_init_fn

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
    """Container holding 2D vision Datasets, DataLoaders, and standardizer."""

    datasets: dict[str, VisionTensorDataset]
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]
    standardizer: ImageChannelStandardizer | None
    class_names: tuple[str, ...]
    input_shape: tuple[int, int, int, int]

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

    dl_cfg = ds_cfg.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 64))
    num_workers = int(dl_cfg.get("num_workers", 0))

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
        raw_splits = stratified_vision_split(
            x_all,
            y_all,
            split_counts={k: int(splits_cfg[k]) for k in ("train", "val", "calibration", "test")},
            seed=seed,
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
    )
