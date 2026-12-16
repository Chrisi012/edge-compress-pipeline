"""Synthetic 6-axis IMU dataset generator and swappable PyTorch DataLoaders.

Tensor Conventions:
    - Window tensor shape: ``(B, C, T)`` where ``B`` is batch size, ``C = 6``
      sensor channels ordered ``[ax, ay, az, gx, gy, gz]`` (accelerometer in ``g``,
      gyroscope in ``deg/s``), and ``T = 128`` temporal samples (~1.28 s at 100 Hz).
    - Target label tensor shape: ``(B,)`` int64 class indices in ``[0, K-1]``.

Quantization Design Note:
    Real MEMS IMUs experience rare, high-amplitude transient spikes (mechanical
    shocks/glitches) that are independent of the underlying motion class. Injecting
    class-independent transient impulses forces naive ``MinMax`` PTQ observers to
    stretch the affine quantization scale
    ``S = (r_max - r_min) / (q_max - q_min)``, wasting INT8 resolution on empty
    dynamic range, whereas ``Histogram`` / ``Percentile`` observers clip outliers.
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from utils.reproducibility import make_torch_generator, make_worker_init_fn

CHANNEL_NAMES: tuple[str, ...] = ("ax", "ay", "az", "gx", "gy", "gz")
DEFAULT_CLASS_NAMES: tuple[str, ...] = (
    "idle",
    "walk",
    "run",
    "tap_shake",
    "circular_gesture",
)
SPLIT_SEED_OFFSETS: dict[str, int] = {
    "train": 0,
    "val": 10_000,
    "calibration": 20_000,
    "test": 30_000,
}


@dataclass
class ChannelStandardizer:
    """Per-channel z-score standardizer fit strictly on the training split.

    For channel ``c`` over training windows ``X_train`` of shape ``(N, C, T)``:
        ``mu_c = mean(X_train[:, c, :])``
        ``sigma_c = max(std(X_train[:, c, :]), eps)``
        ``X_norm[:, c, :] = (X[:, c, :] - mu_c) / sigma_c``

    Stored as shape ``(C, 1)`` so arrays broadcast cleanly over both ``(N, C, T)``
    batches and individual ``(C, T)`` windows.
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-6) -> ChannelStandardizer:
        """Compute per-channel mean and clamped standard deviation from ``(N, C, T)``."""
        if x.ndim != 3:
            raise ValueError(f"Expected (N, C, T) array for fit(), got shape {x.shape}")
        mean = x.mean(axis=(0, 2)).astype(np.float32).reshape(-1, 1)
        std = np.maximum(x.std(axis=(0, 2)), eps).astype(np.float32).reshape(-1, 1)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Apply fitted z-score standardization to ``(N, C, T)`` or ``(C, T)`` arrays."""
        if x.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D array for transform(), got shape {x.shape}")
        return ((x - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize statistics to JSON-friendly lists."""
        return {
            "mean": [float(v) for v in self.mean.reshape(-1)],
            "std": [float(v) for v in self.std.reshape(-1)],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ChannelStandardizer:
        """Reconstruct a ``ChannelStandardizer`` from serialized dictionary stats."""
        mean = np.asarray(payload["mean"], dtype=np.float32).reshape(-1, 1)
        std = np.asarray(payload["std"], dtype=np.float32).reshape(-1, 1)
        return cls(mean=mean, std=std)


class IMUWindowDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping windowed multi-axis IMU time series ``(N, C, T)``.

    Designed so synthetic data can be swapped directly for recorded sensor logs
    using :meth:`from_numpy` or :meth:`from_csv`.
    """

    def __init__(
        self,
        features: np.ndarray | torch.Tensor,
        labels: np.ndarray | torch.Tensor,
        standardizer: ChannelStandardizer | None = None,
    ) -> None:
        """Initialize the windowed IMU dataset.

        Args:
            features: Sensor windows of shape ``(N, C, T)``.
            labels: Integer class labels of shape ``(N,)``.
            standardizer: Optional pre-fitted ``ChannelStandardizer`` applied to
                features before converting to ``torch.float32``.
        """
        x_np = (
            features.detach().cpu().numpy()
            if isinstance(features, torch.Tensor)
            else np.asarray(features)
        ).astype(np.float32)
        y_np = (
            labels.detach().cpu().numpy()
            if isinstance(labels, torch.Tensor)
            else np.asarray(labels)
        ).astype(np.int64)

        if x_np.ndim != 3:
            raise ValueError(f"Expected features shape (N, C, T), got {x_np.shape}")
        if y_np.ndim != 1 or y_np.shape[0] != x_np.shape[0]:
            raise ValueError(
                f"Labels shape {y_np.shape} incompatible with features shape {x_np.shape}"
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
        standardizer: ChannelStandardizer | None = None,
    ) -> IMUWindowDataset:
        """Create an ``IMUWindowDataset`` directly from ``(N, C, T)`` NumPy arrays."""
        return cls(features=x, labels=y, standardizer=standardizer)

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        window_length: int = 128,
        stride: int = 64,
        feature_cols: Sequence[str] = CHANNEL_NAMES,
        label_col: str = "label",
        label_map: dict[str, int] | None = None,
        standardizer: ChannelStandardizer | None = None,
    ) -> IMUWindowDataset:
        """Slice a continuous CSV sensor recording into ``(N, C, T)`` windows.

        Args:
            csv_path: Path to CSV file with header columns for channels and label.
            window_length: Temporal window length ``T``.
            stride: Step size between consecutive sliding windows.
            feature_cols: Ordered channel column names (default 6-axis IMU).
            label_col: Column containing integer or mapped string class labels.
            label_map: Optional mapping from string class names to integer IDs.
            standardizer: Optional pre-fitted ``ChannelStandardizer``.

        Returns:
            ``IMUWindowDataset`` containing windowed tensors of shape ``(N, C, T)``.
        """
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")
        if window_length <= 0 or stride <= 0:
            raise ValueError("window_length and stride must be positive integers")

        rows: list[list[float]] = []
        raw_labels: list[int] = []
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file has no header row: {path}")
            missing = [c for c in (*feature_cols, label_col) if c not in reader.fieldnames]
            if missing:
                raise ValueError(f"CSV missing required columns {missing}: {path}")
            for row in reader:
                rows.append([float(row[col]) for col in feature_cols])
                raw_val = row[label_col].strip()
                if label_map is not None and raw_val in label_map:
                    raw_labels.append(int(label_map[raw_val]))
                else:
                    raw_labels.append(int(raw_val))

        num_rows = len(rows)
        if num_rows < window_length:
            raise ValueError(
                f"CSV contains {num_rows} rows, fewer than window_length={window_length}"
            )

        data = np.asarray(rows, dtype=np.float32)  # (L, C)
        labels_arr = np.asarray(raw_labels, dtype=np.int64)  # (L,)

        windows: list[np.ndarray] = []
        win_labels: list[int] = []
        for start in range(0, num_rows - window_length + 1, stride):
            end = start + window_length
            # Transpose (T, C) -> (C, T) to match Conv1d input layout
            windows.append(data[start:end].T)
            win_labels.append(int(np.bincount(labels_arr[start:end]).argmax()))

        x_arr = np.stack(windows, axis=0)
        y_arr = np.asarray(win_labels, dtype=np.int64)
        return cls(features=x_arr, labels=y_arr, standardizer=standardizer)


class SyntheticIMUGenerator:
    """Deterministic generator for 6-axis IMU gesture & locomotion windows.

    Synthesizes 5 distinct motion regimes across ``(ax, ay, az, gx, gy, gz)``:
        0. ``idle``: stationary randomly oriented gravity vector + micro-tremor.
        1. ``walk``: 1.5-2.3 Hz periodic gait cycle + 2nd harmonic + gyro swing.
        2. ``run``: 2.6-4.0 Hz high-impact stride + sharper harmonics + large gyro.
        3. ``tap_shake``: baseline with 1-3 short damped 7-15 Hz impact bursts.
        4. ``circular_gesture``: quadrature sin/cos planar accel + sustained rotation.

    All classes share identical per-window MEMS bias drift distributions,
    additive Gaussian noise, and class-independent transient spike injection.
    """

    def __init__(
        self,
        num_channels: int = 6,
        window_length: int = 128,
        sample_rate_hz: float = 100.0,
        class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
        noise_cfg: dict[str, Any] | None = None,
    ) -> None:
        if num_channels != 6:
            raise ValueError(f"SyntheticIMUGenerator expects 6 channels, got {num_channels}")
        if len(class_names) != 5:
            raise ValueError(f"SyntheticIMUGenerator expects 5 classes, got {len(class_names)}")

        self.num_channels = num_channels
        self.window_length = window_length
        self.sample_rate_hz = float(sample_rate_hz)
        self.class_names = tuple(class_names)

        cfg = noise_cfg or {}
        self.accel_noise_std = float(cfg.get("accel_noise_std", 0.08))
        self.gyro_noise_std = float(cfg.get("gyro_noise_std", 4.0))
        self.bias_drift_std = float(cfg.get("bias_drift_std", 0.05))
        self.spike_prob = float(cfg.get("spike_prob", 0.15))
        self.spike_amplitude_accel = float(cfg.get("spike_amplitude_accel", 6.5))
        self.spike_amplitude_gyro = float(cfg.get("spike_amplitude_gyro", 220.0))
        self.max_spikes_per_window = int(cfg.get("max_spikes_per_window", 3))

    def _synthesize_window(
        self,
        class_id: int,
        t: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Synthesize one clean ``(6, T)`` window before MEMS noise and spikes."""
        signal = np.zeros((self.num_channels, self.window_length), dtype=np.float32)
        phase = float(rng.uniform(0.0, 2.0 * np.pi))

        # Random slight sensor tilt around vertical gravity reference (0, 0, 1g)
        tilt_x = float(rng.normal(0.0, 0.12))
        tilt_y = float(rng.normal(0.0, 0.12))
        gravity = np.array([tilt_x, tilt_y, 1.0], dtype=np.float32)
        gravity /= np.linalg.norm(gravity)

        if class_id == 0:
            # Idle: stationary arbitrary orientation + subtle physiological micro-tremor
            orient = rng.normal(size=3).astype(np.float32)
            norm = float(np.linalg.norm(orient))
            orient = orient / max(norm, 1e-6)
            signal[:3, :] = orient[:, None]
            tremor_freq = float(rng.uniform(0.3, 0.9))
            signal[:3, :] += 0.02 * np.sin(2.0 * np.pi * tremor_freq * t + phase)
            signal[3:, :] = rng.normal(0.0, 0.6, size=(3, self.window_length)).astype(
                np.float32
            )

        elif class_id == 1:
            # Walk: 1.5 - 2.3 Hz periodic cadence with 2nd harmonic vertical bounce
            freq = float(rng.uniform(1.5, 2.3))
            omega = 2.0 * np.pi * freq
            amp_v = float(rng.uniform(0.32, 0.55))
            amp_h = float(rng.uniform(0.18, 0.34))
            signal[0, :] = gravity[0] + amp_h * np.sin(omega * t + phase)
            signal[1, :] = gravity[1] + 0.8 * amp_h * np.cos(omega * t + phase)
            signal[2, :] = (
                gravity[2]
                + amp_v * np.sin(omega * t + phase)
                + 0.28 * amp_v * np.sin(2.0 * omega * t + 0.4)
            )
            gyro_amp = float(rng.uniform(28.0, 58.0))
            signal[3, :] = gyro_amp * np.cos(omega * t + phase)
            signal[4, :] = 0.7 * gyro_amp * np.sin(omega * t + phase + 0.5)
            signal[5, :] = 0.4 * gyro_amp * np.sin(omega * t + phase)

        elif class_id == 2:
            # Run: higher cadence (2.6 - 4.0 Hz), sharp heel-strike harmonics, strong gyro
            freq = float(rng.uniform(2.6, 4.0))
            omega = 2.0 * np.pi * freq
            amp_v = float(rng.uniform(0.85, 1.45))
            amp_h = float(rng.uniform(0.45, 0.85))
            signal[0, :] = gravity[0] + amp_h * np.sin(omega * t + phase)
            signal[1, :] = gravity[1] + amp_h * np.cos(omega * t + phase + 0.3)
            signal[2, :] = (
                gravity[2]
                + amp_v * np.sin(omega * t + phase)
                + 0.45 * amp_v * np.sin(2.0 * omega * t + phase)
                + 0.20 * amp_v * np.cos(3.0 * omega * t)
            )
            gyro_amp = float(rng.uniform(80.0, 150.0))
            signal[3, :] = gyro_amp * np.cos(omega * t + phase)
            signal[4, :] = 0.85 * gyro_amp * np.sin(omega * t + phase)
            signal[5, :] = 0.60 * gyro_amp * np.cos(2.0 * omega * t + phase)

        elif class_id == 3:
            # Tap / Shake: quiet baseline punctuated by 1-3 damped high-freq bursts
            signal[:3, :] = gravity[:, None]
            num_bursts = int(rng.integers(1, 4))
            margin = min(14, self.window_length // 5)
            for _ in range(num_bursts):
                center_idx = int(rng.integers(margin, self.window_length - margin))
                t_rel = np.maximum(0.0, t - t[center_idx])
                mask = (t >= t[center_idx]).astype(np.float32)
                decay = np.exp(-t_rel / float(rng.uniform(0.05, 0.11))) * mask
                burst_freq = float(rng.uniform(7.5, 14.5))
                osc = np.sin(2.0 * np.pi * burst_freq * t_rel) * decay
                amp_a = float(rng.uniform(0.9, 1.9))
                amp_g = float(rng.uniform(95.0, 185.0))
                ax_dir = rng.normal(size=3).astype(np.float32)
                ax_dir /= max(float(np.linalg.norm(ax_dir)), 1e-6)
                gy_dir = rng.normal(size=3).astype(np.float32)
                gy_dir /= max(float(np.linalg.norm(gy_dir)), 1e-6)
                signal[:3, :] += (amp_a * ax_dir)[:, None] * osc[None, :]
                signal[3:, :] += (amp_g * gy_dir)[:, None] * osc[None, :]

        elif class_id == 4:
            # Circular gesture: smooth quadrature planar acceleration + sustained yaw
            freq = float(rng.uniform(0.75, 1.55))
            omega = 2.0 * np.pi * freq
            radius_a = float(rng.uniform(0.45, 0.90))
            sign = float(rng.choice([-1.0, 1.0]))
            signal[0, :] = gravity[0] + radius_a * np.sin(omega * t + phase)
            signal[1, :] = gravity[1] + sign * radius_a * np.cos(omega * t + phase)
            signal[2, :] = gravity[2] + 0.15 * radius_a * np.sin(omega * t)
            yaw_rate = sign * float(rng.uniform(95.0, 195.0))
            signal[3, :] = 22.0 * np.sin(omega * t + phase)
            signal[4, :] = 22.0 * np.cos(omega * t + phase)
            signal[5, :] = yaw_rate * (0.75 + 0.25 * np.sin(0.5 * omega * t + phase))

        else:
            raise ValueError(f"Unsupported class_id={class_id}")

        return signal

    def _apply_mems_artifacts(
        self,
        window: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Add class-independent bias drift, Gaussian noise, and transient spikes."""
        out = window.copy()

        # Per-window MEMS bias offset
        if self.bias_drift_std > 0.0:
            accel_bias = rng.normal(0.0, self.bias_drift_std, size=(3, 1)).astype(np.float32)
            gyro_bias = rng.normal(0.0, self.bias_drift_std * 25.0, size=(3, 1)).astype(
                np.float32
            )
            out[:3, :] += accel_bias
            out[3:, :] += gyro_bias

        # Additive white Gaussian sensor noise
        if self.accel_noise_std > 0.0:
            out[:3, :] += rng.normal(
                0.0, self.accel_noise_std, size=(3, self.window_length)
            ).astype(np.float32)
        if self.gyro_noise_std > 0.0:
            out[3:, :] += rng.normal(
                0.0, self.gyro_noise_std, size=(3, self.window_length)
            ).astype(np.float32)

        # Class-independent 1-2 sample transient impulses (PTQ MinMax stress test)
        if self.spike_prob > 0.0 and self.max_spikes_per_window > 0:
            if float(rng.random()) < self.spike_prob:
                n_spikes = int(rng.integers(1, self.max_spikes_per_window + 1))
                for _ in range(n_spikes):
                    ch = int(rng.integers(0, self.num_channels))
                    t_idx = int(rng.integers(0, self.window_length))
                    sign = float(rng.choice([-1.0, 1.0]))
                    scale = float(rng.uniform(0.65, 1.0))
                    base_amp = (
                        self.spike_amplitude_accel if ch < 3 else self.spike_amplitude_gyro
                    )
                    amp = sign * scale * base_amp
                    out[ch, t_idx] += amp
                    if t_idx + 1 < self.window_length and float(rng.random()) < 0.4:
                        out[ch, t_idx + 1] += 0.5 * amp

        return out

    def generate_split(self, num_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Generate a balanced, deterministically shuffled ``(N, 6, T)`` dataset split.

        Args:
            num_samples: Total windows in the split.
            seed: Deterministic RNG seed unique to this split.

        Returns:
            Tuple ``(x, y)`` where ``x`` has shape ``(N, 6, T)`` float32 and
            ``y`` has shape ``(N,)`` int64.
        """
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")

        rng = np.random.Generator(np.random.PCG64(seed))
        t = (np.arange(self.window_length, dtype=np.float32) / self.sample_rate_hz)
        num_classes = len(self.class_names)

        base_count = num_samples // num_classes
        remainder = num_samples % num_classes
        labels_list: list[int] = []
        for cls_id in range(num_classes):
            count = base_count + (1 if cls_id < remainder else 0)
            labels_list.extend([cls_id] * count)

        x = np.empty((num_samples, self.num_channels, self.window_length), dtype=np.float32)
        y = np.asarray(labels_list, dtype=np.int64)
        perm = rng.permutation(num_samples)

        for idx, cls_id in enumerate(labels_list):
            clean = self._synthesize_window(cls_id, t, rng)
            x[idx] = self._apply_mems_artifacts(clean, rng)

        return x[perm], y[perm]


@dataclass
class IMUDataBundle:
    """Container holding split Datasets, DataLoaders, and normalization stats."""

    datasets: dict[str, IMUWindowDataset]
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]
    standardizer: ChannelStandardizer | None
    class_names: tuple[str, ...]
    input_shape: tuple[int, int, int]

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


def build_imu_dataloaders(cfg: dict[str, Any]) -> IMUDataBundle:
    """Build deterministic ``train``, ``val``, ``calibration``, and ``test`` DataLoaders.

    Args:
        cfg: Validated pipeline configuration dictionary.

    Returns:
        ``IMUDataBundle`` containing datasets, loaders, and train-fitted standardizer.
    """
    seed = int(cfg["experiment"]["seed"])
    ds_cfg = cfg["dataset"]
    num_channels = int(ds_cfg["num_channels"])
    window_length = int(ds_cfg["window_length"])
    sample_rate_hz = float(ds_cfg.get("sample_rate_hz", 100.0))
    class_names = tuple(ds_cfg.get("class_names", DEFAULT_CLASS_NAMES))
    splits_cfg: dict[str, int] = ds_cfg["splits"]
    normalize = bool(ds_cfg.get("normalize", True))

    dl_cfg = ds_cfg.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 64))
    num_workers = int(dl_cfg.get("num_workers", 0))

    generator = SyntheticIMUGenerator(
        num_channels=num_channels,
        window_length=window_length,
        sample_rate_hz=sample_rate_hz,
        class_names=class_names,
        noise_cfg=ds_cfg.get("noise"),
    )

    raw_splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split_name in ("train", "val", "calibration", "test"):
        split_seed = seed + SPLIT_SEED_OFFSETS[split_name]
        raw_splits[split_name] = generator.generate_split(
            num_samples=int(splits_cfg[split_name]),
            seed=split_seed,
        )

    # Fit channel statistics exclusively on train to avoid val/cal/test leakage
    standardizer = (
        ChannelStandardizer.fit(raw_splits["train"][0]) if normalize else None
    )

    datasets: dict[str, IMUWindowDataset] = {}
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]] = {}
    for split_name, (x_arr, y_arr) in raw_splits.items():
        dataset = IMUWindowDataset(x_arr, y_arr, standardizer=standardizer)
        datasets[split_name] = dataset
        is_train = split_name == "train"
        split_seed = seed + SPLIT_SEED_OFFSETS[split_name]
        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,
            num_workers=num_workers,
            generator=make_torch_generator(split_seed) if is_train else None,
            worker_init_fn=make_worker_init_fn(split_seed) if num_workers > 0 else None,
            drop_last=False,
        )

    return IMUDataBundle(
        datasets=datasets,
        loaders=loaders,
        standardizer=standardizer,
        class_names=class_names,
        input_shape=(1, num_channels, window_length),
    )
