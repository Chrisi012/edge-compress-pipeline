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
import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field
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
        subject_ids: np.ndarray | Sequence[Any] | None = None,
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
        subjects_np = None if subject_ids is None else np.asarray(subject_ids)
        if subjects_np is not None and (
            subjects_np.ndim != 1 or subjects_np.shape[0] != x_np.shape[0]
        ):
            raise ValueError(
                f"Subject IDs shape {subjects_np.shape} incompatible with "
                f"features shape {x_np.shape}"
            )

        if standardizer is not None:
            x_np = standardizer.transform(x_np)

        self.x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y_np, dtype=np.int64))
        self.subject_ids = subjects_np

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


def _validate_real_imu_arrays(
    features: np.ndarray,
    labels: np.ndarray,
    subject_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate and normalize the common windowed-array representation."""
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels)
    subjects = np.asarray(subject_ids)
    if x.ndim != 3 or x.shape[1] != len(CHANNEL_NAMES):
        raise ValueError(f"Expected features with shape (N, 6, T), got {x.shape}")
    if x.shape[0] == 0 or x.shape[2] == 0:
        raise ValueError("Real IMU dataset must contain at least one non-empty window")
    if y.ndim != 1 or y.shape[0] != x.shape[0]:
        raise ValueError(f"Labels shape {y.shape} incompatible with features shape {x.shape}")
    if subjects.ndim != 1 or subjects.shape[0] != x.shape[0]:
        raise ValueError(
            f"Subject IDs shape {subjects.shape} incompatible with features shape {x.shape}"
        )
    if not np.issubdtype(y.dtype, np.integer):
        if not np.issubdtype(y.dtype, np.number) or not np.all(np.isfinite(y)):
            raise ValueError("Real IMU labels must be finite integers")
        if not np.all(y == np.floor(y)):
            raise ValueError("Real IMU labels must be integers")
    if not np.all(np.isfinite(x)):
        raise ValueError("Real IMU features must contain only finite values")
    if np.issubdtype(subjects.dtype, np.number) and not np.all(
        np.isfinite(subjects)
    ):
        raise ValueError("Real IMU subject IDs must be finite")
    if any(value is None or str(value).strip() == "" for value in subjects):
        raise ValueError("Real IMU subject IDs must be present for every window")
    return x, y.astype(np.int64), subjects


def _load_npz_imu(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load windowed arrays from a NumPy archive with common key aliases."""
    with np.load(path, allow_pickle=False) as archive:
        aliases = {
            "features": ("x", "features", "X"),
            "labels": ("y", "labels", "Y"),
            "subjects": ("subject_ids", "subject_id", "subjects", "subject"),
        }
        selected: dict[str, np.ndarray] = {}
        for column, names in aliases.items():
            key = next((name for name in names if name in archive), None)
            if key is None:
                raise ValueError(
                    f"NumPy archive {path} must contain {column} "
                    f"(one of {', '.join(names)})"
                )
            selected[column] = archive[key]
    return _validate_real_imu_arrays(
        selected["features"], selected["labels"], selected["subjects"]
    )


def _uci_har_root(path: Path) -> Path:
    """Resolve a UCI HAR dataset root from the supplied directory."""
    candidates = (path, path / "UCI HAR Dataset")
    for candidate in candidates:
        if all(
            (candidate / split / f"subject_{split}.txt").is_file()
            for split in ("train", "test")
        ):
            return candidate
    raise ValueError(
        f"Could not find UCI HAR train/test subject files under dataset path: {path}"
    )


def _load_uci_har(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the six body acceleration/gyroscope channels from UCI HAR."""
    root = _uci_har_root(path)
    feature_names = tuple(
        f"body_{sensor}_{axis}"
        for sensor in ("acc", "gyro")
        for axis in ("x", "y", "z")
    )
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    subjects: list[np.ndarray] = []
    for split in ("train", "test"):
        split_dir = root / split
        signal_dir = split_dir / "Inertial Signals"
        channels = [
            np.loadtxt(signal_dir / f"{name}_{split}.txt", dtype=np.float32)
            for name in feature_names
        ]
        split_x = np.stack(channels, axis=1)
        split_y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64).reshape(-1)
        split_subjects = np.loadtxt(
            split_dir / f"subject_{split}.txt", dtype=np.int64
        ).reshape(-1)
        features.append(split_x)
        labels.append(split_y - 1)
        subjects.append(split_subjects)
    return _validate_real_imu_arrays(
        np.concatenate(features), np.concatenate(labels), np.concatenate(subjects)
    )


def _load_uci_har_official_splits(
    path: Path,
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
]:
    """Load official UCI-HAR train (21 subjects) and test (9 subjects) partitions separately."""
    root = _uci_har_root(path)
    feature_names = tuple(
        f"body_{sensor}_{axis}"
        for sensor in ("acc", "gyro")
        for axis in ("x", "y", "z")
    )
    loaded: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split in ("train", "test"):
        split_dir = root / split
        signal_dir = split_dir / "Inertial Signals"
        channels = [
            np.loadtxt(signal_dir / f"{name}_{split}.txt", dtype=np.float32)
            for name in feature_names
        ]
        split_x = np.stack(channels, axis=1)
        split_y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64).reshape(-1) - 1
        split_subjects = np.loadtxt(
            split_dir / f"subject_{split}.txt", dtype=np.int64
        ).reshape(-1)
        loaded[split] = _validate_real_imu_arrays(split_x, split_y, split_subjects)

    train_subjs = set(loaded["train"][2].tolist())
    test_subjs = set(loaded["test"][2].tolist())
    overlap = train_subjs & test_subjs
    if overlap:
        raise ValueError(
            f"UCI-HAR official train/test partitions share subjects {sorted(overlap)}."
        )
    return loaded["train"], loaded["test"]


def _load_subject_csv(
    path: Path,
    window_length: int,
    stride: int,
    feature_cols: Sequence[str],
    label_col: str,
    subject_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Window row-wise CSV recordings without crossing subject boundaries."""
    if window_length <= 0 or stride <= 0:
        raise ValueError("window_length and stride must be positive integers")
    recordings: dict[str, tuple[list[list[float]], list[str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header row: {path}")
        required = (*feature_cols, label_col, subject_col)
        missing = [column for column in required if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing required columns {missing}: {path}")
        for row in reader:
            subject = row[subject_col].strip()
            if not subject:
                raise ValueError(f"CSV has an empty {subject_col} value: {path}")
            if subject not in recordings:
                recordings[subject] = ([], [])
            samples, labels = recordings[subject]
            samples.append([float(row[column]) for column in feature_cols])
            labels.append(row[label_col].strip())

    if not recordings:
        raise ValueError(f"CSV contains no recordings: {path}")
    all_label_values = {label for _, labels in recordings.values() for label in labels}
    try:
        label_map = {label: int(label) for label in all_label_values}
    except ValueError:
        label_map = {label: index for index, label in enumerate(sorted(all_label_values))}

    windows: list[np.ndarray] = []
    window_labels: list[int] = []
    window_subjects: list[str] = []
    for subject, (samples, labels) in recordings.items():
        if len(samples) < window_length:
            continue
        data = np.asarray(samples, dtype=np.float32)
        label_array = np.asarray([label_map[label] for label in labels], dtype=np.int64)
        for start in range(0, len(samples) - window_length + 1, stride):
            end = start + window_length
            windows.append(data[start:end].T)
            window_labels.append(int(np.bincount(label_array[start:end]).argmax()))
            window_subjects.append(subject)
    if not windows:
        raise ValueError(f"CSV contains no complete windows of length {window_length}: {path}")
    return _validate_real_imu_arrays(
        np.stack(windows),
        np.asarray(window_labels, dtype=np.int64),
        np.asarray(window_subjects),
    )


def load_imu_from_csv_or_npz(
    dataset_path: str | Path,
    window_length: int = 128,
    stride: int = 64,
    feature_cols: Sequence[str] = CHANNEL_NAMES,
    label_col: str = "label",
    subject_col: str = "subject_id",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real windowed IMU arrays and subject metadata from CSV, NPZ, or UCI HAR.

    NumPy archives contain ``x``/``features`` with shape ``(N, 6, T)``,
    ``y``/``labels``, and ``subject_ids``/``subject_id``. CSV files contain
    one timestamped sensor sample per row and must include a subject column;
    windows are generated independently for each subject. UCI HAR directories
    are read from their six body-acceleration and body-gyroscope signal files.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"IMU dataset path not found: {path}")
    if path.is_file() and path.suffix.lower() == ".npz":
        return _load_npz_imu(path)
    if path.is_file() and path.suffix.lower() == ".csv":
        return _load_subject_csv(
            path, window_length, stride, feature_cols, label_col, subject_col
        )
    if path.is_dir():
        return _load_uci_har(path)
    raise ValueError(
        f"Unsupported real IMU dataset path {path}; expected a CSV, NPZ, or UCI HAR directory"
    )


class RealIMUDatasetLoader:
    """Convenience loader for real IMU files with strict subject-wise splitting."""

    def __init__(
        self,
        dataset_path: str | Path,
        window_length: int = 128,
        stride: int = 64,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.window_length = window_length
        self.stride = stride

    def load(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return validated feature, label, and per-window subject arrays."""
        return load_imu_from_csv_or_npz(
            self.dataset_path,
            window_length=self.window_length,
            stride=self.stride,
        )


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
    """Container holding split Datasets, DataLoaders, normalization stats, and leakage audit."""

    datasets: dict[str, IMUWindowDataset]
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]]
    standardizer: ChannelStandardizer | None
    class_names: tuple[str, ...]
    input_shape: tuple[int, int, int]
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


def subject_wise_split(
    subject_ids: np.ndarray | Sequence[Any],
    split_sizes: dict[str, int],
    seed: int = 0,
    split_names: tuple[str, ...] = ("train", "val", "calibration", "test"),
) -> dict[str, np.ndarray]:
    """Partition window indices by subject, never allowing a subject across splits.

    The configured split sizes determine target proportions; actual split sample
    counts depend on the number of windows per subject.
    """
    subjects = np.asarray(subject_ids)
    if subjects.ndim != 1 or subjects.size == 0:
        raise ValueError("subject_ids must be a non-empty one-dimensional array")
    if set(split_sizes) != set(split_names):
        raise ValueError(f"split_sizes must define exactly {split_names}")
    targets = np.asarray([split_sizes[name] for name in split_names], dtype=np.float64)
    if np.any(targets <= 0):
        raise ValueError("Every subject-wise split must have a positive target size")

    unique_subjects = np.unique(subjects)
    if unique_subjects.size < len(split_names):
        raise ValueError(
            f"Need at least {len(split_names)} unique subjects for "
            f"{len(split_names)} splits, got {unique_subjects.size}"
        )

    rng = np.random.default_rng(seed)
    shuffled_subjects = rng.permutation(unique_subjects)
    shuffled_subjects = sorted(
        shuffled_subjects,
        key=lambda subject: -int(np.count_nonzero(subjects == subject)),
    )
    assigned: dict[str, list[Any]] = {name: [] for name in split_names}
    assigned_counts = np.zeros(len(split_names), dtype=np.int64)
    subject_counts = {
        subject: int(np.count_nonzero(subjects == subject)) for subject in unique_subjects
    }

    for subject in shuffled_subjects:
        ratios = assigned_counts / targets
        split_idx = int(np.argmin(ratios))
        assigned[split_names[split_idx]].append(subject)
        assigned_counts[split_idx] += subject_counts[subject]

    return {
        name: np.flatnonzero(np.isin(subjects, assigned[name]))
        for name in split_names
    }


def verify_imu_split_integrity(
    raw_splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    num_classes: int,
    split_policy: str,
    check_exact_duplicates: bool = True,
    standardizer_fit_split: str | None = "train",
) -> dict[str, Any]:
    """Enforce zero subject overlap and zero cross-split exact window leakage across IMU splits."""
    split_order = ("train", "val", "calibration", "test")
    subjects_by_split: dict[str, list[Any]] = {}
    subject_sets: dict[str, set[Any]] = {}
    samples_by_split: dict[str, int] = {}
    classes_by_split: dict[str, list[int]] = {}

    for name in split_order:
        x_arr, y_arr, subj_arr = raw_splits[name]
        samples_by_split[name] = int(len(y_arr))
        classes_by_split[name] = sorted(int(c) for c in np.unique(y_arr).tolist())
        if subj_arr is not None:
            uniq = sorted({v.item() if hasattr(v, "item") else v for v in subj_arr})
            subjects_by_split[name] = uniq
            subject_sets[name] = set(uniq)

    overlap_pairs: list[dict[str, Any]] = []
    if subject_sets:
        for i, name_a in enumerate(split_order):
            for name_b in split_order[i + 1 :]:
                if name_a in subject_sets and name_b in subject_sets:
                    shared = sorted(subject_sets[name_a] & subject_sets[name_b])
                    if shared:
                        overlap_pairs.append(
                            {"splits": [name_a, name_b], "shared_subjects": shared}
                        )
    if overlap_pairs:
        raise ValueError(f"Subject-wise data leakage detected across splits: {overlap_pairs}")

    cross_split_dups = 0
    if check_exact_duplicates:
        seen_hashes: dict[str, str] = {}
        for name in split_order:
            x_arr = np.ascontiguousarray(raw_splits[name][0], dtype=np.float32)
            split_hashes: set[str] = set()
            for idx in range(x_arr.shape[0]):
                digest = hashlib.sha256(x_arr[idx].tobytes()).hexdigest()
                if digest in seen_hashes and seen_hashes[digest] != name:
                    cross_split_dups += 1
                else:
                    split_hashes.add(digest)
            for digest in split_hashes:
                seen_hashes.setdefault(digest, name)
        if cross_split_dups > 0:
            raise ValueError(
                f"Cross-split exact IMU window leakage detected: {cross_split_dups} duplicate window(s) "
                "appear in more than one split."
            )

    missing_classes = {
        name: sorted(set(range(num_classes)) - set(classes_by_split[name]))
        for name in split_order
        if set(classes_by_split[name]) != set(range(num_classes))
    }

    return {
        "split_policy": split_policy,
        "standardizer_fit_split": standardizer_fit_split,
        "samples_per_split": samples_by_split,
        "subjects_per_split": subjects_by_split,
        "subject_overlap_count": 0,
        "cross_split_exact_duplicates": cross_split_dups,
        "classes_per_split": classes_by_split,
        "missing_classes": missing_classes,
    }


def build_imu_dataloaders(cfg: dict[str, Any]) -> IMUDataBundle:
    """Build deterministic ``train``, ``val``, ``calibration``, and ``test`` DataLoaders.

    Args:
        cfg: Validated pipeline configuration dictionary.

    Returns:
        ``IMUDataBundle`` containing datasets, loaders, train-fitted standardizer,
        and split leakage audit metadata.
    """
    seed = int(cfg["dataset"].get("split_seed", cfg["experiment"]["seed"]))
    order_seed = int(cfg["experiment"].get("order_seed", cfg["experiment"]["seed"]))
    ds_cfg = cfg["dataset"]
    data_cfg = cfg.get("data", {})
    source = str(data_cfg.get("source", ds_cfg.get("source", "synthetic"))).lower()
    dataset_path = data_cfg.get("dataset_path", ds_cfg.get("dataset_path"))
    num_channels = int(ds_cfg["num_channels"])
    window_length = int(ds_cfg["window_length"])
    sample_rate_hz = float(ds_cfg.get("sample_rate_hz", 100.0))
    class_names = tuple(ds_cfg.get("class_names", DEFAULT_CLASS_NAMES))
    num_classes = int(ds_cfg.get("num_classes", len(class_names)))
    splits_cfg: dict[str, int] = ds_cfg["splits"]
    normalize = bool(ds_cfg.get("normalize", True))
    from utils.config import validate_real_profile
    validate_real_profile(cfg)
    split_policy = str(ds_cfg.get("split_policy", "subject_wise")).lower()
    indices_by_split = {}

    dl_cfg = ds_cfg.get("dataloader", {})
    batch_size = int(dl_cfg.get("batch_size", 64))
    num_workers = int(dl_cfg.get("num_workers", 0))

    if source == "synthetic":
        generator = SyntheticIMUGenerator(
            num_channels=num_channels,
            window_length=window_length,
            sample_rate_hz=sample_rate_hz,
            class_names=class_names,
            noise_cfg=ds_cfg.get("noise"),
        )
        raw_splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
        for split_name in ("train", "val", "calibration", "test"):
            split_seed = seed + SPLIT_SEED_OFFSETS[split_name]
            x_arr, y_arr = generator.generate_split(
                num_samples=int(splits_cfg[split_name]),
                seed=split_seed,
            )
            raw_splits[split_name] = (x_arr, y_arr, None)
        split_audit = verify_imu_split_integrity(
            raw_splits,
            num_classes=num_classes,
            split_policy="synthetic_independent_seeds",
            check_exact_duplicates=False,
            standardizer_fit_split="train" if normalize else None,
        )
    elif source == "file":
        if not dataset_path:
            raise ValueError("data.dataset_path is required when data.source is 'file'")
        ds_path = Path(dataset_path)
        if split_policy == "official_subject_holdout":
            if not ds_path.is_dir():
                raise ValueError(
                    "dataset.split_policy='official_subject_holdout' requires a UCI-HAR directory."
                )
            (tr_x, tr_y, tr_s), (te_x, te_y, te_s) = _load_uci_har_official_splits(ds_path)
            for arr_x, arr_y in ((tr_x, tr_y), (te_x, te_y)):
                if arr_x.shape[1:] != (num_channels, window_length):
                    raise ValueError(
                        f"Real IMU windows must have shape (N, {num_channels}, {window_length}), "
                        f"got {arr_x.shape}"
                    )
                if int(arr_y.min()) < 0 or int(arr_y.max()) >= num_classes:
                    raise ValueError(
                        f"Real IMU labels must be in [0, {num_classes - 1}] to match "
                        "dataset.num_classes"
                    )
            if ds_cfg["type"].lower() == "uci_har":
                labels_file = _uci_har_root(ds_path) / "activity_labels.txt"
                if labels_file.exists():
                    labels = labels_file.read_text(encoding="utf-8").lower().split()
                    if labels != [v for i, name in enumerate(class_names, 1) for v in (str(i), name)]:
                        raise ValueError("UCI-HAR activity_labels.txt disagrees with class_names")
                if len(set(tr_s) | set(te_s)) >= 30 or splits_cfg["test"] == 2947:
                    official = {2, 4, 9, 10, 12, 13, 18, 20, 24}
                    if (len(tr_y) != 7352 or len(te_y) != 2947 or set(te_s) != official
                            or set(tr_s) != set(range(1, 31)) - official
                            or splits_cfg != dict(train=5600, val=1050, calibration=700, test=2947)):
                        raise ValueError("Unexpected UCI-HAR partition identity or split targets")
            train_sub_splits = subject_wise_split(
                tr_s,
                split_sizes={
                    name: int(splits_cfg[name]) for name in ("train", "val", "calibration")
                },
                seed=seed,
                split_names=("train", "val", "calibration"),
            )
            raw_splits = {
                name: (tr_x[indices], tr_y[indices], tr_s[indices])
                for name, indices in train_sub_splits.items()
            }
            raw_splits["test"] = (te_x, te_y, te_s)
            indices_by_split = dict(train_sub_splits, test=len(tr_y) + np.arange(len(te_y)))
        elif split_policy == "subject_wise":
            x_arr, y_arr, subject_ids = RealIMUDatasetLoader(
                dataset_path,
                window_length=window_length,
                stride=int(ds_cfg.get("stride", max(1, window_length // 2))),
            ).load()
            if x_arr.shape[1:] != (num_channels, window_length):
                raise ValueError(
                    f"Real IMU windows must have shape (N, {num_channels}, {window_length}), "
                    f"got {x_arr.shape}"
                )
            if int(y_arr.min()) < 0 or int(y_arr.max()) >= num_classes:
                raise ValueError(
                    f"Real IMU labels must be in [0, {num_classes - 1}] to match "
                    "dataset.num_classes"
                )
            indices_by_split = split_indices = subject_wise_split(
                subject_ids,
                split_sizes={
                    name: int(splits_cfg[name])
                    for name in ("train", "val", "calibration", "test")
                },
                seed=seed,
            )
            raw_splits = {
                name: (x_arr[indices], y_arr[indices], subject_ids[indices])
                for name, indices in split_indices.items()
            }
        else:
            raise ValueError(
                f"Unsupported IMU dataset.split_policy '{split_policy}'; "
                "expected 'subject_wise' or 'official_subject_holdout'"
            )
        split_audit = verify_imu_split_integrity(
            raw_splits,
            num_classes=num_classes,
            split_policy=split_policy,
            check_exact_duplicates=True,
            standardizer_fit_split="train" if normalize else None,
        )
    else:
        raise ValueError(
            f"Unsupported data.source '{source}'; expected 'synthetic' or 'file'"
        )

    if ds_cfg["type"].lower() == "uci_har" and split_audit["missing_classes"]:
        raise ValueError(f"UCI-HAR missing class coverage: {split_audit['missing_classes']}")

    # Fit channel statistics exclusively on train to avoid val/cal/test leakage
    standardizer = (
        ChannelStandardizer.fit(raw_splits["train"][0]) if normalize else None
    )

    datasets: dict[str, IMUWindowDataset] = {}
    loaders: dict[str, DataLoader[tuple[torch.Tensor, torch.Tensor]]] = {}
    for split_name, (x_arr, y_arr, subject_ids) in raw_splits.items():
        dataset = IMUWindowDataset(
            x_arr, y_arr, standardizer=standardizer, subject_ids=subject_ids
        )
        dataset.source_indices = indices_by_split.get(split_name, np.arange(len(dataset)))
        datasets[split_name] = dataset
        is_train = split_name == "train"
        split_seed = order_seed + SPLIT_SEED_OFFSETS[split_name]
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
        split_audit=split_audit,
    )
