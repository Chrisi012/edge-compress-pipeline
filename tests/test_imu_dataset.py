"""Unit tests for the synthetic 6-axis IMU dataset and swappable loaders."""

from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np
import pytest
import torch

from data import (
    CHANNEL_NAMES,
    ChannelStandardizer,
    IMUWindowDataset,
    RealIMUDatasetLoader,
    SyntheticIMUGenerator,
    build_imu_dataloaders,
    subject_wise_split,
)
from models.imu_net import IMUNet
from utils import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_build_imu_dataloaders_splits_shapes_and_balance() -> None:
    """All 4 splits must match configured counts, tensor dtypes, shapes, and balance."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    bundle = build_imu_dataloaders(cfg)

    expected_counts = cfg["dataset"]["splits"]
    assert set(bundle.datasets.keys()) == {"train", "val", "calibration", "test"}
    assert set(bundle.loaders.keys()) == {"train", "val", "calibration", "test"}
    assert bundle.input_shape == (1, 6, 128)
    assert len(bundle.class_names) == 5

    for split_name, expected_n in expected_counts.items():
        ds = bundle.datasets[split_name]
        assert len(ds) == expected_n
        assert ds.x.shape == (expected_n, 6, 128)
        assert ds.x.dtype == torch.float32
        assert ds.y.shape == (expected_n,)
        assert ds.y.dtype == torch.int64
        assert int(ds.y.min()) == 0
        assert int(ds.y.max()) == 4

        counts = torch.bincount(ds.y, minlength=5)
        assert torch.all(counts == expected_n // 5) or (
            int(counts.max() - counts.min()) <= 1
        )

    batch_x, batch_y = next(iter(bundle.train_loader))
    assert batch_x.shape == (cfg["dataset"]["dataloader"]["batch_size"], 6, 128)
    assert batch_y.shape == (cfg["dataset"]["dataloader"]["batch_size"],)


def test_dataset_determinism_and_split_independence() -> None:
    """Identical seeds must yield identical splits; different seeds/splits must differ."""
    cfg_a = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    cfg_b = copy.deepcopy(cfg_a)
    cfg_c = copy.deepcopy(cfg_a)
    cfg_c["experiment"]["seed"] = 99

    bundle_a = build_imu_dataloaders(cfg_a)
    bundle_b = build_imu_dataloaders(cfg_b)
    bundle_c = build_imu_dataloaders(cfg_c)

    for split in ("train", "val", "calibration", "test"):
        assert torch.equal(bundle_a.datasets[split].x, bundle_b.datasets[split].x)
        assert torch.equal(bundle_a.datasets[split].y, bundle_b.datasets[split].y)
        assert not torch.equal(bundle_a.datasets[split].x, bundle_c.datasets[split].x)

    # Ensure val and test splits are distinct despite identical class counts
    assert not torch.equal(bundle_a.datasets["val"].x[:50], bundle_a.datasets["test"].x[:50])


def test_train_only_standardization_no_leakage() -> None:
    """Standardizer must normalize train to ~N(0,1) per channel without val/test leakage."""
    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    bundle = build_imu_dataloaders(cfg)
    assert bundle.standardizer is not None

    train_x = bundle.datasets["train"].x.numpy()
    ch_means = train_x.mean(axis=(0, 2))
    ch_stds = train_x.std(axis=(0, 2))
    np.testing.assert_allclose(ch_means, np.zeros(6), atol=1e-5)
    np.testing.assert_allclose(ch_stds, np.ones(6), atol=1e-4)

    # Standardizer serialization roundtrip
    reloaded = ChannelStandardizer.from_dict(bundle.standardizer.to_dict())
    np.testing.assert_allclose(reloaded.mean, bundle.standardizer.mean)
    np.testing.assert_allclose(reloaded.std, bundle.standardizer.std)

    # Confirm test statistics are NOT used to fit standardizer
    cfg_altered = copy.deepcopy(cfg)
    cfg_altered["dataset"]["splits"]["test"] = 1200
    bundle_altered = build_imu_dataloaders(cfg_altered)
    assert bundle_altered.standardizer is not None
    np.testing.assert_allclose(bundle_altered.standardizer.mean, bundle.standardizer.mean)
    np.testing.assert_allclose(bundle_altered.standardizer.std, bundle.standardizer.std)


def test_transient_spike_injection_increases_outliers() -> None:
    """Class-independent transient spikes must substantially raise peak magnitudes."""
    gen_clean = SyntheticIMUGenerator(
        noise_cfg={"spike_prob": 0.0, "accel_noise_std": 0.05, "gyro_noise_std": 2.0}
    )
    gen_spiky = SyntheticIMUGenerator(
        noise_cfg={
            "spike_prob": 1.0,
            "spike_amplitude_accel": 6.5,
            "spike_amplitude_gyro": 220.0,
            "max_spikes_per_window": 3,
            "accel_noise_std": 0.05,
            "gyro_noise_std": 2.0,
        }
    )
    x_clean, y_clean = gen_clean.generate_split(num_samples=200, seed=7)
    x_spiky, y_spiky = gen_spiky.generate_split(num_samples=200, seed=7)

    assert np.array_equal(y_clean, y_spiky)
    # Peak max (tracked by MinMax PTQ observer) jumps substantially on both accel and gyro
    assert np.max(np.abs(x_spiky[:, :3, :])) > np.max(np.abs(x_clean[:, :3, :])) + 3.0
    assert np.max(np.abs(x_spiky[:, 3:, :])) > np.max(np.abs(x_clean[:, 3:, :])) + 120.0
    # Upper tail percentile also shifts upward while staying well below peak spikes
    assert np.percentile(np.abs(x_spiky[:, :3, :]), 99.9) > (
        np.percentile(np.abs(x_clean[:, :3, :]), 99.9) + 2.0
    )
    assert np.percentile(np.abs(x_spiky[:, 3:, :]), 99.9) > (
        np.percentile(np.abs(x_clean[:, 3:, :]), 99.9) + 10.0
    )


def test_swappable_numpy_and_csv_dataset_loaders(tmp_path: Path) -> None:
    """Real recorded sensor arrays and CSV logs must load into (N, 6, T) datasets."""
    x_np = np.random.default_rng(0).normal(size=(16, 6, 128)).astype(np.float32)
    y_np = np.arange(16, dtype=np.int64) % 5
    std = ChannelStandardizer.fit(x_np)
    ds_np = IMUWindowDataset.from_numpy(x_np, y_np, standardizer=std)
    assert len(ds_np) == 16
    assert ds_np[0][0].shape == (6, 128)
    assert ds_np[0][0].dtype == torch.float32

    csv_path = tmp_path / "imu_recording.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*CHANNEL_NAMES, "label"])
        for t_idx in range(256):
            cls_id = 0 if t_idx < 128 else 4
            row = [float(t_idx % 10) * 0.1 for _ in range(6)] + [cls_id]
            writer.writerow(row)

    ds_csv = IMUWindowDataset.from_csv(
        csv_path=csv_path,
        window_length=128,
        stride=64,
        standardizer=std,
    )
    # (256 - 128) // 64 + 1 = 3 sliding windows
    assert len(ds_csv) == 3
    assert ds_csv.x.shape == (3, 6, 128)
    assert ds_csv.y.tolist() == [0, 0, 4]


def test_real_imu_subject_splits_and_train_only_normalization(tmp_path: Path) -> None:
    """Real file splits isolate subjects and fit normalization on train windows only."""
    rng = np.random.default_rng(12)
    subject_ids = np.repeat(np.arange(16), 4)
    features = np.stack(
        [
            rng.normal(loc=float(subject) * 10, scale=1.0, size=(6, 128))
            for subject in subject_ids
        ]
    ).astype(np.float32)
    labels = np.tile(np.arange(4, dtype=np.int64), len(subject_ids) // 4)
    dataset_path = tmp_path / "wearable.npz"
    np.savez(dataset_path, x=features, y=labels, subject_ids=subject_ids)

    cfg = load_config(REPO_ROOT / "configs" / "imu_esp32.yaml")
    cfg["data"] = {"source": "file", "dataset_path": str(dataset_path)}
    bundle = build_imu_dataloaders(cfg)

    subject_sets = {
        split: set(bundle.datasets[split].subject_ids.tolist())
        for split in ("train", "val", "calibration", "test")
    }
    for split_a, split_b in (
        ("train", "val"),
        ("train", "calibration"),
        ("train", "test"),
        ("val", "calibration"),
        ("val", "test"),
        ("calibration", "test"),
    ):
        assert subject_sets[split_a].isdisjoint(subject_sets[split_b])

    assert bundle.standardizer is not None
    expected_train_features = features[
        np.isin(subject_ids, list(subject_sets["train"]))
    ]
    np.testing.assert_allclose(
        bundle.standardizer.mean[:, 0],
        expected_train_features.mean(axis=(0, 2)),
    )
    np.testing.assert_allclose(
        bundle.standardizer.std[:, 0],
        expected_train_features.std(axis=(0, 2)),
    )
    assert not np.allclose(
        bundle.standardizer.mean[:, 0], features.mean(axis=(0, 2))
    )

    batch_x, _ = next(iter(bundle.train_loader))
    assert batch_x.shape == (len(bundle.datasets["train"]), 6, 128)
    assert batch_x.dtype == torch.float32
    model = IMUNet()
    assert model(batch_x).shape == (batch_x.shape[0], 5)


def test_subject_wise_split_requires_one_subject_per_split() -> None:
    """A subject-wise split must fail instead of allowing an empty split."""
    with pytest.raises(ValueError, match="at least 4 unique subjects"):
        subject_wise_split(
            np.asarray([1, 1, 2, 2, 3, 3]),
            {"train": 3, "val": 1, "calibration": 1, "test": 1},
            seed=1,
        )


def test_real_imu_csv_loader_tracks_subjects(tmp_path: Path) -> None:
    """CSV windowing preserves per-subject metadata and never spans subjects."""
    csv_path = tmp_path / "recordings.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([*CHANNEL_NAMES, "label", "subject_id"])
        for subject in range(4):
            for idx in range(128):
                writer.writerow([float(subject + idx / 128)] * 6 + [subject % 2, subject])

    x, y, subject_ids = RealIMUDatasetLoader(
        csv_path, window_length=128, stride=64
    ).load()
    assert x.shape == (4, 6, 128)
    assert y.tolist() == [0, 1, 0, 1]
    assert set(subject_ids.tolist()) == {"0", "1", "2", "3"}
