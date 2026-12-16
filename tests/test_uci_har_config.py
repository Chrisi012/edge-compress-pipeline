"""Unit tests for the UCI-HAR config profile, validation rules, and download helper."""

from __future__ import annotations

import copy
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from data import build_dataloaders
from models import build_model
from run_pipeline import main as run_pipeline_main
from run_pipeline import run_pipeline
from scripts.download_uci_har import (
    DATASET_DIRNAME,
    REQUIRED_RELATIVE_FILES,
    compute_sha256,
    download_and_extract_uci_har,
)
from scripts.download_uci_har import (
    main as download_cli_main,
)
from utils import load_config, validate_config

REPO_ROOT = Path(__file__).resolve().parent.parent
UCI_HAR_CONFIG_PATH = REPO_ROOT / "configs" / "imu_esp32_uci_har.yaml"


def _write_mock_uci_har_tree(root: Path, window_length: int = 128) -> Path:
    """Create a minimal 6-class, 8-subject UCI HAR Dataset folder structure."""
    rng = np.random.default_rng(123)
    dataset_dir = root / DATASET_DIRNAME
    signal_names = tuple(
        f"body_{sensor}_{axis}"
        for sensor in ("acc", "gyro")
        for axis in ("x", "y", "z")
    )
    split_specs = {
        "train": np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int64),
        "test": np.array([5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8], dtype=np.int64),
    }

    for split, subjects in split_specs.items():
        split_dir = dataset_dir / split
        sig_dir = split_dir / "Inertial Signals"
        sig_dir.mkdir(parents=True, exist_ok=True)
        n_windows = len(subjects)
        labels = np.array([(idx % 6) + 1 for idx in range(n_windows)], dtype=np.int64)
        np.savetxt(split_dir / f"y_{split}.txt", labels, fmt="%d")
        np.savetxt(split_dir / f"subject_{split}.txt", subjects, fmt="%d")
        for name in signal_names:
            arr = rng.normal(0.0, 0.5, size=(n_windows, window_length)).astype(np.float32)
            np.savetxt(sig_dir / f"{name}_{split}.txt", arr, fmt="%.6f")

    return dataset_dir


def test_load_and_validate_uci_har_config() -> None:
    """UCI-HAR profile must inherit ESP32 IMUNet settings with 6 classes at 50 Hz."""
    cfg = load_config(UCI_HAR_CONFIG_PATH)
    validate_config(cfg)

    assert cfg["target"]["name"] == "esp32"
    assert cfg["target"]["runtime"] == "tflm"
    assert cfg["data"]["source"] == "file"
    assert cfg["data"]["dataset_path"] == "data/raw/UCI HAR Dataset"
    assert cfg["dataset"]["type"] == "uci_har"
    assert cfg["dataset"]["num_channels"] == 6
    assert cfg["dataset"]["num_classes"] == 6
    assert cfg["dataset"]["window_length"] == 128
    assert cfg["dataset"]["sample_rate_hz"] == 50.0
    assert cfg["dataset"]["class_names"] == [
        "walking",
        "walking_upstairs",
        "walking_downstairs",
        "sitting",
        "standing",
        "laying",
    ]
    assert cfg["model"]["architecture"] == "imu_1d_cnn"
    assert cfg["model"]["num_classes"] == 6
    assert cfg["model"]["conv_channels"] == [32, 64, 96]


def test_uci_har_config_dry_run_succeeds_without_raw_files(tmp_path: Path) -> None:
    """Dry-run validation must pass even before data/raw/UCI HAR Dataset is downloaded."""
    cfg: dict[str, Any] = copy.deepcopy(load_config(UCI_HAR_CONFIG_PATH))
    cfg["experiment"]["artifacts_dir"] = str(tmp_path)
    summary = run_pipeline(cfg, dry_run=True)
    assert summary["target"] == "esp32"
    assert summary["dry_run"] is True
    assert all(stage["status"] == "planned" for stage in summary["stages"].values())
    assert summary["benchmark"]["status"] == "planned"

    assert run_pipeline_main(["--config", str(UCI_HAR_CONFIG_PATH), "--dry-run"]) == 0

    proc = subprocess.run(
        [sys.executable, "run_pipeline.py", "--config", str(UCI_HAR_CONFIG_PATH), "--dry-run"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_uci_har_config_loads_mock_dataset_via_factory(tmp_path: Path) -> None:
    """UCI-HAR config routes through build_dataloaders and feeds IMUNet cleanly."""
    dataset_dir = _write_mock_uci_har_tree(tmp_path)
    cfg: dict[str, Any] = copy.deepcopy(load_config(UCI_HAR_CONFIG_PATH))
    cfg["data"]["dataset_path"] = str(dataset_dir)
    cfg["dataset"]["splits"] = {"train": 12, "val": 4, "calibration": 4, "test": 4}
    cfg["dataset"]["dataloader"]["batch_size"] = 4

    bundle = build_dataloaders(cfg)
    assert bundle.input_shape == (1, 6, 128)
    assert len(bundle.class_names) == 6

    subject_sets = {
        split: set(bundle.datasets[split].subject_ids.tolist())
        for split in ("train", "val", "calibration", "test")
    }
    for s1, s2 in (
        ("train", "val"),
        ("train", "calibration"),
        ("train", "test"),
        ("val", "calibration"),
        ("val", "test"),
        ("calibration", "test"),
    ):
        assert subject_sets[s1].isdisjoint(subject_sets[s2])

    x_batch, y_batch = next(iter(bundle.train_loader))
    assert x_batch.ndim == 3 and x_batch.shape[1:] == (6, 128)
    assert int(y_batch.min()) >= 0 and int(y_batch.max()) <= 5

    model = build_model(cfg).eval()
    with torch.no_grad():
        logits = model(x_batch)
    assert logits.shape == (x_batch.shape[0], 6)


def test_validate_config_rejects_invalid_data_and_dataset_fields() -> None:
    """Config validator must reject invalid data.source, dataset.type, sample_rate, and names."""
    base_cfg = load_config(UCI_HAR_CONFIG_PATH)

    bad_source = copy.deepcopy(base_cfg)
    bad_source["data"]["source"] = "s3"
    with pytest.raises(ValueError, match="data.source"):
        validate_config(bad_source)

    missing_path = copy.deepcopy(base_cfg)
    missing_path["data"]["dataset_path"] = "   "
    with pytest.raises(ValueError, match="data.dataset_path"):
        validate_config(missing_path)

    bad_ds_type = copy.deepcopy(base_cfg)
    bad_ds_type["dataset"]["type"] = "audio_wav"
    with pytest.raises(ValueError, match="dataset.type"):
        validate_config(bad_ds_type)

    bad_sr = copy.deepcopy(base_cfg)
    bad_sr["dataset"]["sample_rate_hz"] = -10.0
    with pytest.raises(ValueError, match="sample_rate_hz"):
        validate_config(bad_sr)

    bad_names = copy.deepcopy(base_cfg)
    bad_names["dataset"]["class_names"] = ["walking", "sitting"]
    with pytest.raises(ValueError, match="class_names"):
        validate_config(bad_names)


def test_download_uci_har_sha256_and_safe_extract(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline download helper must enforce SHA-256, block zip-slip, and extract cleanly."""
    staging_root = tmp_path / "staging"
    mock_ds = _write_mock_uci_har_tree(staging_root)

    valid_zip = tmp_path / "mock_uci_har.zip"
    with zipfile.ZipFile(valid_zip, "w") as zf:
        for file_path in sorted(mock_ds.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(staging_root).as_posix()
                zf.write(file_path, arcname=rel)
        # Include macOS metadata resource-fork artifacts that must be ignored cleanly
        zf.writestr("__MACOSX/UCI HAR Dataset/._extra.txt", "apple-double")

    valid_sha = compute_sha256(valid_zip)
    url = valid_zip.as_uri()

    # Wrong SHA-256 must fail loudly and remove the unverified archive
    dest_bad = tmp_path / "dest_bad_sha"
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        download_and_extract_uci_har(
            dest_dir=dest_bad,
            url=url,
            expected_sha256="0" * 64,
        )
    assert not (dest_bad / "UCI HAR Dataset.zip").exists()

    # Zip-slip path traversal must be rejected without writing outside dest_dir
    slip_zip = tmp_path / "zip_slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("../../outside_escape.txt", "malicious")
    slip_sha = compute_sha256(slip_zip)
    dest_slip = tmp_path / "dest_slip"
    with pytest.raises(ValueError, match="traversal"):
        download_and_extract_uci_har(
            dest_dir=dest_slip,
            url=slip_zip.as_uri(),
            expected_sha256=slip_sha,
        )
    assert not (tmp_path / "outside_escape.txt").exists()

    # Valid archive via CLI prints instructions and cleans up zip by default
    dest_ok = tmp_path / "raw_ok"
    exit_code = download_cli_main(
        ["--dest-dir", str(dest_ok), "--url", url, "--sha256", valid_sha]
    )
    assert exit_code == 0
    extracted_dir = dest_ok / DATASET_DIRNAME
    for rel in REQUIRED_RELATIVE_FILES:
        assert (extracted_dir / rel).is_file()
    assert not (dest_ok / "__MACOSX").exists()
    assert not (dest_ok / "UCI HAR Dataset.zip").exists()

    captured = capsys.readouterr()
    assert valid_sha in captured.out
    assert "python run_pipeline.py --config configs/imu_esp32_uci_har.yaml" in captured.out
