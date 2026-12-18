"""Unit tests for EuroSAT download helper, stratified vision loader, and config profile."""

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
from PIL import Image

from data import (
    EUROSAT_CLASS_NAMES,
    build_dataloaders,
    load_vision_from_npz_or_folder,
    stratified_vision_split,
)
from models import build_model
from run_pipeline import main as run_pipeline_main
from run_pipeline import run_pipeline
from scripts.download_eurosat import (
    EXTRACTED_DIRNAME,
    NPZ_FILENAME,
    ZIP_FILENAME,
    compute_md5,
    compute_sha256,
    download_and_prepare_eurosat,
)
from scripts.download_eurosat import (
    main as download_eurosat_cli_main,
)
from utils import load_config, validate_config

REPO_ROOT = Path(__file__).resolve().parent.parent
EUROSAT_CONFIG_PATH = REPO_ROOT / "configs" / "gpu_sbc_eurosat.yaml"


def _write_mock_eurosat_folder(
    root: Path,
    *,
    per_class: int = 4,
    image_size: int = 64,
    subdir: str = EXTRACTED_DIRNAME,
) -> Path:
    """Create a deterministic mock 10-class EuroSAT RGB JPEG folder tree."""
    rng = np.random.default_rng(17)
    base = root / subdir if subdir else root
    for cls_idx, cls_name in enumerate(EUROSAT_CLASS_NAMES):
        cls_dir = base / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for sample_idx in range(per_class):
            arr = rng.integers(
                low=cls_idx * 15,
                high=min(255, cls_idx * 15 + 90),
                size=(image_size, image_size, 3),
                dtype=np.uint8,
            )
            img = Image.fromarray(arr, mode="RGB")
            img.save(cls_dir / f"{cls_name}_{sample_idx + 1}.jpg", format="JPEG")
    return base


def test_download_eurosat_checksum_zip_slip_and_npz_conversion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Offline EuroSAT download helper enforces MD5/SHA-256, zip-slip, and uint8 NPZ export."""
    staging = tmp_path / "staging"
    mock_root = _write_mock_eurosat_folder(staging, per_class=4, image_size=64)

    valid_zip = tmp_path / "mock_eurosat.zip"
    with zipfile.ZipFile(valid_zip, "w") as zf:
        for img_path in sorted(mock_root.rglob("*.jpg")):
            rel = img_path.relative_to(staging).as_posix()
            zf.write(img_path, arcname=rel)
        zf.writestr("__MACOSX/EuroSAT_RGB/._ignore.jpg", "apple-double")

    valid_md5 = compute_md5(valid_zip)
    valid_sha = compute_sha256(valid_zip)
    zip_url = valid_zip.as_uri()

    # Wrong MD5 must fail loudly and clean up unverified zip
    dest_bad_md5 = tmp_path / "bad_md5"
    with pytest.raises(ValueError, match="MD5 verification failed"):
        download_and_prepare_eurosat(
            dest_dir=dest_bad_md5,
            url=zip_url,
            expected_md5="0" * 32,
            expected_sha256=valid_sha,
        )
    assert not (dest_bad_md5 / ZIP_FILENAME).exists()

    # Wrong SHA-256 must fail loudly and clean up unverified zip
    dest_bad_sha = tmp_path / "bad_sha"
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        download_and_prepare_eurosat(
            dest_dir=dest_bad_sha,
            url=zip_url,
            expected_md5=valid_md5,
            expected_sha256="f" * 64,
        )
    assert not (dest_bad_sha / ZIP_FILENAME).exists()

    # Zip-slip traversal entry must be rejected before extraction
    slip_zip = tmp_path / "zip_slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("../../escape.txt", "malicious")
    slip_md5 = compute_md5(slip_zip)
    slip_sha = compute_sha256(slip_zip)
    with pytest.raises(ValueError, match="traversal"):
        download_and_prepare_eurosat(
            dest_dir=tmp_path / "dest_slip",
            url=slip_zip.as_uri(),
            expected_md5=slip_md5,
            expected_sha256=slip_sha,
        )
    assert not (tmp_path / "escape.txt").exists()

    # Valid run converts 40 JPEGs into compact uint8 eurosat_rgb.npz and cleans intermediates
    dest_ok = tmp_path / "raw_ok"
    rc = download_eurosat_cli_main(
        [
            "--dest-dir",
            str(dest_ok),
            "--url",
            zip_url,
            "--md5",
            valid_md5,
            "--sha256",
            valid_sha,
        ]
    )
    assert rc == 0
    npz_path = dest_ok / NPZ_FILENAME
    assert npz_path.is_file()
    assert not (dest_ok / ZIP_FILENAME).exists()
    assert not (dest_ok / EXTRACTED_DIRNAME).exists()

    with np.load(npz_path, allow_pickle=False) as archive:
        assert archive["X"].dtype == np.uint8
        assert archive["X"].shape == (40, 3, 64, 64)
        assert archive["y"].dtype == np.int64
        assert archive["y"].shape == (40,)
        assert tuple(archive["class_names"].tolist()) == EUROSAT_CLASS_NAMES

    captured = capsys.readouterr()
    assert valid_md5 in captured.out
    assert valid_sha in captured.out
    assert "python run_pipeline.py --config configs/gpu_sbc_eurosat.yaml" in captured.out


def test_stratified_vision_split_and_train_only_standardization(tmp_path: Path) -> None:
    """Stratified splitting balances all 10 classes cleanly with zero val/test leakage."""
    num_classes = 10
    per_class = 12
    total = num_classes * per_class
    x_u8 = np.empty((total, 3, 64, 64), dtype=np.uint8)
    y_i64 = np.empty(total, dtype=np.int64)

    rng = np.random.default_rng(16)
    # Encode unique pixel marker per sample so we can verify zero cross-split leakage/overlap
    for idx in range(total):
        cls_id = idx // per_class
        x_u8[idx, 0] = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        x_u8[idx, 1] = idx % 256
        x_u8[idx, 2] = (cls_id * 23 + 10) % 256
        y_i64[idx] = cls_id

    npz_a = tmp_path / "eurosat_a.npz"
    np.savez(npz_a, X=x_u8, y=y_i64, class_names=np.asarray(EUROSAT_CLASS_NAMES))

    x_loaded, y_loaded, cls_loaded = load_vision_from_npz_or_folder(
        npz_a, expected_channels=3, expected_image_size=64
    )
    assert cls_loaded == EUROSAT_CLASS_NAMES
    assert x_loaded.dtype == np.float32
    assert float(x_loaded.min()) >= 0.0 and float(x_loaded.max()) <= 1.0

    split_counts = {"train": 60, "val": 20, "calibration": 20, "test": 20}
    splits_1 = stratified_vision_split(x_loaded, y_loaded, split_counts=split_counts, seed=42)
    splits_2 = stratified_vision_split(x_loaded, y_loaded, split_counts=split_counts, seed=42)

    for split_name, expected_n in split_counts.items():
        x_s, y_s = splits_1[split_name]
        assert len(x_s) == expected_n
        assert np.array_equal(x_s, splits_2[split_name][0])
        assert np.array_equal(y_s, splits_2[split_name][1])
        # Every class must appear evenly (6, 2, 2, 2)
        counts = np.bincount(y_s, minlength=num_classes)
        assert np.all(counts == expected_n // num_classes)

    # Verify strict zero-overlap via the unique sample id encoded in channel 1 byte
    seen_ids: set[int] = set()
    for split_name in split_counts:
        sample_ids = {int(round(v * 255.0)) for v in splits_1[split_name][0][:, 1, 0, 0]}
        assert len(sample_ids) == split_counts[split_name]
        assert seen_ids.isdisjoint(sample_ids)
        seen_ids.update(sample_ids)

    # Zero data leakage test: mutate non-train images without creating duplicates in npz_b
    train_sample_ids = {int(round(v * 255.0)) for v in splits_1["train"][0][:, 1, 0, 0]}
    x_mut = x_u8.copy()
    for idx in range(total):
        if idx not in train_sample_ids:
            x_mut[idx, 2] = 255
    npz_b = tmp_path / "eurosat_b.npz"
    np.savez(npz_b, X=x_mut, y=y_i64, class_names=np.asarray(EUROSAT_CLASS_NAMES))

    cfg_a = copy.deepcopy(load_config(EUROSAT_CONFIG_PATH))
    cfg_a["data"]["dataset_path"] = str(npz_a)
    cfg_a["dataset"]["splits"] = split_counts
    cfg_a["dataset"]["dataloader"]["batch_size"] = 16

    cfg_b = copy.deepcopy(cfg_a)
    cfg_b["data"]["dataset_path"] = str(npz_b)

    bundle_a = build_dataloaders(cfg_a)
    bundle_b = build_dataloaders(cfg_b)
    assert bundle_a.standardizer is not None
    assert bundle_b.standardizer is not None
    assert np.allclose(bundle_a.standardizer.mean, bundle_b.standardizer.mean, atol=0.0)
    assert np.allclose(bundle_a.standardizer.std, bundle_b.standardizer.std, atol=0.0)


def test_load_validate_dry_run_and_mock_factory_eurosat_config(tmp_path: Path) -> None:
    """Validate configs/gpu_sbc_eurosat.yaml, offline dry-run, and factory model feeding."""
    cfg = load_config(EUROSAT_CONFIG_PATH)
    validate_config(cfg)

    assert cfg["target"]["name"] == "gpu_sbc"
    assert cfg["target"]["runtime"] == "tensorrt"
    assert cfg["data"]["source"] == "file"
    assert cfg["data"]["dataset_path"] == "data/raw/eurosat_rgb.npz"
    assert cfg["dataset"]["type"] == "eurosat"
    assert cfg["dataset"]["image_size"] == 64
    assert cfg["dataset"]["num_channels"] == 3
    assert cfg["dataset"]["num_classes"] == 10
    assert tuple(cfg["dataset"]["class_names"]) == EUROSAT_CLASS_NAMES
    assert cfg["model"]["architecture"] == "edge_vision_2d_cnn"
    assert cfg["model"]["image_size"] == 64

    # Dry-run succeeds even without downloaded data/raw/eurosat_rgb.npz
    dry_cfg = copy.deepcopy(cfg)
    dry_cfg["experiment"]["artifacts_dir"] = str(tmp_path / "dry_artifacts")
    dry_summary = run_pipeline(dry_cfg, dry_run=True)
    assert dry_summary["target"] == "gpu_sbc"
    assert all(stage["status"] == "planned" for stage in dry_summary["stages"].values())
    assert run_pipeline_main(["--config", str(EUROSAT_CONFIG_PATH), "--dry-run"]) == 0

    proc = subprocess.run(
        [sys.executable, "run_pipeline.py", "--config", str(EUROSAT_CONFIG_PATH), "--dry-run"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    # Mismatched model.image_size must fail config validation loudly
    bad_img = copy.deepcopy(cfg)
    bad_img["model"]["image_size"] = 32
    with pytest.raises(ValueError, match="model.image_size"):
        validate_config(bad_img)

    # Factory works from both .npz archive and class-folder tree
    mock_folder = _write_mock_eurosat_folder(tmp_path / "folder_ds", per_class=4, image_size=64)
    folder_cfg: dict[str, Any] = copy.deepcopy(cfg)
    folder_cfg["data"]["dataset_path"] = str(mock_folder)
    folder_cfg["dataset"]["splits"] = {"train": 10, "val": 10, "calibration": 10, "test": 10}
    folder_cfg["dataset"]["dataloader"]["batch_size"] = 8

    bundle = build_dataloaders(folder_cfg)
    assert bundle.input_shape == (1, 3, 64, 64)
    assert bundle.class_names == EUROSAT_CLASS_NAMES
    x_b, y_b = next(iter(bundle.train_loader))
    assert x_b.shape[1:] == (3, 64, 64)
    assert int(y_b.min()) >= 0 and int(y_b.max()) <= 9

    model = build_model(folder_cfg).eval()
    with torch.no_grad():
        logits = model(x_b)
    assert logits.shape == (x_b.shape[0], 10)
