"""Helper to download, checksum-verify, and convert EuroSAT RGB to compressed NPZ.

Usage:
    python scripts/download_eurosat.py
    python scripts/download_eurosat.py --dest-dir data/raw --keep-zip
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
EUROSAT_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
EUROSAT_SHA256 = "b4f5b234ecb7d7ff9c6cddb046543b4717c53fd6e9815be6c0e80cc614f51b90"

# Official PyTorch torchvision / TorchGeo pinned mirror used if Zenodo rate-limits
# or blocks cloud VM IP ranges (never used when a custom --url is provided).
EUROSAT_FALLBACK_URL = (
    "https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
    "c4629ffcef452ee1dd8025fb71c57a0dfb4ba61c/EuroSAT.zip"
)
EUROSAT_FALLBACK_MD5 = "c8fa014336c82ac7804f0398fcb19387"
EUROSAT_FALLBACK_SHA256 = "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"

DEFAULT_DEST_DIR = Path("data/raw")
ZIP_FILENAME = "EuroSAT_RGB.zip"
EXTRACTED_DIRNAME = "EuroSAT_RGB"
NPZ_FILENAME = "eurosat_rgb.npz"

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
IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


def compute_md5(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hexadecimal MD5 digest of ``file_path``."""
    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().lower()


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``file_path``."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_checksums(
    file_path: Path,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, str]:
    """Verify ``file_path`` against MD5 and/or SHA-256 checksums."""
    if not expected_md5 and not expected_sha256:
        raise ValueError("At least one of expected_md5 or expected_sha256 must be provided.")

    actual_md5 = compute_md5(file_path)
    actual_sha256 = compute_sha256(file_path)

    if expected_md5:
        exp_md5 = expected_md5.strip().lower()
        if actual_md5 != exp_md5:
            raise ValueError(
                f"MD5 verification failed for {file_path}: expected {exp_md5}, got {actual_md5}"
            )
    if expected_sha256:
        exp_sha = expected_sha256.strip().lower()
        if actual_sha256 != exp_sha:
            raise ValueError(
                f"SHA-256 verification failed for {file_path}: "
                f"expected {exp_sha}, got {actual_sha256}"
            )

    return {"md5": actual_md5, "sha256": actual_sha256}


def download_file(url: str, dest_path: Path, timeout: int = 120) -> Path:
    """Download ``url`` atomically into ``dest_path`` via a temporary ``.part`` file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "edge-compress-pipeline/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with part_path.open("wb") as out_handle:
                shutil.copyfileobj(response, out_handle)
        part_path.replace(dest_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
    return dest_path


def _is_macos_metadata_entry(filename: str) -> bool:
    """Return True for macOS AppleDouble/resource-fork archive metadata entries."""
    parts = Path(filename).parts
    return (
        filename == "__MACOSX"
        or filename.startswith("__MACOSX/")
        or any(part.startswith("._") for part in parts)
    )


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> Path:
    """Extract ``zip_path`` safely into ``dest_dir``, preventing zip-slip traversal.

    Skips macOS metadata artifacts (``__MACOSX/`` and ``._*``) and validates
    every member path against ``dest_dir.resolve()`` before writing any file.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as archive:
        safe_members: list[tuple[zipfile.ZipInfo, Path]] = []
        for member in archive.infolist():
            if _is_macos_metadata_entry(member.filename):
                continue
            member_path = Path(member.filename)
            if member_path.is_absolute():
                raise ValueError(
                    f"Unsafe absolute path in archive entry: '{member.filename}'"
                )
            target_path = (resolved_root / member_path).resolve()
            if not target_path.is_relative_to(resolved_root):
                raise ValueError(
                    f"Zip-slip path traversal detected in archive entry: '{member.filename}'"
                )
            if target_path == resolved_root and not member.is_dir():
                raise ValueError(f"Invalid archive member path: '{member.filename}'")
            safe_members.append((member, target_path))

        for member, target_path in safe_members:
            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member, "r") as src, target_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    return dest_dir


def find_eurosat_class_root(
    extracted_dir: Path,
    expected_classes: Sequence[str] = EUROSAT_CLASS_NAMES,
) -> Path:
    """Locate the directory containing all EuroSAT class subdirectories."""
    required = tuple(expected_classes)

    def _has_all_classes(candidate: Path) -> bool:
        return candidate.is_dir() and all((candidate / cls_name).is_dir() for cls_name in required)

    candidates: list[Path] = [
        extracted_dir,
        extracted_dir / EXTRACTED_DIRNAME,
        extracted_dir / EXTRACTED_DIRNAME / EXTRACTED_DIRNAME,
        extracted_dir / "2750",
        extracted_dir / "eurosat" / "2750",
    ]
    if extracted_dir.is_dir():
        for child in sorted(extracted_dir.iterdir()):
            if child.is_dir():
                candidates.append(child)
                for grandchild in sorted(child.iterdir()):
                    if grandchild.is_dir():
                        candidates.append(grandchild)

    for candidate in candidates:
        if _has_all_classes(candidate):
            return candidate

    raise FileNotFoundError(
        f"Could not locate EuroSAT class folders {required} inside {extracted_dir}"
    )


def convert_eurosat_folders_to_npz(
    class_root: Path,
    npz_path: Path,
    class_names: Sequence[str] = EUROSAT_CLASS_NAMES,
    image_size: int = 64,
) -> dict[str, Any]:
    """Decode EuroSAT class folders deterministically into ``(N, 3, H, W)`` uint8 NPZ."""
    ordered_classes = tuple(class_names)
    records: list[tuple[Path, int]] = []

    for cls_idx, cls_name in enumerate(ordered_classes):
        cls_dir = class_root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Missing EuroSAT class folder: {cls_dir}")
        img_paths = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        if not img_paths:
            raise ValueError(f"EuroSAT class folder contains no images: {cls_dir}")
        for img_path in img_paths:
            records.append((img_path, cls_idx))

    total = len(records)
    x = np.empty((total, 3, int(image_size), int(image_size)), dtype=np.uint8)
    y = np.empty(total, dtype=np.int64)

    for idx, (img_path, cls_idx) in enumerate(records):
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            if rgb.size != (image_size, image_size):
                rgb = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)
            arr_hwc = np.asarray(rgb, dtype=np.uint8)
        x[idx] = np.transpose(arr_hwc, (2, 0, 1))
        y[idx] = cls_idx

    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npz_path.with_name(f"{npz_path.stem}.tmp.npz")
    try:
        np.savez(
            tmp_npz,
            X=x,
            y=y,
            class_names=np.asarray(ordered_classes),
        )
        tmp_npz.replace(npz_path)
    except Exception:
        tmp_npz.unlink(missing_ok=True)
        raise

    return {
        "npz_path": str(npz_path),
        "num_samples": total,
        "shape": list(x.shape),
        "class_names": list(ordered_classes),
    }


def _validate_existing_npz(npz_path: Path) -> dict[str, Any] | None:
    """Validate an existing cached EuroSAT NPZ file if present."""
    if not npz_path.is_file():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            if "X" not in data or "y" not in data:
                return None
            x = data["X"]
            y = data["y"]
            if x.ndim != 4 or x.shape[1] != 3 or x.shape[0] <= 0 or y.shape != (x.shape[0],):
                return None
            cls_names = (
                [str(v) for v in data["class_names"].tolist()]
                if "class_names" in data
                else list(EUROSAT_CLASS_NAMES)
            )
            return {
                "npz_path": str(npz_path),
                "num_samples": int(x.shape[0]),
                "shape": [int(d) for d in x.shape],
                "class_names": cls_names,
            }
    except Exception:
        return None


def download_and_prepare_eurosat(
    dest_dir: Path | str = DEFAULT_DEST_DIR,
    url: str = EUROSAT_URL,
    expected_md5: str | None = None,
    expected_sha256: str | None = None,
    force: bool = False,
    keep_zip: bool = False,
    keep_extracted: bool = False,
    image_size: int = 64,
) -> tuple[Path, dict[str, Any]]:
    """Download, verify checksum, safely extract, and convert EuroSAT RGB to NPZ."""
    dest_root = Path(dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    npz_path = dest_root / NPZ_FILENAME
    zip_path = dest_root / ZIP_FILENAME
    extract_dir = dest_root / EXTRACTED_DIRNAME

    if not force:
        cached = _validate_existing_npz(npz_path)
        if cached is not None:
            cached["cached"] = True
            return npz_path, cached

    if force:
        npz_path.unlink(missing_ok=True)
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        zip_path.unlink(missing_ok=True)

    is_default_url = url == EUROSAT_URL and expected_md5 is None and expected_sha256 is None
    active_url = url
    active_md5 = EUROSAT_MD5 if (url == EUROSAT_URL and expected_md5 is None) else expected_md5
    active_sha256 = (
        EUROSAT_SHA256 if (url == EUROSAT_URL and expected_sha256 is None) else expected_sha256
    )

    if not zip_path.is_file():
        try:
            download_file(url=active_url, dest_path=zip_path)
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            if not is_default_url:
                raise
            print(
                f"Primary Zenodo URL unavailable ({exc}); falling back cleanly to pinned "
                "PyTorch torchvision/TorchGeo Hugging Face EuroSAT mirror..."
            )
            active_url = EUROSAT_FALLBACK_URL
            active_md5 = EUROSAT_FALLBACK_MD5
            active_sha256 = EUROSAT_FALLBACK_SHA256
            download_file(url=active_url, dest_path=zip_path)

    try:
        digests = verify_checksums(
            zip_path,
            expected_md5=active_md5,
            expected_sha256=active_sha256,
        )
    except Exception:
        zip_path.unlink(missing_ok=True)
        raise

    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    safe_extract_zip(zip_path=zip_path, dest_dir=extract_dir)
    class_root = find_eurosat_class_root(extract_dir)
    npz_meta = convert_eurosat_folders_to_npz(
        class_root=class_root,
        npz_path=npz_path,
        class_names=EUROSAT_CLASS_NAMES,
        image_size=image_size,
    )

    if not keep_zip:
        zip_path.unlink(missing_ok=True)
    if not keep_extracted and extract_dir.exists():
        shutil.rmtree(extract_dir)

    npz_meta.update(
        {
            "cached": False,
            "source_url": active_url,
            "md5": digests["md5"],
            "sha256": digests["sha256"],
        }
    )
    return npz_path, npz_meta


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the EuroSAT RGB download and conversion helper."""
    parser = argparse.ArgumentParser(
        description="Download, checksum-verify, and package EuroSAT RGB into uint8 NPZ."
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=DEFAULT_DEST_DIR,
        help="Destination parent directory (default: data/raw).",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=EUROSAT_URL,
        help="Archive URL to download.",
    )
    parser.add_argument(
        "--md5",
        type=str,
        default=None,
        help="Optional expected MD5 hex digest (defaults to official dataset checksum).",
    )
    parser.add_argument(
        "--sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest (defaults to official dataset checksum).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-conversion even if eurosat_rgb.npz already exists.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Retain the downloaded zip archive after conversion.",
    )
    parser.add_argument(
        "--keep-extracted",
        action="store_true",
        help="Retain extracted EuroSAT JPEG folders after generating eurosat_rgb.npz.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status."""
    args = parse_args(argv)
    npz_path, meta = download_and_prepare_eurosat(
        dest_dir=args.dest_dir,
        url=args.url,
        expected_md5=args.md5,
        expected_sha256=args.sha256,
        force=args.force,
        keep_zip=args.keep_zip,
        keep_extracted=args.keep_extracted,
    )
    if not meta.get("cached"):
        print(f"Source URL       : {meta['source_url']}")
        print(f"Verified MD5     : {meta['md5']}")
        print(f"Verified SHA-256 : {meta['sha256']}")
    else:
        print("Using cached validated EuroSAT NPZ archive.")
    print(f"Dataset ready at : {npz_path} (shape={meta['shape']}, samples={meta['num_samples']})")
    print("Run the benchmark pipeline with:")
    print("  python run_pipeline.py --config configs/gpu_sbc_eurosat.yaml --dry-run")
    print("  python run_pipeline.py --config configs/gpu_sbc_eurosat.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
