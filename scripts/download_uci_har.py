"""Optional helper to download and SHA-256 verify the official UCI HAR Dataset.

Usage:
    python scripts/download_uci_har.py
    python scripts/download_uci_har.py --dest-dir data/raw --keep-zip
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip"
)
UCI_HAR_SHA256 = "2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0"
DEFAULT_DEST_DIR = Path("data/raw")
DATASET_DIRNAME = "UCI HAR Dataset"
ZIP_FILENAME = "UCI HAR Dataset.zip"

REQUIRED_RELATIVE_FILES: tuple[str, ...] = (
    "train/subject_train.txt",
    "train/y_train.txt",
    "test/subject_test.txt",
    "test/y_test.txt",
    *(
        f"{split}/Inertial Signals/body_{sensor}_{axis}_{split}.txt"
        for split in ("train", "test")
        for sensor in ("acc", "gyro")
        for axis in ("x", "y", "z")
    ),
)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hexadecimal SHA-256 digest of ``file_path``."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_sha256(file_path: Path, expected_sha256: str) -> str:
    """Verify ``file_path`` matches ``expected_sha256`` and return its digest."""
    expected = expected_sha256.strip().lower()
    actual = compute_sha256(file_path)
    if actual != expected:
        raise ValueError(
            f"SHA-256 verification failed for {file_path}: expected {expected}, got {actual}"
        )
    return actual


def download_file(url: str, dest_path: Path, timeout: int = 60) -> Path:
    """Download ``url`` atomically into ``dest_path`` via a temporary ``.part`` file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(f"{dest_path.name}.part")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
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

    return dest_dir / DATASET_DIRNAME


def validate_extracted_dataset(dataset_dir: Path) -> None:
    """Ensure required UCI-HAR split, subject, label, and 6-axis signal files exist."""
    missing = [
        rel for rel in REQUIRED_RELATIVE_FILES if not (dataset_dir / rel).is_file()
    ]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
        raise FileNotFoundError(
            f"Incomplete UCI HAR Dataset in {dataset_dir}; missing: {preview}{suffix}"
        )


def download_and_extract_uci_har(
    dest_dir: Path | str = DEFAULT_DEST_DIR,
    url: str = UCI_HAR_URL,
    expected_sha256: str = UCI_HAR_SHA256,
    force: bool = False,
    keep_zip: bool = False,
) -> Path:
    """Download, SHA-256 verify, and extract the official UCI HAR Dataset."""
    dest_root = Path(dest_dir)
    dataset_dir = dest_root / DATASET_DIRNAME
    zip_path = dest_root / ZIP_FILENAME

    if not force and dataset_dir.is_dir():
        try:
            validate_extracted_dataset(dataset_dir)
            return dataset_dir
        except FileNotFoundError:
            pass

    if force and dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    if force or not zip_path.is_file():
        download_file(url=url, dest_path=zip_path)

    try:
        verify_sha256(zip_path, expected_sha256=expected_sha256)
    except Exception:
        zip_path.unlink(missing_ok=True)
        raise

    safe_extract_zip(zip_path=zip_path, dest_dir=dest_root)
    validate_extracted_dataset(dataset_dir)

    if not keep_zip:
        zip_path.unlink(missing_ok=True)

    return dataset_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the UCI-HAR download helper."""
    parser = argparse.ArgumentParser(
        description="Download and SHA-256 verify the official UCI HAR Dataset."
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
        default=UCI_HAR_URL,
        help="Archive URL to download.",
    )
    parser.add_argument(
        "--sha256",
        type=str,
        default=UCI_HAR_SHA256,
        help="Expected SHA-256 checksum of the downloaded zip archive.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and re-extraction even if the dataset already exists.",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Retain the downloaded zip archive after extraction.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning POSIX exit status."""
    args = parse_args(argv)
    dataset_dir = download_and_extract_uci_har(
        dest_dir=args.dest_dir,
        url=args.url,
        expected_sha256=args.sha256,
        force=args.force,
        keep_zip=args.keep_zip,
    )
    print(f"Verified SHA-256 : {args.sha256.strip().lower()}")
    print(f"Dataset ready at : {dataset_dir}")
    print("Run the benchmark pipeline with:")
    print("  python run_pipeline.py --config configs/imu_esp32_uci_har.yaml --dry-run")
    print("  python run_pipeline.py --config configs/imu_esp32_uci_har.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
