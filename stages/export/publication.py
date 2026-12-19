"""Recoverable single-writer Stage 4 publication with a last-written inventory."""

import json
import os
import tempfile
from pathlib import Path

from utils.artifacts import atomic_write_bytes, atomic_write_json, file_sha256

INVENTORY = "export_inventory.json"
JOURNAL = ".export-rollback"


def recover(manager, allowed):
    """Restore the prior generation. A second interruption can replay the same journal."""
    journal = manager.experiment_dir / JOURNAL
    if not journal.exists():
        return
    if journal.is_symlink():
        raise ValueError("Invalid export rollback directory")
    records = json.loads((journal / "backups.json").read_text(encoding="utf-8"))
    if not records or not set(records) <= allowed:
        raise ValueError("Incompatible export recovery journal")
    for name, old in records.items():
        dest = manager.artifact_path(name)
        if old is None:
            dest.unlink(missing_ok=True)
        else:
            backup = journal / name
            if file_sha256(backup) != old:
                raise ValueError("Damaged export recovery journal")
            atomic_write_bytes(dest, backup.read_bytes())
    with tempfile.TemporaryDirectory(dir=manager.experiment_dir) as tmp:
        os.replace(journal, Path(tmp) / "restored")


def publish(manager, tmp, names, stale, metrics_name, metrics):
    """Back up all affected names before replacing the first file, including sidecars."""
    root = manager.experiment_dir
    journal = root / JOURNAL
    if journal.exists():
        raise ValueError("Unfinished export publication")
    sidecars = {metrics_name: metrics}
    if "hardware" in metrics:
        sidecars["hardware_report.json"] = metrics["hardware"]
    for name, data in sidecars.items():
        atomic_write_json(tmp / name, data)
    files = sorted(names | sidecars.keys())
    atomic_write_json(
        tmp / INVENTORY, {"schema": 1, "files": {name: file_sha256(tmp / name) for name in files}}
    )
    files.append(INVENTORY)
    backup = tmp / "previous"
    backup.mkdir()
    records = {}
    for name in set(files) | stale:
        dest = manager.artifact_path(name)
        records[name] = file_sha256(dest) if dest.exists() else None
        if records[name]:
            atomic_write_bytes(backup / name, dest.read_bytes())
    atomic_write_json(backup / "backups.json", records)
    os.replace(backup, journal)
    try:
        for name in stale:
            manager.artifact_path(name).unlink(missing_ok=True)
        for name in files:
            os.replace(tmp / name, manager.artifact_path(name))
        os.replace(journal, backup)
    except BaseException:
        recover(manager, set(records))
        raise


def verify_inventory(manager, metrics_name, metrics):
    if (manager.experiment_dir / JOURNAL).exists() or not manager.metrics_exists(INVENTORY):
        raise ValueError("Export provenance mismatch: incomplete publication")
    hashes = dict(metrics["artifact_sha256"])
    for name in [metrics_name, *(["hardware_report.json"] if "hardware" in metrics else [])]:
        if not manager.metrics_exists(name):
            raise ValueError(f"Export provenance mismatch: missing {name}")
        hashes[name] = file_sha256(manager.metrics_path(name))
    if manager.load_metrics(INVENTORY) != {"schema": 1, "files": hashes}:
        raise ValueError("Export provenance mismatch: changed quality or artifact inventory")
