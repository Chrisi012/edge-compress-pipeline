"""Deterministic seeding and DataLoader reproducibility helpers."""

from __future__ import annotations

import os
import random
from collections.abc import Callable
from functools import partial

import numpy as np
import torch


def set_deterministic_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Args:
        seed: Non-negative integer random seed used across all RNG backends.
        deterministic: If True, enable PyTorch deterministic algorithm checks
            and disable cuDNN autotuning.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # warn_only=True avoids hard crashes on CPU ops that lack deterministic kernels
        # while still enforcing determinism on Conv1d, Linear, and pooling operations.
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def make_torch_generator(seed: int) -> torch.Generator:
    """Create an isolated CPU PyTorch Generator seeded deterministically.

    Args:
        seed: Integer seed for the generator.

    Returns:
        Seeded ``torch.Generator`` suitable for ``DataLoader(generator=...)``.
    """
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def make_worker_init_fn(seed: int) -> Callable[[int], None]:
    """Create a DataLoader ``worker_init_fn`` deriving per-worker RNG seeds.

    Args:
        seed: Base experiment seed.

    Returns:
        Callable accepting ``worker_id`` that seeds Python and NumPy inside
        DataLoader worker subprocesses.
    """

    return partial(_init_worker, seed=seed)


def _init_worker(worker_id: int, *, seed: int) -> None:
    """A module-level initializer supports Windows spawn workers."""
    worker_seed = (int(seed) + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def reset_training_rng(loader: torch.utils.data.DataLoader, seed: int) -> None:
    """Replay the same sampler stream, Python/NumPy/PyTorch RNGs, and dropout sequence."""
    if loader.generator is None:
        raise ValueError("A dedicated training DataLoader generator is required")
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    loader.generator.manual_seed(loader.generator.initial_seed())
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)


def loader_settings(cfg, split):
    """Sample order is independent of synthetic generation and model RNG streams."""
    dl = cfg["dataset"].get("dataloader", {})
    exp = cfg["experiment"]
    seed = int(exp.get("order_seed", exp["seed"]))
    offset = {"train": 0, "val": 10000, "calibration": 20000, "test": 30000}[split]
    return dict(batch_size=int(dl.get("batch_size", 64)), num_workers=int(dl.get("num_workers", 0)),
                shuffle=split == "train", drop_last=False, generator_seed=seed + offset)


def make_loader(dataset, cfg, split):
    settings = loader_settings(cfg, split)
    seed = settings.pop("generator_seed")
    return torch.utils.data.DataLoader(
        dataset, **settings, generator=make_torch_generator(seed),
        worker_init_fn=make_worker_init_fn(seed) if settings["num_workers"] else None,
    )
