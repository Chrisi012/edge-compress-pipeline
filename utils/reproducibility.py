"""Deterministic seeding and DataLoader reproducibility helpers."""

from __future__ import annotations

import os
import random
from collections.abc import Callable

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

    def _init_worker(worker_id: int) -> None:
        worker_seed = (int(seed) + int(worker_id)) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_worker
