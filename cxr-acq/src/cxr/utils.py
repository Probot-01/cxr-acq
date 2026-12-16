"""Small utilities shared by every component."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> int:
    """Seed Python, NumPy and (if installed) PyTorch.

    Input: integer seed (default seeds in this project are 0, 1, 2).
    Output: the seed, so callers can log it. LightGBM and samplers take the seed
    from the config directly.
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is optional on machines that only run CPU steps
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
