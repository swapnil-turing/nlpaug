"""Utilities for controlling randomness across Python, NumPy, and (optionally) PyTorch.

Provides Randomness.seed(seed) to set seeds for Python's random, numpy.random,
and torch (if installed). Torch seeding is best-effort; if torch is unavailable
this no-ops.
"""

try:
    import torch
except ImportError:
    # No installation required if not using this function
    pass
import numpy as np
import random


class Randomness:
    """Helper namespace for reproducibility-related utilities."""

    @staticmethod
    def seed(seed):
        """Seed RNGs across Python, NumPy, and PyTorch (if available).

        Args:
            seed (int): The seed value to use.

        Notes:
            - Silently skips PyTorch if it's not installed.
            - Also seeds CUDA RNGs when torch is present.
        """

        random.seed(seed)
        np.random.seed(seed)
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(2021)
        except:
            pass
