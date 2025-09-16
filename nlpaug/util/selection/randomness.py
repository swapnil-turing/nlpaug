"""
Randomness utility module for nlpaug.

This module provides utilities for managing random number generation across different libraries
(PyTorch, NumPy, and Python's built-in random module) to ensure reproducible results.
"""

try:
    import torch
except ImportError:
    # No installation required if not using this function
    pass
import numpy as np
import random


class Randomness:
    """
    Utility class for managing random number generation across multiple libraries.

    This class provides a centralized way to set random seeds for PyTorch, NumPy,
    and Python's built-in random module to ensure reproducible results in NLP
    augmentation tasks.
    """

    @staticmethod
    def seed(seed):
        """
        Set the random seed for all supported random number generators.

        This method ensures reproducible results by setting the same seed across:
        - Python's built-in random module
        - NumPy's random number generator
        - PyTorch's random number generator (if available)
        - PyTorch's CUDA random number generator (if CUDA is available)

        Args:
            seed (int): The seed value to use for all random number generators.
                      Should be a non-negative integer for best results.

        Note:
            If PyTorch is not installed or CUDA is not available, the corresponding
            seeding operations will be silently skipped.
        """
        random.seed(seed)
        np.random.seed(seed)
        try:
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        except:
            pass
