"""Seed control + mean/std helpers (SOP-7.7: seeds must be reported)."""
import random
import numpy as np

SEEDS = [0, 1, 2]


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(s)
    except ImportError:
        pass


def mean_std(values):
    """Mean and sample std (ddof=1) over seeds. std=0 if only one value."""
    a = np.asarray(list(values), dtype=float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
