"""Multi-threaded Gaussian and maximum filters for 2-D images, and a few helpers."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from scipy import ndimage

PARTS = 8


def along_both(filter1d: Callable, a: np.ndarray) -> np.ndarray:
    """Filter along the columns, then along the rows, in parallel strips."""
    for axis in (0, 1):
        strips = np.array_split(a, PARTS, 1 - axis)
        with ThreadPoolExecutor(PARTS) as pool:  # one per call: a lasting one would hang in forked processes
            a = np.concatenate([*pool.map(partial(filter1d, axis=axis), strips)], 1 - axis)
    return a


def blur(a: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    return along_both(partial(ndimage.gaussian_filter1d, sigma=sigma, truncate=truncate), a)


def highest(a: np.ndarray, size: float) -> np.ndarray:
    """Maximum of the square around each px, `size` px a side (odd, else one more)."""
    return along_both(partial(ndimage.maximum_filter1d, size=int(size) | 1), a)


def binned(a: np.ndarray, k: int) -> np.ndarray:
    """Means of k x k px of one or more planes, without the rest at the end of a side."""
    h, w = (n // k for n in a.shape[-2:])
    return a[..., : h * k, : w * k].reshape(*a.shape[:-2], h, k, w, k).mean((-3, -1), dtype=np.float32)


def ramp(a: np.ndarray, low: float, high: float) -> np.ndarray:
    """0 up to `low`, 1 from `high` on, linear in between."""
    return np.clip((a - low) / (high - low), 0, 1)


def mad(a: np.ndarray) -> float:
    """Robust standard deviation, from the median absolute deviation."""
    return float(1.4826 * np.median(np.abs(a - np.median(a))))


def noise_sigma(y: np.ndarray) -> float:
    """Px noise from diagonal differences 2 px apart. Too high on gradients, unlike Calm's slower one."""
    return mad(y[2:, 2:] - y[:-2, :-2]) / np.sqrt(2)
