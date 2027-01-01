"""Measurements on an image: noise, star widths, star shapes and positions."""

import logging
import math
from typing import NamedTuple

import numpy as np
import sep
from scipy import ndimage, optimize
from scipy.spatial import KDTree

from aletheia.filters import noise_sigma

log = logging.getLogger("aletheia")

HALF = 12  # px, half the stamp of a star
BROADEST = 16  # px, widest star that is fitted
sep.set_extract_pixstack(10_000_000)  # px per object: a galaxy can fill the image
sep.set_sub_object_limit(100_000)  # merged stars per object: globular clusters have thousands


def over_sky(y: np.ndarray, size: int = 64) -> np.ndarray:
    """y minus its background, measured in squares of `size` px."""
    return y - sep.Background(y, bw=size, bh=size).back()


def moffat_fwhm(y: np.ndarray) -> float:
    """Median Moffat FWHM (px) of up to 60 bright, unsaturated stars; NaN with fewer than 3. Only of the narrow ones, as
    many points in a nebula are broader knots."""
    y = over_sky(y.astype(float), 32)
    sigma = noise_sigma(y)
    found = sep.extract(y, 15, err=sigma, minarea=5)
    at = np.rint([found["y"], found["x"]]).astype(int).T
    inside = ((at >= HALF) & (at < np.array(y.shape) - HALF)).all(1)
    good = inside & (found["flag"] == 0) & (found["peak"] < 0.5 * y.max())
    brightest = at[good][np.argsort(-found["peak"][good])][:60]
    widths = np.array([fit_fwhm(y, *star) for star in brightest])
    widths = widths[widths < 0.99 * BROADEST]  # else it is no star
    stars = widths[widths < 2 * np.percentile(widths, 20)] if len(widths) else widths
    return float(np.median(stars)) if len(stars) >= 3 else math.nan


def star_widths(planes: np.ndarray) -> list[float]:
    """Star width per colour, or the mean of the others where it cannot be measured."""
    widths = np.array([moffat_fwhm(p) for p in planes])
    unknown = np.isnan(widths)
    if unknown.all():
        raise ValueError(
            "too few clear stars: is the image linear? If so, give the star width (FWHM) in px with --fwhm, "
            "after Sharpen often about 1.2"
        )
    if unknown.any():
        log.warning("a colour has too few clear stars to measure: it is taken to be as sharp as the others")
    return np.where(unknown, np.nanmean(widths), widths).tolist()


def fit_fwhm(y: np.ndarray, y0: int, x0: int) -> float:
    stamp = y[y0 - HALF : y0 + HALF + 1, x0 - HALF : x0 + HALF + 1]
    v = np.arange(-HALF, HALF + 1)

    def miss(p: np.ndarray) -> np.ndarray:
        top, x, y, fwhm, beta = p
        r2 = (v - x) ** 2 + (v[:, None] - y) ** 2
        return (top * (1 + 4 * r2 / fwhm**2 * (2 ** (1 / beta) - 1)) ** -beta - stamp).ravel() / stamp.max()

    low, high = (0, -3, -3, 0.8, 1.2), (np.inf, 3, 3, BROADEST, 12)
    return optimize.least_squares(miss, (stamp.max(), 0, 0, 3, 3), bounds=(low, high), max_nfev=40).x[3]


class Lonely(NamedTuple):
    """Isolated, clear, unsaturated stars: centred, without background, scaled to a flux of 1."""

    stamps: np.ndarray  # (n, side, side)
    at: np.ndarray  # (n, 2) y, x
    light: np.ndarray  # (n,)
    found: np.ndarray  # (m, 2) y, x of everything found
    sigma: float
    most: float  # brighter peaks may be saturated
    r: np.ndarray  # (side, side) px from the centre


def lonely_stars(y: np.ndarray, fwhm: float) -> Lonely:
    flat = over_sky(y)
    sigma = noise_sigma(y)
    found = sep.extract(flat, 10, err=sigma, minarea=5, deblend_nthresh=1)
    half, most = int(np.ceil(4 * fwhm)), 0.4 * flat.max()
    at = np.rint([found["y"], found["x"]]).astype(int).T
    inside = ((at > half) & (at < np.array(y.shape) - half - 1)).all(1)
    alone = KDTree(at).query(at, k=2)[0][:, 1] > 4 * fwhm
    good = inside & alone & (found["flag"] == 0) & (found["peak"] > 25 * sigma) & (found["peak"] < most)
    v = np.arange(-half, half + 1)
    r = np.hypot(v[:, None], v)
    fade = np.cos(np.clip((r / fwhm - 1.8) / 0.8, 0, 1) * np.pi / 2) ** 2
    stamps, places, light = [], [], []
    for a, b in at[good]:
        c = flat[a - half : a + half + 1, b - half : b + half + 1]
        c = c - np.median(c[r > 3.3 * fwhm])
        w = c * (r < 1.4 * fwhm)
        off = np.array([w.sum(1) @ v, w.sum(0) @ v]) / w.sum()
        if np.abs(off).max() < 1.5:  # else a defect or no star
            c = ndimage.shift(c, -off, order=3) * fade
            light.append(c[r < 1.1 * fwhm].sum())
            stamps.append(c / light[-1])
            places.append((a, b))
    arrays = np.array(stamps), np.array(places), np.array(light)
    return Lonely(*arrays, at, sigma, most, r)


class Shape(NamedTuple):
    length: float  # length over width
    second: float
    width: float  # px, standard deviation across its length


def star_shape(star: np.ndarray, r: np.ndarray, fwhm: float) -> Shape:
    star = star - np.median(star[r > 0.8 * r[0, len(r) // 2]])
    y, x = np.unravel_index(np.argmax(np.where(r < fwhm, star, -np.inf)), star.shape)
    v = np.arange(len(star))
    y, x = v[:, None] - y, v - x
    for _ in range(4):
        w = star * np.exp(-(y**2 + x**2) / 8)
        y, x = y - (w * y).sum() / w.sum(), x - (w * x).sum() / w.sum()
    w = w.clip(0)  # total + bent is twice the variance along the star, total - bent twice that across
    total, bent = (w * (x**2 + y**2)).sum(), np.hypot((w * (x**2 - y**2)).sum(), 2 * (w * x * y).sum())
    peaks = np.sort(star[(star == ndimage.maximum_filter(star, 3)) & (r < 2 * fwhm)])[::-1]
    second = peaks[1] / peaks[0] if len(peaks) > 1 else 0.0
    short = max(total - bent, 1e-6 * total)
    return Shape(((total + bent) / short) ** 0.5, second, (short / w.sum() / 2) ** 0.5)


def star_centres(y: np.ndarray, at: np.ndarray, fwhm: float) -> np.ndarray:
    flat = over_sky(y)
    column, row, _ = sep.winpos(flat, *at.T[::-1].astype(float), fwhm / 2.355)
    return np.c_[row, column] - at
