"""Measurements on an image and its header: pixel scale, star width, noise."""

import contextlib
import math
import warnings

import numpy as np
import sep
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from astropy.wcs.utils import proj_plane_pixel_scales
from scipy import ndimage, optimize, stats
from scipy.spatial import KDTree

from aletheia.filters import blur, mad

SKY_MIN = 20  # noise units: lowest sky level told to the net, for images whose sky was subtracted
sep.set_extract_pixstack(10_000_000)  # px per object: a nebula can fill the image
sep.set_sub_object_limit(100_000)  # merged stars per object: globular clusters have thousands


def number(header: fits.Header, name: str) -> float:
    """Header value, also from text; NaN if missing."""
    try:
        return float(header[name])
    except (KeyError, TypeError, ValueError, fits.VerifyError):
        return math.nan


def pixel_scale(header: fits.Header) -> float | None:
    """ "/px from the WCS, else from pixel size and focal length."""
    # XPIXSZ includes the binning
    scales = [206.265 * number(header, "XPIXSZ") / (number(header, "FOCALLEN") or math.nan)]
    with contextlib.suppress(ValueError, TypeError), warnings.catch_warnings():  # broken WCS
        warnings.simplefilter("ignore", FITSFixedWarning)
        sky = WCS(header, naxis=2).celestial
        if sky.has_celestial:
            scales.insert(0, float(np.mean(proj_plane_pixel_scales(sky)) * 3600))
    return next((s for s in scales if 0.01 <= s <= 100), None)


def shift_between(a: np.ndarray, b: np.ndarray) -> tuple[int, int] | None:
    """Offset in px (y, x) of the stars in b from those in a; None if too few match."""
    size = 1024
    box = tuple(slice(max(n - size, 0) // 2, max(n - size, 0) // 2 + size) for n in a.shape)
    fine = [p[box] - blur(p[box], 4) for p in (a, b)]
    stars = [np.clip(f / mad(f), 3, 30) - 3 for f in fine]
    fa, fb = map(np.fft.rfft2, stars)
    match = np.fft.irfft2(fa.conj() * fb, stars[0].shape)
    if match.max() < 0.3 * np.prod([np.linalg.norm(s) for s in stars]):  # 1 for equal images, up to .26 by chance
        return None
    at = np.unravel_index(match.argmax(), match.shape)
    y, x = (int(i) if i <= n // 2 else int(i) - n for i, n in zip(at, match.shape, strict=True))
    return y, x


def ground(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Background under the stars."""
    return sep.Background(np.ascontiguousarray(image, np.float32), mask=mask, bw=32, bh=32, fw=3, fh=3).back()


def sky_level(image: np.ndarray) -> float:
    """Background level in the darkest places."""
    return float(np.percentile(ground(image), 2))


def noise_sigma(image: np.ndarray) -> float:
    """Px noise, from each px minus the mean of two px 4 px away: cancels gradients and avoids correlated neighbours.
    Without sources, borders and px of exactly 0 (saturated px in image - result)."""
    a = np.asarray(image, np.float32)[64:-64, 64:-64]
    good = a != 0
    flat = np.where(good, a, np.median(a[good][::7])).astype(np.float32)
    flat = flat - ground(flat, ~good)
    label, _ = ndimage.label((flat > 3 * mad(flat[good][::5])) & good)
    size = np.bincount(label.ravel())
    size[0] = 0
    good &= ~ndimage.binary_dilation(size[label] >= 5, iterations=4)

    def off(b: np.ndarray, ok: np.ndarray) -> np.ndarray:
        return ((b[8:] + b[:-8]) / 2 - b[4:-4])[ok[8:] & ok[:-8] & ok[4:-4]]

    # variance 1 + 1/2
    return mad(np.concatenate([off(a, good), off(a.T, good.T)])) / math.sqrt(1.5)


# px: star FWHM by a Moffat fit, as for --fwhm, and by the Gaussian fit below
AS_MOFFAT, AS_GAUSSIAN = (1, 2, 3.5, 5, 7, 9), (1.2, 2.23, 3.86, 5.48, 7.44, 9.1)


def gaussian_fwhm(image: np.ndarray, sigma: float, saturation: float = math.inf) -> float:
    """Mean Gaussian FWHM (px) of up to 100 isolated, unsaturated stars, without broader sources such as knots of a
    nebula."""
    sky = ground(image)
    flat = np.ascontiguousarray(image - sky, np.float32)
    found = sep.extract(flat, 5, err=sigma, minarea=5)
    at = np.c_[found["y"], found["x"]]
    snr = found["flux"] / (sigma * np.sqrt(np.maximum(found["npix"], 1)))
    good = (found["flag"] == 0) & (KDTree(at).query(at, 2)[0][:, 1] > 20) & (snr > 20) & (snr < 1000)
    good &= (found["b"] / found["a"] > 0.7) & np.all((at > 16) & (at < np.array(image.shape) - 16), 1)
    good &= found["peak"] < 0.5 * (saturation - float(np.median(sky)))
    if good.sum() < 3:
        few = f"too few clear stars to measure ({good.sum()})"
        raise ValueError(f"{few}: give the star width (FWHM) in px with --fwhm, after Sharpen often about 1.2")
    at = np.round(at[good][np.argsort(-snr[good])]).astype(int)
    stamps = np.array([flat[y - 5 : y + 6, x - 5 : x + 6] for y, x in at])
    over = stamps - np.median(stamps[:, (0, -1)], (1, 2), keepdims=True)
    peaked = over[:, 4:7, 4:7].sum((1, 2)) / np.abs(over).sum((1, 2))
    stars = (stamps / over.sum((1, 2), keepdims=True))[peaked > 0.7 * np.percentile(peaked, 90)][:100]
    star = np.clip(stats.trim_mean(stars, 0.2), 0, None)
    return gaussian_fit(np.pad((star / star.sum()).astype(np.float32), 2))


def gaussian_fit(star: np.ndarray) -> float:
    r = len(star) // 2
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]

    def miss(p: np.ndarray) -> np.ndarray:
        top, sigma, x, y, under = p
        return (top * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2)) + under - star).ravel()

    fit, _ = optimize.leastsq(miss, [star.max(), 1.5, 0, 0, 0])
    return float(2.3548 * abs(fit[1]))


def expected_noise(light: np.ndarray, sigma: float, sky: float) -> np.ndarray:
    """Noise of px with this light relative to the sky's, as in `noise_map`."""
    q = max(sky, SKY_MIN * sigma)
    return np.sqrt(np.maximum(q + light - sky, 0.05 * q) / q)


def noisy_borders(image: np.ndarray, sigma: float, sky: float) -> np.ndarray | None:
    """Relative noise of a stack's borders, where fewer exposures overlap; None if they are not noisier."""
    c = border_noise(image, sigma, sky)[:, None] * border_noise(image.T, sigma, sky)
    return np.minimum(c, 8).astype(np.float32) if c.max() > 1.25 else None


def border_noise(a: np.ndarray, sigma: float, sky: float) -> np.ndarray:
    """Noise of each row relative to the middle, from both ends up to the first quiet strip; 1 from there on."""
    k, n = 8, len(a) // 8
    strips = np.split(a, range(k, n * k, k))
    # px 3 apart are hardly correlated
    c = np.array([np.median(np.abs(s[:, 3::2] - s[:, :-3:2])) for s in strips])
    c /= [expected_noise(np.median(s[:, ::4]), sigma, sky) for s in strips]
    c = np.maximum(c / np.median(c[n // 4 : -n // 4]), 1)
    for end in (c[: (n + 1) // 2], c[::-1][: (n + 1) // 2]):  # views: this changes c
        end[np.logical_or.accumulate(end < 1.1)] = 1
    return np.interp((np.arange(len(a)) + 0.5) / k - 0.5, np.arange(n), c)


def uneven_noise(image: np.ndarray, out: np.ndarray, sigma: float, sky: float) -> np.ndarray | None:
    """Noise relative to what the net was told, 1 on average; None if even within 25 %. Rotated frames and mosaics can
    be twice as noisy in places."""
    k = 64
    h, w = (n // k * k for n in image.shape)
    squares = lambda a: a[:h, :w].reshape(h // k, k, w // k, k)
    c = np.median(np.abs(squares(image - out)), (1, 3)) / expected_noise(squares(out).mean((1, 3)), sigma, sky)
    if (middle := np.median(c)) <= 0:
        return None
    c = np.where(c > 0.2 * middle, c / middle, 1)  # 1 for squares without data
    c = blur(ndimage.median_filter(c.astype(np.float32), 3, mode="nearest"), 0.7)
    low, high = np.percentile(c, (5, 95))
    if high < 1.25 * low:
        return None
    at = [np.clip((np.arange(n) + 0.5) / k - 0.5, 0, m - 1) for n, m in zip(image.shape, c.shape, strict=True)]
    c = ndimage.map_coordinates(c, np.meshgrid(*at, indexing="ij"), order=1)
    return np.clip(c, 0.5, 2.5).astype(np.float32)
