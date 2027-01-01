"""Real noise and real image pairs for training: halves.py HALVES.csv OUT

HALVES.csv names two stacks per night, made of different exposures on the same px: name, night, rig, a, b (FITS, px
weights in an extension WEIGHT if there are any). What differs between them is noise. Writes
sharpen/noise/: frames of noise, and the corners of their good crops
calm/noise.npy: tiles of the same noise
calm/pairs/: windows of both stacks
calm/r2r/: the mean of both, with its noise"""

from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np
from astropy.io import fits
from astropy.table import Table
from numpy.lib.stride_tricks import sliding_window_view
from products import arguments
from scipy import ndimage
from scipy.signal import fftconvolve

from aletheia import files
from aletheia.calm.finish import compact
from aletheia.calm.measure import AS_GAUSSIAN, AS_MOFFAT, ground, pixel_scale
from aletheia.filters import binned, blur, highest, mad
from aletheia.sharpen.measure import star_widths
from aletheia.sharpen.net import WINDOW as CROP

EDGE, STEP = 32, 32  # px: border left out, step between corners
TILE, WINDOW = 128, 256  # px: tiles of noise, windows of the pairs
TILES, WINDOWS = 24_000, 300  # noise tiles from all nights together, windows per pair of stacks


class Night(NamedTuple):
    """Both halves with their sky at 0, in units of the first one's noise there."""

    a: np.ndarray
    b: np.ndarray
    var_a: np.ndarray  # noise variance
    var_b: np.ndarray
    good: np.ndarray  # px with at least half the usual weight, not saturated
    burnt: np.ndarray
    sky: float
    scale: float  # "/px
    fwhm: float  # px


def grown(mask: np.ndarray, px: int) -> np.ndarray:
    return highest(mask.astype(np.uint8), 2 * px + 1) > 0


def box(a: np.ndarray, size: int) -> np.ndarray:
    return ndimage.uniform_filter(np.asarray(a, np.float32), size)


def variance(z: np.ndarray, light: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Variance of the noise z: constant plus a part that grows with the light, scaled locally."""
    dark = good & (light < np.median(light[good]))
    sky, top = mad(z[dark]) ** 2, np.percentile(light[good], 99.99)
    # faint bins only: brighter px are mostly stars, which differ by more than noise
    edges = np.geomspace(np.percentile(light[good], 80), top, 10)[:4]
    bins = [good & (light >= lo) & (light < hi) for lo, hi in pairwise(edges)]
    slopes = [(mad(z[b]) ** 2 - sky) / np.median(light[b]) for b in bins if b.sum() > 2000]
    var = sky + max(float(np.median(slopes)), 0) * np.maximum(light, 0)
    even = good & (z**2 < 25 * var)
    return var * box(np.where(even, z**2 / var, 0), 256) / np.maximum(box(even, 256), 1e-3)


def stack(path: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(image, weights, "/px)"""
    image, header = files.read(Path(path))
    if image.ndim != 2:
        raise ValueError(f"{path} is not mono but {image.shape}")
    if not (scale := pixel_scale(header)):
        raise ValueError(f"{path}: its header has neither coordinates nor XPIXSZ and FOCALLEN, so no size of a px")
    with fits.open(path, memmap=False) as f:
        weight = np.asarray(f["WEIGHT"].data, np.float32) if "WEIGHT" in f else np.ones_like(image)
    return image, np.where(np.isfinite(image) & (image != 0), weight, 0), scale


def surface(d: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Quadratic surface fitted to d in the known px: the sky difference of the two halves."""
    y, x = np.meshgrid(*(np.linspace(-1, 1, n, dtype=np.float32) for n in d.shape), indexing="ij")
    terms = np.stack([y**0, y, x, y * x, y**2, x**2])
    share = binned(known, 8).ravel()
    means = binned(np.where(known, d, 0), 8).ravel() / np.maximum(share, 1e-6)
    use = share > 0.75
    use &= abs(means - np.median(means[use])) < 5 * mad(means[use])
    fit = np.linalg.lstsq(binned(terms, 8).reshape(6, -1).T[use], means[use], rcond=None)[0]
    return np.tensordot(fit.astype(np.float32), terms, 1)


def read(path_a: str, path_b: str) -> Night:
    (a, wa, scale), (b, wb, _) = stack(path_a), stack(path_b)
    seen = (wa > 0) & (wb > 0)
    good = seen & (wa >= 0.5 * np.median(wa[seen])) & (wb >= 0.5 * np.median(wb[seen]))
    good &= np.pad(np.ones([n - 2 * EDGE for n in good.shape], bool), EDGE)
    a, b, wa, wb = (np.where(seen, x, np.median(x[seen])) for x in (a, b, wa, wb))
    b = b + surface(a - b, good)
    both = (a * wa + b * wb) / (wa + wb)
    burnt = both >= 0.98 * np.percentile(both[good], 99.9999)
    good &= ~grown(burnt, 4)
    sky = float(np.percentile(ground(both, ~seen), 2))
    var = variance((a - b) / np.sqrt(1 / wa + 1 / wb), box(both, 3) - sky, good)
    unit = float(np.sqrt(np.percentile((var / wa)[good], 25)))
    if not unit > 0:
        raise ValueError(f"{path_a}, {path_b}: no noise to measure between them")
    middle = tuple(slice(max(n // 2 - 1500, 0), n // 2 + 1500) for n in both.shape)
    fwhm = float(np.interp(star_widths(both[middle][None])[0], AS_MOFFAT, AS_GAUSSIAN))
    var_a, var_b = (np.where(seen, var / w / unit**2, 0).astype(np.float32) for w in (wa, wb))
    return Night((a - sky) / unit, (b - sky) / unit, var_a, var_b, good, burnt, sky / unit, scale, fwhm)


def corners(mask: np.ndarray, size: int, share: float) -> np.ndarray:
    """(n, 2) corners, every STEP px, of squares with at least this share in the mask."""
    parts = binned(mask, STEP)
    return STEP * np.argwhere(sliding_window_view(parts, (size // STEP,) * 2).mean((2, 3)) >= share)


def spectrum(z: np.ndarray, good: np.ndarray, size: int) -> np.ndarray:
    """(size, size) power spectrum of the noise z, 1 on average."""
    found = (corners(good, size, share) for share in (0.9, 0.7, 0.5))
    places = next((c for c in found if len(c) >= 100), None)
    if places is None:
        raise ValueError(f"under 100 squares of {size} px with good noise: the image is too small or too full of stars")
    power = np.zeros((size, size))
    for y, x in places[::4]:
        at = np.s_[y : y + size, x : x + size]
        power += abs(np.fft.fft2(np.where(good[at], z[at] - z[at][good[at]].mean(), 0))) ** 2
    power[0, 0] = (power[0, 1] + power[1, 0] + power[0, -1] + power[-1, 0]) / 4
    return power / power.mean()


def noise_of(night: Night, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(noise of variance 1, its px that are real). Simulated where stars differ between the halves."""
    z = (night.a - night.b) / np.sqrt(np.maximum(night.var_a + night.var_b, 1e-9))
    smooth = blur(np.where(night.good, z, 0), 1.5)
    real = night.good & ~grown(abs(smooth) > 5 * mad(smooth[night.good]), 6) & ~grown(night.good & (abs(z) > 5), 1)
    z = z - box(np.where(real, z, 0), 128) / np.maximum(box(real, 128), 1e-3)
    z /= z[real].std()
    kernel = np.fft.fftshift(np.fft.ifft2(np.sqrt(spectrum(z, real, CROP))).real)
    like = fftconvolve(rng.standard_normal(z.shape, np.float32), kernel.astype(np.float32), mode="same")
    return np.where(real, z, like).astype(np.float32), real


def tiles(z: np.ndarray, real: np.ndarray, n: int, rng: np.random.Generator) -> list[np.ndarray]:
    out = []
    for y, x in rng.permutation(corners(real, TILE, 0.98)):
        t = z[y : y + TILE, x : x + TILE]
        spread = t.reshape(TILE // 16, 16, TILE // 16, 16).std((1, 3))
        if 0.75 < spread.min() and spread.max() < 1.35:
            out.append((t - t.mean()).astype(np.float16))
        if len(out) == n:
            break
    return out


def star_light(night: Night) -> float:
    """Flux of the stars in b relative to a: not 1 after clouds or a focus change."""
    fa, fb = (compact(p, night.fwhm) for p in (night.a, night.b))
    star = (fa == highest(fa, 3 * night.fwhm)) & (fa > 20) & (fa < 300) & night.good
    return float(np.median(fb[star] / fa[star]))


def pairs(night: Night, real: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """(WINDOWS, 3, WINDOW, WINDOW): a, b and the variance of b, 0 where they differ by more than noise. Three of four
    on gas or a galaxy."""
    places = corners(real, WINDOW, 0.7)
    middle = tuple((places + WINDOW // 2).T)
    gas = places[blur(night.a, 4)[middle] >= 1]
    var = np.where(real, night.var_b, 0)
    out = []
    for i in range(WINDOWS):
        y, x = rng.choice(gas if len(gas) and i % 4 else places)
        out.append([p[y : y + WINDOW, x : x + WINDOW] for p in (night.a, night.b, var)])
    w = np.array(out, np.float32)
    for a, b, v in w:  # again per window: a whole sky is no quadratic surface
        b += surface(a - b, v > 0)
    if abs(star_light(night) - 1) >= 0.015:
        for a, b, v in w:
            s = compact((a + b) / 2, night.fwhm)
            v[grown(abs(s) > 5 * mad(s), int(2 * night.fwhm))] = 0
    return w.clip(-6e4, 6e4).astype(np.float16)


def together(night: Night) -> tuple[dict[str, np.ndarray], float]:
    """(weighted mean of both halves, its variance, good and saturated px; its sky), in units of its own noise."""
    total = np.maximum(night.var_a + night.var_b, 1e-9)
    var = night.var_a * night.var_b / total
    unit = float(np.sqrt(np.percentile(var[night.good], 25)))
    y = ((night.a * night.var_b + night.b * night.var_a) / total / unit).astype(np.float32)
    var = (var / unit**2).astype(np.float16)
    return {"y": y, "var": var, "ok": night.good, "sat": night.burnt}, night.sky / unit


def main(table: Path, out: Path) -> None:
    nights = Table.read(table)
    noise, calm, rng = out / "sharpen/noise", out / "calm", np.random.default_rng(0)
    for folder in (noise, calm / "pairs", calm / "r2r"):
        folder.mkdir(parents=True, exist_ok=True)
    stock, paired, single = [], [], []
    for row in nights:
        name, night = row["name"], read(row["a"], row["b"])
        z, real = noise_of(night, rng)
        free = corners(real, CROP, 0.95)
        if not len(free):
            raise ValueError(f"{name}: no square of {CROP} px without stars")
        np.save(noise / f"{name}.npy", z.astype(np.float16))
        np.save(noise / f"{name}.corners.npy", free)
        stock += tiles(z, real, TILES // len(nights), rng)
        measured = {"scale": night.scale, "fwhm": night.fwhm}
        np.save(calm / f"pairs/{name}.npy", pairs(night, real, rng))
        paired.append({"name": name, "night": row["night"], **measured, "q": night.sky})
        layers, sky = together(night)
        for key, layer in (layers | {"nps": spectrum(z, real, TILE).astype(np.float32)}).items():
            np.save(calm / f"r2r/{name}.{key}.npy", layer)
        single.append({"name": name, "rig": row["rig"], **measured, "q": sky})
    np.save(calm / "noise.npy", np.stack(stock))
    Table(paired).write(calm / "pairs.csv", overwrite=True)
    Table(single).write(calm / "r2r.csv", overwrite=True)


if __name__ == "__main__":
    main(*map(Path, arguments(__doc__, 2)))
