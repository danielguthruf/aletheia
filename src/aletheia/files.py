"""Read and write linear FITS files, and find px without data or burnt out."""

import logging
import math
from pathlib import Path

import numpy as np
import sep
from astropy.io import fits
from scipy import ndimage

from aletheia.filters import highest, noise_sigma

log = logging.getLogger("aletheia")

SMALLEST = 192  # px a side


def read(path: Path) -> tuple[np.ndarray, fits.Header]:
    """First image of a FITS file as fp32, (H, W) or (3, H, W), NaN where not finite, and its header."""
    with open(path, "rb") as f:  # astropy leaves files open that it cannot read
        try:
            with fits.open(f, memmap=False) as hdus:
                hdu = next((h for h in hdus if h.data is not None and h.data.ndim >= 2), None)
                first = hdus[0].header
        except (OSError, TypeError, ValueError, KeyError) as e:
            raise ValueError(f"{path} is damaged or not a FITS file: save the stack as FITS, 32-bit float") from e
    if hdu is None:
        raise ValueError(f"{path} holds no image")
    header = hdu.header
    if header is not first:  # an extension: camera and focal length are often only in the first header
        header = first.copy()
        header.extend(hdu.header, update=True)
    check_shape(hdu.data.shape, path.name)
    image = np.asarray(hdu.data, np.float32)
    return np.where(np.isfinite(image), image, np.nan), header


def check_shape(shape: tuple[int, ...], name: str = "the image") -> None:
    if len(shape) < 2 or shape[:-2] not in ((), (1,), (3,)):
        raise ValueError(f"{name} is neither mono (height, width) nor RGB (3, height, width) but {shape}")
    if min(shape[-2:]) < SMALLEST:
        raise ValueError(f"{name} is too small to measure its noise and stars: at least {SMALLEST} px a side")


def write(path: Path, image: np.ndarray, header: fits.Header) -> None:
    """Write fp32 with the header, less the keys that no longer fit. Never overwrites."""
    header = header.copy()
    for key in ("BLANK", "DATAMIN", "DATAMAX", "CHECKSUM", "DATASUM"):
        header.remove(key, ignore_missing=True)
    path.touch(exist_ok=False)
    try:  # silentfix repairs odd entries
        fits.writeto(path, image.astype(np.float32), header, output_verify="silentfix+ignore", overwrite=True)
    except BaseException:  # do not leave half a file
        path.unlink(missing_ok=True)
        raise


def gaps(black: np.ndarray) -> np.ndarray:
    """The black px of a stack's empty border or of a hole: those in all-black squares of 9 px. Smaller spots are
    clipped sky."""
    side = 9
    lit = np.pad(~black, side, mode="edge").astype(np.uint8)
    return highest(1 - highest(lit, side), side)[side:-side, side:-side] > 0


def black(planes: np.ndarray) -> np.ndarray:
    """Px that are 0 or the darkest of their plane, or smoother than noise: a border after gradient removal. Burnt-out
    stars are smooth too, but bright."""
    bend = np.abs(np.diff(planes, 2))
    flat = bend < 0.01 * np.nanmedian(bend, (1, 2), keepdims=True)
    # four px in line: three are in every frame of a colour camera, whose missing px are means of their neighbours
    flat = np.pad(flat[..., 1:] & flat[..., :-1], ((0, 0), (0, 0), (3, 3)))
    smooth = flat[..., 3:] | flat[..., 2:-1] | flat[..., 1:-2] | flat[..., :-3]
    smooth &= planes <= np.nanmedian(planes, (1, 2), keepdims=True)
    return (planes == 0) | (planes == np.nanmin(planes, (1, 2), keepdims=True)) | smooth


def fill(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The planes (n, H, W) as fp32 with simulated sky where there is no data, and a mask of those px."""
    check_shape(image.shape)
    planes = image.reshape(-1, *image.shape[-2:]).astype(np.float32, order="C")
    lost = ~np.isfinite(planes)  # counts as black, so that a thin black rim beside it is border too
    empty = lost | np.stack([gaps(b) for b in black(planes) | lost])
    rng = np.random.default_rng(0)
    for i, e in enumerate(empty):
        p = planes[i]
        apart = np.abs(p[2:, 2:] - p[:-2, :-2])[~(e[2:, 2:] | e[:-2, :-2])]
        usual = np.median(apart) if len(apart) else 0
        last_digit = apart[apart > 0].min(initial=np.inf)
        if usual < 1.5 * last_digit:  # rounded: most differ by one step at most
            raise ValueError(
                "no noise in the image, or in a colour of it: it is empty, or was rounded to whole numbers "
                "(then stack or export it again as 32-bit float)"
            )
        if usual < 1e-9:
            raise ValueError(
                f"the numbers in the image are too small, its noise is {usual:.0e}: multiply it by a constant"
            )
        if e.any():
            level = np.median(p[~e])
            p[e] = level
            sky = level + sep.Background(p - level, mask=e, bw=32, bh=32).back()[e]  # a step would show as a rim
            p[e] = rng.normal(sky, 1.4826 * usual / 2**0.5)
    if any(np.median(p) - p.min() > 0.05 * (p.max() - p.min()) for p in planes):
        log.warning("the image looks stretched: use the linear one (a small crop without bright stars may be fine)")
    cut = max(np.mean(p[~e] == p[~e].min()) for p, e in zip(planes, empty, strict=True))
    if cut > 0.4:  # from about half on the noise measures 0, and its grains become bright stars
        raise ValueError(f"the sky is cut off: {cut:.0%} of the px are at its darkest level. Keep it above 0")
    if cut > 0.05:
        log.warning("the sky is cut off at its darkest: noise may turn into faint points; keep the sky above 0")
    return planes, empty


def clip_level(y: np.ndarray) -> float:
    """Level at which the stars of the linear image y are burnt out, inf if none are.

    A star is burnt out if over a third of its px above half its height are within 3 % of one level (a tenth in a round
    star). The median, as registration makes the edges of flat tops overshoot."""
    light = y - np.median(y)
    least = 0.5 * light.max()
    bright = light > 0.5 * least
    spots, n = ndimage.label(bright)
    spot, light, every = spots[bright], light[bright], np.arange(n + 1)
    height = np.asarray(ndimage.maximum(light, spot, every))
    top = light > 0.8 * height[spot]
    level = np.asarray(ndimage.median(light[top], spot[top], every))
    flat = abs(light - level[spot]) < 0.03 * level[spot]
    all_flat, wide = (np.bincount(spot[px], minlength=n + 1) for px in (flat, light > 0.5 * height[spot]))
    clear = height > max(least, 20 * noise_sigma(y))  # not the brightest grain of an empty sky
    burnt = clear & (all_flat >= 5) & (3 * all_flat > wide)
    return float(np.median(y[bright][flat & burnt[spot]])) if burnt.any() else math.inf
