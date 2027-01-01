"""The net on whole images: in tiles, on binned images, and on colour differences."""

import math
from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from aletheia.calm.measure import SKY_MIN, noise_sigma
from aletheia.calm.net import BOX, GAUSS, TOLD, Net, background, condition, noise_map
from aletheia.files import clip_level
from aletheia.filters import binned, blur, highest

TILE, MARGIN = 512, 128  # px; the margin is what the net sees beyond a tile
COARSE_AS = 1.0, 3.5  # "/px and star width told to the net for binned images, found by trial
COLOUR_WEIGHT = 0.7  # of the colour pass against the colour of the single channels


@torch.no_grad()
def one_pass(
    net: Net,
    image: np.ndarray,
    sigma: float,
    sky: float,
    scale: float,
    fwhm: float,
    saturation: float | np.ndarray = math.inf,
    ground: np.ndarray | None = None,
) -> np.ndarray:
    """The net on an image (H, W) with px noise `sigma` and sky level `sky`. scale: "/px; fwhm: Gaussian star width in
    px; ground: background to use instead of the image's own."""
    h, w = image.shape
    y = in_noise(net, image, sigma, sky)
    under = background(y) if ground is None else in_noise(net, ground, sigma, sky)
    x = y - under
    noise = noise_map(x, under, y.new_tensor(max(sky / sigma, SKY_MIN)))
    cond = condition(y.new_tensor([scale]), y.new_tensor([np.interp(fwhm, GAUSS, TOLD)]))
    clean = torch.empty_like(x)
    for top in range(0, x.shape[2], TILE):
        for left in range(0, x.shape[3], TILE):
            a, b = max(top - MARGIN, 0), max(left - MARGIN, 0)
            tile = np.s_[..., a : top + TILE + MARGIN, b : left + TILE + MARGIN]
            inner = np.s_[..., top - a : top - a + TILE, left - b : left - b + TILE]
            clean[..., top : top + TILE, left : left + TILE] = net(x[tile], noise[tile], cond)[inner]
    out = ((under + clean) * sigma + sky)[0, 0, :h, :w].cpu().numpy()
    return np.where(image >= sky + 0.95 * (saturation - sky), image, out).astype(np.float32)


def in_noise(net: Net, image: np.ndarray, sigma: float, sky: float) -> torch.Tensor:
    """(1, 1, H, W) over the sky in noise units, padded to whole boxes."""
    y = np.pad((image - sky) / sigma, [(0, -s % BOX) for s in image.shape], mode="reflect").astype(np.float32)
    return torch.from_numpy(y).to(next(net.parameters()).device)[None, None]


def all_passes(
    net: Net,
    image: np.ndarray,
    sigma: float,
    sky: float,
    scale: float,
    fwhm: float,
    saturation: float | np.ndarray = math.inf,
) -> np.ndarray:
    """`one_pass`, then passes on the image binned 2 x 2 and 4 x 4 against coarse noise."""
    sigma = min(sigma, 1.1 * noise_taken(net, image, sigma, sky, scale, fwhm))
    out = one_pass(net, image, sigma, sky, scale, fwhm, saturation)
    burnt = out == image
    stars = star_light(out, narrow(out, fwhm) > 3 * sigma, sky, fwhm)
    for k in (2, 4):
        if min(image.shape) >= 256 * k:
            out = np.where(burnt, out, out + coarse_change(net, image, out, stars, sigma, sky, k))
    return out


def noise_taken(net: Net, image: np.ndarray, sigma: float, sky: float, scale: float, fwhm: float) -> float:
    """Px noise in what the net takes away: in crowded star fields the image itself gives up to 1.6 x too much."""
    (h, w), size = image.shape, 1024
    at = [(0, 0)] if max(h, w) <= size else [(y, x) for y in (h // 4, 3 * h // 4) for x in (w // 4, 3 * w // 4)]
    parts = [image[max(y - size // 2, 0) :, max(x - size // 2, 0) :][:size, :size] for y, x in at]
    outs = [one_pass(net, p, sigma, sky, scale, fwhm, clip_level(p)) for p in parts]
    return float(np.median([noise_sigma(p - out) for p, out in zip(parts, outs, strict=True)]))


def coarse_change(
    net: Net, image: np.ndarray, out: np.ndarray, stars: np.ndarray, sigma: float, sky: float, k: int
) -> np.ndarray:
    """Half of what a pass on the image binned k x k, without stars, changes in out. With the background of the full
    image, as boxes k times as wide leave noise."""
    h, w = image.shape
    bare = out - stars
    ground = background(in_noise(net, bare, sigma, sky))[0, 0, :h, :w].cpu().numpy() * sigma + sky
    # at most the noise that out took away: bright gas in a binned image looks like noise
    raw = binned(image - stars, k)
    sigma = min(noise_sigma(raw), 1.1 * noise_sigma(binned(image - out, k)))
    again = one_pass(net, raw, sigma, sky, *COARSE_AS, ground=binned(ground, k))
    return enlarge(0.5 * blur(again - binned(bare, k), 8 / k), k, image.shape)


def enlarge(a: np.ndarray, k: int, shape: tuple[int, ...]) -> np.ndarray:
    """Bilinear, cut or edge-padded to `shape`."""
    t = torch.from_numpy(a)[None, None]
    large = F.interpolate(t, scale_factor=k, mode="bilinear", align_corners=False)[0, 0, : shape[0], : shape[1]].numpy()
    return np.pad(large, [(0, n - m) for n, m in zip(shape, large.shape, strict=True)], mode="edge")


def narrow(image: np.ndarray, fwhm: float) -> np.ndarray:
    """The image without anything broader than a star."""
    return blur(image, fwhm / 4) - blur(image, 1.2 * fwhm)


def star_light(image: np.ndarray, is_peak: np.ndarray, sky: float, fwhm: float) -> np.ndarray:
    """What stands above the smooth surroundings of each peak in a denoised image."""
    near = np.clip(blur(highest(is_peak.astype(np.float32), 2 * fwhm), fwhm / 3), 0, 1)
    around = blur((image - sky) * (1 - near), fwhm) / np.maximum(blur(1 - near, fwhm), 0.01)
    return (image - sky - around) * near


def recolour(net: Net, planes: np.ndarray, out: np.ndarray, noise: np.ndarray, fwhm: float) -> np.ndarray:
    """Take part of the coarse colour from the net on colour differences, where the brightness and its errors cancel.

    The channels are rotated to the brightness axis and two axes perpendicular to it; the net gets those two, without
    stars and binned 2 x 2. The noise-weighted sum does not change."""
    if min(out.shape[1:]) < 512:
        return out
    base = 1000.0  # artificial sky level, high enough for a flat noise map
    sky = np.array([np.percentile(blur(p, 8)[::8, ::8], 2) for p in out], np.float32)

    def small(a: np.ndarray, stars: np.ndarray) -> np.ndarray:
        return binned((a - stars - sky[:, None, None]) / noise[:, None, None], 2)

    def axes(a: np.ndarray) -> np.ndarray:
        """Two colour axes of a, then its brightness axis."""
        a = binned(a, 4).reshape(3, -1)
        a = np.clip(a - np.median(a, 1, keepdims=True), -100, 100)
        return np.linalg.eigh(a @ a.T)[1].T.astype(np.float32)

    def lights(peaks: Iterable[np.ndarray]) -> np.ndarray:
        return np.stack([star_light(p, at, s, fwhm) for p, at, s in zip(out, peaks, sky.tolist(), strict=True)])

    # A star is a peak in one colour, or a faint one in the colour differences, unlike wisps of a bright cloud. Removed
    # from all three: from some only would leave a false colour
    peaks = np.stack([narrow(p, fwhm) / n for p, n in zip(out, noise, strict=True)])
    bright = axes(small(out, lights(peaks > 1)))[2]
    is_peak = (peaks > 1) | (peaks - bright[:, None, None] * np.tensordot(bright, peaks, 1) > 0.1)
    stars = lights([is_peak.any(0)] * 3)

    raw, now = small(planes, stars), small(out, stars)
    change = np.zeros_like(now)
    for axis in axes(now)[:2]:
        a = np.tensordot(axis, raw, 1) + base
        if (sigma := noise_sigma(a)) < 0.01:  # two equal colours
            continue
        a = all_passes(net, a, sigma, base, *COARSE_AS) - base
        change += axis[:, None, None] * (a - np.tensordot(axis, now, 1))
    change = COLOUR_WEIGHT * np.stack([blur(p, fwhm / 2) for p in change])
    total = 1 / noise / np.linalg.norm(1 / noise)
    change -= total[:, None, None] * np.tensordot(total, change, 1)
    change = np.stack([enlarge(p, 2, out.shape[1:]) for p in change])
    return (out + change * noise[:, None, None]).astype(np.float32)
