"""The net on one plane, in windows and on four rotations, with a second look at long or double stars."""

import logging
import math
import time
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from scipy.spatial import KDTree

from aletheia.nets import half_precision
from aletheia.sharpen.measure import Lonely, lonely_stars, star_shape
from aletheia.sharpen.net import WINDOW, Net, expand, sky_sigma

log = logging.getLogger("aletheia")

MARGIN = 32  # px, rim of each window that is not used
STEP = 96  # px between windows
BATCH = 8  # windows at a time; changes the last digits of bright px
ENOUGH_TO_COPY = 12  # isolated stars in the image
ALIKE = 1.25  # times the noise: two stars that differ by less are alike
LONG, DOUBLE = 1.12, 0.12  # length over width, second peak over the first: from here on a star gets a second look
NARROWER = 0.88  # a star that gets narrower than this share of its width was a galaxy
AGAIN = 400  # maximum number looked at again for their length, or a tenth of all stars if that is more


def on_tiles(
    net: Net, y: torch.Tensor, t: float, clip: float, fwhm: float, sigma: torch.Tensor | None = None
) -> torch.Tensor:
    """The net on linear tiles (n, WINDOW, WINDOW), each with its own sky, and its own noise unless `sigma` is given."""
    sky, own = sky_sigma(y)
    sigma = own if sigma is None else sigma
    burnt = y >= sky + 0.98 * (clip - sky)  # a little below the clip level
    with half_precision(y.device):
        x = net((y - sky) / sigma, burnt, y.new_full((len(y),), t), y.new_full((len(y),), fwhm))
    return expand(x) * sigma + sky


@torch.no_grad()
def on_image(net: Net, y: torch.Tensor, t: float, clip: float, fwhm: float) -> torch.Tensor:
    """The net on a linear image (H, W) clipped at `clip`, for stars of FWHM t px, in overlapping windows.

    Mirrored padding only if the image is smaller than a window: it mirrors oval stars too, and the net leaves them
    oval."""
    h, w = y.shape
    full = F.pad(y[None], (0, max(WINDOW - w, 0), 0, max(WINDOW - h, 0)), mode="reflect")[0]
    _, sigma = sky_sigma(y[None])
    shared = WINDOW - 2 * MARGIN - STEP  # overlap of the used parts
    rise = (torch.arange(WINDOW, device=y.device) - MARGIN + 0.5) / shared
    rise, full_weight = torch.sin(math.pi / 2 * rise.clamp(0, 1)) ** 2, torch.ones_like(rise)

    def places(size: int) -> list[tuple[int, torch.Tensor]]:
        """Window starts along one side, and their weights."""
        last = size - WINDOW
        starts = sorted({min(k, last) for k in range(0, last + STEP, STEP)})
        return [(a, (rise if a > 0 else full_weight) * (rise.flip(0) if a < last else full_weight)) for a in starts]

    out, total = torch.zeros_like(full), torch.zeros_like(full)
    at = [(a, b, v[:, None], u) for a, v in places(full.shape[0]) for b, u in places(full.shape[1])]
    for k in range(0, len(at), BATCH):
        tiles = torch.stack([full[a : a + WINDOW, b : b + WINDOW] for a, b, *_ in at[k : k + BATCH]])
        for (a, b, v, u), tile in zip(at[k : k + BATCH], on_tiles(net, tiles, t, clip, fwhm, sigma), strict=True):
            out[a : a + WINDOW, b : b + WINDOW] += tile * (v * u)
            total[a : a + WINDOW, b : b + WINDOW] += v * u
    return (out / total)[:h, :w]


def mean_of_turns(sharpen: Callable[[torch.Tensor], torch.Tensor], y: torch.Tensor, turns: int = 4) -> np.ndarray:
    """Mean of `sharpen` over the first `turns` rotations of y by 90 degrees."""
    turned = []
    for k in range(turns):
        start = time.time()
        turned.append(torch.rot90(sharpen(torch.rot90(y, k, (-2, -1)).contiguous()), -k, (-2, -1)).cpu())
        if y.ndim == 2 and (left := turns - k - 1):
            log.info("%d of %d looks at it done, the others take %.0f s", k + 1, turns, left * (time.time() - start))
    return torch.stack(turned).mean(0).numpy()


def sharpen_plane(
    net: Net, y: np.ndarray, t: float, clip: float, fwhm: float, turns: int, name: str = "the image"
) -> np.ndarray:
    """The linear image y sharpened to stars of FWHM t px, with the second look."""
    log.info("sharpening %s", name)
    stars = lonely_stars(y, fwhm)
    if len(stars.at) < ENOUGH_TO_COPY:
        log.warning("only %d lonely clear stars to copy: oval stars may stay oval", len(stars.at))
    image = torch.from_numpy(y).to(next(net.parameters()).device)
    out = mean_of_turns(lambda a: on_image(net, a, t, clip, fwhm), image, turns)
    return second_look(net, y, out, stars, t, clip, fwhm)


@torch.no_grad()
def second_look(net: Net, y: np.ndarray, out: np.ndarray, s: Lonely, t: float, clip: float, fwhm: float) -> np.ndarray:
    """Repair stars that the net took for two, as at the seams of a stack.

    Long or double stars with look-alikes go through the net again, with 10 copies of those around them. The result is
    used if it is rounder and hardly narrower."""
    if min(y.shape) < WINDOW or len(s.at) < ENOUGH_TO_COPY:
        return out
    half = len(s.r) // 2
    found = KDTree(s.found)
    rng = np.random.default_rng(0)
    cut = lambda at: np.s_[at[0] - half : at[0] + half + 1, at[1] - half : at[1] + half + 1]
    shapes = [star_shape(out[cut(at)], s.r, fwhm) for at in s.at]
    longest = sorted((shape.length for shape in shapes), reverse=True)[: max(len(shapes) // 10, AGAIN)]
    doubtful = [i for i, f in enumerate(shapes) if f.length >= max(LONG, longest[-1]) or f.second >= DOUBLE]
    alike = ((i, look_alikes(s, i, fwhm)) for i in doubtful)
    todo = [(i, *among_copies(y, s, i, like, found, fwhm, rng)) for i, like in alike if len(like)]
    out = out.copy()
    soft = np.clip((2.6 * fwhm + 1 - s.r) / 2, 0, 1)
    device = next(net.parameters()).device
    for k in range(0, len(todo), BATCH):
        windows = torch.from_numpy(np.stack([w for _, w, _ in todo[k : k + BATCH]])).to(device)
        again = mean_of_turns(lambda a: on_tiles(net, a, t, clip, fwhm), windows)
        for (i, _, corner), new in zip(todo[k : k + BATCH], again, strict=True):
            star, new = cut(s.at[i]), new[cut(s.at[i] - corner)]
            before, after = shapes[i], star_shape(new, s.r, fwhm)
            rounder = after.length < before.length and after.second < max(before.second, DOUBLE)
            if rounder and after.width > NARROWER * before.width:
                out[star] += soft * (new - out[star])
    return out


def among_copies(
    y: np.ndarray, s: Lonely, i: int, like: np.ndarray, found: KDTree, fwhm: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The window of y around star i with 10 copies of its look-alikes near it, and its corner."""
    half = len(s.r) // 2
    copy = np.average(s.stamps[like], 0, s.light[like])
    corner = np.clip(s.at[i] - WINDOW // 2, 0, np.array(y.shape) - WINDOW)
    window = y[corner[0] : corner[0] + WINDOW, corner[1] : corner[1] + WINDOW].copy()
    spots = rng.integers(half + 1, WINDOW - half - 1, (4000, 2)) + corner
    away = np.hypot(*(spots - s.at[i]).T)
    free = (away > 5 * fwhm) & (found.query(spots)[0] > 3 * fwhm)
    nearest = np.argsort(away)
    put = []
    for spot in spots[nearest][free[nearest]]:
        if len(put) < 10 and all(np.hypot(*(spot - p)) > 4 * fwhm for p in put):
            peak = max(s.light[i] * s.stamps[i].max(), 30 * s.sigma) * (1.5 if len(put) % 2 else 1)
            star = ndimage.shift(copy, rng.uniform(-0.5, 0.5, 2), order=3)
            a, b = spot - corner
            window[a - half : a + half + 1, b - half : b + half + 1] += min(peak, s.most) * star / star.max()
            put.append(spot)
    return window, corner


def look_alikes(s: Lonely, i: int, fwhm: float) -> np.ndarray:
    """The (up to 3) stars most like star i, if enough of its neighbours share its shape; else none."""
    j = KDTree(s.at).query(s.at[i], min(81, len(s.at)))[1][1:]
    core = s.r < 2 * fwhm
    star, others = s.stamps[i], s.stamps[j]
    noise = (s.sigma / s.light[i]) ** 2 + (s.sigma / s.light[j]) ** 2
    enough = ALIKE**2 * (noise + (0.02 * star.max()) ** 2)
    # difference to the others, also rotated by 90 degrees either way
    apart, left, right = (((np.rot90(others, k, (1, 2)) - star)[:, core] ** 2).mean(1) for k in (0, 1, 3))
    same = apart < enough
    # Distorted stars point the same way, so the others fit far better unrotated. Else the star is round or a real pair
    turned = (left < enough).sum() + (right < enough).sum()
    if same.sum() < max(2, 0.2 * len(j)) or same.sum() <= 1 + turned:
        return j[:0]
    if wider(star, np.average(others[same], 0, s.light[j[same]]), core) > 0.03:  # a galaxy
        return j[:0]
    clearly = apart - noise * (1 - 2 * (2 / core.sum()) ** 0.5)  # subtract the noise, else faint stars never match
    return j[same][np.argsort(clearly[same])][:3]


def wider(star: np.ndarray, usual: np.ndarray, core: np.ndarray) -> float:
    """By what share a star is wider than `usual`, fitted by the change of `usual` when it grows at constant flux."""
    v = np.arange(len(star)) - len(star) // 2
    down, right = np.gradient(usual)
    grown = -(v[:, None] * down + v * right) - 2 * usual
    return ((star - usual) * grown)[core].sum() / (grown[core] ** 2).sum()
