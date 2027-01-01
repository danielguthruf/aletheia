"""Training pairs for Calm, made on the GPU: space telescope images as a small telescope would see them.

All in units of the sky's px noise. The target is the image without noise, blurred where light cannot be told from
noise."""

import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from astropy.table import Table
from torch.utils.data import DataLoader

from aletheia.calm.net import GAUSS, SCALES, TOLD, background, condition, noise_map
from aletheia.calm.windows import GROW, RIM, WIDE, P, Stream, Window
from aletheia.simulation import centred, convolve, frequencies2, gaussian, moffat, offsets, unit

FFT, SUB = 512, 8  # px of a window with a rim for the blur, and sub-px steps of the blur
TOGETHER = 4  # batches made at once

COARSER = 0.5  # share of patches told a coarser scale than theirs, as few tiles are large enough for real ones
FWHM = (1.4, 7.5)  # px, Moffat
SLOPE, OVAL = (2.5, 4.5), 0.14  # Moffat slope of the seeing, and its maximum 1 - b / a
NATIVE, CHANGED = 50.0, 0.5  # ignore px where new spikes change tile stars above the first by more than the second

BRIGHT = 100.0  # peak over the noise from which a star is drawn whole and may lie outside the patch
# px: canvas of a star and reach of its shape, for bright and faint ones
WHOLE, SMALL = (576, 128), (128, 63)
FIELD, STEEP = (30, 5000), 0.8  # stars above S/N 5 per Mpx; N(> S/N) ~ (S/N)^-STEEP from FAINTEST to LARGEST
FAINTEST, LARGEST = 1.5, 5e4  # S/N
GIANTS = (300.0, 3e4)  # peak over the noise, in the patches made for giants
APERTURE, AREA = 5, 81  # px, radius of the star aperture and px in it

BLANK = 0.4  # share of patches with only noise
GRADIENT = (-5.53, 0.35)  # log10 of the sky's change per arcsec over its level: mean and sigma in real images
REAL = 0.5  # share of patches with real noise
MADE = (0.15, 0.35, 0.25, 0.25)  # else: white, registered, registered and drizzled, debayered
# Registration correlates the noise, like a kernel of 1 with these taps on both sides: Lanczos 3 and 4, cubic, linear
REGISTERED = (
    (0.06, -0.041, 0.016, -0.004),
    (0.046, -0.038, 0.026, -0.012),
    (0.081, -0.026, 0.003, -0.001),
    (0.13, -0.009, 0.001, 0),
)
# Drizzled noise: correlation of neighbours, and the Gaussian width in px that gives it
CORRELATION, WIDTH = (0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8), (0, 0.1, 0.159, 0.227, 0.329, 0.5, 0.696, 1.058)
UNEVEN, PATCHY = 0.15, (6.0, 24.0)  # maximum spread of the variance over an image, and patch size in px
HITS, HIT = (1e-6, 4e-5), (5.0, 9.0)  # cosmic rays left by stacking: per px, and their light
SURE, SPREAD = (4.0, 5.0), 4  # S/N at which light starts to be known, and surely is; blur of added stars below it
ZONE = 12  # px around a sure place that also count as sure


class Batch(NamedTuple):
    """b patches in units of the sky's noise, over their own smooth background."""

    x: torch.Tensor  # (b, 1, P, P), the input
    noise: torch.Tensor  # `noise_map`
    cond: torch.Tensor  # (b, 2), `condition`
    target: torch.Tensor
    var: torch.Tensor  # variance of the noise, 0 where the target is unknown
    stars: torch.Tensor  # (n, 6) known stars: patch, y, x, light within APERTURE, its sum times r^2, S/N


class Stock:
    """Star shapes and tiles of real noise, on the GPU."""

    def __init__(self, folder: Path, device: str):
        point = np.zeros((1, 257, 257), np.float32)  # index -1: only the seeing's Moffat
        point[0, 128, 128] = 1
        self.shapes = torch.from_numpy(np.concatenate([np.load(folder / "stars.npy"), point])).to(device)
        self.fwhm = np.append(Table.read(folder / "stars.csv")["fwhm"], 0)
        self.noise = torch.from_numpy(np.load(folder / "noise.npy")).to(device)


class Scene(NamedTuple):
    """n patches after telescope and seeing, before stars, sky and noise."""

    light: torch.Tensor  # (n, P, P)
    known: torch.Tensor
    shape: torch.Tensor  # (n, 257, 257), the star shape without seeing
    seeing: tuple[torch.Tensor, ...]  # Moffat parameters for `moffat`
    fwhm: np.ndarray  # px, of shape and seeing together


def normal(rng: np.random.Generator, device: torch.device | str, *shape: int) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device).manual_seed(int(rng.integers(2**62))), device=device)


def each(values: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """One number per image as (n, 1, 1)."""
    return torch.as_tensor(values, dtype=torch.float32, device=device).view(-1, 1, 1)


def turned(squares: Iterable[torch.Tensor], codes: np.ndarray) -> torch.Tensor:
    """Each square in one of the 8 orientations."""
    flips = (), (-1,), (-2,), (-2, -1)
    return torch.stack([(a.mT if c & 4 else a).flip(flips[c & 3]) for a, c in zip(squares, codes, strict=True)])


def blurred(a: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """(n, P, P), each blurred by a Gaussian of `sigma` px."""
    pad = math.ceil(4 * float(sigma.max()))
    a = F.pad(a, (pad,) * 4, mode="reflect")
    k = gaussian(sigma[:, None, None], frequencies2(a.shape[-1], a.device))
    return convolve(a, k)[:, pad : pad + P, pad : pad + P]


def turn_and_blur(
    image: torch.Tensor, valid: torch.Tensor, turn: torch.Tensor, seeing: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, WIDE, WIDE) rotated by `turn`, the image also blurred by the seeing. Each px becomes a Moffat at its rotated
    place, so nothing rings."""
    rim = (FFT - WIDE) // 2
    light = torch.fft.rfft2(F.pad(image, (rim,) * 4, mode="reflect"))
    v = offsets(FFT, image.device)
    fine = image.new_empty(len(image), FFT, SUB, FFT, SUB)
    fwhm, slope, ratio, angle = seeing
    for i in range(SUB):
        for j in range(SUB):
            k = moffat(v[:, None] + i / SUB, v + j / SUB, fwhm, slope, ratio, angle - turn)
            fine[:, :, i, :, j] = torch.fft.irfft2(light * torch.fft.rfft2(k), s=(FFT, FFT))
    at = torch.arange(WIDE, device=image.device) - (WIDE - 1) / 2
    y, x, c, s = at[:, None], at, torch.cos(turn), torch.sin(turn)
    place = torch.stack([c * x + s * y, c * y - s * x], -1) + (FFT - 1) / 2  # px

    def look_up(a: torch.Tensor, per_px: int) -> torch.Tensor:
        return F.grid_sample(a[:, None], 2 * per_px * place / (a.shape[-1] - 1) - 1, align_corners=True)[:, 0]

    return look_up(fine.flatten(3).flatten(1, 2), SUB), look_up(F.pad(valid, (rim,) * 4), 1)


def scene(w: Window, stock: Stock, rng: np.random.Generator) -> Scene:
    n, device = len(w.image), stock.shapes.device
    on = lambda a: each(a, device)
    # shape, seeing and the tile's own width add in quadrature
    shape = stock.fwhm[w.shape]
    fwhm = np.exp(rng.uniform(*np.log(FWHM), n))
    fwhm = np.maximum.reduce([fwhm, 1.1 * w.own, np.sqrt(shape**2 + w.own**2 + 0.09)])
    air, less = (np.sqrt(np.maximum(fwhm**2 - shape**2 - v, 0.09)) for v in (0, w.own**2))
    slope, codes = rng.uniform(*SLOPE, n), rng.integers(8, size=n)
    form = [on(a) for a in (slope, 1 - rng.uniform(0, OVAL, n), rng.uniform(0, math.pi, n))]
    shapes = turned(stock.shapes[w.shape], codes)
    image, valid = (torch.as_tensor(a, device=device) for a in (w.image, w.valid))
    image, valid = turn_and_blur(image, valid, on(rng.uniform(0, 2 * math.pi, n)), (on(less), *form))

    spikes = torch.fft.rfft2(unit(centred(shapes, FFT, RIM)))
    image = F.pad(image, ((FFT - WIDE) // 2,) * 4, mode="reflect")
    middle = np.s_[:, (FFT - P) // 2 : (FFT + P) // 2, (FFT - P) // 2 : (FFT + P) // 2]
    light = convolve(image, spikes)[middle]
    # bright stars of the tile have their own spikes: ignore px that the new ones change
    changed = convolve(image * (image > NATIVE), spikes - 1)[middle].abs() > CHANGED
    unknown = changed | (valid[:, RIM:-RIM, RIM:-RIM] <= 0.5)
    known = F.max_pool2d(unknown.float(), 2 * GROW + 1, stride=1, padding=GROW) == 0
    return Scene(light, known, shapes, (on(air), *form), fwhm)


def star_image(s: Scene, size: tuple[int, int], patch: np.ndarray, yx: np.ndarray, light: np.ndarray) -> torch.Tensor:
    """(n, P, P) with the stars' Moffat evaluated at their sub-px positions."""
    (canvas, reach), device = size, s.light.device
    pad, step = canvas // 2 + 16, 2**23 // canvas**2  # step: stars at once, 8 million px together
    wide, v = P + 2 * pad, offsets(canvas, device)
    shapes, out = torch.fft.rfft2(centred(s.shape, canvas, reach)), s.light.new_zeros(len(s.light) * wide**2)
    for i in range(0, len(patch), step):
        which = torch.as_tensor(patch[i : i + step], device=device)
        whole = np.floor(yx[i : i + step])
        dy, dx = torch.as_tensor(yx[i : i + step] - whole, dtype=torch.float32, device=device).T[..., None, None]
        k = convolve(moffat(v[:, None] - dy, v - dx, *(a[which] for a in s.seeing)), shapes[which])
        k *= torch.as_tensor(light[i : i + step], dtype=torch.float32, device=device)[:, None, None]
        px = torch.as_tensor(whole, device=device).long()[..., None] + pad + v.long()
        index = (which[:, None, None] * wide + px[:, 0, :, None]) * wide + px[:, 1, None]
        out.index_add_(0, index.flatten(), k.flatten())
    return out.view(-1, wide, wide)[:, pad:-pad, pad:-pad]


def real_noise(n: int, stock: Stock, rng: np.random.Generator) -> torch.Tensor:
    """(n, P, P) of real noise tiles side by side."""
    side = stock.noise.shape[-1]
    k = P // side
    tiles = stock.noise[rng.integers(len(stock.noise), size=n * k * k)]
    tiles = turned(tiles.float(), rng.integers(8, size=len(tiles)))
    return tiles.view(n, k, k, side, side).transpose(2, 3).reshape(n, P, P)


def made_noise(n: int, rng: np.random.Generator, device: torch.device | str) -> torch.Tensor:
    """(n, P, P) of unit noise: white, registered, registered and drizzled, or debayered."""
    kind = rng.choice(len(MADE), n, p=MADE)
    taps = np.array(REGISTERED)[rng.integers(len(REGISTERED), size=n)] * np.isin(kind, (1, 2))[:, None]
    width = np.interp(rng.uniform(0, CORRELATION[-1], n), CORRELATION, WIDTH) * (kind == 2)
    white = normal(rng, device, n, P + 4, P + 4)
    even = linked(white[:, 2:-2, 2:-2], taps, width)
    return torch.where(each(kind == 3, device) > 0, debayered(white, rng), even)


def linked(white: torch.Tensor, taps: np.ndarray, width: np.ndarray) -> torch.Tensor:
    """White noise (n, P, P) convolved along both axes with 1 and `taps` (n, 4) on both sides and a Gaussian of `width`
    (n,) px, with a variance of 1."""
    on = lambda a: torch.as_tensor(a, dtype=torch.float32, device=white.device)
    f = torch.fft.fftfreq(P, device=white.device)
    waves = 2 * torch.cos(2 * math.pi * torch.arange(1, taps.shape[1] + 1, device=white.device)[:, None] * f)
    passed = (1 + on(taps) @ waves) * gaussian(on(width)[:, None], f**2)  # transfer function
    passed = passed / (passed**2).mean(1, keepdim=True).sqrt()
    return convolve(white, passed[:, :, None] * passed[:, None, : P // 2 + 1])


def debayered(white: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """White noise (n, P + 4, P + 4) as a colour camera records it, (n, P, P) with a variance of 1: a mix of the three
    interpolated colours."""
    n = len(white)
    on = lambda a: torch.as_tensor(a, dtype=torch.float32, device=white.device)
    start = torch.as_tensor(rng.integers(2, size=(n, 2)), device=white.device)[..., None]
    row, column = ((torch.arange(P + 4, device=white.device) + start) % 2).unbind(1)
    odd = row[:, :, None] + column[:, None]  # 0 red, 1 green, 2 blue
    mix = np.array([(1, 2, 1), (0, 1, 0), (1, 0, 0)])[rng.integers(3, size=n)]
    mix = np.where(rng.random((n, 1)) < 0.25, rng.dirichlet((1, 1, 1), n), mix)
    corner = [[0.25, 0.5, 0.25], [0.5, 1, 0.5], [0.25, 0.5, 0.25]]
    beside = [[0, 0.25, 0], [0.25, 1, 0.25], [0, 0.25, 0]]
    colours = [
        on(mix[:, i])[:, None, None] * F.conv2d((white * (odd == i))[:, None], on(kernel)[None, None])[:, 0]
        for i, kernel in enumerate((corner, beside, corner))
    ]
    out = torch.stack(colours).sum(0)[:, 1:-1, 1:-1]
    return out / out.std((1, 2), keepdim=True)


def patchy(n: int, rng: np.random.Generator, device: torch.device | str) -> torch.Tensor:
    """(n, P, P) around 1: slow changes of the noise variance over a stack."""
    on = lambda a: each(a, device)
    white = normal(rng, device, n, P, P)
    size = on(np.exp(rng.uniform(*np.log(PATCHY), n)))
    much = on(rng.uniform(0, UNEVEN, n))
    a = convolve(white, gaussian(size, frequencies2(P, device)))
    return torch.exp(much * a / a.std((1, 2), keepdim=True) - much**2)


def hits(n: int, rng: np.random.Generator) -> np.ndarray:
    """(n, P, P): cosmic rays and hot px left by stacking."""
    out = np.zeros((n, P, P), np.float32)
    count = rng.poisson(10 ** rng.uniform(*np.log10(HITS), n) * P**2) * (rng.random(n) < 0.7)
    for i in np.repeat(np.arange(n), count):
        y, x = rng.integers(P, size=2)
        light = rng.uniform(*HIT) * rng.choice([-1, 1])
        dy, dx = rng.integers(-1, 2, 2)
        for j in range(1 if rng.random() < 0.8 else rng.integers(2, 4)):
            out[i, (y + j * dy) % P, (x + j * dx) % P] += light * (1 - 0.15 * j)
    return out


def knowable(clean: torch.Tensor, noise: torch.Tensor, added: torch.Tensor, fwhm: torch.Tensor) -> torch.Tensor:
    """The target: light that does not stand out from this noise at star width is blurred, else the net would learn to
    turn noise into points. Added stars are blurred more than the scene."""
    star, far = fwhm / 2.355, torch.full_like(fwhm, 8)
    fine = lambda a: a - blurred(a, far)
    found = lambda a: blurred(fine(a), star)
    n = found(noise).flatten(1)
    sigma = 1.4826 * (n - n.median(1, keepdim=True).values).abs().median(1).values
    snr = found(clean).abs() / sigma[:, None, None]
    sure = ((snr - SURE[0]) / (SURE[1] - SURE[0])).clamp(0, 1)
    unsure = blurred(1 - F.max_pool2d(sure, 2 * ZONE + 1, 1, ZONE), far * ZONE / 32)
    rest, stars = unsure * fine(clean - added), unsure * added
    return clean - rest - stars + blurred(rest, 2 * star) + blurred(stars, SPREAD * star)


def draw_stars(
    s: Scene, giants: bool, empty: np.ndarray, rng: np.random.Generator
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """(their image; patch, y and x of each; its light within APERTURE and that times r^2)."""
    n, device = len(s.light), s.light.device
    count = rng.poisson(10 ** rng.uniform(*np.log10(FIELD), n) * P**2 / 1e6 * (5 / FAINTEST) ** STEEP)
    patch = np.repeat(np.arange(n), count * ~empty)
    snr = FAINTEST * rng.uniform((FAINTEST / LARGEST) ** STEEP, 1, len(patch)) ** (-1 / STEEP)
    # in white noise of 1, a Gaussian of peak 1 has S/N sqrt(pi) sigma = .753 FWHM
    peak = snr / (0.753 * np.interp(s.fwhm[patch], TOLD, GAUSS))
    if giants:
        more = np.repeat(np.arange(n), 1 + rng.poisson(1.5, n))
        patch, peak = np.r_[patch, more], np.r_[peak, 10 ** rng.uniform(*np.log10(GIANTS), len(more))]
    whole = peak > BRIGHT
    yx = rng.random((len(patch), 2)) * (P + 16 * whole[:, None]) - 8 * whole[:, None]

    v = offsets(WHOLE[0], device)
    r2 = v[:, None] ** 2 + v**2
    star = convolve(moffat(v[:, None], v, *s.seeing), torch.fft.rfft2(centred(s.shape, *WHOLE)))
    near = star * (r2 <= APERTURE**2)
    light = peak / star.amax((1, 2)).cpu().numpy()[patch]
    within = light[:, None] * torch.stack([near.sum((1, 2)), (near * r2).sum((1, 2))], 1).cpu().numpy()[patch]
    large, small = (star_image(s, size, patch[k], yx[k], light[k]) for size, k in ((WHOLE, whole), (SMALL, ~whole)))
    return large + small, np.c_[patch, yx], within


def simulate(w: Window, stock: Stock, rng: np.random.Generator, giants: bool) -> Batch:
    s = scene(w, stock, rng)
    n, device = len(s.light), s.light.device
    on = lambda a: each(a, device)
    empty = rng.random(n) < BLANK * (not giants)
    stars, place, within = draw_stars(s, giants, empty, rng)

    scale = np.where(rng.random(n) < COARSER, np.maximum(w.scale, np.exp(rng.uniform(*np.log(SCALES), n))), w.scale)
    sky, ramp = on(10 ** rng.uniform(1, 3.5, n)), torch.linspace(-0.5, 0.5, P, device=device)
    slope, angle = 10 ** rng.normal(*GRADIENT, n) * scale * P, rng.uniform(0, 2 * math.pi, n)
    clean = s.light * on(~empty) + stars
    clean = clean + sky * (on(slope * np.sin(angle)) * ramp[:, None] + on(slope * np.cos(angle)) * ramp)
    saturation = on(10 ** rng.uniform(math.log10(200), math.log10(3e4), n))
    burnt, clean = clean >= saturation, torch.minimum(clean, saturation)
    read = on(rng.uniform(0, 0.5, n))  # share of the sky's noise that does not grow with the light
    var = (read + (1 - read) * (sky + clean).clamp_min(0) / sky) * patchy(n, rng, device)
    noise = torch.where(on(rng.random(n) < REAL) > 0, real_noise(n, stock, rng), made_noise(n, rng, device))
    noise = var.sqrt() * noise * ~burnt

    y = (clean + noise + torch.from_numpy(hits(n, rng)).to(device))[:, None]
    under = background(y)
    x = y - under
    target = knowable(clean, noise, stars, on(s.fwhm)[:, 0, 0])[:, None] - under
    told = condition(torch.as_tensor(scale, device=device), torch.as_tensor(s.fwhm, device=device)).float()

    # only stars that are surely seen
    patch, row, column = np.clip(place.round().astype(int), 0, P - 1).T
    snr = within[:, 0] / np.sqrt(np.maximum(var[patch, row, column].cpu().numpy(), 1e-6) * AREA)
    use = (snr >= SURE[1]) & ((place[:, 1:] >= APERTURE) & (place[:, 1:] <= P - 1 - APERTURE)).all(1)
    table = torch.as_tensor(np.c_[place, within, snr][use], dtype=torch.float32, device=device)
    return Batch(x, noise_map(x, under, sky[:, None]), told, target, (var * (s.known & ~burnt))[:, None], table)


def made(folder: Path, stock: Stock, b: int, rng: np.random.Generator, giants: bool, workers: int) -> Iterator[Batch]:
    """Batches of b patches. Making TOGETHER at once takes hardly longer than one."""
    seed = int(rng.integers(2**62))
    windows = DataLoader(Stream(folder, TOGETHER * b, giants, seed), None, num_workers=workers, collate_fn=tuple)
    for w in windows:
        whole = simulate(Window(*w), stock, rng, giants)
        for i in range(0, TOGETHER * b, b):
            stars = whole.stars[(whole.stars[:, 0] >= i) & (whole.stars[:, 0] < i + b)]
            stars[:, 0] -= i
            yield Batch(*(a[i : i + b] for a in whole[:-1]), stars)
