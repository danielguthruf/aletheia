"""Training pairs from real images: two images of the same sky with independent noise (Noise2Noise)."""

import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from astropy.table import Row, Table

from aletheia.calm.measure import SKY_MIN
from aletheia.calm.net import GAUSS, SCALES, TOLD, background, condition, noise_map
from aletheia.calm.sim import Batch, normal, turned
from aletheia.calm.windows import P
from aletheia.simulation import convolve, falling

FINER, ZOOM, SHARP = 0.5, (1.4, 2.2), 2.2  # share of half stacks that are enlarged, how much, from which star width
DRIZZLED = 0.6  # share of those that keep the smooth noise of the enlargement
ALPHA = (0.5, 2.0)  # how the added noise is shared between input and target
FILLED = 0.7  # minimum share of a window with data


def pick(table: Table, rng: np.random.Generator) -> Row:
    """A random row of a random group: each night or camera is drawn equally often."""
    group = table.groups[rng.integers(len(table.groups))]
    return group[rng.integers(len(group))]


def batch(pairs: Iterable[tuple], rng: np.random.Generator) -> Batch:
    """The pairs, flipped or rotated at random, as input for the net.

    A pair: input, target and variance of the target's noise (0: ignored), (P, P) each, in units of the input's noise;
    sky level; "/px; Gaussian star width in px."""
    seen, wanted, var, sky, scale, fwhm = zip(*pairs, strict=True)
    codes = rng.integers(8, size=len(seen))
    images = lambda a: turned(a, codes)[:, None]
    y, target, var = images(seen), images(wanted), images(var)
    numbers = lambda a: torch.tensor(a, dtype=torch.float32, device=y.device)
    under = background(y)
    x = y - under
    noise = noise_map(x, under, numbers(sky).clamp_min(SKY_MIN)[:, None, None, None])  # as in `one_pass`
    told = condition(numbers(np.minimum(scale, SCALES[1])), numbers(np.interp(fwhm, GAUSS, TOLD)))  # as in the tool
    return Batch(x, noise, told, target - under, var, y.new_zeros(0, 6))


def finer(w: torch.Tensor, zoom: float, fill: bool, rng: np.random.Generator) -> tuple[torch.Tensor, float]:
    """The pair as a camera with px `zoom` times smaller would record it, and its noise before scaling to 1.

    w: (3, H, W) of a, b and the variance of b. Enlarged in Fourier space with a soft cut-off, which does not ring.
    `fill` adds the white noise missing beyond it."""
    old = min(int(P / zoom / 2) * 2 + 40, w.shape[-1])
    new = round(old * zoom / 2) * 2
    rim, grow, w = (new - old) // 2, new / old, w[:, :old, :old]
    good, var = w[2:] > 0, torch.where(w[2:] > 0, w[2:], 1)
    at = torch.arange(old, device=w.device)
    taper = torch.minimum(at, at.flip(0)).clamp(max=16) / 16
    f = torch.fft.fftshift(torch.fft.fftfreq(old, device=w.device)).abs()
    band = falling(f, 0.3, 0.2)
    band = F.pad(band * band[:, None], (rim,) * 4)
    spectra = lambda a: torch.fft.fftshift(torch.fft.fft2(a), (-2, -1))
    image = lambda s: torch.fft.ifft2(torch.fft.ifftshift(s, (-2, -1))).real
    up = lambda a: F.interpolate(a[None], size=(new, new), mode="bilinear", align_corners=False)[0]
    middle = w[:2].median()
    both = image(F.pad(spectra((w[:2] - middle) * taper * taper[:, None]) * grow**2, (rim,) * 4) * band) + middle
    if fill:
        missing = image(spectra(normal(rng, w.device, 2, new, new)) * grow * (1 - band**2).sqrt())
        both = both + missing * up(torch.cat([var / var.median(), var])).sqrt()
    cut = slice((new - P) // 2, (new + P) // 2)
    both, var, good = (a[:, cut, cut] for a in (both, up(var), up(good.float()) > 0.99))
    d = (both[:1] - both[1:])[good]
    noise = float(1.4826 * (d - d.median()).abs().median() / (1 + var[good].median()) ** 0.5)
    return torch.cat([both / noise, var * good]), noise


def half_stacks(folder: Path, rng: np.random.Generator, device: str) -> Iterator[tuple]:
    """Two stacks of half a night each, in units of the first one's noise."""
    nights = Table.read(folder / "pairs.csv").group_by("night")
    windows = {name: np.load(folder / f"pairs/{name}.npy", mmap_mode="r") for name in nights["name"]}
    while True:
        r = pick(nights, rng)
        stored = windows[r["name"]]
        w = torch.as_tensor(np.float32(stored[rng.integers(len(stored))]), device=device)
        sky, scale, fwhm = r["q"], r["scale"], r["fwhm"]
        most = min(ZOOM[1], 9 / fwhm, scale / SCALES[0])
        if fwhm >= SHARP and most > ZOOM[0] and rng.random() < FINER:
            zoom = rng.uniform(ZOOM[0], most)
            w, noise = finer(w, zoom, rng.random() > DRIZZLED, rng)
            sky, scale, fwhm = sky / noise, scale / zoom, fwhm * zoom
        yield *w, sky, scale, fwhm


def noisier(folder: Path, rng: np.random.Generator, device: str) -> Iterator[tuple]:
    """Images y with added noise z: y + alpha z and y - z / alpha have independent noise (Recorrupted-to-Recorrupted,
    Pang et al. 2021)."""
    cameras = Table.read(folder / "r2r.csv").group_by("rig")
    files = {name: folder / f"r2r/{name}" for name in cameras["name"]}
    images = {n: [np.load(f"{f}.{k}.npy", mmap_mode="r") for k in ("y", "var", "ok", "sat")] for n, f in files.items()}
    power = {n: torch.as_tensor(for_patch(np.load(f"{f}.nps.npy")), device=device).float() for n, f in files.items()}
    while True:
        r = pick(cameras, rng)
        y, var, good, burnt = images[r["name"]]
        for _ in range(50):
            i, j = (int(rng.integers(0, s - P)) for s in y.shape)
            at = np.s_[i : i + P, j : j + P]
            if good[at].mean() >= FILLED:
                break
        y, var, good, burnt = (
            torch.as_tensor(np.array(a[at], np.float32), device=device) for a in (y, var, good, burnt)
        )
        alpha = math.exp(rng.uniform(*np.log(ALPHA)))
        z = convolve(normal(rng, device, P, P), power[r["name"]][:, : P // 2 + 1].sqrt()) * var.sqrt() * (1 - burnt)
        noise = math.sqrt(1 + alpha**2)
        seen, wanted = (y + alpha * z) / noise, (y - z / alpha) / noise
        yield seen, wanted, var / alpha**2 * good, r["q"] / noise, r["scale"], r["fwhm"]


def for_patch(power: np.ndarray) -> np.ndarray:
    """The noise's power spectrum for P x P px, uncorrelated farther out."""
    rim = (P - len(power)) // 2
    close = np.pad(np.fft.fftshift(np.fft.ifft2(power).real), rim)
    power = np.maximum(np.fft.fft2(np.fft.ifftshift(close)).real, 0)
    return power / power.mean()
