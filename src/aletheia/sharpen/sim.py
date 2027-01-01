"""Training pairs for Sharpen, made on the GPU: star-free space telescope scenes and simulated stars.

In the target, each star has its own mean profile, round and shrunk to FWHM t, and noise goes with the light. All in
units of the sky noise."""

import math
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from astropy.table import Table

from aletheia.sharpen.net import WINDOW, sky_sigma
from aletheia.sharpen.optics import (
    FWHM_PER_SIGMA,
    Bank,
    G,
    Grid,
    N,
    Points,
    Q,
    Shapes,
    draw_shapes,
    slipped,
    stack,
    subs,
    to_grid,
    to_px,
)
from aletheia.simulation import convolve, frequencies2, gaussian, offsets

CLIP = (3e2, 2e5)  # clip level over the sky noise
SURE = (5.0, 7.0)  # matched-filter S/N from which a star is sharpened: not at all, fully
PARTS = 24  # parts of a knot: with fewer, large ones fall apart into dots
CUT = slice((N - WINDOW) // 2, (N + WINDOW) // 2)


class Batch(NamedTuple):
    """Input, target and marked stars."""

    u: torch.Tensor  # the image over its sky, in sigma
    clipped: torch.Tensor
    t: torch.Tensor  # px, star width asked for
    fwhm: torch.Tensor  # px, star width told to the net, 0 if unknown
    target: torch.Tensor
    stars: torch.Tensor  # 1 on up to about 64 certain, unclipped stars per tile
    width: torch.Tensor  # px, true star width


class Stock:
    """Star-free scenes, star shapes and frames of real noise (datasets/)."""

    def __init__(self, folder: Path, device: str):
        table = Table.read(folder / "scenes.csv")
        self.scenes = np.load(folder / "scenes.npy", mmap_mode="r")
        self.noise, share = (np.asarray(table[name], np.float32) for name in ("noise", "share"))
        self.share = share / share.sum(dtype=float)
        self.bank = Bank(folder, device)
        self.frames = [  # of variance 1, and the corners of their good squares of WINDOW px
            (torch.from_numpy(np.load(p)).to(device), np.load(p.with_suffix(".corners.npy")))
            for p in sorted((folder / "noise").glob("*.npy"))
            if not p.name.endswith(".corners.npy")
        ]
        self.device = device
        print(f"{len(self.scenes)} scenes, {len(self.frames)} frames of real noise")

    def read(self, b: int, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """b random scenes, flipped or rotated, and their px noise."""
        pick = rng.choice(len(self.share), b, p=self.share)
        scenes = [np.rot90(self.scenes[i], rng.integers(4))[:: rng.choice((-1, 1))] for i in pick]
        put = lambda a: torch.from_numpy(a).to(self.device).float()
        return put(np.stack(scenes)), put(self.noise[pick])[:, None, None]


def draw_giants(g: Grid, s: Shapes, clip: torch.Tensor) -> Points:
    """1-8 giants at 0.01-200x the clip level in 60 % of the skies. Many are unclipped, else the net adds light to every
    bright star."""
    b = len(clip)
    count = (g.draw(1, 9, b) * g.chance(0.6, b)).long()
    sky = torch.repeat_interleave(count)
    n = len(sky)
    xy = g.draw(0, N, n, 2)
    phi, d = g.draw(0, 2 * math.pi, n), g.draw(4, 40, n, log=True)
    beside = xy.roll(1, 0) + d[:, None] * torch.stack([phi.cos(), phi.sin()], 1)  # their spikes cross
    xy = torch.where((g.chance(0.4, n) & (sky == sky.roll(1)))[:, None], beside, xy)
    return Points(sky, xy, clip[sky] * g.draw(0.01, 200, n, log=True) / s.peak[sky])


def draw_stars(g: Grid, s: Shapes, clip: torch.Tensor) -> Points:
    """All stars, some clustered or paired, and the giants."""
    b = len(clip)
    count = g.draw(3, 10000, b, log=True) * (N / 256) ** 2 * ~g.chance(0.06, b)
    count = torch.where(g.chance(0.1, b), g.draw(1, 15, b), count)  # nearly empty
    sky = torch.repeat_interleave(count.long())
    n = len(sky)

    # Peaks: N(> top) falls as top^-a, from faintest to brightest
    faintest = g.draw(0.3, 10, b, log=True)
    brightest = torch.maximum(faintest * 10, 50 * (0.9 * clip / 50) ** g.draw(0, 1, b))
    a = g.draw(0.5, 1.3, b)[sky]
    most, least = faintest[sky] ** -a, brightest[sky] ** -a
    top = (most - g.draw(0, 1, n) * (most - least)) ** (-1 / a)

    # Positions: uniform, or most in a cluster with density (1 + (r / size)^2)^-2.5
    xy = g.draw(0, N, n, 2)
    centre, size = g.draw(0, N, b, 2)[sky], g.draw(15, 120, b, log=True)[sky]
    r = size * (g.draw(0.02, 1, n) ** (-2 / 3) - 1).clamp_min(0).sqrt()
    phi = g.draw(0, 2 * math.pi, n)
    way = torch.stack([phi.cos(), phi.sin()], 1)
    member = g.chance(0.33, b)[sky] & g.chance(0.7, n)
    xy = torch.where(member[:, None], centre + r[:, None] * way, xy)

    # Pair some with the star before them, at any angle; the twins of slipped frames all lie at the same one
    paired = g.chance(0.12, n)
    rich, share = g.chance(0.15, b)[sky], g.draw(0.3, 1, b)[sky]
    every_other = torch.arange(n, device=g.device) % 2 == 1
    paired = torch.where(rich, every_other & g.chance(share, n), paired) & (sky == sky.roll(1))
    beside = xy.roll(1, 0) + (g.draw(0.4, 2.5, n) * s.fwhm[sky])[:, None] * way
    xy = torch.where(paired[:, None], beside, xy)

    giants = draw_giants(g, s, clip)
    sky, xy, flux = (torch.cat(v) for v in zip((sky, xy, top / s.peak[sky]), giants, strict=True))
    return Points(sky, xy % N, flux.clamp_max(1e9))  # more shows fp32 rounding


def slope(g: Grid, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Shapes get worse to one side: (position along that direction, how bad it is there from 0 to 1)."""
    way, v = g.each(b, 0, 2 * math.pi), torch.arange(N, device=g.device) / N - 0.5
    across = way.cos() * v + way.sin() * v[:, None]
    return across, (0.5 + g.each(b, 0, 1) * across + g.each(b, -0.5, 0.5)).clamp(0, 1)


def slip_some(
    g: Grid, s: Shapes, across: torch.Tensor, ramp: torch.Tensor, stars: Points
) -> tuple[Shapes, torch.Tensor]:
    """The shapes and the ramp from good (0) to bad (1). In some skies the bad shape gets a shifted twin, as if frames
    had slipped. At least 4 clear stars have to show it: a single one could be a real pair."""
    b = len(ramp)
    strip = g.each(b, 0.7, 1) * torch.exp(-(((across - g.each(b, -0.3, 0.3)) / g.each(b, 0.02, 0.2, log=True)) ** 2))
    sky, y, x = stars.px()
    some = g.draw(0, 1, len(sky)) < g.draw(0.02, 0.3, b)[sky]
    spots = torch.zeros(b, N, N, device=g.device)
    spots[sky[some], y[some], x[some]] = g.draw(0.7, 1, int(some.sum()))
    v = offsets(N, g.device)
    disc = torch.exp(-(((v[:, None] ** 2 + v**2) / (1.5 * s.fwhm[:, None, None]) ** 2) ** 3))
    spots = convolve(spots, torch.fft.rfft2(disc)).clamp(0, 1)
    where = torch.where(g.chance(0.5, b, 1, 1), strip, spots)
    clear = (where[sky, y, x] > 0.5) & (stars.flux * s.peak[sky] > 10)
    slips = g.chance(0.4, b, 1, 1) & (torch.bincount(sky[clear], minlength=b) >= 4)[:, None, None]
    twin = slipped(g, b, s.fwhm)
    s = s._replace(bad=torch.where(slips, s.good * twin, s.bad), worse=torch.where(slips, twin, s.worse))
    return s, torch.where(slips, where, ramp)


def gas(g: Grid, scene: torch.Tensor, grit: torch.Tensor, clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(spectra of the nebulae, their brightness). Smoothed by `soft` px to allow brighter ones, as their own grain has
    to stay under half the noise."""
    b = len(scene)
    soft = g.each(b, 1.5, 8, log=True) * g.chance(0.6, b, 1, 1)
    grit = grit * (FWHM_PER_SIGMA / (2 * math.sqrt(math.pi) * soft.clamp_min(0.1))).clamp_max(1)
    light = g.each(b, 2, 6000, log=True) * g.chance(0.85, b, 1, 1)
    top = 0.3 * clip[:, None, None] * torch.where(g.chance(0.1, b, 1, 1), 10, 1)  # some galaxy cores saturate too
    light = torch.minimum(torch.minimum(light, 0.5 / grit), top)
    flat = (scene * light).repeat_interleave(Q, 1).repeat_interleave(Q, 2)
    flat = torch.fft.rfft2(torch.roll(flat, (-(Q // 2), -(Q // 2)), (1, 2))) * g.gauss(soft)
    # replace the fine structure lost by smoothing, as a power law
    rough = torch.fft.rfft2(g.normal(b, G, G)) * g.f2.clamp_min(1e-6) ** (-g.each(b, 1.2, 1.8) / 2)
    rough = to_grid(rough * (1 - torch.exp(-g.f2 * (6 + 3 * soft) ** 2)))
    rough = rough / rough.std((1, 2), keepdim=True) * g.each(b, 0.02, 0.4, log=True) * g.chance(0.6, b, 1, 1)
    rough = torch.exp(rough - rough.square().mean((1, 2), keepdim=True) / 2)
    return torch.fft.rfft2(to_grid(flat) * rough), light


def draw_knots(
    g: Grid, scene: torch.Tensor, light: torch.Tensor, s: Shapes, clip: torch.Tensor
) -> tuple[Points, Points, torch.Tensor]:
    """(small extended sources with the flux that counts for S/N, PARTS parts of each, the spectra of a part in each
    sky).

    Gas clouds, or galaxies in skies without a nebula. Their sizes and axis ratios vary, else the net takes wide stars
    for them."""
    b = len(scene)
    shape = g.gauss((0.5 * s.fwhm).clamp_min(1.2)[:, None, None])
    count = g.draw(5, 800, b, log=True) * g.chance(0.35, b)
    galaxies = g.draw(1, 60, b, log=True) * g.chance(0.5, b)
    count = torch.where(light.flatten() < 20, galaxies, count).long()
    sky = torch.repeat_interleave(count)
    lit = (scene - scene.flatten(1).median(1).values[:, None, None]).clamp_min(0).flatten(1)
    lit = torch.where(light[:, 0] < 20, 1, lit / lit.mean(1, keepdim=True).clamp_min(1e-9) + 0.01)
    spot = torch.multinomial(lit, 800, replacement=True, generator=g.gen)
    spot = torch.cat([spot[i, :n] for i, n in enumerate(count.tolist())])
    size = g.draw(0.3, 1.6, len(sky))
    off = g.normal(PARTS, len(sky), dtype=torch.cfloat) * 2**0.5
    off = torch.complex(off.real, off.imag * g.draw(1, 3, len(sky), log=True).reciprocal())
    off = (
        torch.view_as_real(off * torch.exp(1j * g.draw(0, math.pi, len(sky))))
        * (size * s.fwhm[sky] / FWHM_PER_SIGMA)[:, None]
    )
    centre = torch.stack([spot % N, spot // N], 1) + g.draw(-0.5, 0.5, len(sky), 2)
    area = (1.25 + size**2) / 1.25  # of the blurred clump relative to a point
    peak = to_px(s.point * shape)[:, 0, 0] * Q**2
    top = torch.minimum(g.draw(1, 20, b, log=True)[sky] * g.draw(0.01, 1, len(sky)) ** -0.8, 0.3 * clip[sky])
    flux = top * area / peak[sky]
    parts = Points(sky.repeat(PARTS), (centre + off).view(-1, 2) % N, flux.repeat(PARTS) / PARTS)
    return Points(sky, centre, flux / area.sqrt()), parts, shape


def grain(g: Grid, frames: list[tuple[torch.Tensor, np.ndarray]], b: int) -> torch.Tensor:
    """Unit-variance noise (b, N, N): white, smoothed, or re-sharpened as after resampling; some of it real."""
    x = g.normal(b, N, N)
    sigma = g.each(b, 0.4, 2.2) * g.chance(0.6, b, 1, 1) / FWHM_PER_SIGMA
    k = gaussian(sigma, frequencies2(N, g.device))
    k = k * (1 + g.each(b, 0, 1.5) * g.chance(0.4, b, 1, 1) * (1 - k))
    x = convolve(x, k)
    for i in np.flatnonzero(g.rng.random(b) < (0.3 if frames else 0)):
        frame, corners = frames[g.rng.integers(len(frames))]
        at = corners[g.rng.integers(len(corners))] - (N - WINDOW) // 2
        y0, x0 = np.clip(at, 0, np.array(frame.shape) - N)
        crop = torch.rot90(frame[y0 : y0 + N, x0 : x0 + N].float(), int(g.rng.integers(4)))
        x[i] = crop * (1 if g.rng.random() < 0.5 else -1)
    return x / x[:, 32:-32, 32:-32].std((1, 2), keepdim=True)


def certain(shape: torch.Tensor, noise: torch.Tensor, var: torch.Tensor, stars: Points) -> torch.Tensor:
    """0-1 per star: how surely it is one, by its matched-filter S/N with the noise at its place."""
    p = to_px(shape) * Q**2
    seen = convolve(noise, torch.fft.rfft2(p).conj())
    sky, y, x = stars.px()
    snr = stars.flux * ((p**2).sum((1, 2)) / seen.std((1, 2)))[sky] / var[sky, y, x].sqrt()
    snr = snr + (seen / seen.std((1, 2), keepdim=True))[sky, y, x]
    k = ((snr - SURE[0]) / (SURE[1] - SURE[0])).clamp(0, 1)
    return k * k * (3 - 2 * k)


def expose(
    g: Grid, frames: torch.Tensor, clean: torch.Tensor, noise: torch.Tensor, clip: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """(the stack of these `subs`, where it is burnt out). Half of the stacks are aligned by interpolation, the others
    (drizzled) not."""
    b = len(clean)
    near = g.draw(0.02, 0.3, b, 1, 1, 1, 1) * g.draw(-1, 1, b, Q, Q, 1, 1)
    levels = clip[:, None, None, None, None] * (1 + near)
    aligned = stack(g, torch.minimum(frames, levels), clip * g.draw(1e-3, 0.1, b, log=True))[:, CUT, CUT]
    y = torch.minimum(clean[:, None, None], levels).mean((1, 2))
    y = torch.where(g.chance(0.5, b, 1, 1), aligned, y)
    clipped = y >= 0.97 * levels.mean((1, 2))
    y = y + noise * ~clipped
    # the clipped plateau of a stack is wavy
    waves = g.normal(b, WINDOW, WINDOW)
    waves = convolve(waves, gaussian(g.each(b, 1.5, 5), frequencies2(WINDOW, g.device)))
    waves = waves / waves.std((1, 2), keepdim=True)
    return torch.where(clipped, y * (1 + g.each(b, 0, 0.015) * waves), y), clipped


def mark(g: Grid, stars: Points, sure: torch.Tensor, clipped: torch.Tensor) -> torch.Tensor:
    """1 on up to about 64 certain, unclipped stars per tile, for the loss per star."""
    b = len(clipped)
    sky, y, x = stars.px()
    y, x = y - CUT.start, x - CUT.start
    inside = (torch.minimum(x, y) >= 24) & (torch.maximum(x, y) < WINDOW - 24)
    sky, x, y, sure = sky[inside], x[inside], y[inside], sure[inside]
    good = (sure > 0.9) & ~clipped[sky, y, x]
    share = 64 / torch.bincount(sky[good], minlength=b).clamp_min(1)
    good = good & g.chance(share[sky], len(good))
    marks = torch.zeros(b, WINDOW, WINDOW, device=g.device)
    marks[sky[good], y[good], x[good]] = 1
    return marks


@torch.no_grad()
def simulate(g: Grid, stock: Stock, scene: torch.Tensor, grit: torch.Tensor) -> Batch:
    """One training tile per scene (B, N, N) with px noise grit (B, 1, 1)."""
    b = len(scene)
    s = draw_shapes(g, stock.bank, b)
    across, ramp = slope(g, b)
    clip = g.draw(*CLIP, b, log=True)
    stars = draw_stars(g, s, clip)
    s, ramp = slip_some(g, s, across, ramp, stars)
    points = g.splat(stars, b)
    flat, light = gas(g, scene, grit, clip)
    knots, parts, shape = draw_knots(g, scene, light, s, clip)
    flat = flat + g.splat(parts, b) * shape
    truth = points + flat
    frames = torch.lerp(subs(truth * s.good), subs(truth * s.bad), ramp[:, None, None])
    clean, gain, noise = frames[:, 0, 0], g.each(b, 1e-3, 0.3, log=True), grain(g, stock.frames, b)
    var = 1 + gain * clean.clamp_min(0)

    def doubt(shape: torch.Tensor | int, points: Points) -> torch.Tensor:
        """0-1 per star or knot: how likely it is a noise bump."""
        good, bad = (certain(k * shape, noise, var, points) for k in (s.point, s.point * s.worse))
        return 1 - torch.lerp(good, bad, ramp[points.px()])

    # doubtful stars stay as they are, else noise bumps become points
    doubtful = doubt(1, stars)
    unsure = g.splat(stars._replace(flux=stars.flux * doubtful), b)
    part = parts.flux * doubt(shape, knots).repeat(PARTS)  # one answer for a whole knot
    unsure = unsure + g.splat(parts._replace(flux=part), b) * shape
    sharp = to_px((truth - unsure) * s.fine) + torch.lerp(to_px(unsure * s.good), to_px(unsure * s.bad), ramp)
    left = 1 + gain * sharp.clamp_min(0)
    noise = var.sqrt() * noise
    kept = (left / var).clamp_max(1).sqrt() * noise
    clean, sharp, noise, kept = (a[:, CUT, CUT] for a in (clean, sharp, noise, kept))
    # at most 5 % of a tile clips: one big plateau holds nothing to recover
    clip = torch.maximum(clip, clean[:, ::4, ::4].flatten(1).kthvalue(int(0.95 * WINDOW**2 / 16), 1).values)
    y, clipped = expose(g, frames, clean, noise, clip)
    told = clipped & g.chance(0.6, b, 1, 1)
    target = sharp + kept * ~clipped
    level, sigma = sky_sigma(y)
    level, sigma = level + g.each(b, -0.5, 0.5), sigma * g.each(b, 0.8, 1.25, log=True)
    width = (s.fwhm**2 + 0.46).sqrt()  # .46: the px's own width, squared: 8 ln 2 / 12
    fwhm = width * g.draw(0.85, 1.18, b, log=True) * g.chance(0.5, b)
    marks = mark(g, stars, 1 - doubtful, clipped)
    return Batch((y - level) / sigma, told, s.t, fwhm, (target - level) / sigma, marks, width)


def batches(folder: Path, b: int, seed: int, device: str) -> Iterator[Batch]:
    """Endless training batches, made two at a time as 20 skies take as long as 10."""
    stock, g, rng = Stock(folder, device), Grid(seed, device), np.random.default_rng([seed, 1])
    with ThreadPoolExecutor(1) as reader:
        ahead = deque(reader.submit(stock.read, 2 * b, rng) for _ in range(2))
        while True:
            ahead.append(reader.submit(stock.read, 2 * b, rng))
            both = simulate(g, stock, *ahead.popleft().result())
            yield from (Batch(*(v[i::2].contiguous() for v in both)) for i in range(2))
