"""Star shapes for training Sharpen, and the fine grid they are drawn on.

A sky is N x N px and periodic, on a grid Q times as fine. Shapes are `spectra` (rfft2 of the fine grid) or images of it
with the star on node (0, 0)."""

import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from astropy.table import Table

from aletheia.sharpen.net import SHARPEST
from aletheia.simulation import centred, falling, gaussian, moffat, offsets, unit

N, Q = 320, 3  # px of a sky, nodes per px (with 2, very bright stars ring)
G = N * Q
W = 6  # nodes per axis a point is spread over (Kaiser-Bessel window)
KB = 2.34 * W  # its shape parameter, after Fessler & Sutton (2003)
FWHM_PER_SIGMA = 2 * math.sqrt(2 * math.log(2))
FWHM, BETA, AXIS = (0.8, 9.0), (1.6, 12.0), 0.6  # px, Moffat slope, smallest axis ratio
RATIO = 1, 4.5  # star width over target width
FAR = 140 * Q  # nodes, radius of profiles: beyond, the periodic neighbours show
SPIKE = 1.0  # px, width of the target's spikes: thinner lines break into steps
UNEVEN = (1, 0.6, 0.5, 0.5, 0.2, 0.2)  # relative strength of a star's angular terms 1 to 6


class Points(NamedTuple):
    sky: torch.Tensor  # (n,) of the batch
    xy: torch.Tensor  # (n, 2) x, y in px
    flux: torch.Tensor  # (n,)

    def px(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = (self.xy.round().long() % N).T
        return self.sky, y, x


def kaiser_bessel(z: torch.Tensor) -> torch.Tensor:
    root = (1 - z * z).clamp_min(0).sqrt()
    return torch.special.i0e(KB * root) * torch.exp(KB * (root - 1))


class Grid:
    """Constants of the fine grid, and random numbers."""

    def __init__(self, seed: int, device: str):
        self.device, self.gen = device, torch.Generator(device).manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        fy, fx = torch.fft.fftfreq(G, 1 / Q, device=device)[:, None], torch.fft.rfftfreq(G, 1 / Q, device=device)[None]
        self.fy, self.fx, self.f2 = fy, fx, fy**2 + fx**2  # cycles per px
        off = torch.arange(-3, 4, device=device) + torch.arange(Q, device=device)[:, None] / Q
        lanczos = torch.sinc(off) * torch.sinc(off / 3) * (off.abs() < 3)
        self.lanczos = (lanczos[:, None, :, None] * lanczos[None, :, None]).flatten(0, 1)  # (Q^2, 7, 7)
        # rolled off, else very sharp bright stars get a cross
        edge = lambda f: falling(f.abs(), 1, Q / 2 - 1)
        self.edge = edge(fy) * edge(fx)
        self.box = torch.sinc(fy) * torch.sinc(fx) * self.edge  # the px's own blur
        fine = (torch.arange(2000, device=device) + 0.5) / 1000 - 1
        spread = lambda f: (kaiser_bessel(fine) * torch.cos(math.pi * f[..., None] / Q * fine * W)).mean(-1) * W
        self.unspread = 1 / (spread(fy[:, 0])[:, None] * spread(fx[0])[None])
        v = offsets(G, device) / Q
        self.y, self.x = v[:, None], v[None]  # px from the star
        turn = torch.atan2(self.y, self.x) * torch.arange(1, len(UNEVEN) + 1, device=device)[:, None, None]
        # angular terms vanish at the sky's rim, where they would jump
        self.rim = falling(torch.maximum(self.y.abs(), self.x.abs()), 100, 55)
        self.waves = torch.cat([turn.cos(), turn.sin()]) * self.rim
        self.half_degree = (torch.atan2(self.y, self.x) * 360 / math.pi).round().long() % 720

    def draw(self, lo: float, hi: float, *shape: int, log: bool = False) -> torch.Tensor:
        """Uniform or log-uniform from lo to hi."""
        x = torch.rand(shape, generator=self.gen, device=self.device)
        return lo * (hi / lo) ** x if log else lo + (hi - lo) * x

    def each(self, b: int, lo: float, hi: float, log: bool = False) -> torch.Tensor:
        """One number per sky, (b, 1, 1)."""
        return self.draw(lo, hi, b, 1, 1, log=log)

    def chance(self, share: float | torch.Tensor, *shape: int) -> torch.Tensor:
        return self.draw(0, 1, *shape) < share

    def normal(self, *shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen, device=self.device, dtype=dtype)

    def gauss(self, fwhm: torch.Tensor | float) -> torch.Tensor:
        """Spectrum of a Gaussian, FWHM in px."""
        return gaussian(fwhm / FWHM_PER_SIGMA, self.f2)

    def splat(self, points: Points, b: int) -> torch.Tensor:
        """Spectra (b, G, G/2+1) of b skies with these points."""
        at = points.xy * Q
        base = torch.floor(at).long()[:, None] + torch.arange(1 - W // 2, W // 2 + 1, device=self.device)[:, None]
        k = kaiser_bessel((base - at[:, None]) / (W / 2))
        x, y = base[..., 0] % G, base[..., 1] % G
        index = (points.sky[:, None, None] * G + y[:, :, None]) * G + x[:, None, :]
        light = points.flux[:, None, None] * k[..., 1][:, :, None] * k[..., 0][:, None, :]
        grid = torch.zeros(b * G * G, device=self.device).index_add_(0, index.flatten(), light.flatten())
        return torch.fft.rfft2(grid.view(b, G, G)) * self.unspread * Q**2


def to_grid(spectra: torch.Tensor) -> torch.Tensor:
    """(B, G, G)"""
    return torch.fft.irfft2(spectra, s=(G, G))


def to_px(spectra: torch.Tensor) -> torch.Tensor:
    """(B, N, N), as sampled by the camera's px."""
    return to_grid(spectra)[:, ::Q, ::Q]


def traced(g: Grid, b: int, rms: torch.Tensor) -> torch.Tensor:
    """b spectra of a point through a misaligned telescope, `rms` px (b, 1) wide, by ray tracing with mixed
    aberrations."""
    draw = lambda *a: g.draw(*a, b, 1)
    ring, angle = (torch.arange(m, device=g.device) + 0.5 for m in (32, 128))
    ring = (draw(0, 0.45) ** 2 * (1 - ring / 32) + ring / 32).sqrt()[..., None]  # central obstruction
    z = (ring * torch.exp(2j * math.pi * (angle / 128 + g.draw(0, 1, b, 32, 1)))).flatten(1)
    size = g.normal(b, 6) * g.chance(0.7, b, 6)
    size = size * torch.tensor([0.3, 1, 0.8, 0.8, 0.3, 0.4], device=g.device)
    focus, astig, coma, trefoil, sphere, square = (size * torch.exp(1j * g.draw(0, 2 * math.pi, b, 6))).T[..., None]
    r2, w = z.abs() ** 2, z.conj()
    land = focus.real * z + astig * w + (coma.conj() * z**2 + 2 * coma * r2) / 3
    land = land + trefoil * w**2 + sphere.real * r2 * z + square * w**3
    land = land - land.mean(1, keepdim=True)
    land = land / (land.abs() ** 2).mean(1, keepdim=True).sqrt().clamp_min(0.05) * rms
    sky = torch.arange(b, device=g.device).repeat_interleave(z.shape[1])
    light = torch.full_like(sky, 1 / z.shape[1] / Q**2, dtype=z.real.dtype)
    return g.splat(Points(sky, torch.view_as_real(land).flatten(0, 1), light), b)


def corner_shapes(g: Grid, b: int, fwhm: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """(b, G, G) stars as in the corners of real frames: kites, triangles, crosses."""
    share = g.draw(0.25, 0.8, b, 1, 1)  # share of the seeing in the star's width
    k = traced(g, b, 0.6 * (fwhm * (1 - share**2).sqrt())[..., 0]) * g.edge
    seeing = (fwhm * share).clamp_min(3 / Q)  # narrower ones ring
    return unit(to_grid(k * torch.fft.rfft2(moffat(g.y, g.x, seeing, beta))).clamp_min(0))


class Bank:
    """Star shapes computed from the optics of whole telescopes, 121 x 121 px each (datasets/shapes.py)."""

    def __init__(self, folder: Path, device: str):
        k = np.load(folder / "shapes.npy")
        fwhm = np.asarray(Table.read(folder / "shapes.csv")["fwhm"])
        r = np.hypot(*np.mgrid[-60:61, -60:61])
        inner, outer = (k[:, abs(r - at) < 1.5].mean(1) for at in (28, 40))
        slope = np.clip(np.log(inner / outer) / np.log(40 / 28), 2.2, 6)
        self.shapes = torch.from_numpy(k).to(device)
        self.fwhm = torch.from_numpy(fwhm).float().to(device)
        self.wing = torch.from_numpy(np.stack([outer, slope])).float().to(device)  # level at 40 px, slope

    def pick(self, g: Grid, b: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(b, G, G) of them on the fine grid, and their FWHM."""
        which = torch.randint(len(self.shapes), (b,), generator=g.gen, device=g.device)
        # they end at 60 px, which would show around giants: continue with their own slope from 40 px
        v = offsets(N, g.device)
        r = torch.hypot(v[:, None], v[None])
        level, slope = self.wing[:, which, None, None]
        own = falling(r, 35, 10)
        k = centred(self.shapes[which], N, 60) * own + level * (r.clamp_min(1) / 40) ** -slope * (1 - own)
        half = torch.fft.rfft2(unit(k))
        fade = falling(v.abs() / N, 0.38, 0.12)
        half = half * fade[:, None] * fade[None, : N // 2 + 1]
        # known only up to 0.5 cycles per px
        wide, m = torch.zeros(b, G, G // 2 + 1, dtype=half.dtype, device=g.device), N // 2
        wide[:, :m, :m], wide[:, -m + 1 :, :m] = half[:, :m, :m], half[:, -m + 1 :, :m]
        return unit(to_grid(wide).clamp_min(0)), self.fwhm[which][:, None, None]


def spikes(g: Grid, b: int) -> torch.Tensor:
    """(b, G, G) thin lines through a star: 4 spikes, or 6 from three vanes."""
    turn, reach, three = g.each(b, 0, math.pi), g.each(b, 10, 120, log=True), g.chance(0.25, b, 1, 1)
    steep = g.each(b, 0, 2)  # brighter close to the star

    def line(a: torch.Tensor, reach: torch.Tensor, off: torch.Tensor | int) -> torch.Tensor:
        along, across = (torch.cos(v) * g.x + torch.sin(v) * g.y for v in (a, a + math.pi / 2))
        across = across - off
        return torch.exp(-along.abs() / reach - (across / 0.5) ** 2) * (1 + (along / 3) ** 2) ** (-steep / 2)

    # a weaker second spike beside some, as from a bent vane
    weak = g.each(b, 0.05, 0.6, log=True) * g.chance(0.33, b, 1, 1)
    bent = g.chance(0.5, b, 1, 1)
    bend, off = bent * g.each(b, -0.1, 0.1), ~bent * g.each(b, -8, 8)
    out = torch.zeros(b, G, G, device=g.device)
    for j in range(3):
        a = turn + j * torch.where(three, math.pi / 3, math.pi / 2)
        there = three if j == 2 else 1
        out = out + line(a, reach, 0) * there
        out = out + weak * line(a + bend, reach, off) * there
    # more lines at any angle, as from cables and mirror clips
    for _ in range(3):
        more = g.each(b, 0.02, 0.3, log=True) * g.chance(0.3, b, 1, 1)
        out = out + more * line(g.each(b, 0, math.pi), g.each(b, 10, 120, log=True), 0)
    return out


def dust_rays(g: Grid, b: int) -> torch.Tensor:
    """(b, G, G) faint one-sided rays, as scattered by dust."""
    way = g.draw(0, 1, b, 720).clamp_min(1e-6).log().neg() * (g.draw(0, 1, b, 720) < g.draw(0.015, 0.08, b, 1))
    way = (way + 0.6 * (way.roll(1, 1) + way.roll(-1, 1)) + 0.1).flatten()
    way = way[g.half_degree + 720 * torch.arange(b, device=g.device)[:, None, None]]
    r2 = g.x**2 + g.y**2
    return way * torch.exp(-r2.sqrt() / g.each(b, 10, 80, log=True)) * (1 + r2 / 9) ** (-(1 + g.each(b, 0, 2)) / 2)


def draw_light(g: Grid, bank: Bank, b: int) -> tuple[torch.Tensor, ...]:
    """b stars before px sampling, (b, G, G); light share of dust rays, those rays; share of spikes, those spikes. Rays
    and spikes are spectra scaled to their share."""
    fwhm, angle = g.each(b, *FWHM, log=True), g.each(b, 0, math.pi)
    q = 1 - (1 - g.each(b, AXIS, 1)) * g.chance(0.6, b, 1, 1)
    beta = g.each(b, *BETA, log=True)
    k = moffat(g.y, g.x, fwhm, beta, q, angle)
    side = g.each(b, 0, 0.4) * g.chance(0.4, b, 1, 1)  # coma or a double exposure
    d, a = g.each(b, 0.2, 0.9) * fwhm, g.each(b, 0, 2 * math.pi)
    k = (1 - side) * k + side * moffat(g.y - d * torch.sin(a), g.x - d * torch.cos(a), fwhm * g.each(b, 1, 1.7), beta)
    computed, computed_fwhm = bank.pick(g, b)
    kind = g.each(b, 0, 1)
    k = torch.where(kind > 0.65, corner_shapes(g, b, fwhm, beta), k)
    k = torch.where(kind < 0.35, computed, k)
    fwhm = torch.where(kind < 0.35, computed_fwhm, fwhm)
    # no real star is this round
    part = g.normal(b, len(g.waves)) * torch.tensor(UNEVEN * 2, device=g.device)
    part = part / part.norm(dim=1, keepdim=True) * g.draw(0, 0.8, b, 1)
    r2 = (g.x**2 + g.y**2) / (0.6 * fwhm) ** 2
    k = k * (1 + r2 / (1 + r2) * torch.einsum("bm,mhw->bhw", part, g.waves)).clamp_min(0.1)
    halo = g.each(b, 0.003, 0.2, log=True)  # scattered light
    k = (1 - halo) * k / k.sum((1, 2), keepdim=True) + halo * moffat(
        g.y, g.x, fwhm * g.each(b, 4, 12, log=True), g.each(b, 1.4, 2.5)
    )
    lines, rays = spikes(g, b), dust_rays(g, b)
    dust = g.each(b, 0, 0.03) * g.chance(0.5, b, 1, 1)
    rays = dust * torch.fft.rfft2(unit(rays * g.rim)) * torch.fft.rfft2(k)
    spiked = g.each(b, 0, 0.05) * g.chance(0.5, b, 1, 1)
    return k, dust, rays, spiked, spiked * torch.fft.rfft2(unit(lines * g.rim))


def profile(g: Grid, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(r^2 of every node from the star centre; mean r^2 and mean log light, never rising, for the rings 0 to FAR), in
    nodes."""
    b, rings = len(k), FAR + 2  # the last one holds the rest
    w = unit(k**2)
    x, y = ((w * v).sum((1, 2), keepdim=True) for v in (g.x, g.y))
    half = N / 2
    r2 = (((g.x - x + half) % N - half) ** 2 + ((g.y - y + half) % N - half) ** 2) * Q**2
    ring = r2.sqrt().round().long().clamp_max(rings - 1) + rings * torch.arange(b, device=g.device)[:, None, None]
    total = lambda v: torch.zeros(b * rings, device=g.device).index_add_(0, ring.flatten(), v.flatten()).view(b, rings)
    n = total(torch.ones_like(k))
    at, level = ((total(v) / n.clamp_min(1))[:, :-1] for v in (r2, k.clamp_min(1e-14).log()))
    # log light is linear in r^2 for a Gaussian: extrapolate to a centre between nodes
    peak = level[:, 1] + (level[:, 1] - level[:, 2]) * at[:, 1] / (at[:, 2] - at[:, 1])
    level[:, 0] = torch.where(n[:, 0] == 0, peak, level[:, 0])
    return r2, at, level.cummin(1).values


def segment(at: torch.Tensor, level: torch.Tensor, i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(r^2 and log light at the rings i of a `profile`, slope to the next ones)."""
    at0, at1 = at.gather(1, i), at.gather(1, i + 1)
    level0, level1 = level.gather(1, i), level.gather(1, i + 1)
    return at0, level0, (level1 - level0) / (at1 - at0)


def full_width(at: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """FWHM of a `profile`, in px."""
    half = level[:, :1] - math.log(2)
    last = (level > half).sum(1, keepdim=True).clamp_max(FAR) - 1
    at0, level0, slope = segment(at, level, last)
    return 2 * (at0 + (half - level0) / slope).sqrt()[:, 0] / Q


def look_up(r2: torch.Tensor, at: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """Light of a `profile` at r2 (b, ...), a power law beyond the last ring."""
    want = r2.flatten(1)
    i = want.sqrt().round().long().clamp(1, FAR - 1)
    i = (i - (at.gather(1, i) > want).long()).clamp_min(0)
    at0, level0, slope = segment(at, level, i)
    inner = level0 + slope * (want - at0)
    middle, end = [FAR // 2], [FAR - 1]
    fall = ((level[:, middle] - level[:, end]) / (at[:, end] / at[:, middle]).log()).clamp_min(1.1)
    outer = level[:, end] - fall * (want / at[:, end]).log()
    return torch.where(want < at[:, end], inner, outer).exp().view_as(r2)


def narrowed(g: Grid, k: torch.Tensor, ratio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(spectra of the target stars, FWHM of k, FWHM t of the target): the mean profile of k shrunk by `ratio`, but not
    below SHARPEST."""
    r2, at, level = profile(g, k)
    fwhm = full_width(at, level)
    t = torch.maximum(fwhm / ratio, fwhm.clamp_max(SHARPEST))
    return torch.fft.rfft2(unit(look_up(r2 * ((fwhm / t) ** 2)[:, None, None], at, level))), fwhm, t


class Shapes(NamedTuple):
    """The star of each sky, as spectra with the px's own blur."""

    point: torch.Tensor  # without spikes
    good: torch.Tensor  # where the image is sharp
    bad: torch.Tensor  # where it is worst
    worse: torch.Tensor  # extra blur of the bad place
    fine: torch.Tensor  # the target star
    fwhm: torch.Tensor  # px
    t: torch.Tensor  # FWHM of `fine`
    peak: torch.Tensor  # highest px of a star of light 1


def draw_shapes(g: Grid, bank: Bank, b: int) -> Shapes:
    """b shapes. Each star serves two skies, as drawing them is most of the work."""
    few = (b + 1) // 2
    star, dust, rays, spiked, lines = draw_light(g, bank, few)
    small, fwhm, t = narrowed(g, star, g.draw(*RATIO, few))
    # Stars get wider towards a corner. With one shape per tile, the net learns to leave wide stars soft
    worse = traced(g, few, (g.draw(0, 0.9, few) * g.chance(0.6, few) * fwhm)[:, None])
    point = torch.fft.rfft2((1 - dust) * star + to_grid(rays).clamp_min(0)) * g.box
    small = small * g.box
    # Spikes vary in width too, else the net reads the star width off a giant's spikes
    vane = lines * (g.gauss((g.draw(0.4, 1.6, few, log=True) * fwhm)[:, None, None]) * g.box)
    good = (1 - spiked) * point + vane
    bad = (1 - spiked) * point * worse + vane
    # target: the shrunk profile, the rays unchanged, and thin spikes
    thin = (SPIKE**2 - t**2).clamp_min(0).sqrt()
    fine = (1 - spiked) * ((1 - dust) * small + rays * g.box) + lines * g.gauss(thin[:, None, None]) * small
    peak = to_px(good)[:, 0, 0] * Q**2
    return Shapes(*(v.repeat_interleave(2, 0)[:b] for v in (point, good, bad, worse, fine, fwhm, t, peak)))


def slipped(g: Grid, b: int, fwhm: torch.Tensor) -> torch.Tensor:
    """b spectra of stars seen two or three times, 0.5-1.2 star widths apart, as when frames slip."""
    phi, d = g.draw(0, 2 * math.pi, 2, b), g.draw(0.5, 1.2, 2, b)
    part = g.draw(0.25, 0.7, 2, b) / d.clamp_min(1) ** 2
    part[1] *= g.chance(0.5, b)
    at = torch.stack([phi.sin(), phi.cos()]) * d * fwhm  # (y or x, twin, sky)
    part = torch.cat([torch.ones_like(part[:1]), part]) / (1 + part.sum(0))
    at = torch.cat([torch.zeros_like(at[:, :1]), at], 1)
    y, x = (at - (part * at).sum(1, keepdim=True))[..., None, None]
    return (part[..., None, None] * torch.exp(-2j * math.pi * (y * g.fy + x * g.fx))).sum(0)


def subs(spectra: torch.Tensor) -> torch.Tensor:
    """(B, Q, Q, N, N): `to_px` for a camera shifted by 0, 1 / Q ... px in y and x."""
    return F.pixel_unshuffle(to_grid(spectra)[:, None], Q).unflatten(1, (Q, Q))


def stack(g: Grid, frames: torch.Tensor, sky: torch.Tensor) -> torch.Tensor:
    """(B, N, N): the mean of all `subs`, aligned by Lanczos-3 as in stacking programs.

    It leaves a dark ring around small stars, but not around bright ones (the usual clamping, 0.3). Without this in
    training, the net takes bright stars for clipped ones."""
    x = F.pad(frames.flatten(1, 2) + sky[:, None, None, None], (3, 3, 3, 3), mode="circular")
    up, down = g.lanczos.clamp_min(0), -g.lanczos.clamp_max(0)
    plus, minus = (F.conv2d(x, w[:, None], groups=Q * Q) for w in (up, down))
    fade = ((1 - minus / plus) / 0.7).clamp(0, 1) ** 2
    mean = (plus - fade * minus) / (up.sum((1, 2))[:, None, None] - fade * down.sum((1, 2))[:, None, None])
    return mean.mean(1) - sky[:, None, None]
