"""Skies and measures for Calm. The best answer is the sky without its noise."""

from dataclasses import replace
from functools import partial

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.signal import fftconvolve
from scipy.spatial import KDTree
from skies import BURNT, GAIN, NEBULAE, RIM, SKY, Sky, far, kernel, lights, paint, scatter, stamps, structure

from aletheia.calm import calm_image, load_net  # noqa: F401  load_net is for run.py
from aletheia.calm.net import Net
from aletheia.filters import mad
from aletheia.nets import fetch

N = 1024  # px a side, enough for all of Calm's passes


def stars(
    seed: int,
    density: float = 100,
    fwhm: float = 3.0,
    colours: int = 1,
    linked: float = 0,
    uneven: float = 1,
    gas: ArrayLike = 0.0,
) -> Sky:
    """`density` stars per 256 x 256 px from S/N 4 on, over gas. linked: FWHM in px of the noise correlation. uneven:
    noise on the right side relative to the left."""
    rng, star = np.random.default_rng(seed), kernel(fwhm)
    white = rng.normal(size=(colours, N, N))
    if linked:
        white = gaussian_filter(white, linked / 2.355, axes=(1, 2), mode="wrap")
        white /= white.std()
    for_one = np.linalg.norm(star) ** 2 / fftconvolve(white[0], star, "same").std()  # S/N of a star of flux 1
    at = scatter(rng, density, N)
    light = np.ones((colours, 1)) * lights(rng, len(at), fwhm, 4 * star.max() / for_one)
    if colours > 1:
        light *= rng.uniform(0.5, 1, light.shape)
    clean = np.stack([paint(at, k, fwhm, size=N) for k in light]) + gas
    noise = np.sqrt(1 + GAIN * clean) * np.linspace(1, uneven, N)
    y, perfect = (np.minimum(SKY + a, BURNT).astype(np.float32) for a in (clean + noise * white, clean))
    snr = np.linalg.norm(light * for_one / noise[(..., *np.rint(at).astype(int).clip(0, N - 1).T)], axis=0)
    y, perfect, clean, noise = (a if colours > 1 else a[0] for a in (y, perfect, clean, noise))
    return Sky(y, perfect, clean, noise, at, snr, fwhm)


def nebula(seed: int, colours: int) -> Sky:
    """Stars over a Hubble nebula at 10 to 100 times the noise. In colour each plane also has a third of another
    nebula."""
    scenes, star = np.load(fetch(*NEBULAE), mmap_mode="r"), kernel(3.0)
    see = lambda i: fftconvolve(np.pad(scenes[i % 5], len(star) // 2, mode="reflect"), star, "valid")
    gas = np.stack([see(seed) + (see(seed + 1 + c) / 3 if colours > 1 else 0) for c in range(colours)])
    return stars(seed, 30, colours=colours, gas=gas * [10, 100, 30, 100, 10][seed] / np.percentile(gas, 99))


def two_filters(seed: int) -> Sky:
    """The nebula in one filter, with a stack in another one as `other`. The S/N is that of both together."""
    both = nebula(seed, 2)
    one = (a[0] for a in (both.y, both.perfect, both.truth, both.noise))
    return Sky(*one, both.at, both.snr, both.fwhm, other=both.y[1])


def clouds(seed: int) -> Sky:
    """Small dark clouds in front of gas at 80 times the noise."""
    y, x = (np.mgrid[:N, :N] + 40 * seed) % 256 - 128
    return stars(seed, 30, gas=80 / (1 + np.exp((60 - np.hypot(y, x)) / 6)))


def stripes(seed: int) -> Sky:
    """The stars, with row noise of .4 of the px noise."""
    sky = stars(seed)
    rows = np.random.default_rng(seed + 100).normal(0, 0.4, (N, 1))
    return replace(sky, y=np.minimum(sky.y + rows, BURNT).astype(np.float32))


def distance(sky: Sky, out: np.ndarray) -> dict:
    """Rms distance from the true sky relative to the untouched image: in total, and in what is broader than 8 px."""
    miss = [np.where(sky.y >= BURNT, 0, (a - sky.perfect) / sky.noise) for a in (out, sky.y)]
    broad = [gaussian_filter(m, 8, axes=(-2, -1)) for m in miss]
    return {k: a[RIM].std() / b[RIM].std() for k, (a, b) in (("distance", miss), ("distance, broad", broad))}


def alone(sky: Sky, low: float, high: float) -> np.ndarray:
    """Stars of this S/N whose neighbours have less than a tenth of their light."""
    some = ((sky.at > 30) & (sky.at < sky.y.shape[-1] - 30)).all(1) & (sky.snr > low) & (sky.snr < high)
    near = KDTree(sky.at).query_ball_point(sky.at[some], 3 * sky.fwhm)
    return sky.at[some][[sky.snr[k].sum() < 1.1 * s for k, s in zip(near, sky.snr[some], strict=True)]]


def within(sky: Sky, image: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Flux in an aperture of one star width around each place, minus the ring around it."""
    r = int(2.5 * sky.fwhm) + 1
    away, stamp = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]), stamps(image, at, r)
    ring = np.mean(stamp[..., (away > 1.7 * sky.fwhm) & (away <= r)], -1)
    return (stamp - ring[..., None, None])[..., away <= sky.fwhm].sum(-1)


def light(sky: Sky, out: np.ndarray) -> dict:
    """Flux of clear, isolated stars relative to the true one."""
    each = np.divide(*(within(sky, a, alone(sky, 50, 1e4)) for a in (out, sky.perfect)))
    return {"light": np.median(each), "light off, worst 5 %": np.percentile(np.abs(each - 1), 95)}


def faint(sky: Sky, out: np.ndarray) -> dict:
    """Total flux of faint isolated stars relative to the true one."""
    some = {f"light, S/N {a} to {b}": alone(sky, a, b) for a, b in ((4, 5), (5, 10))}
    return {k: np.divide(*(within(sky, a, at).sum() for a in (out, sky.perfect))) for k, at in some.items() if len(at)}


def invented(sky: Sky, out: np.ndarray) -> dict:
    """Points away from all stars, 3 sigma above the true sky at star width."""
    star = kernel(sky.fwhm)
    star = star - gaussian_filter(star, 1.5 * sky.fwhm)
    got, true, seen = (fftconvolve((a - SKY) / sky.noise, star, "same") for a in (out, sky.perfect, sky.y))
    point = (got == maximum_filter(got, int(2 * sky.fwhm) | 1)) & (got - true > 3 * (seen - true)[RIM].std())
    return {"invented": np.count_nonzero((point & far(sky, 0, 2 * sky.fwhm))[RIM])}


def tints(sky: Sky, out: np.ndarray) -> dict:
    """Colour errors: of clear stars; of the empty sky relative to the untouched image; and how much of their colour
    faint stars keep."""
    at, away = alone(sky, 50, 1e4), far(sky, 0, 12)
    red_blue = lambda a: within(sky, a, at)[::2] / within(sky, a, at)[1]
    miss = [gaussian_filter(a - sky.perfect, 4, axes=(-2, -1)) for a in (out, sky.y)]
    new, old = ((m[::2] - m[1])[:, away].std() for m in miss)
    fine = lambda a: (gaussian_filter(a, 4 / 2.355, axes=(1, 2)) - gaussian_filter(a, 8 / 2.355, axes=(1, 2)))[:, away]
    gas, noise = (fine((a - sky.perfect)[::2] - (a - sky.perfect)[1]).std() for a in (out, sky.y))
    kept = {}
    for low, high in ((4, 10), (10, 20)):
        ours, true = (within(sky, a, alone(sky, low, high)) for a in (out, sky.perfect))
        usual = np.median((true[0] - true[2]) / true.sum(0))
        excess, more = (v[0] - v[2] - usual * v.sum(0) for v in (ours, true))
        light = (ours.sum(0) * true.sum(0)).sum() / (true.sum(0) ** 2).sum()
        kept[f"colour kept, S/N {low} to {high}"] = (excess * more).sum() / (more**2).sum() / light
    off = np.median(np.abs(red_blue(out) / red_blue(sky.perfect) - 1))
    return {"star colour off": off, "sky colour": new / old, "sky colour, 4 to 8 px": gas / noise} | kept


COMMON = distance, light, faint, invented
SKIES = {
    "stars": (stars, COMMON),
    "crowded": (partial(stars, density=1500), (distance, light)),
    "small": (partial(stars, fwhm=1.6), COMMON),
    "wide": (partial(stars, fwhm=8.0, density=30), COMMON),
    "linked noise": (partial(stars, linked=1.8), COMMON),
    "uneven": (partial(stars, uneven=2.0), COMMON),
    "empty": (partial(stars, density=0), (distance, invented)),
    "nebula": (partial(nebula, colours=1), (*COMMON, partial(structure, finest=1.5, apart=5))),
    "nebula, two filters": (two_filters, (*COMMON, partial(structure, finest=1.5, apart=5))),
    "stripes": (stripes, COMMON),
    "dark clouds": (clouds, (distance,)),
    "colour": (partial(nebula, colours=3), (distance, tints)),
}


def classic(sky: Sky, over: float = 3) -> np.ndarray:
    """A wavelet filter: at every width from 1 to 16 px it keeps the detail above `over` sigma."""
    out, planes = [], lambda a: np.broadcast_to(a, sky.y.shape).reshape(-1, *sky.y.shape[-2:])
    for y, perfect, noise in zip(planes(sky.y), planes(sky.perfect), planes(sky.noise), strict=True):
        blurred = lambda a: [a, *(gaussian_filter(a, 2.0**k) for k in range(5))]
        wide = blurred(y.astype(float))
        only_noise = blurred((y - perfect) / noise)
        kept = wide[-1]
        for k in range(5):
            detail = wide[k] - wide[k + 1]
            kept = kept + detail * (abs(detail) > over * noise * mad(only_noise[k] - only_noise[k + 1]))
        out.append(kept)
    return np.stack(out).reshape(sky.y.shape)


def run(sky: Sky, net: Net) -> np.ndarray:
    """At full strength: the noise that Calm gives back by default would hide its errors."""
    others = [] if sky.other is None else [sky.other]
    return calm_image(sky.y, 1.0, fwhm=None if len(sky.at) else sky.fwhm, others=others, net=net, fine=1.0)
