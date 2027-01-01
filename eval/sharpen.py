"""Skies and measures for Sharpen."""

from collections.abc import Sequence
from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.signal import fftconvolve
from scipy.spatial import KDTree
from skies import NEBULAE, RIM, SKY, N, Sky, far, kernel, lattice, lights, paint, scatter, show, stamps, structure

from aletheia.filters import mad
from aletheia.nets import fetch
from aletheia.sharpen import SHARPEST, SHARPNESS, load_net, sharpen_image  # noqa: F401  load_net is for run.py
from aletheia.sharpen.net import Net

FWHM = 3.0  # px, default star width


def asked(fwhm: float) -> float:
    """The star width Sharpen aims at. .46 is the px's own width, squared."""
    return max(SHARPNESS * (fwhm**2 + 0.46) ** 0.5, SHARPEST)


# ---- skies


def stars(seed: int, density: float = 300, fwhm: float = FWHM, linked: float = 0, faintest: float = 3) -> Sky:
    """linked: FWHM in px of the noise correlation, as in drizzled stacks. faintest: peak over the noise."""
    rng = np.random.default_rng(seed)
    at, white = scatter(rng, density), rng.normal(size=(N, N))
    if linked:
        white = gaussian_filter(white, linked / 2.355, mode="wrap")
        white /= white.std()
    light = lights(rng, len(at), fwhm, faintest)
    sky = show(paint(at, light, fwhm), paint(at, light, asked(fwhm)), white, at, light, fwhm)
    if linked:  # correlated noise has more power at star width, so the S/N is lower
        star = kernel(fwhm)
        sky.snr *= np.linalg.norm(star) / fftconvolve(white, star, "same").std()
    return sky


def burnt(seed: int) -> Sky:
    """Six stars at 2 to 20 times the saturation level with a wide glow, among others."""
    rng = np.random.default_rng(seed)
    at = np.r_[rng.uniform(60, N - 60, (6, 2)), scatter(rng, 300)]
    light = np.r_[1e5 * np.geomspace(2, 20, 6) / kernel(FWHM).max(), lights(rng, len(at) - 6, FWHM)]
    see = lambda w: paint(at, light, w) + paint(at[:6], 0.1 * light[:6], 6 * w, 1.6)
    return show(see(FWHM), see(asked(FWHM)), rng.normal(size=(N, N)), at, light, FWHM)


def grid(rng: np.random.Generator, gap: int = 44) -> np.ndarray:
    """Positions of isolated stars."""
    v = np.arange(24, N, gap)
    return lattice(v) + rng.uniform(-6, 6, (len(v) ** 2, 2))


def pairs(seed: int) -> Sky:
    rng = np.random.default_rng(seed)
    at = grid(rng)
    light, n = lights(rng, len(at), FWHM, 30), len(at[::3])
    far, turn = rng.uniform(0.7, 2, n) * FWHM, rng.uniform(0, 2 * np.pi, n)
    at = np.r_[at, at[::3] + np.c_[far * np.sin(turn), far * np.cos(turn)]]
    light = np.r_[light, light[::3] * rng.uniform(0.4, 1, n)]
    return show(paint(at, light, FWHM), paint(at, light, asked(FWHM)), rng.normal(size=(N, N)), at, light, FWHM)


def corners(seed: int, gap: int = 44) -> Sky:
    """Round stars in the middle, up to 1.8 times as long as wide in the corners."""
    rng = np.random.default_rng(seed)
    at = grid(rng, gap)
    light, out = lights(rng, len(at), FWHM, 30), at - N / 2
    clean = paint(at, light, FWHM, long=1 + 1.6 * (out**2).sum(1) / N**2, angle=np.arctan2(*out.T))
    return show(clean, paint(at, light, asked(FWHM)), rng.normal(size=(N, N)), at, light, FWHM)


def nebula(seed: int, density: float = 100, over: Sequence[float] = (30, 300, 30, 300, 100)) -> Sky:
    """Gas and dust from Hubble images, `over` times the noise, at normal seeing."""
    rng = np.random.default_rng(seed)
    gas = np.load(fetch(*NEBULAE), mmap_mode="r")[seed].clip(0) * over[seed]
    at = scatter(rng, density)
    light = lights(rng, len(at), FWHM)
    see = lambda w: paint(at, light, w) + fftconvolve(gas, kernel(w), "same")[128:-128, 128:-128]
    return show(see(FWHM), see(asked(FWHM)), rng.normal(size=(N, N)), at, light, FWHM)


def three(planes: list[Sky], at: np.ndarray) -> Sky:
    y, perfect, truth, noise = (np.stack([getattr(p, v) for p in planes]) for v in ("y", "perfect", "truth", "noise"))
    return Sky(y, perfect, truth, noise, at, planes[1].snr, planes[1].fwhm)


def colour(seed: int) -> Sky:
    """Stars of many colours, red and blue half a px apart, with other widths. The best answer has one shape."""
    rng = np.random.default_rng(seed)
    at = scatter(rng, 100)
    light = lights(rng, len(at), 3.0, 4) * rng.uniform(0.5, 1, (3, len(at)))
    planes = [
        show(paint(at + d, k, w), paint(at, k, asked(3.0)), rng.normal(size=(N, N)), at, k, w)
        for d, k, w in zip(([0.2, -0.2], [0, 0], [-0.1, 0.2]), light, (2.7, 3.0, 3.5), strict=True)
    ]
    return three(planes, at)


def galaxy(seed: int) -> Sky:
    """The middle of a galaxy: yellow light 1,000 times over the noise, dust, 300 blue knots, and some stars."""
    rng = np.random.default_rng(seed)
    dust = np.load(fetch(*NEBULAE), mmap_mode="r")[seed]
    middle = paint(np.array([[N / 2 + 128, N / 2 + 128]]), 7e6, 50, beta=1.5, size=N + 256)
    at = np.r_[rng.normal(N / 2, 60, (300, 2)), scatter(rng, 40)]
    light = np.r_[lights(rng, 300, FWHM, 10, 300), lights(rng, len(at) - 300, FWHM, 10)]
    planes = []
    for old, thick, young in ((1.0, 0.6, 0.6), (0.85, 0.9, 0.8), (0.7, 1.3, 1.0)):
        glow, knots = old * middle * np.exp(-thick * dust), young * light
        see = lambda w: paint(at, knots, w) + fftconvolve(glow, kernel(w), "same")[128:-128, 128:-128]  # noqa: B023
        planes.append(show(see(FWHM), see(asked(FWHM)), rng.normal(size=(N, N)), at, knots, FWHM))
    return three(planes, at)


# ---- measures: of an answer to a sky, name -> number


def clear(sky: Sky, snr: float, rim: int = 30) -> np.ndarray:
    """Stars far enough above the noise and from the rim, and not saturated."""
    inside = ((sky.at > rim) & (sky.at < N - rim)).all(1)
    inside[inside] = stamps(sky.y, sky.at[inside], 6).max((-1, -2)).reshape(-1, inside.sum()).max(0) < 9e4
    return inside & (sky.snr > snr)


def distance(sky: Sky, out: np.ndarray) -> dict:
    """Rms distance from the best answer, relative to the untouched image. asinh, so that star peaks do not dominate."""
    q = lambda a: np.arcsinh((a[RIM] - SKY) / 3)
    miss = lambda a: np.mean((q(a) - q(sky.perfect)) ** 2) ** 0.5
    return {"distance": miss(out) / miss(sky.y)}


def light(sky: Sky, out: np.ndarray) -> dict:
    """Flux and width of clear stars, relative to the best answer. A lower peak at the same flux is a wider star."""
    half = round(3 * sky.fwhm)
    r = np.hypot(*np.mgrid[-half : half + 1, -half : half + 1])

    def seen(image: np.ndarray) -> np.ndarray:
        stamp = stamps(image, sky.at[clear(sky, 50)], half)
        return stamp[:, r <= 2 * sky.fwhm] - np.median(stamp[:, r > 2.5 * sky.fwhm], 1)[:, None]

    got, true = seen(out), seen(sky.perfect)
    kept, peak = got.sum(1) / true.sum(1), got.max(1) / true.max(1)
    return {
        "light": np.median(kept),
        "light off, worst 5 %": np.percentile(np.abs(kept - 1), 95),
        "star width": np.median((kept / peak).clip(0) ** 0.5),
    }


def guessed(sky: Sky, out: np.ndarray) -> dict:
    """Flux of the six saturated stars of `burnt`, relative to the true one."""
    half = round(3 * sky.fwhm)
    near = np.hypot(*np.mgrid[-half : half + 1, -half : half + 1]) <= half
    got, true = (stamps(a - SKY, sky.at[:6], half)[:, near].sum(1) for a in (out, sky.perfect))
    return {"burnt-out stars' light": np.mean(got / true)}


def brightest(sky: Sky, out: np.ndarray) -> dict:
    """Brightest px relative to the best answer: catches a star painted into a bright nebula."""
    return {"brightest px": (out[RIM].max() - SKY) / (sky.perfect[RIM].max() - SKY)}


def noise(sky: Sky, out: np.ndarray) -> dict:
    """Noise of the empty places relative to the untouched image, from diagonal differences."""
    empty = far(sky, 0, 6)
    both = empty[2:, 2:] & empty[:-2, :-2]
    step = lambda a: mad((a[2:, 2:] - a[:-2, :-2])[both])
    return {"noise": step(out) / step(sky.y)}


def invented(sky: Sky, out: np.ndarray) -> dict:
    """Points 5 sigma and 30 % above the best answer, with no true star near."""
    core = np.hypot(*np.mgrid[-1:2, -1:2]) < 1.5
    got, true, noise = fftconvolve(out - SKY, core, "same"), fftconvolve(sky.perfect - SKY, core, "same"), 3 * sky.noise
    more = got - true
    point = (got == maximum_filter(got, 5)) & (more > 5 * noise) & (got > 1.3 * true)
    known = KDTree(sky.at[sky.snr > 4])
    # relative to its surroundings too: a glow that is too bright is no point
    return {
        "invented": sum(
            known.query((y, x))[0] > max(2, sky.fwhm / 2)
            and more[y, x] - np.median(more[y - 6 : y + 7, x - 6 : x + 7]) > 5 * noise[y, x]
            for y, x in np.argwhere(point[RIM]) + 24
        )
    }


def faint(sky: Sky, out: np.ndarray) -> dict:
    """Share of the stars of S/N 7 to 10 that stand out more than 99 % of the empty places."""
    empty, some = far(sky, 0, 6), clear(sky, 7) & (sky.snr < 10)
    seen = np.zeros(some.sum(), bool)
    for w in (sky.fwhm, asked(sky.fwhm)):  # stars may be wide or narrow
        bump = maximum_filter(gaussian_filter(out, w / 2.355) - gaussian_filter(out, 3 * w / 2.355), 3)
        seen |= bump[tuple(np.rint(sky.at[some]).astype(int).T)] > np.quantile(bump[RIM][empty[RIM]], 0.995)
    return {"faint stars found": seen.mean()}


def parted(sky: Sky, out: np.ndarray) -> dict:
    """Share of pairs with a separate peak within 1 px of each star."""
    peaks = KDTree(np.argwhere((out == maximum_filter(out, 3)) & (out - SKY > 5 * sky.noise)))
    two = np.array(sorted(KDTree(sky.at).query_pairs(2 * sky.fwhm)))
    two = two[clear(sky, 0)[two].all(1)]
    apart = np.hypot(*(sky.at[two[:, 0]] - sky.at[two[:, 1]]).T) / sky.fwhm
    off, peak = peaks.query(sky.at[two])
    seen = (off < 1).all(1) & (peak[:, 0] != peak[:, 1])
    return {"pairs under 1 width seen as two": seen[apart < 1].mean(), "pairs of 1 to 2 widths": seen[apart > 1].mean()}


def length(star: np.ndarray) -> float:
    """Length over width of a star, from second moments in a round window, corrected for it."""
    v = np.arange(len(star)) - len(star) // 2
    y, x = v[:, None], v
    for _ in range(4):
        w = star * np.exp(-(y**2 + x**2) / 8)
        y, x = y - (w * y).sum() / w.sum(), x - (w * x).sum() / w.sum()
    total, bent = (w * (x**2 + y**2)).sum(), np.hypot((w * (x**2 - y**2)).sum(), 2 * (w * x * y).sum())
    along, across = (1 / max(2 * w.sum() / max(v, 1e-3 * total) - 1 / 4, 0.01) for v in (total + bent, total - bent))
    return (along / across) ** 0.5


def long(sky: Sky, out: np.ndarray) -> dict:
    there = clear(sky, 100, 12) & (np.hypot(*(sky.at - N / 2).T) > 0.75 * N / 2**0.5)
    return {"long stars in the corners": np.mean([length(s) > 1.25 for s in stamps(out - SKY, sky.at[there], 8)])}


def doubled(sky: Sky, out: np.ndarray) -> dict:
    """Share of clear stars with a second peak, over a tenth of the first."""
    star = stamps(out - SKY, sky.at[clear(sky, 50)], round(sky.fwhm))
    peaks = (star == maximum_filter(star, 3, axes=(1, 2))) & (star > 0.1 * star.max((1, 2), keepdims=True))
    return {"doubled stars": np.mean(peaks.sum((1, 2)) > 1)}


def tints(sky: Sky, out: np.ndarray) -> dict:
    """Colour errors: of clear stars; of faint ones (common shift of red against blue); between a star's left and right
    side; and the correlation of the colours' noise."""
    at = sky.at[clear(sky, 50)]
    got, true = (stamps(a, at, 6) - SKY for a in (out, sky.perfect))
    kept = got.sum((2, 3)) / true.sum((2, 3))
    side = lambda a: np.log((a[:, :, 4:9, 4:6].sum((2, 3)) / a[:, :, 4:9, 7:9].sum((2, 3))).clip(1e-3))
    rim, empty = side(got)[0] - side(got)[2], far(sky, 0, 12)
    alone = KDTree(sky.at).query(sky.at, k=2)[0][:, 1] > 12
    faint = sky.at[clear(sky, 10) & (sky.snr < 20) & alone]
    red, _, blue = stamps(out - SKY, faint, 5).sum((2, 3)) / stamps(sky.perfect - SKY, faint, 5).sum((2, 3))
    return {
        "star colour off": np.median(np.abs(kept[::2] / kept[1] - 1)),
        "faint stars' colour off": abs(np.median(red / blue) - 1),
        "one side against the other": np.mean(
            [abs(np.median(rim[half])) for half in (at[:, 1] < N / 2, at[:, 1] >= N / 2)]
        ),
        "colours' noise alike": np.corrcoef(out[:, empty])[np.triu_indices(3, 1)].mean(),
    }


def specks(sky: Sky, out: np.ndarray) -> dict:
    """Number of px with a wrong colour: over .1 of the light and 8 sigma outside the true shares within a px."""
    light = np.maximum(sky.truth.sum(0), 3)
    true, got = sky.truth / light, (out - SKY) / np.maximum((out - SKY).sum(0), 3)
    low, high = minimum_filter(true, (1, 3, 3)), maximum_filter(true, (1, 3, 3))
    off = np.maximum(low - got, got - high)
    return {"coloured specks": np.any((off > 0.1) & (off * light > 8 * sky.noise), axis=0)[RIM].sum()}


# ---- which sky answers what

COMMON = distance, light, invented
SKIES = {
    "stars": (stars, (*COMMON, noise, faint)),
    "crowded": (partial(stars, density=2000), COMMON),
    "small": (partial(stars, fwhm=1.6), COMMON),
    "wide": (partial(stars, fwhm=8.0), COMMON),
    "linked noise": (partial(stars, linked=1.8), (*COMMON, noise)),
    "burnt": (burnt, (*COMMON, guessed)),
    "pairs": (pairs, (*COMMON, parted)),
    "corners": (corners, (*COMMON, doubled, long)),
    "corners, few stars": (partial(corners, gap=100), (*COMMON, doubled, long)),
    "empty": (partial(stars, density=0), (invented, noise)),
    "nebula": (nebula, (*COMMON, structure)),
    "nebula, no star": (partial(nebula, density=0, over=[3000] * 5), (invented, brightest)),
    "colour": (colour, (tints,)),
    "galaxy": (galaxy, (specks,)),
}


def classic(sky: Sky) -> np.ndarray:
    """Richardson-Lucy without the sky, told the star shape. 20 rounds: with 40 it splits more pairs but invents 80
    points."""
    star, out = kernel(sky.fwhm), []
    blur = lambda a: fftconvolve(np.pad(a, len(star) // 2, mode="reflect"), star, "valid")
    for y in sky.y.reshape(-1, N, N):
        y = np.maximum(y - SKY + 1, 0.1).astype(float)  # needs positive light
        x = np.full(y.shape, y.mean())
        for _ in range(20):
            x = x * blur(y / blur(x))
        out.append(x + SKY - 1)
    return np.stack(out).reshape(sky.y.shape)


def run(sky: Sky, net: Net) -> np.ndarray:
    return sharpen_image(sky.y, fwhm=None if len(sky.at) else sky.fwhm, net=net)
