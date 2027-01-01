"""Simulated skies with known truth, in units of the empty sky's noise. Shares no code with the training simulator."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import distance_transform_edt, gaussian_filter

N = 768  # px, a side
RIM = np.s_[..., 24:-24, 24:-24]  # measured part
SKY, BURNT = 200.0, 1e5  # empty sky with a constant offset; saturation level
GAIN = 0.018  # variance per unit of light
# five star-free Hubble images of four nebulae, 0 to 1, for `aletheia.nets.fetch`
NEBULAE = "nebula-scenes.npy", "ceba83f397f8a96dd59721143bd242d8eeda32358b0ca410ea32338894de534d"
PX = [np.polynomial.legendre.leggauss(n) for n in (4, 2)]  # sample points in a px and weights, for narrow, wide stars


@dataclass
class Sky:
    y: np.ndarray  # what the tool gets
    perfect: np.ndarray  # the best answer: for Sharpen the sky at better seeing with its noise, for Calm without noise
    truth: np.ndarray  # that without noise and sky
    noise: np.ndarray  # standard deviation in y
    at: np.ndarray  # (n, 2) y, x of the stars
    snr: np.ndarray  # (n,)
    fwhm: float  # px, star width in y
    other: np.ndarray | None = None  # a second stack of the same field


def paint(
    at: np.ndarray,
    light: ArrayLike,
    fwhm: ArrayLike,
    beta: float = 3.5,
    long: ArrayLike = 1.0,
    angle: ArrayLike = 0.0,
    size: int = N,
) -> np.ndarray:
    """Stars at (y, x), `long` times as long as wide towards `angle`, drawn out to 1 % of the sky's noise."""
    out = np.zeros((size, size))
    each = (np.broadcast_to(v, len(at)) for v in (light, fwhm, long, angle))
    for (y, x), f, w, q, phi in zip(at, *each, strict=True):
        (nodes, shares), a2 = PX[int(w > 6)], w**2 / 4 / (2 ** (1 / beta) - 1)
        top = f * (beta - 1) / np.pi / a2
        half = int(min((q * a2 * max(100 * top, 1) ** (1 / beta)) ** 0.5, size)) + 2
        i, j = round(y), round(x)
        v = (np.arange(-half, half + 1)[:, None] + nodes / 2).ravel()
        dy, dx = (v + i - y)[:, None], v + j - x
        along, across = np.cos(phi) * dx + np.sin(phi) * dy, np.cos(phi) * dy - np.sin(phi) * dx
        star = top * (1 + (along**2 / q + across**2 * q) / a2) ** -beta
        star = np.einsum("aibj,i,j", star.reshape(2 * half + 1, len(nodes), -1, len(nodes)), shares / 2, shares / 2)
        seen = out[max(i - half, 0) : max(i + half + 1, 0), max(j - half, 0) : max(j + half + 1, 0)]
        seen += star[max(half - i, 0) :, max(half - j, 0) :][: seen.shape[0], : seen.shape[1]]
    return out


def kernel(fwhm: float) -> np.ndarray:
    return paint(np.array([[40.0, 40.0]]), 1e4, fwhm, size=81) / 1e4


def lattice(v: ArrayLike) -> np.ndarray:
    return np.stack(np.meshgrid(v, v), -1).reshape(-1, 2)


def scatter(rng: np.random.Generator, density: float, size: int = N) -> np.ndarray:
    """Positions of `density` stars per 256 x 256 px, some just outside the image."""
    return rng.uniform(-30, size + 30, (int(density * ((size + 60) / 256) ** 2), 2))


def lights(rng: np.random.Generator, n: int, fwhm: float, faintest: float = 3, brightest: float = 3000) -> np.ndarray:
    """Flux of n stars with peaks from `faintest` to `brightest` times the noise, as a power law."""
    low, high = faintest**-0.9, brightest**-0.9
    return (low - rng.random(n) * (low - high)) ** (-1 / 0.9) / kernel(fwhm).max()


def show(
    clean: np.ndarray, truth: np.ndarray, white: np.ndarray, at: np.ndarray, light: np.ndarray, fwhm: float
) -> Sky:
    """What a camera records of `clean`. truth: the same light in the best answer."""
    noise = np.sqrt(1 + GAIN * clean)
    left = np.minimum(np.sqrt(1 + GAIN * truth), noise)  # noise goes with the light that has gone
    y = np.minimum(SKY + clean + noise * white, BURNT).astype(np.float32)
    return Sky(y, SKY + truth + left * white, truth, noise, at, light * np.linalg.norm(kernel(fwhm)), fwhm)


def far(sky: Sky, snr: float, px: float) -> np.ndarray:
    """Px with no star over this S/N within `px`."""
    marked, last = np.pad(np.ones(sky.y.shape[-2:], bool), 1), sky.y.shape[-1] - 1
    marked[0, 0] = False
    marked[tuple(np.rint(sky.at[sky.snr > snr]).astype(int).clip(0, last).T + 1)] = False
    return distance_transform_edt(marked)[1:-1, 1:-1] > px


def stamps(image: np.ndarray, at: np.ndarray, half: int) -> np.ndarray:
    """(..., n, side, side): the px up to `half` from each place."""
    v = np.arange(-half, half + 1)
    i, j = np.rint(at).astype(int).T[..., None, None]
    return image[..., i + v[:, None], j + v]


def structure(sky: Sky, out: np.ndarray, finest: float = 1, apart: float = 4) -> dict:
    """Contrast of the structure of `finest` to 4 px away from stars, and the error in it, relative to the true one."""
    away = far(sky, 10, apart * sky.fwhm)[RIM]
    band = lambda a: (gaussian_filter(a, finest) - gaussian_filter(a, 4))[RIM][away]
    true, wrong = band(sky.truth), band(out - sky.perfect)
    return {"contrast": 1 + (true * wrong).sum() / (true**2).sum(), "false structure": wrong.std() / true.std()}
