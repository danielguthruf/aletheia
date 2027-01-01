"""Skies and measures for both tools in a row: sharpened, then calmed. The best answer is the sharp sky without
noise."""

from collections.abc import Callable
from dataclasses import replace
from functools import partial
from pathlib import Path

import calm
import numpy as np
import sharpen
from skies import SKY, Sky, structure


def noiseless(make: Callable[[int], Sky]) -> Callable[[int], Sky]:
    return lambda seed: replace(sky := make(seed), perfect=SKY + sky.truth)


def invented(sky: Sky, out: np.ndarray) -> dict:
    """Calm's measure, for the narrow stars of a good answer."""
    noise = sky.noise * np.random.default_rng(0).normal(size=sky.y.shape)
    return calm.invented(replace(sky, y=sky.perfect + noise, fwhm=2.0), out)


def whole(measure: Callable) -> Callable:
    """Calm's star measures with apertures of 6 px, wide enough for the untouched image too."""
    return lambda sky, out: measure(replace(sky, fwhm=6.0), out)


COMMON = sharpen.distance, whole(calm.light), whole(calm.faint), invented
SKIES = {
    "stars": (noiseless(partial(sharpen.stars, density=100, faintest=2)), COMMON),
    "corners": (noiseless(sharpen.corners), (*COMMON, sharpen.long)),
    "nebula": (noiseless(sharpen.nebula), (*COMMON, structure)),
    "colour": (noiseless(sharpen.colour), (sharpen.distance, whole(calm.tints))),
}


def load_net(first: Path | None = None, second: Path | None = None) -> tuple[sharpen.Net, calm.Net]:
    return sharpen.load_net(first), calm.load_net(second)


def classic(sky: Sky) -> np.ndarray:
    """Denoise first, and strictly: sharpening turns left-over noise into points."""
    noise = sky.noise * np.random.default_rng(0).normal(size=sky.y.shape)  # as in y
    return sharpen.classic(replace(sky, y=calm.classic(replace(sky, perfect=sky.y - noise), 4)))


def run(sky: Sky, nets: tuple[sharpen.Net, calm.Net]) -> np.ndarray:
    return calm.run(replace(sky, y=sharpen.run(sky, nets[0])), nets[1])
