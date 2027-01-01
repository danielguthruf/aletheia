"""Calm: remove the noise from a linear image without changing its stars and structures.

The net runs on each colour and on their weighted sum, the guide. Structure comes from the guide, colour from the
channels."""

import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

from aletheia.calm.finish import add_others, away_from_stars, channel_mean, finished, give_back
from aletheia.calm.measure import (
    AS_GAUSSIAN,
    AS_MOFFAT,
    SKY_MIN,
    gaussian_fwhm,
    noise_sigma,
    noisy_borders,
    shift_between,
    sky_level,
    uneven_noise,
)
from aletheia.calm.net import SCALES, Net
from aletheia.calm.passes import all_passes
from aletheia.files import clip_level, fill
from aletheia.nets import load

log = logging.getLogger("aletheia")

WEIGHTS = "calm-0.1.safetensors", "3715e832437888e090431b6012a0a1b847af94f95421caea4be45546b27dd43e"  # SHA-256
WIDTHS = 1, 9  # px, star widths that Calm is meant for


def load_net(path: str | Path | None = None, device: str | None = None) -> Net:
    """The net from a weights file, or the released one; on the NVIDIA card by default."""
    return load(Net, WEIGHTS, path, device)


class Field(NamedTuple):
    """The planes of an image, with their weighted sum as the last if it has colours."""

    planes: np.ndarray  # (n, H, W)
    noise: np.ndarray  # (n,)
    skies: np.ndarray  # (n, 1, 1)
    saturations: Sequence[np.ndarray | float]  # level from which a plane is burnt out, else inf
    others: Sequence[np.ndarray]  # more planes (H, W) of the same field
    levelled: np.ndarray | float = 1.0  # what the light over the sky was divided by


def level(field: Field, by: np.ndarray) -> Field:
    """Divide by the relative noise `by`, as the net takes one noise level per image. `calm_image` undoes it."""
    log.info("the noise is uneven, %.2f to %.2f times the usual: allowed for", by.min(), by.max())
    planes = (field.planes - field.skies) / by + field.skies
    return field._replace(
        planes=planes,
        noise=np.array([noise_sigma(p) for p in planes], np.float32),
        saturations=[(top - s) / by + s for top, s in zip(field.saturations, field.skies, strict=True)],
        others=[(o - np.median(o)) / by for o in field.others],
        levelled=field.levelled * by,
    )


def registered(image: np.ndarray, others: Sequence[np.ndarray]) -> list[np.ndarray]:
    """The planes of the other images. Raises if one is not registered to `image`."""
    filled = [fill(o)[0] for o in others]
    for i, o in enumerate(filled, 1):
        if o.shape[1:] != image.shape:
            raise ValueError(f"other image {i} has another size: register it to this one first")
        if (off := shift_between(image, o[-1])) is None:
            log.warning("other image %d has too few stars in common with this one to see if it is registered", i)
        elif max(map(abs, off)) > 1:
            raise ValueError(f"other image {i} lies {off} px (y, x) beside this one: register it first")
    return [plane for o in filled for plane in o]


def calm_image(
    image: np.ndarray,
    scale: float,
    *,
    fwhm: float | None = None,
    saturation: float | None = None,
    others: Sequence[np.ndarray] = (),
    net: Net | None = None,
    fine: float = 0.9,
    coarse: float = 1.0,
    colour: float = 1.0,
) -> np.ndarray:
    """The linear image, (H, W) or (3, H, W), without its noise. `nets.reuse_memory` speeds up large images on Linux.

    scale: arcseconds per px.
    fwhm: star width in px by a Moffat fit, as for Sharpen; measured if None.
    saturation: level at which stars are burnt out; measured if None.
    others: more images of the same field, registered to this one, to tell structure from noise.
    net: from `load_net`, to load it only once for many images.
    fine, coarse, colour: how much noise to remove, 0 to 1 (`finish.give_back`)."""
    if not (scale and scale > 0 and (fwhm is None or fwhm > 0)):
        raise ValueError(f"scale and fwhm have to be over 0, not {scale} and {fwhm}")
    if not all(0 <= s <= 1 for s in (fine, coarse, colour)):
        raise ValueError(f"fine, coarse and colour have to be 0 to 1, not {fine}, {coarse} and {colour}")
    net = net or load_net()
    planes, empty = fill(image)
    n = len(planes)
    noise = np.array([noise_sigma(p) for p in planes], np.float32)
    if n == 3:  # the guide, which has the least noise
        planes = np.concatenate([planes, channel_mean(planes, noise)[None]])
        noise = np.append(noise, np.float32(noise_sigma(planes[-1])))
    skies = np.array([sky_level(p) for p in planes], np.float32)[:, None, None]
    if skies.item(-1) < SKY_MIN * noise[-1]:
        log.warning(
            "the sky is hardly brighter than 0. If a tool took it out, bright parts may come out too smooth: "
            "give Calm the image from before that"
        )
    if saturation is not None and not saturation > skies.max():
        raise ValueError(f"saturation has to be over the sky, {skies.max():.4g}, not {saturation}")
    saturations = [clip_level(p) if saturation is None else saturation for p in planes]
    field = Field(planes, noise, skies, saturations, registered(planes[-1], others))

    # from here on the Gaussian width
    if fwhm:
        gauss = float(np.interp(fwhm, AS_MOFFAT, AS_GAUSSIAN))
    else:
        gauss = gaussian_fwhm(planes[-1], noise[-1], saturations[-1])
        fwhm = float(np.interp(gauss, AS_GAUSSIAN, AS_MOFFAT))
    burnt = f"from {saturations[-1]:.4g} on" if saturations[-1] < math.inf else "nowhere"
    log.info("%.2f arcseconds per px, stars %.2f px wide, burnt out %s", scale, fwhm, burnt)
    if not (SCALES[0] <= scale <= SCALES[1] and WIDTHS[0] <= fwhm <= WIDTHS[1]):
        meant = "Calm is meant for %g to %g arcseconds per px and stars %g to %g px wide: check this result closely"
        log.warning(meant, *SCALES, *WIDTHS)
    scale = float(np.clip(scale, *SCALES))

    def calmed(field: Field, i: int) -> np.ndarray:
        log.info("calming %s", "the image" if n == 1 else "the sum of the colours" if i < 0 else f"colour {i + 1} of 3")
        return all_passes(net, field.planes[i], field.noise[i], skies.item(i), scale, gauss, field.saturations[i])

    if (by := noisy_borders(planes[-1], noise[-1], skies.item(-1))) is not None:
        field = level(field, by)
    guide = calmed(field, -1)
    if (by := uneven_noise(field.planes[-1], guide, field.noise[-1], skies.item(-1))) is not None:
        field = level(field, by)
        guide = calmed(field, -1)
    clean = np.stack([calmed(field, i) for i in range(3)] if n == 3 else [guide])

    planes, total, noise, wide = field.planes[:n], field.planes[-1], field.noise[:n], None
    if field.others:
        wide = add_others(total, guide, field.others, away_from_stars(planes, guide, gauss))
        wide = all_passes(net, wide, noise_sigma(wide), sky_level(wide), scale, gauss, clip_level(wide))
    out = finished(net, planes, clean, total, guide, noise, gauss, wide)
    out = give_back(planes, out, noise, fine, coarse, colour)
    out = (out - skies[:n]) * field.levelled + skies[:n]
    return np.where(empty, image.reshape(out.shape), out).astype(np.float32).reshape(image.shape)
