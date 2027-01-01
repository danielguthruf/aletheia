"""Sharpen: narrower, round stars and finer detail in a linear image. The noise stays as it is."""

import logging
from pathlib import Path

import numpy as np

from aletheia.files import clip_level, fill
from aletheia.nets import load
from aletheia.sharpen.colour import SHIFTED, align_colours, keep_glow_colour, sharpen_colours
from aletheia.sharpen.measure import star_widths
from aletheia.sharpen.net import SHARPEST, Net
from aletheia.sharpen.passes import sharpen_plane

log = logging.getLogger("aletheia")

WEIGHTS = "sharpen-0.1.safetensors", "f002cc496d9b7c20392c0ba3ca604df29153e7be327084911b974d3caa969df9"  # SHA-256
SHARPNESS = 0.28  # star width afterwards over before
WIDEST = 9  # px, widest stars in training


def load_net(path: str | Path | None = None, device: str | None = None) -> Net:
    """The net from a weights file, or the released one; on the NVIDIA card by default."""
    return load(Net, WEIGHTS, path, device)


def sharpen_image(
    image: np.ndarray,
    *,
    sharpness: float = SHARPNESS,
    fwhm: float | None = None,
    net: Net | None = None,
    quick: bool = False,
) -> np.ndarray:
    """The linear image, (H, W) or (3, H, W), with narrower stars.

    sharpness: star width asked for over the present one, at least SHARPEST px. The px add their own: stars of 3 px
    measure about 1.2 px at .28.
    fwhm: star width in px; measured if None.
    net: from `load_net`, to load it only once.
    quick: run the net once, not on four rotations, except for the second look."""
    if not (0 < sharpness <= 1 and (fwhm is None or fwhm > 0)):
        raise ValueError(f"sharpness has to be over 0 and at most 1, fwhm over 0, not {sharpness} and {fwhm}")
    net, turns = net or load_net(), 1 if quick else 4
    planes, empty = fill(image)
    widths = [fwhm] * len(planes) if fwhm else star_widths(planes)
    if max(widths) > WIDEST:
        log.warning("the stars are wider than the %g px that the net knows: make the image smaller first", WIDEST)
    if len(planes) == 3:
        planes, moved, left = align_colours(planes, widths)
        if moved >= SHIFTED:
            log.info("colours lie up to %.2f px apart: %s", moved, "register them first" if left > 0.1 else "corrected")
    # one factor for all, or the glow of bright stars changes its colour
    factor = min(max(sharpness, SHARPEST / min(widths)), 1)
    before, after = (", ".join(f"{k * w:.2f}" for w in widths) for k in (1, factor))
    log.info("star width %s px, aimed at %s px plus the blur of the px themselves", before, after)
    if len(planes) == 3:
        sharp = keep_glow_colour(planes, sharpen_colours(net, planes, factor, widths, turns), max(widths))
    else:
        sharp = sharpen_plane(net, planes[0], factor * widths[0], clip_level(planes[0]), widths[0], turns)[None]
    sharp = np.maximum(sharp, planes.min((1, 2), keepdims=True))
    return np.where(empty, image.reshape(planes.shape), sharp).astype(np.float32).reshape(image.shape)
