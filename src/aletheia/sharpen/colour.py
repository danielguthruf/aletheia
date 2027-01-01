"""Keeps three colours consistent: aligned, with one shape and one colour per star."""

import numpy as np
from scipy import ndimage

from aletheia.files import clip_level
from aletheia.filters import blur, highest, mad, noise_sigma, ramp
from aletheia.sharpen.measure import lonely_stars, moffat_fwhm, over_sky, star_centres
from aletheia.sharpen.net import Net
from aletheia.sharpen.passes import sharpen_plane

SURE = (7.0, 10.0)  # S/N of a star in its faintest colour from which each keeps its own result: not at all, fully
SHIFTED = 0.1  # px: smaller shifts are not visible


def align_colours(planes: np.ndarray, widths: list[float]) -> tuple[np.ndarray, float, float]:
    """The colours (3, H, W) aligned to the middle one by their stars, the largest shift and what is left of it in
    px."""
    size = np.array(planes.shape[1:])
    at = lonely_stars(planes[1], widths[1]).at
    if len(at) < 30:
        return planes, 0.0, 0.0
    middle = star_centres(planes[1], at, widths[1])
    out, moved, left = planes.copy(), 0.0, 0.0
    for k in (0, 2):
        if (over_sky(planes[k])[tuple(at.T)] > 10 * noise_sigma(planes[k])).sum() < 30:
            continue
        off = star_centres(planes[k], at, widths[k]) - middle
        terms, shift, rest = fit_shift(2 * at / size - 1, off, widths[1])
        moved, left = max(moved, shift), max(left, rest)
        if shift >= SHIFTED and rest <= 0.1:
            out[k] = shifted(planes[k], terms)
    return out, moved, left


def fit_shift(place: np.ndarray, off: np.ndarray, fwhm: float) -> tuple[np.ndarray, float, float]:
    """Linear map, without outliers, through the offsets (n, 2) of stars at `place`, (n, 2), -1 to 1 over the image.

    Returns its terms (3, 2) in y and x, the largest shift in the corners, and the largest median rest in a quarter of
    the image (inf with under 30 stars)."""
    ground = np.c_[np.ones(len(place)), place]
    good = (abs(off) < 0.6 * fwhm).all(1)
    for _ in range(5):
        terms = np.linalg.lstsq(ground[good], off[good], rcond=None)[0]
        rest = off - ground @ terms
        miss = np.hypot(*rest.T)
        good = miss <= 4 * np.median(miss)  # 0 for two equal colours
    corners = np.array([[1, y, x] for y in (-1, 1) for x in (-1, 1)]) @ terms
    quarters = [good & ((place >= 0) == side).all(1) for side in ((0, 0), (0, 1), (1, 0), (1, 1))]
    left = [np.hypot(*np.median(rest[q], 0)) for q in quarters if q.sum() > 5]
    return terms, np.hypot(*corners.T).max(), max(left, default=0.0) if good.sum() >= 30 else np.inf


def shifted(plane: np.ndarray, terms: np.ndarray) -> np.ndarray:
    matrix, start = np.eye(2) + 2 * terms[1:].T / plane.shape, terms[0] - terms[1:].sum(0)
    laid = lambda a, order: ndimage.affine_transform(a, matrix, start, order=order, mode="nearest")
    # no dark rings from the spline, and nothing above the clip level
    return np.clip(laid(plane, 3), laid(ndimage.minimum_filter(plane, 3), 0), plane.max())


def sharpen_colours(net: Net, planes: np.ndarray, factor: float, widths: list[float], turns: int) -> np.ndarray:
    """The colours (3, H, W), each sharpened to `factor` times its star width.

    The change comes from their sum, shared out by the detail in each colour: alone, faint stars come out sharp in one
    colour and soft in another. Stars that are clear in all colours keep the result of each."""
    own = [
        sharpen_plane(net, p, factor * w, clip_level(p), w, turns, f"colour {k} of 3")
        for k, (p, w) in enumerate(zip(planes, widths, strict=True), 1)
    ]
    noise = np.array([noise_sigma(p) for p in planes], np.float32)[:, None, None]
    total, width = (planes / noise).sum(0), float(np.mean(widths))
    change = sharpen_plane(net, total, factor * width, clip_level(total), width, turns, "their sum") - total

    broad = max(widths)
    # detail as small as a star, in noise units
    bumps = (alike(planes, broad / 2.355, widths) - alike(planes, 3 * broad / 2.355, widths)) / noise
    spread = 1.4826 * np.median(np.abs(bumps), (1, 2), keepdims=True)
    snr = np.stack([star_snr(a, broad) for a in bumps / spread]).min(0)
    sure = blur(ramp(snr, *SURE), width / 2)

    # rms detail around each px, less the noise
    detail = np.sqrt((np.stack([blur(a**2, broad / 2.355) for a in bumps]) - spread**2).clip(0))
    little = 3 * spread.max()  # with less detail, equal shares
    share = (detail + little / len(planes)) / (detail.sum(0) + little)
    sharp = sure * np.stack(own) + (1 - sure) * (planes + noise * share * change)
    now = [moffat_fwhm(p) for p in sharp]  # the net does not reach every width asked for, which would tint the stars
    return one_shape(sharp, noise, width, [factor * w for w in widths] if np.isnan(now).any() else now)


def star_snr(snr: np.ndarray, fwhm: float) -> np.ndarray:
    """S/N of the star that each px belongs to: S/N 7 counts up to 1.5 star widths away, 700 up to 4.5."""
    return np.max([highest(snr, 2 * round(1.5 * k * fwhm) + 1) / 10 ** (k - 1) for k in (1, 2, 3)], 0)


def alike(planes: np.ndarray, sigma: float, widths: list[float]) -> np.ndarray:
    """The colours blurred by `sigma` px, or more where stars are narrower, to the same star width."""
    more = [(max(widths) ** 2 - w**2) / 2.355**2 for w in widths]
    return np.stack([blur(p, (sigma**2 + m) ** 0.5) for p, m in zip(planes, more, strict=True)])


def one_shape(sharp: np.ndarray, noise: np.ndarray, fwhm: float, narrow: list[float]) -> np.ndarray:
    """Give small bright things one shape in all sharpened colours (3, H, W): shifts of .05 px already show as red and
    blue sides. fwhm: star width before; narrow: that of each colour now."""
    planes = sharp / noise
    size = 2 * round(1.25 * fwhm) + 1
    under = (ndimage.grey_opening(blur(p, 0.3 * fwhm), size) for p in planes)
    planes = planes - np.stack([blur(p, 0.5 * fwhm) for p in under])
    near, total = alike(planes, 0.4 * fwhm, narrow), planes.sum(0)
    light, around = near.sum(0), np.stack([blur(p, 1.2 * fwhm) for p in planes])
    # beside a bright knot this share is unstable: add a quarter of the surroundings
    share = near.clip(0) + around.clip(0) / 4 + mad(light) / 2
    share /= share.sum(0)
    snr = (light - np.median(light)) / mad(light)
    there = blur(highest(ramp(snr, 4, 8), 2 * round(0.4 * fwhm) + 1), 0.3 * fwhm)
    return sharp + noise * there * (share * total - planes)


def keep_glow_colour(before: np.ndarray, after: np.ndarray, fwhm: float) -> np.ndarray:
    """Give the smooth glow around burnt-out stars in `after` the colour it had in `before`."""
    out = after.copy()
    ground, top = np.median(before, (1, 2), keepdims=True), before.max((1, 2), keepdims=True)
    burnt = (before >= ground + 0.9 * (top - ground)).any(0)
    label, _ = ndimage.label(burnt)
    size = np.bincount(label.ravel())[1:]
    boxes = ndimage.find_objects(label)
    for k in np.argsort(-size)[:300]:
        if size[k] < 2:  # px; more would miss the brightest of narrow stars
            break
        y, x = ((s.start + s.stop - 1) // 2 for s in boxes[k])
        far = round(25 * fwhm)
        box = np.s_[:, max(y - far, 0) : y + far + 1, max(x - far, 0) : x + far + 1]
        yy, xx = (np.arange(n)[s] for n, s in zip(burnt.shape, box[1:], strict=True))
        r = np.hypot(yy[:, None] - y, xx - x)
        far = min(far, round(r.max()))
        radii = np.arange(far + 1)
        was, now = glow(before[box], r, radii), glow(out[box], r, radii)
        share = np.clip(now.sum(0) / np.maximum(was.sum(0), 1e-9), 0, 1)
        core = (size[k] / np.pi) ** 0.5
        start = max(fwhm, 2.3)  # px from the core; nearer, `glow` smears the light of narrow cores
        weight = np.clip((radii - core - start) / (2 * start), 0, 1) * np.clip((0.9 * far - radii) / (0.2 * far), 0, 1)
        weight *= now.sum(0) > 0  # no glow where the surroundings are brighter
        out[box] += np.stack([np.interp(r, radii, p) for p in weight * (share * was - now)])
    return out


def glow(planes: np.ndarray, r: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """(3, len(radii)): median of each colour on rings around a star, over the sky; r: px from the star."""
    rings = np.stack([ndimage.median(p, r.round().astype(int), radii) for p in planes])
    sky = np.median(rings[:, -radii[-1] // 6 :], 1, keepdims=True)
    return ndimage.gaussian_filter1d(rings - sky, 1)
