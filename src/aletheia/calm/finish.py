"""Steps after the net: drop doubtful dots, share stars and colour between the channels, give noise back.

x = input, f = output of the net, r = x - f; channels first, lengths in px. fwhm here and in `passes` is the Gaussian
width, not the Moffat one of --fwhm. The guide is the net's output for the channel sum."""

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

from aletheia.calm.net import Net
from aletheia.calm.passes import enlarge, recolour
from aletheia.filters import binned, blur, highest, mad, ramp

SHOWS = (2.0, 3.5)  # S/N in the guide at which a star starts to count, and counts fully
NARROW = 0.55  # a peak is a star if a blur twice as wide keeps at most this share of it
COARSE = 4  # px, sigma that separates fine from coarse noise
SPIKE = 2.6  # noise sigma, over the strength: clips the noise given back, else its brightest px look like stars
DOUBT = (2.0, 3.2), (0.35, 0.15)  # star width in px, and the share of raw light below which a bump is dropped
LIKELY = (0.35, 0.5), (4.0, 4.5)  # share and raw S/N at which a star starts to get its raw light, and gets all of it
REAL = 1, 4  # times the noise power: light missing from the guide starts to count, and counts fully


def bins(a: np.ndarray, k: int = 4) -> np.ndarray:
    """Means of k x k px, padded with the edge: zeros would leave a step there."""
    return binned(np.pad(a, [(0, -s % k) for s in a.shape], "edge"), k)


def bumps(a: np.ndarray, fwhm: float) -> np.ndarray:
    """a minus everything broader than a star."""
    return a - blur(a, 2 * fwhm)


def compact(a: np.ndarray, fwhm: float) -> np.ndarray:
    """`bumps`, blurred by the star width."""
    return blur(bumps(a, fwhm), fwhm / 2.355)


def noise_in(a: np.ndarray) -> float:
    return mad(a[::3, ::3])


def shown(x: np.ndarray, f: np.ndarray, fwhm: float) -> tuple[np.ndarray, np.ndarray]:
    """The bumps of f, and the share of the raw light in them: low where the net doubts a star."""
    bump, raw = bumps(f, fwhm), bumps(x, fwhm)
    power = blur(bump * bump, 0.6 * fwhm)
    return bump, power / np.maximum(blur(raw * bump, 0.6 * fwhm), 0.5 * power + 1e-20)


def believed(share: np.ndarray, doubt: float) -> np.ndarray:
    return ramp(share, doubt, 1.75 * doubt)


def drop_doubtful(x: np.ndarray, f: np.ndarray, fwhm: float, doubt: float) -> np.ndarray:
    """f without the bumps that are most likely noise, bright and dark alike to keep the mean level."""
    bump, share = shown(x, f, fwhm)
    return f - (1 - believed(share, doubt)) * bump


def spread(a: np.ndarray, fwhm: float, size: float = 2.5) -> np.ndarray:
    """Extend a (0 to 1) from each px to the whole star around it."""
    return np.clip(blur(highest(a, size * fwhm), fwhm / 2.355), 0, 1)


def find_stars(
    total: np.ndarray, guide: np.ndarray, noise: np.ndarray, fwhm: float, doubt: float
) -> tuple[np.ndarray, np.ndarray]:
    """The bumps of the guide, and 0 to 1 how clearly a px belongs to a star. noise: per channel, at star size."""
    psf = fwhm / 2.355
    star, share = shown(total, guide, fwhm)
    peak = blur(star, psf)
    snr = peak * np.sqrt((1 / noise**2).sum())
    # only narrow peaks: a nebula keeps the net's result
    narrow = (peak == highest(peak, fwhm)) & (blur(star, 2 * psf) < NARROW * peak)
    raw = compact(total, fwhm)
    likely = ramp(share, *LIKELY[0]) * ramp(raw / noise_in(raw), *LIKELY[1]) * believed(share, doubt)
    return star, spread(narrow * np.maximum(ramp(snr, *SHOWS), likely), fwhm)


def share_stars(
    x: np.ndarray, f: np.ndarray, total: np.ndarray, guide: np.ndarray, fwhm: float, doubt: float
) -> np.ndarray:
    """Give each channel the guide's stars, scaled to its own input. Where that does not fit (stars of one colour,
    H-alpha knots) the channel keeps its own result."""
    psf = fwhm / 2.355
    high = [bumps(c, fwhm) for c in x]
    noise = np.array([noise_in(blur(c, psf)) for c in high])  # at star size, for correlated noise
    light, shows = find_stars(total, guide, noise, fwhm, doubt)
    power = blur(light * light, 0.6 * fwhm) + 1e-20
    out = []
    for c, own in zip(high, f, strict=True):
        star = blur(c * light, 0.6 * fwhm) / power * light
        rest = blur(c - star, psf)
        fits = 1 - spread(ramp(np.abs(rest) / noise_in(rest), 3, 4), fwhm, 1.5)
        change = shows * fits * (star - bumps(own, fwhm))
        out.append(own + change - blur(change, 4 * fwhm))  # keep the level around the stars
    return np.stack(out).astype(np.float32)


Bands = list[tuple[int, np.ndarray]]  # fine to broad: binning k and the band on px of k x k


def split(a: np.ndarray, widths: list[float]) -> Bands:
    """Bands between Gaussians of doubling `widths`, broad ones binned; without what is broader than the last."""
    out, k, last = [], 1, 0.0
    for s in widths:
        if last >= 4 * k:
            a, k = bins(a, 2), 2 * k
        low = blur(a, (s * s - last * last) ** 0.5 / k, truncate=3)
        out.append((k, a - low))
        a, last = low, s
    return out


def join(bands: Bands) -> np.ndarray:
    last, total = bands[-1]
    for k, band in bands[-2::-1]:
        total = band + (enlarge(total, 2, band.shape) if k < last else total)
        last = k
    return total


def channel_mean(a: np.ndarray, noise: np.ndarray) -> np.ndarray:
    return np.average(a, 0, weights=noise**-2)


def small_light(raw: np.ndarray, own: np.ndarray, fwhm: float) -> np.ndarray:
    """0 to 1: where own shows something as small as a star."""
    seen = np.abs(compact(own, fwhm)) / noise_in(compact(raw, fwhm))
    return spread(ramp(seen, 1, 2), fwhm, 1.5)


def band_noise(raw: Bands, own: Bands, widths: list[float]) -> list[float]:
    """Noise variance per band, from what the net took away; extrapolated above 20 px, where the net misses noise."""
    seen = [mad(x - f) ** 2 for s, (_, x), (_, f) in zip(widths, raw, own, strict=True) if s < 20]
    last = widths[len(seen) - 1]
    return seen + [seen[-1] * (last / s) ** 1.72 for s in widths[len(seen) :]]


def follow(
    raw: np.ndarray, own: np.ndarray, lead: Bands, widths: list[float], fwhm: float, above: float = 0
) -> np.ndarray:
    """own with its bands above `above` px replaced by the lead's, scaled to raw."""
    raws, owns = split(raw, widths), split(own, widths)
    small, change = small_light(raw, own, fwhm), []
    for s, var, (k, x), (_, f), (_, g) in zip(widths, band_noise(raws, owns, widths), raws, owns, lead, strict=True):
        fitted = g * gain(x, g, 3 * s / k, var)
        # keep own at stars and where raw holds more light than the lead and noise explain
        keep = ramp(blur((x - fitted) ** 2, 1.5 * s / k) / max(var, 1e-30), *REAL)
        if s < 4 * fwhm:
            keep = np.maximum(keep, bins(small, k))
        change.append((k, (1 - keep) * (fitted - f) * (s > above)))
    return own + join(change)


def gain(x: np.ndarray, g: np.ndarray, width: float, var: float) -> np.ndarray:
    """Local factor that fits g to x; pulled towards 0 where g is below the noise."""
    both, power = (blur(bins(a), width / 4) for a in (g * x, g * g))
    return enlarge(both / (power + 0.03 * var + 1e-30), 4, x.shape)


def away_from_stars(x: np.ndarray, guide: np.ndarray, fwhm: float) -> np.ndarray:
    """1 where the guide shows no star, 0 at clear stars."""
    star = np.abs(compact(guide, fwhm)) * sum(noise_in(compact(c, fwhm)) ** -2 for c in x) ** 0.5 > 2
    return (~ndimage.binary_dilation(star, iterations=max(1, int(1.2 * fwhm)))).astype(np.float32)


def add_others(total: np.ndarray, guide: np.ndarray, others: Sequence[np.ndarray], away: np.ndarray) -> np.ndarray:
    """Sum of total and other stacks of the field, on the level of total, weighted by signal / noise^2.

    Signal: the guide's structure of 8 to 32 px that the stack shows. Noise on 4 x 4 px, as neighbours are correlated in
    drizzled stacks."""
    away = bins(away)

    def band(a: np.ndarray) -> np.ndarray:
        a = bins(a)
        return (blur(a, 2) - blur(a, 8)) * away

    grain = lambda a: noise_in(a - blur(a, 1))
    g = band(guide)
    middle = np.median(total)
    weight = grain(bins(total - guide)) ** -2
    top = (total - middle) * weight
    for o in others:
        slope = max(float((band(o) * g).sum() / (g * g).sum()), 0)
        w = slope / grain(bins(o - slope * guide)) ** 2
        top += (o - np.median(o)) * np.float32(w)
        weight += w * slope
    return (top / weight + middle).astype(np.float32)


def share_colour(
    x: np.ndarray, f: np.ndarray, guide: np.ndarray, noise: np.ndarray, fwhm: float, wide: np.ndarray | None = None
) -> np.ndarray:
    """Structure from the guide, colour from the channels, in bands from star size to 50 to 100 px.

    In each band a channel is the guide's band times a local gain, plus its own light beyond that. The channel sum then
    follows the guide above 6 px. wide: a guide made with more stacks, not for the narrowest band as stars differ
    between filters."""
    widths = [max(1.0, 0.8 * fwhm / 2.355)]
    while widths[-1] < 48:
        widths.append(2 * widths[-1])
    lead = split(guide, widths)
    if wide is not None:
        lead[1:] = split(wide, widths)[1:]
    out = np.stack([follow(raw, own, lead, widths, fwhm) for raw, own in zip(x, f, strict=True)])
    if len(x) == 1:
        return out.astype(np.float32)
    raw, own = (channel_mean(a, noise) for a in (x, out))
    return (out + follow(raw, own, lead, widths, fwhm, above=6) - own).astype(np.float32)


def finished(
    net: Net,
    x: np.ndarray,
    f: np.ndarray,
    total: np.ndarray,
    guide: np.ndarray,
    noise: np.ndarray,
    fwhm: float,
    wide: np.ndarray | None,
) -> np.ndarray:
    """All steps but `give_back`. For one channel, total is the channel and guide its own output. wide: output for
    `add_others`."""
    doubt = float(np.interp(fwhm, *DOUBT))
    f = np.stack([drop_doubtful(c, own, fwhm, doubt) for c, own in zip(x, f, strict=True)])
    f = share_stars(x, f, total, guide, fwhm, doubt)
    guide = drop_doubtful(total, guide, fwhm, doubt)
    out = recolour(net, x, share_colour(x, f, guide, noise, fwhm), noise, fwhm) if len(x) > 1 else f
    if wide is not None:  # the others only steer the brightness
        out = out + channel_mean(share_colour(x, f, guide, noise, fwhm, wide) - out, noise)
    return out


def give_back(x: np.ndarray, f: np.ndarray, noise: np.ndarray, fine: float, coarse: float, colour: float) -> np.ndarray:
    """Give part of the removed noise back: strength 1 gives none, 0 all. `fine` and `coarse`: noise common to all
    channels; `colour`: their differences."""
    r = x - f
    low = np.stack([blur(c, COARSE) for c in r])
    spike = SPIKE / max(fine, 1e-9) * noise[:, None, None]
    high = np.clip(r - low, -spike, spike)
    grey_high, grey_low = channel_mean(high, noise), channel_mean(low, noise)
    return f + (1 - fine) * grey_high + (1 - coarse) * grey_low + (1 - colour) * (high - grey_high + low - grey_low)
