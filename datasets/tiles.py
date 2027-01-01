"""Clean 512 px tiles from space telescope images: tiles.py RAW TILES [PRODUCT ...]

RAW is where the images are or are downloaded to, 316 GB for all, 380 GB unpacked. Gaps, cosmic rays, burnt-out stars
and satellite trails are masked and filled from their surroundings, and the noise is removed. Writes per product:
image.npy (fp16, microjansky per px times the product's gain) and, as packed bits, valid.npy, hard.npy (no data near:
never to be shown to a net) and star.npy (light of stars, for star-free scenes)."""

import csv
import gzip
import math
import sys
import warnings
from collections import defaultdict
from http.client import HTTPException
from pathlib import Path

import numpy as np
from products import HERE, Cut, Product, Tile, arguments, around, cut, fetch, read, rows, tiles_of
from scipy import ndimage

from aletheia.filters import binned, blur
from aletheia.nets import fetch as released

STARS = "stars.csv.gz", "d3ebe295523e4057a7e0ddbe51f3eea3e89d21cb6d7b126c6ddede5c033412c4"  # SHA-256
TILE, MARGIN = 512, 64  # px; the margin is cut off after cleaning
WINDOW, INNER = TILE + 2 * MARGIN, np.s_[MARGIN:-MARGIN, MARGIN:-MARGIN]
NOISY = 1.5  # times the noise of tiles.csv: print a warning
SPLINE = np.array([1, 4, 6, 4, 1], np.float32) / 16
# noise of 1 per px in each scale of the starlet transform, finest first
STARLET = (0.889, 0.2, 0.086, 0.041, 0.02, 0.01, 0.005)


def smooth(a: np.ndarray, step: int) -> np.ndarray:
    """a convolved with the spline along both axes, its points `step` px apart."""
    for _ in range(2):
        wide = np.pad(a, ((2 * step, 2 * step), (0, 0)), mode="reflect")
        a = sum(weight * wide[i * step : i * step + len(a)] for i, weight in enumerate(SPLINE)).T
    return a


def denoise(image: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Soft-threshold each scale of the starlet transform at 3 sigma."""
    kept = 0
    for j, part in enumerate(STARLET):
        wide = smooth(image, 2**j)
        layer, image = image - wide, wide
        kept = kept + np.sign(layer) * np.maximum(np.abs(layer) - 3 * noise * part, 0)
    return image + kept


def medians(a: np.ndarray, good: np.ndarray, k: int) -> np.ndarray:
    """Median of the good px of each block, NaN without any."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        n = len(a) // k
        square = np.where(good, a, np.nan)[: n * k, : n * k]
        return np.nanmedian(square.reshape(n, k, n, k).swapaxes(1, 2).reshape(n, n, k * k), 2)


def seams(weight: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Px with much less exposure than those around them, as in the gaps between chips."""
    usual = ndimage.median_filter(np.nan_to_num(medians(weight, good, 16)), 4, mode="nearest")
    return ndimage.binary_dilation(good & (weight < 0.6 * usual.repeat(16, 0).repeat(16, 1)), iterations=2)


def noise_map(image: np.ndarray, good: np.ndarray, weight: np.ndarray | None, sky: float) -> np.ndarray:
    """Noise per px: higher in short exposures and in bright gas."""
    noise = np.full_like(image, sky)
    if weight is not None and good.any():
        usual = float(np.median(weight[good]))
        depth = usual / np.clip(np.where(good, weight, usual), 0.01 * usual, None)
        noise *= np.sqrt(depth).clip(0.3, 10).astype(np.float32)
    level = ndimage.median_filter(image, 5)
    found = 1.4826 * medians(np.abs(image - smooth(image, 1)), good, 32) / STARLET[0]
    lit, dark = medians(level, good, 32), medians(noise, good, 32) ** 2
    bright = np.isfinite(found) & (lit > 5 * np.sqrt(dark))
    slope = np.percentile((found**2 - dark)[bright] / lit[bright], 25) if bright.sum() >= 4 else 0
    return np.sqrt(noise**2 + max(float(slope), 0) * np.maximum(level, 0)).astype(np.float32)


def noise_in(image: np.ndarray, good: np.ndarray) -> float:
    """Noise per px in the darker parts, from diagonal differences."""
    apart, both = image[2:, 2:] - image[:-2, :-2], good[2:, 2:] & good[:-2, :-2]
    return 1.4826 * float(np.nanpercentile(medians(np.abs(apart), both, 32), 30)) / math.sqrt(2)


def fill(image: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Replace bad px by the mean of the good ones around: enough to find saturated stars."""
    share, light = (binned(a, 4) for a in (good, np.where(good, image, 0)))
    sky = float(np.median(light[share == 1])) if (share == 1).any() else 0
    share, light = ndimage.uniform_filter(share, 9), ndimage.uniform_filter(light, 9)
    near = np.where(share > 0.05, light / np.maximum(share, 0.05), sky)
    return np.where(good, image, near.repeat(4, 0).repeat(4, 1)).astype(np.float32)


def inpaint(image: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Fill bad px from their rim inwards."""
    out, known = image.copy(), good.copy()
    for sigma in (1, 2, 4, 8, 16, 32, 64):
        if known.all():
            break
        share = blur(known.astype(np.float32), sigma)
        light = blur(np.where(known, out, 0).astype(np.float32), sigma)
        new = ~known & (share > 0.1)
        out[new] = light[new] / share[new]
        known |= new
    out[~known] = np.median(out[known]) if known.any() else 0
    out[~good] = blur(out, 2)[~good]
    return out


def discs(stars: np.ndarray) -> np.ndarray:
    out = np.zeros((WINDOW, WINDOW), bool)
    for x, y, r, _ in stars:
        yy, xx = np.ogrid[-int(y) : WINDOW - int(y), -int(x) : WINDOW - int(x)]
        out |= yy**2 + xx**2 <= r * r
    return out


def burnt_cores(image: np.ndarray, good: np.ndarray, noise: np.ndarray, stars: np.ndarray) -> np.ndarray:
    """Saturated stars: a flat or missing core, and the spikes that start there."""
    out = np.zeros_like(good)
    for x, y, r, _ in stars:
        x, y, far = int(x), int(y), math.ceil(4 * r)
        if not (0 <= x < WINDOW and 0 <= y < WINDOW):
            continue
        box = np.s_[max(0, y - far) : min(WINDOW, y + far + 1), max(0, x - far) : min(WINDOW, x + far + 1)]
        light, ok, sigma = image[box], good[box], float(noise[y, x])
        yy, xx = np.ogrid[box]
        away = np.hypot(yy - y, xx - x)
        holes, _ = ndimage.label(~ok)
        hole = np.isin(holes, holes[(away <= 1.5) & ~ok])
        rim = ndimage.binary_dilation(hole, iterations=2) & ~hole & ok
        edge = float(np.median(light[rim])) if rim.any() and not (hole & (away > r)).any() else 0
        core = (away <= max(1.5, r / 2)) & ok
        peak = float(light[core].max(initial=0))
        flat = core & (light >= 0.9 * peak)
        if edge >= 20 * sigma:
            seed, level = hole, edge
        elif peak >= 50 * sigma and flat.sum() >= 5:
            seed, level = flat, peak
        else:
            continue
        sharp = light - ndimage.median_filter(light, 15) >= max(10 * sigma, 0.05 * level)
        spikes, _ = ndimage.label(sharp & ok & (away <= 4 * r) | seed)
        out[box] |= ndimage.binary_dilation(np.isin(spikes, spikes[seed]), iterations=2)
    return out


def near_lines(lines: str, reach: int) -> np.ndarray:
    """Px up to `reach` from the lines, each angle:offset: angle of the normal in degrees, offset in px from the middle
    of the tile."""
    y, x = np.mgrid[-WINDOW // 2 : WINDOW // 2, -WINDOW // 2 : WINDOW // 2]
    out = np.zeros((WINDOW, WINDOW), bool)
    for line in lines.split():
        angle, offset = map(float, line.split(":"))
        out |= abs(x * math.cos(math.radians(angle)) + y * math.sin(math.radians(angle)) - offset) <= reach
    return out


def clean(seen: Cut, p: Product, t: Tile, stars: np.ndarray) -> tuple[np.ndarray, ...]:
    """(image, valid, hard, star) of the tile, from its window and the stars in it (`read_stars`)."""
    image = np.where(seen.good, (np.nan_to_num(seen.light) - p.pedestal) * p.gain, 0).astype(np.float32)
    valid = seen.good if seen.weight is None else seen.good & ~seams(seen.weight, seen.good)
    empty = 1 - valid[INNER].mean()
    noise = noise_map(image, valid, seen.weight, t.noise)
    middle = ndimage.median_filter(image, 3)
    dead = valid & (image < middle - 5 * noise) & (image == ndimage.minimum_filter(image, 3))
    image = fill(np.where(dead, middle, image), valid)
    hard = ~valid & (ndimage.distance_transform_edt(~valid) > 16) | seen.burnt
    image[hard] = 0
    burnt = burnt_cores(image, valid, noise, stars[stars[:, 3] == 1])
    hard |= burnt | near_lines(t.trails, 3)
    valid = valid & ~hard
    star = discs(stars) & valid
    image = inpaint(image, valid)
    holes, _ = ndimage.label(~valid)
    small = (np.bincount(holes.ravel()) <= 1.1 * math.pi * (0.6 / p.scale) ** 2)[holes] & ~valid & ~hard
    if small[INNER].mean() <= 0.01:
        valid |= small
    image = denoise(image, noise)
    image[hard] = 0
    middle = ndimage.median_filter(image, 5)
    deep, rim = middle - image, middle - around(image)
    dead = valid & (image == ndimage.minimum_filter(image, 3)) & (deep > 8 * t.noise) & (rim < 0.15 * deep)
    image = np.where(dead, ndimage.median_filter(image, 3), image)
    valid &= ~near_lines(t.lines, 6)
    if valid[INNER].mean() < 0.4 or empty > 0.5:
        valid[:] = False
    return image[INNER].astype(np.float16), *(np.packbits(a[INNER], axis=-1) for a in (valid, hard, star))


def read_stars(path: Path) -> dict[str, np.ndarray]:
    """{product: (n, 4) x, y and radius in px of its tiles, and 1 for a star, 0 for more of a star's light}."""
    stars = defaultdict(list)
    with gzip.open(path, "rt", newline="") as f:
        for r in csv.DictReader(f):
            stars[r["product"]].append([float(r[k]) for k in ("x", "y", "r", "star")])
    return {name: np.array(s) for name, s in stars.items()}


def make(p: Product, tiles: list[Tile], stars: np.ndarray, raw: Path, out: Path) -> None:
    image, made, noise = read(p, fetch(p, raw)), [], []
    for t in tiles:
        s = stars - [t.x - MARGIN, t.y - MARGIN, 0, 0]
        s = s[(s[:, :2] > -s[:, 2:3]).all(1) & (s[:, :2] < WINDOW + s[:, 2:3]).all(1)]
        seen = cut(image, p, t.y - MARGIN, t.x - MARGIN, WINDOW)
        made.append(clean(seen, p, t, s))
        if t.state == "good":
            noise.append(noise_in(seen.light * p.gain, seen.good) / t.noise)
    if noise and (over := np.median(noise)) > NOISY:
        print(
            f"{p.product}: {over:.1f} times the noise in tiles.csv, a part of it stays: look at its tiles", flush=True
        )
    part = out.with_name(out.name + ".part")  # no half products if the disk is full
    part.mkdir(parents=True, exist_ok=True)
    for name, layers in zip(("image", "valid", "hard", "star"), zip(*made, strict=True), strict=True):
        np.save(part / f"{name}.npy", np.stack(layers))
    part.rename(out)


def paste(layers: np.ndarray, tiles: list[Tile], y: int, x: int, n: int, empty: float = 0) -> np.ndarray:
    """The n x n px from (y, x) on of a product's image or packed bits; `empty` where there is no tile."""
    out = np.full((n, n), empty, np.float32)
    for layer, t in zip(layers, tiles, strict=True):
        a, b = t.y - y, t.x - x
        if -TILE < a < n and -TILE < b < n:
            whole = layer if layer.dtype == np.float16 else np.unpackbits(layer, axis=-1)
            out[max(0, a) : a + TILE, max(0, b) : b + TILE] = whole[max(0, -a) : n - a, max(0, -b) : n - b]
    return out


def shrink(a: np.ndarray, n: int) -> np.ndarray:
    """Resample a square to n x n larger px by area."""
    edge, px = np.arange(n + 1)[:, None] * (len(a) / n), np.arange(len(a))
    share = np.clip(np.minimum(edge[1:], px + 1) - np.maximum(edge[:-1], px), 0, None)
    return (share @ a @ share.T).astype(np.float32)


def main(raw: Path, out: Path, names: list[str]) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    known, failed = read_stars(released(*STARS)), []
    products = [p for p in rows(HERE / "products.csv", Product) if not names or p.product in names]
    if unknown := set(names) - {p.product for p in products}:
        sys.exit(f"not in products.csv: {' '.join(unknown)}")
    tiles = tiles_of(products)
    for p in products:
        if not (out / p.product / "star.npy").exists():
            print(p.product, len(tiles[p.product]), "tiles", flush=True)
            try:
                make(p, tiles[p.product], known.get(p.product, np.zeros((0, 4))), raw, out / p.product)
            except (OSError, HTTPException) as e:  # go on with the other images
                print(e, flush=True)
                failed.append(p.product)
    if failed:
        sys.exit(f"not made, run it again for: {' '.join(failed)}")


if __name__ == "__main__":
    raw, tiles, *names = arguments(__doc__, 2)
    main(Path(raw), Path(tiles), names)
