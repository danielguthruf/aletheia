"""Star-free scenes for training Sharpen, whose simulator adds its own stars: scenes.py TILES OUT

Writes scenes.npy (n, 320, 320) fp16: the surroundings of most tiles, binned 1.6 and 3.2 times, with stars and gaps
filled, scaled from 0 (1st percentile) to 1 (99.5th). scenes.csv: the px noise on that scale, and how often to draw the
scene."""

import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from astropy.table import Table
from products import Product, Tile, arguments, made, tiles_of
from scipy import ndimage
from tiles import TILE, inpaint, paste, shrink

from aletheia.filters import highest, noise_sigma
from aletheia.sharpen.optics import N as SIDE

LINES = [np.ones((1, 9)), np.ones((9, 1)), np.eye(9), np.eye(9)[::-1]]


def scaled(x: np.ndarray) -> tuple[np.ndarray, float]:
    low, high = np.quantile(x.ravel()[::7], (0.01, 0.995))
    x = (x - low) / max(high - low, 1e-9)
    return x.astype(np.float32), noise_sigma(x)


def dots(x: np.ndarray, noise: float) -> np.ndarray:
    """Points that stand out along all four directions, unlike filaments: stars missing in the star list."""
    level = np.max([ndimage.median_filter(x, footprint=line, mode="mirror") for line in LINES], axis=0)
    return highest((x - level > 5 * noise + 0.01).astype(np.uint8), 5) > 0


def scene(image: np.ndarray, sky: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(scene, noise, share of px that were dots) from a square and its px without stars and gaps."""
    share = shrink(sky, SIDE) * (SIDE / len(sky)) ** 2
    x = shrink(image * sky, SIDE) * (SIDE / len(sky)) ** 2 / np.maximum(share, 1e-3)
    x, noise = scaled(inpaint(x, share > 0.5))
    first = dots(x, noise)
    x = inpaint(x, ~first)
    second = dots(x, noise)  # hidden in the first pass
    x, noise = scaled(inpaint(x, ~second))
    return x, noise, float((first | second).mean())


def scenes_of(p: Product, tiles: list[Tile], folder: Path) -> Iterator[tuple[np.ndarray, float, float]]:
    """(scene, noise, weight) around each good tile, with its neighbours."""
    image, valid, star = (np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("image", "valid", "star"))
    for t in tiles:
        for side in (512, 1024) if t.state != "out" else ():
            y, x = t.y + (TILE - side) // 2, t.x + (TILE - side) // 2
            good, stars = (paste(a, tiles, y, x, side) > 0 for a in (valid, star))
            if good.mean() > 0.9 and stars.mean() < 0.5:
                found, noise, spots = scene(paste(image, tiles, y, x, side), good & ~stars)
                if spots < 0.25:  # else a star cluster
                    yield found, noise, p.share * (1 if t.structure > 0.02 else 0.3)


def main(tiles: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    products = [p for p in made(tiles) if p.share]
    of, table = tiles_of(products), []
    with open(out / "scenes.npy", "wb") as f:
        shape = lambda n: {"descr": "<f2", "fortran_order": False, "shape": (n, SIDE, SIDE)}
        np.lib.format.write_array_header_1_0(f, shape(0))
        for p in products:
            for found, *row in scenes_of(p, of[p.product], tiles / p.product):
                f.write(found.clip(-1, 60).astype(np.float16).tobytes())
                table.append(row)
        f.seek(0)
        np.lib.format.write_array_header_1_0(f, shape(len(table)))
    if not table:
        sys.exit(f"no scene: none of the {len(products)} products has a tile with enough good sky")
    noise, weight = np.array(table).T
    Table({"noise": noise, "share": weight / weight.sum()}).write(out / "scenes.csv", overwrite=True)


if __name__ == "__main__":
    main(*map(Path, arguments(__doc__, 2)))
