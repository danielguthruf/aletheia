"""Star fields and nebulae for training Calm, at the pixel scales of ground telescopes: calm_tiles.py TILES OUT

Writes img.npy (n, 512, 512) fp16, microjansky per px times the product's gain; valid.npy and hard.npy, packed bits;
meta.csv. Holds the tiles, and larger squares of sky on px up to 4 times as large, unless the px are too small for
Calm's windows (most of Hubble and Webb)."""

import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from products import Tile, arguments, made, tiles_of
from scipy import ndimage
from tiles import TILE, paste, shrink

from aletheia.calm.net import SCALES
from aletheia.calm.windows import WIDE
from aletheia.filters import binned

LEVELS = (1, 1.25, 1.5, 2, 3, 4)
FINEST, COARSEST = SCALES[0] * WIDE / TILE, SCALES[1]  # "/px; no training window fits into a tile of finer px


def squares(tiles: list[Tile], side: int) -> list[tuple[int, int, float]]:
    """(y, x, noise per px) of the squares of `side` px that the tiles cover by half or more, most of it good."""
    if side == TILE:
        return [(t.y, t.x, t.noise) for t in tiles if t.state == "good"]
    y, x = (np.array([getattr(t, a) for t in tiles]) for a in "yx")
    out = []
    for a in range(y.min(), y.max() + TILE, side):
        for b in range(x.min(), x.max() + TILE, side):
            high, wide = (np.minimum(v + TILE, c + side) - np.maximum(v, c) for v, c in ((y, a), (x, b)))
            share = np.maximum(high, 0) * np.maximum(wide, 0) / side**2
            kept = share[[t.state != "out" for t in tiles]].sum()
            if share.sum() >= 0.5 and kept >= 0.5 * share.sum():
                out.append((a, b, tiles[share.argmax()].noise))
    return out


def extended(image: np.ndarray, noise: float) -> float:
    """Share of the image with light from gas or a galaxy."""
    x = binned(image, 4)
    return float((ndimage.median_filter(x - np.median(x), 5) >= 5 * noise / 4).mean())


def main(tiles: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    products = [p for p in made(tiles) if p.calm]
    of = tiles_of(products)
    todo = [
        (p, level, *square)
        for level in LEVELS
        for p in products
        if FINEST <= p.scale * level <= COARSEST
        for square in squares(of[p.product], round(TILE * level))
    ]
    if not todo:
        sys.exit(f"nothing for Calm: its windows fit into no tile of the {len(products)} products")
    new = lambda name, kind, width: np.lib.format.open_memmap(out / name, "w+", kind, (len(todo), TILE, width))
    img, *bits = new("img.npy", "f2", TILE), new("valid.npy", "u1", TILE // 8), new("hard.npy", "u1", TILE // 8)
    table = []
    for i, (p, level, y, x, noise) in enumerate(todo):
        side, near = round(TILE * level), of[p.product]
        image, valid, hard = (
            paste(np.load(tiles / p.product / f"{name}.npy", mmap_mode="r"), near, y, x, side, empty)
            for name, empty in (("image", 0), ("valid", 0), ("hard", 1))
        )
        img[i] = shrink(image, TILE)
        hard = shrink(hard, TILE) > 1e-3
        bits[0][i] = np.packbits((shrink(1 - valid, TILE) < 1e-3) & ~hard, axis=-1)
        bits[1][i] = np.packbits(hard, axis=-1)
        gas = extended(img[i].astype(np.float32), noise * level)
        table.append((p.product, p.field, level, p.scale * level, noise * level, p.fwhm, gas))
    names = ("product", "field", "level", "scale", "noise", "fwhm", "extended")
    Table(rows=table, names=names).write(out / "meta.csv", overwrite=True)


if __name__ == "__main__":
    main(*map(Path, arguments(__doc__, 2)))
