"""Windows of space telescope images for training Calm (datasets/calm_tiles.py), cut on the CPU."""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from astropy.table import Table
from scipy import ndimage
from torch.utils.data import IterableDataset, get_worker_info

from aletheia.calm.net import SCALES

P, RIM = 256, 56  # px of a training patch, and the rim for blur and rotation
WIDE, TILE = P + 2 * RIM, 512  # px of a window, of a stored tile
FINE, FINE_SHARE = 0.5, 0.12  # "/px, and the share of windows below it
EXTENDED, OFTEN = 0.25, 2.5  # tiles with this share of nebula or galaxy are drawn this much more often
GROW, MASKED = 2, 0.3  # px around missing data that are ignored, and their maximum share
DEPTH = (0.02, 0.1)  # noise of the tile itself relative to the simulated noise
SHAPES = {"moffat": 0.3, "measured": 0.35, "computed": 0.35}  # shares


class Window(NamedTuple):
    image: np.ndarray  # (n, WIDE, WIDE), noise units
    valid: np.ndarray  # share of each px that holds data
    scale: np.ndarray  # "/px
    own: np.ndarray  # px, star width of the tile itself
    shape: np.ndarray  # index of the star shape, -1 for a Moffat


class Tiles:
    """Images of space telescopes, sorted by pixel scale."""

    def __init__(self, folder: Path):
        table = Table.read(folder / "meta.csv")
        self.at = np.argsort(table["scale"], kind="stable")
        self.scale, self.noise, self.fwhm, extended = (
            np.asarray(table[name][self.at]) for name in ("scale", "noise", "fwhm", "extended")
        )
        fields, field = np.unique(table["field"][self.at], return_inverse=True)
        many = np.bincount(field, minlength=len(fields))[field]
        self.weight = np.where(extended >= EXTENDED, 1, 1 / OFTEN) / np.sqrt(many)  # else a few large fields dominate
        self.image, self.valid, self.hard = (
            np.load(folder / f"{k}.npy", mmap_mode="r") for k in ("img", "valid", "hard")
        )
        self.shapes = Table.read(folder / "stars.csv")


def pick_shape(shapes: Table, scale: float, rng: np.random.Generator, bright: bool) -> int:
    """Index of a measured star shape within a factor of 2 in scale, or of the computed one of the nearest scale; -1 for
    a Moffat. `bright`: no Moffat, and measured shapes of any scale."""
    if bright:
        kind = "computed" if rng.random() < 0.5 else "measured"
    else:
        kind = str(rng.choice(list(SHAPES), p=list(SHAPES.values())))
    if kind == "moffat":
        return -1
    off, computed = np.abs(np.log(shapes["scale"] / scale)), shapes["kind"] == "computed"
    fits = ~computed & (bright | (off <= math.log(2)))
    if kind == "computed" or not fits.any():
        fits = computed & (off == off[computed].min())
    return int(rng.choice(np.flatnonzero(fits)))


def cut(tiles: Tiles, rng: np.random.Generator) -> tuple[float, int, tuple[slice, slice], np.ndarray, np.ndarray]:
    """(pixel scale, tile, window, px without data, valid px) of a random window with enough data."""
    unpack = lambda a, y, x, w: np.unpackbits(a[y : y + w], axis=-1)[:, x : x + w].astype(bool)
    for _ in range(10_000):
        lo, hi = (SCALES[0], FINE) if rng.random() < FINE_SHARE else (FINE, SCALES[1])
        scale = math.exp(rng.uniform(math.log(lo), math.log(hi)))
        first, last = np.searchsorted(tiles.scale, scale * WIDE / TILE), np.searchsorted(tiles.scale, scale, "right")
        if last <= first:
            continue
        weight = tiles.weight[first:last]
        j = int(first + rng.choice(last - first, p=weight / weight.sum()))
        zoom = scale / tiles.scale[j]
        w, rim, grow = math.ceil(WIDE * zoom), round(RIM * zoom), math.ceil(GROW * zoom)
        for _ in range(10):
            y, x = (int(v) for v in rng.integers(0, TILE - w + 1, 2))
            hard = unpack(tiles.hard[tiles.at[j]], y, x, w)
            if hard.mean() > 0.01:
                continue
            valid = unpack(tiles.valid[tiles.at[j]], y, x, w)
            sure = ndimage.minimum_filter(valid[rim : w - rim, rim : w - rim], 2 * grow + 1, mode="constant", cval=1)
            if 1 - sure.mean() <= MASKED:
                return scale, j, np.s_[y : y + w, x : x + w], hard, valid
    raise RuntimeError("no window with enough data in 10,000 tries: Calm needs more tiles")


def draw_windows(tiles: Tiles, n: int, rng: np.random.Generator, bright: bool) -> Window:
    """n random windows, resampled to their pixel scale. px without data take the nearest value."""
    rows = []
    for _ in range(n):
        scale, j, at, hard, valid = cut(tiles, rng)
        image = np.asarray(tiles.image[tiles.at[j]][at], np.float32)
        if hard.any():
            image = image[tuple(ndimage.distance_transform_edt(hard, return_distances=False, return_indices=True))]
        pair = torch.from_numpy(np.stack([image, valid.astype(np.float32)]))[None]
        pair = F.interpolate(pair, size=(WIDE, WIDE), mode="bilinear", antialias=True)[0].numpy()
        depth = 10 ** rng.uniform(*np.log10(DEPTH)) * scale / tiles.scale[j] / tiles.noise[j]
        rows.append((pair[0] * np.float32(depth), pair[1], scale, tiles.fwhm[j] / scale))
    image, valid, scale, own = (np.array(v) for v in zip(*rows, strict=True))
    shape = np.array([pick_shape(tiles.shapes, s, rng, bright) for s in scale])
    return Window(image, valid, scale, own, shape)


class Stream(IterableDataset):
    """Endless sets of n random windows."""

    def __init__(self, folder: Path, n: int, bright: bool, seed: int):
        self.folder, self.n, self.bright, self.seed = folder, n, bright, seed

    def __iter__(self) -> Iterator[Window]:
        worker = get_worker_info()
        rng, tiles = np.random.default_rng([self.seed, self.bright, worker.id if worker else 0]), Tiles(self.folder)
        while True:
            yield draw_windows(tiles, self.n, rng, self.bright)
