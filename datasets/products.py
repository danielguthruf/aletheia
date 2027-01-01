"""The space telescope images behind the training data: list, download and read them.

products.csv has one row per image, tiles.csv one per 512 px tile. All manual choices are in these tables."""

import csv
import gzip
import hashlib
import shutil
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, get_type_hints

import numpy as np
from astropy.io import fits
from scipy import ndimage

HERE = Path(__file__).parent
GOOD_FLAGS = 1 << 4 | 1 << 6 | 1 << 18 | 1 << 23 | 1 << 24  # Euclid flags of usable px


@dataclass(frozen=True)
class Product:
    product: str
    field: str  # patch of sky
    url: str  # may end with "#bytes=a-b,c-d": only these bytes of the file
    size: int  # bytes
    sha256: str  # empty if the original file was not kept
    url2: str  # weight or flag map, if separate
    size2: int
    sha2562: str
    bin: int  # image px per tile px, along each axis
    scale: float  # "/px of a tile
    fwhm: float  # ", star width of the telescope
    to_ujy: float  # microjansky per unit
    gain: float  # makes noisy images fainter, for similar noise in all tiles
    pedestal: float  # microjansky per px of a tile
    rim: int  # px of a tile left out along the edges of the data
    limit: float  # image unit: no data above
    burnt: float  # image unit: stars are saturated from here on
    floor: float  # weight unit: no data below; 0: the weight gives the noise
    rays: int  # 1: has cosmic rays
    share: float  # how often Sharpen draws its scenes; 0: not used
    calm: int  # 1: used for Calm
    licence: str
    credit: str


@dataclass(frozen=True)
class Tile:
    product: str
    y: int  # px of a tile, from the image's corner
    x: int
    noise: float  # microjansky per px times gain, before cleaning
    structure: float  # amount of structure, 0: empty sky
    state: str  # good; flawed: not for Calm at full resolution; out: only as surroundings of others
    trails: str  # satellite trails as angle:offset, see tiles.near_lines
    lines: str  # other straight lines


def arguments(usage: str | None, least: int) -> list[str]:
    """The command line arguments; exits with the usage if there are too few."""
    given = sys.argv[1:]
    if len(given) < least or any(a.startswith("-") for a in given):
        sys.exit(usage)
    return given


def rows[T](path: Path, kind: Callable[..., T]) -> list[T]:
    types = get_type_hints(kind)
    with open(path, newline="") as f:
        return [kind(**{k: types[k](v) for k, v in r.items()}) for r in csv.DictReader(f)]


def made(tiles: Path) -> list[Product]:
    """The products whose tiles exist: a trial needs only a few."""
    products = rows(HERE / "products.csv", Product)
    there = [p for p in products if (tiles / p.product / "star.npy").exists()]
    print(f"{tiles} has the tiles of {len(there)} of {len(products)} products")
    if not there:
        sys.exit("nothing to do: tiles.py makes them")
    return there


def tiles_of(products: list[Product]) -> dict[str, list[Tile]]:
    out: dict[str, list[Tile]] = {p.product: [] for p in products}
    for t in rows(HERE / "tiles.csv", Tile):
        if t.product in out:
            out[t.product].append(t)
    return out


def download(url: str, size: int, sha256: str, to: Path) -> Path:
    """Download a file, or the given byte ranges of it. Resumes if interrupted."""
    if to.exists():
        return to
    url, _, parts = url.partition("#bytes=")
    spans = [tuple(map(int, p.split("-"))) for p in parts.split(",")] if parts else [(0, size - 1)]
    part = to.with_name(to.name + ".part")
    with open(part, "ab") as f:
        end = 0  # bytes of the spans so far
        for a, b in spans:
            end += b - a + 1
            if (missing := end - f.tell()) > 0:  # the rest of the span: an earlier run may have fetched its start
                request = urllib.request.Request(url, headers={"Range": f"bytes={b + 1 - missing}-{b}"})
                with urllib.request.urlopen(request, timeout=300) as r:
                    if r.status != 206:
                        raise OSError(f"{url}: the archive did not send the part asked for")
                    shutil.copyfileobj(r, f, 1 << 20)
                if f.tell() < end:
                    raise OSError(f"{url}: the connection ended early, the next run goes on from there")
    with open(part, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest() if sha256 else ""
        f.seek(0)
        zipped = f.read(2) == b"\x1f\x8b"
    if part.stat().st_size != size or found != sha256:
        raise OSError(f"{part}: not the file that the table names. Delete it to try again, or the archive changed it")
    if zipped:
        with gzip.open(part) as f, open(to.with_name(to.name + ".tmp"), "wb") as out:
            shutil.copyfileobj(f, out, 1 << 24)
        part.unlink()
        part = to.with_name(to.name + ".tmp")
    return part.rename(to)


def fetch(p: Product, folder: Path) -> list[Path]:
    files = [(p.url, p.size, p.sha256), (p.url2, p.size2, p.sha2562)]
    return [download(*f, folder / f"{p.product}.{i}.fits") for i, f in enumerate(files) if f[0]]


class Raw(NamedTuple):
    """An image as in the archive, memory-mapped."""

    image: np.ndarray
    second: np.ndarray | None  # weights or flags
    burnt: np.ndarray | None  # px that a burnt-out star affects
    seconds: float


class Cut(NamedTuple):
    """A square of an image, in px of a tile."""

    light: np.ndarray  # microjansky per px
    good: np.ndarray
    weight: np.ndarray | None
    burnt: np.ndarray


def plane(path: Path, hdu: fits.PrimaryHDU | fits.ImageHDU) -> np.ndarray:
    """The px of an HDU, memory-mapped. Some mosaics were fetched only in part, so NAXIS2 can be too large."""
    width, height = hdu.header["NAXIS1"], hdu.header["NAXIS2"]
    px = np.memmap(path, {-32: ">f4", 32: ">i4"}[hdu.header["BITPIX"]], "r", hdu.fileinfo()["datLoc"])
    height = min(height, len(px) // width)
    return px[: width * height].reshape(height, width)


def reach(image: np.ndarray, level: float) -> np.ndarray:
    """Px affected by saturated stars: the larger the spot, the farther."""
    spots, _ = ndimage.label(ndimage.binary_dilation(np.nan_to_num(image) >= level, iterations=2))
    out = np.zeros(image.shape, bool)
    for i, (rows, columns) in enumerate(ndimage.find_objects(spots), 1):
        r = int(3 * np.sqrt(np.count_nonzero(spots[rows, columns] == i)) + 6)
        box = np.s_[max(0, rows.start - r) : rows.stop + r, max(0, columns.start - r) : columns.stop + r]
        out[box] |= ndimage.distance_transform_edt(spots[box] != i) <= r
    return out


def read(p: Product, paths: list[Path]) -> Raw:
    with fits.open(paths[0]) as f:
        hdu = next(h for h in f if h.header["NAXIS"] == 2)
        image = plane(paths[0], hdu)
        seconds = hdu.header.get("EXPTIME", f[0].header.get("EXPTIME")) or 1
        second = plane(paths[0], f["WHT"]) if not p.url2 and "WHT" in f else None
    if p.url2:
        with fits.open(paths[1]) as f:
            second = plane(paths[1], next(h for h in f if h.header["NAXIS"] == 2))
    return Raw(image, second, reach(image, p.burnt) if np.isfinite(p.burnt) else None, float(seconds))


def disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return y * y + x * x <= r * r


def around(image: np.ndarray) -> np.ndarray:
    """Mean of the 8 px around each px."""
    return (ndimage.uniform_filter(image, 3) * 9 - image) / 8


def cosmic_rays(image: np.ndarray, seconds: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Px far brighter than the 8 around them, unlike any star, and dead ones. `seconds`: exposure per px."""
    middle, usual = ndimage.median_filter(image, 3), np.median(seconds[good])
    over = image - middle
    sky = 1.4826 * np.median(np.abs(over[good] * np.sqrt(seconds[good] / usual)))
    z = over / np.sqrt(sky * sky * usual / seconds + np.maximum(middle, 0) / seconds)
    hot = good & (z > 6) & (image > 4 * np.maximum(around(image), 0))
    return ndimage.binary_dilation(hot, disk(2)) | ndimage.binary_dilation(good & (z < -6), disk(1))


def cut(raw: Raw, p: Product, y: int, x: int, n: int) -> Cut:
    """The n x n px from (y, x) on; outside the image is no data."""
    k, r = p.bin, p.rim + 12 if p.floor else p.rim
    y, x, n = y - r, x - r, n + 2 * r
    height, width = (s // k for s in raw.image.shape)
    ya, yb, xa, xb = max(0, y), min(height, y + n), max(0, x), min(width, x + n)
    native = np.s_[ya * k : yb * k, xa * k : xb * k]
    blocks = lambda a: a.reshape(yb - ya, k, xb - xa, k)
    whole = lambda a: np.pad(a, ((ya - y, y + n - yb), (xa - x, x + n - xb)))
    image = np.asarray(raw.image[native], np.float32)
    good = np.isfinite(image) & (image != 0) & (np.abs(image) <= p.limit)
    burnt = np.zeros_like(good) if raw.burnt is None else raw.burnt[native]
    good &= ~burnt
    weight = None
    if raw.second is not None and raw.second.dtype.kind == "i":
        good &= (raw.second[native] & ~GOOD_FLAGS) == 0
    elif raw.second is not None:
        weight = np.nan_to_num(np.asarray(raw.second[native], np.float32))
        good &= weight > 0
    image, seen = np.where(good, image, 0), good
    if p.rays and good.sum() > 100:
        seconds = np.full_like(image, raw.seconds)
        if weight is not None:  # in older images the weight is the exposure
            exposed = weight if p.floor else weight / np.median(weight[good]) * raw.seconds
            seconds = np.where(good, exposed, seconds)
        good = good & ~cosmic_rays(image, seconds, good)
    light = whole(blocks(image).sum((1, 3), dtype=np.float32) * np.float32(p.to_ujy))
    good, seen = (whole(blocks(a).all((1, 3))) for a in (good, seen))
    if weight is not None:
        weight = whole(blocks(weight).mean((1, 3)))
        good, seen = good & (weight > p.floor), seen & (weight > p.floor)
        weight = None if p.floor else weight
    if p.floor:  # gaps have a bad rim, and no light is good among many bad px, as in a saturated star
        good &= ndimage.binary_erosion(seen, disk(p.rim))
        good &= ndimage.uniform_filter(good.astype(np.float32), 25) >= 0.6
    elif r:  # wide gaps have bad rims, single bad px have none
        gaps = ndimage.binary_opening(~good, np.ones((3, 3), bool))
        good &= ~ndimage.maximum_filter(gaps, 2 * r + 1)
    inner = np.s_[r : n - r, r : n - r]
    burnt = whole(blocks(burnt).any((1, 3)))
    return Cut(light[inner], good[inner], None if weight is None else weight[inner], burnt[inner])
