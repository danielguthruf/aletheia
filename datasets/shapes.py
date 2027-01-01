"""Star shapes computed from the optics of the telescopes in telescopes.csv: shapes.py OUT

Each row is one telescope, drawn at random (Sharpen) or typical of its kind at one pixel scale (Calm), with diffraction
in every colour, seeing, tracking errors and scattered light. Writes sharpen/shapes.npy (n, 121, 121) and calm/stars.npy
(n, 257, 257), fp32, each with a table of star widths. Calm's also get nine real stars, which are downloaded."""

import math
from dataclasses import dataclass
from itertools import pairwise
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from astropy.table import Table
from products import HERE, arguments, rows
from scipy.signal import fftconvolve

from aletheia.nets import fetch

MEASURED = "measured.npz", "2208563855ee5b83f7affe2d445ddf53fb99a48223b87d42dd57602babfd01c7"  # SHA-256
SIZE = {"sharpen": 121, "calm": 257}  # px
FINE = 3  # points per px along each axis
COLOURS = {
    "L": (range(400, 701, 20), 550, math.inf),
    "G": (range(440, 621, 15), 530, 35),
}  # nm; middle, width of filter


@dataclass(frozen=True)
class Telescope:
    net: str
    scale: float  # "/px
    colour: str
    aperture: float  # mm
    hole: float  # diameter of the central obstruction over the aperture
    blades: int  # of a lens; 0: round
    vanes: str  # mm, widths
    cable: float  # mm, width
    angle: float  # degrees, of vanes, blades and cable
    bend: float  # degrees, of the vanes
    points: int  # across the aperture, enough to avoid aliased copies of the star
    defocus: float  # nm rms wavefront error, as all that follow
    astig_y: float
    astig_x: float
    coma_y: float
    coma_x: float
    trefoil_y: float
    trefoil_x: float
    seeing: float  # px, FWHM
    beta: float  # Moffat slope of the seeing
    track: str  # tracking error: none, drift, jitter, jump
    way: float  # px
    heading: float  # rad
    jumped: float  # share of the light after a jump
    scatter: float  # share of the light
    slope: float  # of the scattered light, with distance
    fwhm: float  # px, of the star; for Sharpen only of the seeing


def distance(x: np.ndarray, y: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance of each point from a line through several points."""
    out = np.full(x.shape, np.inf)
    for (x0, y0), (x1, y1) in pairwise(line):
        dx, dy = x1 - x0, y1 - y0
        t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        out = np.minimum(out, np.hypot(x - x0 - t * dx, y - y0 - t * dy))
    return out


def opening(t: Telescope) -> np.ndarray:
    """Transmission of each point of the aperture, 0 to 1."""
    step, radius, turn = t.aperture / t.points, t.aperture / 2, math.radians(t.angle)
    y, x = (np.mgrid[: t.points, : t.points] - (t.points - 1) / 2) * step
    inside = lambda far: np.clip(far / step + 0.5, 0, 1)  # far: mm from the edge
    r = np.hypot(x, y)
    if t.blades:
        side = turn + 2 * math.pi * np.arange(t.blades) / t.blades
        edge = [radius * math.cos(math.pi / t.blades) - x * math.cos(a) - y * math.sin(a) for a in side]
        out = inside(np.min(edge, axis=0))
    else:
        out = inside(radius - r) * (inside(r - t.hole * radius) if t.hole else 1)
    along = np.linspace(t.hole * radius - step, 1.2 * radius, 40 if t.bend else 2)
    bend = math.radians(t.bend) * (along - along[0]) / (along[-1] - along[0])
    widths = [float(w) for w in t.vanes.split()]
    for i, width in enumerate(widths):
        a = turn + 2 * math.pi * i / len(widths) + bend
        out = out * inside(distance(x, y, np.c_[along * np.cos(a), along * np.sin(a)]) - width / 2)
    if t.cable:
        end = radius * np.array([math.cos(turn), math.sin(turn)])
        out = out * inside(distance(x, y, np.array([-end, end])) - t.cable / 2)
    return out


def wave_error(t: Telescope) -> np.ndarray:
    """Wavefront error in nm, from Zernike polynomials."""
    y, x = (np.mgrid[: t.points, : t.points] - (t.points - 1) / 2) / (t.points / 2)
    r, a = np.hypot(x, y), np.arctan2(y, x)
    out = t.defocus * math.sqrt(3) * (2 * r**2 - 1)
    out += math.sqrt(6) * r**2 * (t.astig_y * np.sin(2 * a) + t.astig_x * np.cos(2 * a))
    out += math.sqrt(8) * (3 * r**3 - 2 * r) * (t.coma_y * np.sin(a) + t.coma_x * np.cos(a))
    return out + math.sqrt(8) * r**3 * (t.trefoil_y * np.sin(3 * a) + t.trefoil_x * np.cos(3 * a))


def diffracted(t: Telescope, n: int) -> np.ndarray:
    """The star without seeing, on n x n fine points."""
    light, error, out = opening(t), wave_error(t), np.zeros((n, n))
    at = (np.arange(t.points) - (t.points - 1) / 2) * t.aperture / t.points * 1e-3  # m
    to = (np.arange(n) - n // 2) * t.scale / FINE * math.pi / 180 / 3600  # rad
    colours, middle, width = COLOURS[t.colour]
    for nm in colours:
        turn = np.exp(-2j * np.pi * np.outer(to, at) / (nm * 1e-9))
        star = np.abs(turn @ (light * np.exp(2j * np.pi * error / nm)) @ turn.T) ** 2
        out += math.exp(-0.5 * ((nm - middle) / width) ** 2) * star / star.sum()
    return out


def tracked(t: Telescope, n: int) -> np.ndarray:
    """Path of the star during the exposure, on n x n fine points."""
    way, c, out = t.way * FINE, n // 2, np.zeros((n, n))
    dx, dy = math.cos(t.heading), math.sin(t.heading)
    if t.track == "jitter":
        y, x = np.mgrid[:n, :n] - c
        along, across = (x * dx + y * dy) / max(way / 4, 0.4), (y * dx - x * dy) / max(way / 12, 0.4)
        out = np.exp(-0.5 * (along**2 + across**2))
    elif t.track == "drift":
        s = np.linspace(-way / 2, way / 2, int(way * 4) + 2)
        np.add.at(out, (np.rint(c + s * dy).astype(int), np.rint(c + s * dx).astype(int)), 1)
    else:
        out[c, c] = 1 - t.jumped
        out[round(c + way * dy), round(c + way * dx)] += t.jumped
    return out / out.sum()


def shape(t: Telescope) -> np.ndarray:
    size = SIZE[t.net]
    n = size * FINE
    star = diffracted(t, n)
    if t.seeing:
        y, x = np.mgrid[:n, :n] - n // 2
        air = (1 + (x**2 + y**2) * 4 * (2 ** (1 / t.beta) - 1) / (t.seeing * FINE) ** 2) ** -t.beta
        air /= air.sum()
        air = air if t.track == "none" else fftconvolve(air, tracked(t, n), mode="same")
        star = np.maximum(fftconvolve(star, air, mode="same"), 0)
    star = star.reshape(size, FINE, size, FINE).mean((1, 3))
    y, x = np.mgrid[:size, :size] - size // 2
    scattered = (1 + (x**2 + y**2) / 25) ** (-t.slope / 2)
    star = (1 - t.scatter) * star / star.sum() + t.scatter * scattered / scattered.sum()
    return (star / star.sum()).astype(np.float32)


def write(folder: Path, name: str, shapes: np.ndarray, table: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / f"{name}.npy", shapes)
    Table(table).write(folder / f"{name}.csv", overwrite=True)


def main(out: Path) -> None:
    telescopes, real = rows(HERE / "telescopes.csv", Telescope), np.load(fetch(*MEASURED))
    with Pool(2) as pool:
        sharpen, calm = (np.stack(pool.map(shape, [t for t in telescopes if t.net == net])) for net in SIZE)
    write(out / "sharpen", "shapes", sharpen, [{"fwhm": t.fwhm} for t in telescopes if t.net == "sharpen"])
    table = [{"kind": "computed", "scale": t.scale, "fwhm": t.fwhm} for t in telescopes if t.net == "calm"]
    table += [{"kind": "measured", "scale": s, "fwhm": f} for s, f in zip(real["scale"], real["fwhm"], strict=True)]
    write(out / "calm", "stars", np.concatenate([calm, real["shape"]]), table)


if __name__ == "__main__":
    main(*map(Path, arguments(__doc__, 1)))
