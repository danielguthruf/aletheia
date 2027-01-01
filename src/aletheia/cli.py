"""aletheia sharpen IN.fits OUT.fits, aletheia calm IN.fits OUT.fits"""

import argparse
import logging
import os
import re
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

from aletheia import files

log = logging.getLogger("aletheia")
VERSION = version("aletheia-astro")


def sharpen(a: argparse.Namespace, image: np.ndarray, header: fits.Header) -> np.ndarray:
    from aletheia.sharpen import load_net, sharpen_image

    if "HEADROOM" in header:
        log.warning("this image has been sharpened before")
    if re.search(r"aletheia \S+ calm", str(header.get("HISTORY", ""))):
        log.warning("Calm has been at this image: sharpen first, then calm, or left-over noise becomes false stars")
    sharp = sharpen_image(image, sharpness=a.sharpness, fwhm=a.fwhm, net=load_net(a.net, a.device), quick=a.quick)
    header.remove("SATURATE", ignore_missing=True)
    header["HEADROOM"] = (a.headroom * float(header.get("HEADROOM", 1)), "the image was divided by this")
    top = np.nanmax(image, (-2, -1), keepdims=True)
    most = a.headroom * top
    if cut := ndimage.label((sharp > most).reshape(-1, *image.shape[-2:]).any(0))[1]:
        log.warning("star peaks cut: %d; --headroom %d keeps them", cut, np.ceil(np.nanmax(sharp / top)))
    return np.minimum(sharp, most) / a.headroom


def calm(a: argparse.Namespace, image: np.ndarray, header: fits.Header) -> np.ndarray:
    from aletheia.calm import calm_image, load_net
    from aletheia.calm.measure import pixel_scale

    if not (scale := a.scale or pixel_scale(header)):
        raise ValueError(
            "the header does not tell the pixel scale: give it with --scale, in arcseconds per px. It is 206 times the "
            "size of a px in micrometres over the focal length in mm"
        )
    others = [files.read(p)[0] for p in a.others]
    net = load_net(a.net, a.device)
    strengths = {"fine": a.fine, "coarse": a.coarse, "colour": a.colour}
    return calm_image(image, scale, fwhm=a.fwhm, saturation=a.saturation, others=others, net=net, **strengths)


def between(low: float, high: float) -> Callable[[str], float]:
    def number(text: str) -> float:
        if not low <= float(text) <= high:
            raise argparse.ArgumentTypeError(f"{text} is not {low:g} to {high:g}")
        return float(text)

    return number


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="aletheia", description="Sharpen and denoise linear astrophotos.")
    ap.add_argument("--version", action="version", version=f"aletheia {VERSION}")
    tools = ap.add_subparsers(required=True, metavar="TOOL")

    def tool(run, about: str) -> argparse.ArgumentParser:
        p = tools.add_parser(run.__name__, help=about, description=about, allow_abbrev=False)
        p.set_defaults(run=run)
        p.add_argument("image", metavar="IN.fits", type=Path, help="a stacked, linear FITS image, mono or RGB")
        p.add_argument("out", metavar="OUT.fits", type=Path, help="a new file: an existing one is never overwritten")
        p.add_argument("--net", type=Path, help="a weights file to use instead of the released one")
        p.add_argument("--device", choices=("cuda", "cpu"), help="cpu runs without an NVIDIA card, but slowly")
        width = "star width (FWHM of a Moffat fit) in px, instead of measuring it"
        p.add_argument("--fwhm", type=between(0.5, 50), help=width)
        return p

    p = tool(sharpen, "narrower, round stars and finer detail; the noise stays")
    about = "new star width as a share of the old one, but at least .8 px: smaller is sharper, trained down to .22"
    p.add_argument("--sharpness", type=between(0.05, 1), default=0.28, help=f"{about} (default: %(default)s)")
    about = "divides the result, so that star peaks fit (default: %(default)g)"
    p.add_argument("--headroom", type=between(1, 1000), default=4.0, help=about)
    about = "three to four times as fast, with up to a tenth more error: to try things out"
    p.add_argument("--quick", action="store_true", help=about)
    p = tool(calm, "less noise; stars and structures stay")
    for kind, default in ("fine", 0.9), ("coarse", 1.0), ("colour", 1.0):
        about = f"{kind} noise taken out, 0 to 1 (default: %(default)g)"
        p.add_argument(f"--{kind}", type=between(0, 1), default=default, help=about)
    about = "other stacks of the same field, registered to it; goes last"
    p.add_argument("--with", dest="others", type=Path, nargs="+", default=[], help=about)
    p.add_argument("--scale", type=between(0.01, 100), help="arcseconds per px, instead of the header's")
    p.add_argument("--saturation", type=float, help="level at which stars are burnt out, instead of finding it")
    return ap


def main() -> None:
    ap = parser()
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for path in filter(None, (a.image, a.net, *getattr(a, "others", ()))):
        if not path.is_file():
            ap.error(f"no file {path}")
    if a.out.exists():
        ap.error(f"{a.out} exists: give the new file another name")
    if not a.out.name.lower().removesuffix(".gz").endswith((".fits", ".fit", ".fts")):
        ap.error(f"{a.out.name}: the result is a FITS file, so its name has to end with .fits")
    if not (a.out.parent.is_dir() and os.access(a.out.parent, os.W_OK)):
        ap.error(f"no folder {a.out.parent} to write to")
    try:
        from aletheia.nets import reuse_memory  # PyTorch takes seconds to load

        reuse_memory()
        image, header = files.read(a.image)
        out = a.run(a, image, header)
        # the command without folders
        typed = [re.sub(r"^(--\w+=)?.*[/\\]", r"\1", word) for word in sys.argv[1:]]
        header["HISTORY"] = re.sub("[^ -~]", "?", " ".join(["aletheia", VERSION, *typed]))  # ASCII only in FITS
        files.write(a.out, out, header)
    except KeyboardInterrupt:
        sys.exit("aletheia: stopped, nothing written")
    except (OSError, ValueError, RuntimeError, MemoryError) as e:
        if sys.flags.dev_mode:  # python -X dev: show the traceback
            raise
        sys.exit(f"aletheia: {e}")
