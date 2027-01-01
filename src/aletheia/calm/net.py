"""The denoising net: a U-Net for images in noise units over a smooth background."""

from itertools import chain, pairwise

import torch
import torch.nn.functional as F
from torch import nn

SCALES = 0.35, 3.0  # "/px, range in training
STRETCH = 2.0  # noise units, linear range of the input asinh(x / STRETCH)
BOX = 128  # px
DEEP = 5  # noise units, how far the background may lie above the smoothed light
# px: star width told to the net, and the Gaussian width of such stars. Not `measure.AS_MOFFAT`: TOLD adds star shape
# and seeing in quadrature, which is wider than a Moffat fit below 2 px
TOLD = 1.4, 1.7, 2.0, 2.4, 2.9, 3.5, 4.2, 5.0, 6.0, 7.5
GAUSS = 1.61, 1.69, 2.21, 2.65, 3.21, 3.87, 4.64, 5.62, 6.66, 7.84


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.SiLU(), nn.Conv2d(c_out, c_out, 3, padding=1), nn.SiLU()
    )


class Broad(nn.Module):
    """Extends the reach of the net from 48 to 120 px. Reflect padding, as zeros would teach it the edge of the training
    patch."""

    def __init__(self, c: int):
        super().__init__()
        w = c // 2
        convs = [(nn.Conv2d(a, w, 3, padding=1, padding_mode="reflect"), nn.SiLU()) for a in (c + 1, w, w, w)]
        self.body = nn.Sequential(*chain(*convs))
        self.out = nn.Conv2d(w, c, 1)
        for p in self.out.parameters():
            nn.init.zeros_(p)

    def forward(self, h: torch.Tensor, light: torch.Tensor) -> torch.Tensor:
        a = self.body(torch.cat([F.avg_pool2d(h, 2), 32 * F.avg_pool2d(light, 16)], 1))
        return h + F.interpolate(self.out(a), scale_factor=2, mode="bilinear", align_corners=False)


class Net(nn.Module):
    """17 M parameters. The condition scales and shifts the features after each block (FiLM)."""

    def __init__(self, widths: tuple[int, ...] = (80, 160, 320, 640)):
        super().__init__()
        self.config = {"widths": tuple(widths)}
        self.down = nn.ModuleList(conv_block(a, b) for a, b in pairwise((2, *widths)))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in pairwise(widths))
        self.dec = nn.ModuleList(conv_block(2 * w, w) for w in widths[:-1])
        self.out = nn.Conv2d(widths[0], 1, 1)
        self.film_sizes = [2 * w for w in (*widths, *widths[-2::-1])]
        self.film = nn.Sequential(nn.Linear(2, 128), nn.SiLU(), nn.Linear(128, sum(self.film_sizes)))
        for p in self.film[-1].parameters():
            nn.init.zeros_(p)
        self.broad = Broad(widths[-1])

    def forward(self, x: torch.Tensor, noise: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """x: image over its background, noise: `noise_map`, both (B, 1, H, W); cond: `condition`."""
        film = iter(self.film(cond).split(self.film_sizes, 1))

        def adapt(h: torch.Tensor) -> torch.Tensor:
            a, b = next(film)[..., None, None].chunk(2, 1)
            return h * (1 + a) + b

        light = torch.asinh(x / STRETCH)
        first, *rest = self.down[0].children()
        with torch.autocast(x.device.type, enabled=False):  # half precision is up to 3 % off for bright px
            h = first(torch.cat([light, noise], 1).float())
        skips = [adapt(nn.Sequential(*rest)(h))]
        for block in self.down[1:]:
            skips.append(adapt(block(F.max_pool2d(skips[-1], 2))))
        h = self.broad(skips.pop(), light)
        for up, dec, skip in zip(reversed(self.up), reversed(self.dec), reversed(skips), strict=True):
            h = adapt(dec(torch.cat([up(h), skip], 1)))
        return x + self.out(h)


def condition(scale: torch.Tensor, fwhm: torch.Tensor) -> torch.Tensor:
    """(B, 2) from the pixel scale ("/px) and the stars' Moffat FWHM (px)."""
    return torch.stack([torch.log2(scale), torch.log2(fwhm / 3)], -1)


def noise_map(x: torch.Tensor, background: torch.Tensor, sky: torch.Tensor) -> torch.Tensor:
    """Noise of each px relative to the sky, estimated from the image: sqrt(light / sky)."""
    light = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    return torch.sqrt(torch.clamp(sky + background + light, min=0.05 * sky) / sky)


def background(y: torch.Tensor) -> torch.Tensor:
    """Smooth background of (B, 1, H, W) in noise units; H and W are multiples of BOX, at least two boxes.

    A plane per box, fitted without stars. Limited to DEEP above the smoothed light: far below the background, as in
    small dark clouds, the net leaves noise."""
    cells = lambda a: a.unflatten(2, (-1, BOX)).unflatten(4, (-1, BOX)).transpose(3, 4).flatten(-2)
    total = lambda a: cells(a).sum(-1)
    first = surface(cells(y).median(-1).values)
    keep = (F.max_pool2d((y - first > 3).float(), 7, stride=1, padding=3) == 0).to(y.dtype)
    at = lambda n: (torch.arange(n, device=y.device) % BOX - (BOX - 1) / 2).to(y.dtype)  # px from the box centre
    terms = torch.ones_like(y), at(y.shape[2])[:, None].expand_as(y), at(y.shape[3]).expand_as(y)
    a = torch.stack([torch.stack([total(p * q * keep) for q in terms], -1) for p in terms], -2)
    b = torch.stack([total(y * p * keep) for p in terms], -1)
    enough = a[..., 0, 0] >= BOX**2 / 4
    a = torch.where(enough[..., None, None], a, torch.eye(3, device=y.device, dtype=y.dtype))
    centre = torch.linalg.solve(a, b[..., None])[..., 0, 0]
    ground = surface(torch.where(enough, centre, F.avg_pool2d(first, BOX)))
    low, kept = y * keep + 0.001 * ground, keep + 0.001  # without stars, which would lift it in a square
    for size in ((17, 1), (1, 17)) * 2:
        low, kept = (F.avg_pool2d(q, size, 1, (size[0] // 2, size[1] // 2)) for q in (low, kept))
    return torch.minimum(ground, low / kept + DEEP)


def surface(m: torch.Tensor) -> torch.Tensor:
    """Box values to a smooth background, without outliers."""
    middle = extend(m).unfold(2, 3, 1).unfold(3, 3, 1).flatten(-2).median(-1).values
    m = torch.where((m - middle).abs() > 0.5, middle, m)
    k = torch.tensor([0.25, 0.5, 0.25], device=m.device, dtype=m.dtype)
    m = F.conv2d(extend(m), (k[:, None] * k)[None, None])
    up = F.interpolate(extend(extend(m)), scale_factor=BOX, mode="bilinear", align_corners=False)
    up = F.avg_pool2d(F.avg_pool2d(up, (BOX + 1, 1), stride=1), (1, BOX + 1), stride=1)  # 15x faster than in 2D
    rim = 3 * BOX // 2
    return up[..., rim:-rim, rim:-rim]


def extend(m: torch.Tensor) -> torch.Tensor:
    """One more cell on every side, extrapolated linearly."""
    m = torch.cat([2 * m[..., :1, :] - m[..., 1:2, :], m, 2 * m[..., -1:, :] - m[..., -2:-1, :]], -2)
    return torch.cat([2 * m[..., :1] - m[..., 1:2], m, 2 * m[..., -1:] - m[..., -2:-1]], -1)
