"""The sharpening net: a NAFNet U-Net (Chen et al. 2022), told the star width now and the one asked for.

Works on w = ALPHA asinh(u / ALPHA) with u = (image - sky) / sigma, and adds a correction to w."""

import math

import torch
import torch.nn.functional as F
from torch import nn

ALPHA = 3.0  # sigma, linear range of the asinh
WINDOW = 256  # px, tile size in training and use
SHARPEST = 0.8  # px, narrowest star width asked for: below, bright stars ring
PLANES = 4  # input: w, clipped px, target FWHM, measured FWHM (0: unknown)


def compress(u: torch.Tensor) -> torch.Tensor:
    return ALPHA * torch.asinh(u / ALPHA)


def expand(w: torch.Tensor) -> torch.Tensor:
    return ALPHA * torch.sinh(w / ALPHA)


class LayerNorm2d(nn.LayerNorm):
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return super().forward(input.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).to(input.dtype)


class Block(nn.Module):
    """The gains come from means over the whole tile, where one bright star affects all others; a `local` block mixes in
    the means over 48 px around."""

    def __init__(self, c: int, local: bool = False):
        super().__init__()
        self.share = nn.Parameter(torch.full((1, c, 1, 1), 0.25)) if local else None
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.wide, self.depth = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.gain, self.mix = nn.Conv2d(c, c, 1), nn.Conv2d(c, c, 1)
        self.wide2, self.mix2 = nn.Conv2d(c, 2 * c, 1), nn.Conv2d(c, c, 1)
        self.beta, self.gamma = (nn.Parameter(torch.zeros(1, c, 1, 1)) for _ in range(2))

    def gains(self, h: torch.Tensor) -> torch.Tensor:
        tile = h.mean((2, 3), keepdim=True)
        if self.share is None:
            return self.gain(tile)
        near = F.avg_pool2d(F.adaptive_avg_pool2d(h, WINDOW // 16), 3, 1, 1, count_include_pad=False)
        return F.interpolate(self.gain(tile + self.share * (near - tile)), size=h.shape[2:], mode="bilinear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.depth(self.wide(self.norm1(x))).chunk(2, 1)
        h = a * b
        x = x + self.mix(h * self.gains(h.float()).to(h.dtype)) * self.beta
        a, b = self.wide2(self.norm2(x)).chunk(2, 1)
        return x + self.mix2(a * b) * self.gamma


class Net(nn.Module):
    """39 M parameters, for tiles of WINDOW px."""

    def __init__(
        self, width: int = 32, enc: tuple[int, ...] = (4, 4, 6, 10), mid: int = 16, dec: tuple[int, ...] = (4, 4, 4, 4)
    ):
        super().__init__()
        self.config = {"width": width, "enc": tuple(enc), "mid": mid, "dec": tuple(dec)}
        self.first, self.last = nn.Conv2d(PLANES, width, 3, padding=1), nn.Conv2d(width, 1, 3, padding=1)
        for p in self.last.parameters():
            nn.init.zeros_(p)
        self.enc, self.down, self.up, self.dec = (nn.ModuleList() for _ in range(4))
        c = width
        for k, n in enumerate(enc):
            self.enc.append(nn.Sequential(*(Block(c, local=k == len(enc) - 1) for _ in range(n))))
            self.down.append(nn.Conv2d(c, 2 * c, 2, stride=2))
            c = 2 * c
        self.mid = nn.Sequential(*(Block(c) for _ in range(mid)))
        for n in dec:
            self.up.append(nn.Sequential(nn.Conv2d(c, 2 * c, 1, bias=False), nn.PixelShuffle(2)))
            c = c // 2
            self.dec.append(nn.Sequential(*(Block(c) for _ in range(n))))

    def forward(self, u: torch.Tensor, clipped: torch.Tensor, t: torch.Tensor, fwhm: torch.Tensor) -> torch.Tensor:
        """u (B, H, W) in sigma; clipped (B, H, W) bool; t, fwhm (B,): star width asked for and measured, px. Returns w.
        First and last layer in fp32: bf16 is ~4 % off for bright stars."""
        w = compress(u.float())
        flat = lambda v: (v.float() / 4)[:, None, None].expand_as(w)
        with torch.autocast(u.device.type, enabled=False):
            h = self.first(torch.stack([w / 4, clipped.float(), flat(t), flat(fwhm)], 1))
        skips = []
        for blocks, down in zip(self.enc, self.down, strict=True):
            h = blocks(h)
            skips.append(h)
            h = down(h)
        h = self.mid(h)
        for up, blocks, skip in zip(self.up, self.dec, reversed(skips), strict=True):
            h = blocks(up(h) + skip)
        with torch.autocast(u.device.type, enabled=False):
            return w + self.last(h.float())[:, 0]


def sky_sigma(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(sky, noise sigma), (B, 1, 1) each, of images (B, H, W). Used in training and inference."""
    b, h, w = y.shape
    d = (y[:, 2:, 2:] - y[:, :-2, :-2])[:, : (h - 2) // 16 * 16, : (w - 2) // 16 * 16]
    blocks = lambda a: a.unfold(1, 16, 16).unfold(2, 16, 16).reshape(b, -1, 256)
    level = blocks(y[:, : d.shape[1], : d.shape[2]]).median(-1).values
    spread = blocks(d).abs().median(-1).values * 1.4826 / math.sqrt(2)
    faint = level <= level.median(1, keepdim=True).values
    spread = torch.where(faint, spread, torch.nan).nanquantile(0.3, 1)
    return level.quantile(0.2, 1)[:, None, None], spread.clamp_min(1e-12)[:, None, None]
