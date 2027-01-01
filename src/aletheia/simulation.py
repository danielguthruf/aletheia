"""Helpers for the simulators of both nets."""

import math

import torch
import torch.nn.functional as F

Number = torch.Tensor | float  # one for all images, or one each as (n, 1, 1)


def convolve(a: torch.Tensor, spectra: torch.Tensor) -> torch.Tensor:
    """Periodic convolution of the images a with kernels given as rfft2 spectra."""
    return torch.fft.irfft2(torch.fft.rfft2(a) * spectra, s=a.shape[-2:])


def frequencies2(n: int, device: torch.device | str) -> torch.Tensor:
    """(n, n // 2 + 1): squared frequencies of an rfft2 of n x n px, in (cycles per px)^2."""
    return torch.fft.fftfreq(n, device=device)[:, None] ** 2 + torch.fft.rfftfreq(n, device=device) ** 2


def offsets(n: int, device: torch.device | str) -> torch.Tensor:
    """0, 1, 2 ... -2, -1: distance of the px of a periodic row from the first one, where the star is."""
    return torch.fft.fftfreq(n, 1 / n, device=device)


def gaussian(sigma: Number, f2: torch.Tensor) -> torch.Tensor:
    """Spectrum of a Gaussian of flux 1 and `sigma` px, at the squared frequencies f2."""
    return torch.exp(-2 * (math.pi * sigma) ** 2 * f2)


def falling(x: torch.Tensor, start: float, width: float) -> torch.Tensor:
    """1 up to `start`, then a smooth fall to 0 over `width`."""
    return torch.cos(((x - start) / width).clamp(0, 1) * math.pi / 2) ** 2


def unit(k: torch.Tensor) -> torch.Tensor:
    """Scale the images (B, H, W) to a sum of 1."""
    return k / k.sum((-2, -1), keepdim=True)


def centred(k: torch.Tensor, canvas: int, reach: int) -> torch.Tensor:
    """Star shapes out to `reach` px on an empty canvas, centred on px (0, 0)."""
    cut = slice(k.shape[-1] // 2 - reach, k.shape[-1] // 2 + reach + 1)
    return F.pad(k[:, cut, cut], (0, canvas - 2 * reach - 1) * 2).roll((-reach, -reach), (1, 2))


def moffat(
    y: torch.Tensor, x: torch.Tensor, fwhm: Number, beta: Number, q: Number = 1.0, angle: Number = 0.0
) -> torch.Tensor:
    """Moffat stars of flux 1 at the distances y and x from their centre, with axis ratio q."""
    c, s = torch.cos(torch.as_tensor(angle)), torch.sin(torch.as_tensor(angle))
    r2 = (c * x + s * y) ** 2 * q + (c * y - s * x) ** 2 / q
    return unit((1 + 4 * r2 / fwhm**2 * (2 ** (1 / beta) - 1)) ** -beta)
