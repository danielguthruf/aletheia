"""Trains Calm: python -m aletheia.calm.train DATA OUT. Goes on where OUT/last.pt stopped."""

from collections.abc import Iterator
from itertools import batched
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from aletheia.calm import load_net
from aletheia.calm.net import Net
from aletheia.calm.pairs import batch, half_stacks, noisier
from aletheia.calm.sim import APERTURE, Batch, Stock, made
from aletheia.nets import half_precision
from aletheia.training import fit, options

SHARES = (0.425, 0.075, 0.25, 0.25)  # of the batches: made, made with giant stars, half stacks, noise added
BAND, COARSE, LIGHT, SIZE = 10, 0.1, 0.042, 0.8  # loss weights, relative to the px loss
BLOCKS = (8, 16, 32)  # px, squares whose mean light is compared
BRIGHTNESS = ((5, 10), (10, 30))  # S/N of the stars whose light and size are compared


def batches(folder: Path, b: int, seed: int, device: str) -> Iterator[Batch]:
    stock, rng = Stock(folder, device), np.random.default_rng(seed)
    real = lambda pairs: (batch(some, rng) for some in batched(pairs, b))
    kinds = (
        made(folder, stock, b, rng, giants=False, workers=4),  # the number of workers changes the batches
        made(folder, stock, b, rng, giants=True, workers=1),
        real(half_stacks(folder, rng, device)),
        real(noisier(folder, rng, device)),
    )
    while True:
        yield next(kinds[rng.choice(len(kinds), p=SHARES)])


def losses(out: torch.Tensor, b: Batch) -> dict[str, torch.Tensor]:
    """Errors in units of each px's noise, and the light and size of faint stars, summed over many to catch a common
    bias."""
    good = b.var > 0
    error = (out - b.target) / b.var.clamp(min=1e-3).sqrt() * good
    px = error.square().sum() / good.sum()
    terms = {"px": px, "band": BAND * band(error, good.float()), "coarse": COARSE * coarse(error, good.float())}
    if not len(b.stars):  # real pairs: mostly the target's noise, so logged apart
        return {f"real {name}": term for name, term in terms.items()}
    light, size = star_errors(out - b.target, b.stars)
    return terms | {"light": LIGHT * light, "size": SIZE * size}


def band(error: torch.Tensor, good: torch.Tensor) -> torch.Tensor:
    """Power of the error at wavelengths of 3 to 8 px."""
    at = torch.arange(-6, 7, device=error.device)
    narrow, wide = (torch.exp(-0.5 * (at / s) ** 2) * (at.abs() <= 4 * s) for s in (0.75, 1.5))
    narrow, wide = narrow / narrow.sum(), wide / wide.sum()
    k = (narrow[:, None] * narrow - wide[:, None] * wide)[None, None]
    power, expected = F.conv2d(error, k, padding=6) ** 2, F.conv2d(good, k**2, padding=6)
    return (power * good).sum() / (expected * good).sum().clamp(min=1e-6)


def coarse(error: torch.Tensor, good: torch.Tensor) -> torch.Tensor:
    def power(size: int) -> torch.Tensor:
        mean, share = F.avg_pool2d(error, size), F.avg_pool2d(good, size)
        use = share > 0.5
        return (mean[use] ** 2 / share[use]).sum() * size**2 / use.sum().clamp(min=1)

    return torch.stack([power(size) for size in BLOCKS]).mean()


def star_errors(error: torch.Tensor, stars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared relative errors of the stars' light and size."""
    patch, y, x, light, light_r2, snr = stars.T
    at = torch.arange(-APERTURE, APERTURE + 1, device=error.device)
    rows, columns = y.round().long()[:, None, None] + at[:, None], x.round().long()[:, None, None] + at
    r2 = (rows - y[:, None, None]) ** 2 + (columns - x[:, None, None]) ** 2
    d = error[patch.long()[:, None, None], 0, rows, columns] * (r2 <= APERTURE**2)
    more, wider = d.sum((1, 2)), (d * r2).sum((1, 2))
    lights = sizes = error.new_zeros(())
    for low, high in BRIGHTNESS:
        s = (snr >= low) & (snr < high)
        if s.sum() >= 5:
            lights = lights + (more[s].sum() / light[s].sum()) ** 2
            sizes = sizes + ((wider - more * light_r2 / light)[s].sum() / light_r2[s].sum()) ** 2
    return lights, sizes


def main() -> None:
    a = options(__doc__, steps=50_000, batch=8, rate=3e-4).parse_args()
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    net = (load_net(a.start, "cuda") if a.start else Net().cuda()).train().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), weight_decay=1e-4, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, a.rate, a.steps, pct_start=0.05)

    def step(b: Batch) -> dict[str, torch.Tensor]:
        with half_precision(b.x.device):
            out = net(b.x.to(memory_format=torch.channels_last), b.noise, b.cond)
        return losses(out.float(), b)

    skies = lambda first: batches(a.data, a.batch, a.seed * 1_000_003 + first, "cuda")
    fit(net, skies, step, opt, schedule, a.steps, a.out, vars(a))


if __name__ == "__main__":
    main()
