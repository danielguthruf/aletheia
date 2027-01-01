"""Trains Sharpen: python -m aletheia.sharpen.train DATA OUT. Goes on where OUT/last.pt stopped."""

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from aletheia.nets import half_precision
from aletheia.sharpen import load_net
from aletheia.sharpen.net import Net, compress, expand
from aletheia.sharpen.sim import Batch, batches
from aletheia.simulation import convolve, frequencies2, gaussian
from aletheia.training import fit, options

# px: tile rim without loss, and squares whose light is compared
RIM, BLOCK = 16, 16
LIGHT, STARS = 0.5, 0.3  # loss weights: light of those squares, stars one by one
EASY = 0.1  # input error below which a tile stops gaining weight
WARM, LOWEST = 2000, 1e-6  # steps until the full learning rate, and the final rate


def huber(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Not L1: that aims at the median, which dims faint stars."""
    return F.huber_loss(a, b, reduction="none")


def losses(w: torch.Tensor, b: Batch) -> dict[str, torch.Tensor]:
    """Error of the net's output w (asinh domain) per px, in the light of squares and around marked stars. Relative to
    the untouched input's error, else the few skies with giants dominate."""
    now, u, target = (a[:, RIM:-RIM, RIM:-RIM] for a in (w, b.u, b.target))
    y0, x0 = torch.randint(BLOCK, (2,)).tolist()
    light = lambda a: compress(F.avg_pool2d(a[:, None, y0:, x0:], BLOCK) * BLOCK)

    def relative(a: torch.Tensor, untouched: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
        error, before = (huber(v, wanted).flatten(1).mean(1) for v in (a, untouched))
        return (error / (before + EASY)).mean()

    return {
        "px": relative(now, compress(u), compress(target)),
        "light": LIGHT * relative(light(expand(now)), light(u), light(target)),
        "stars": STARS * star_error(w, b),
    }


def star_error(w: torch.Tensor, b: Batch) -> torch.Tensor:
    """Every star of a tile counts the same, and every tile too."""
    f2, wanted = frequencies2(w.shape[-1], w.device), compress(b.target)
    near = gaussian(0.7 * b.width[:, None, None], f2)
    around = lambda a: convolve(huber(a, wanted), near)
    each = (b.stars * around(w) / (around(compress(b.u)) + EASY)).sum((1, 2))
    count = b.stars.sum((1, 2))
    return (each / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def main() -> None:
    a = options(__doc__, steps=300_000, batch=10, rate=1.6e-4).parse_args()
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    net = (load_net(a.start, "cuda") if a.start else Net().cuda()).train().to(memory_format=torch.channels_last)
    run = torch.compile(net)
    opt = torch.optim.AdamW(net.parameters(), a.rate, betas=(0.9, 0.99), weight_decay=1e-4, fused=True)
    n = min(WARM, a.steps // 5) or 1
    warm, fall = LinearLR(opt, 1 / n, total_iters=n - 1), CosineAnnealingLR(opt, a.steps - n, LOWEST)
    schedule = SequentialLR(opt, [warm, fall], [n])

    def step(b: Batch) -> dict[str, torch.Tensor]:
        with half_precision(b.u.device):
            w = run(b.u, b.clipped, b.t, b.fwhm)
        return losses(w, b)

    skies = lambda first: batches(a.data, a.batch, a.seed * 1_000_003 + first, "cuda")
    fit(net, skies, step, opt, schedule, a.steps, a.out, vars(a))


if __name__ == "__main__":
    main()
