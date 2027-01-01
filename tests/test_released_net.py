"""The released weights on the CPU. Skipped if they are missing."""

import numpy as np
import pytest
from calm import stars
from scipy.ndimage import maximum_filter
from skies import SKY, kernel, lattice, paint, stamps

from aletheia import calm, nets, sharpen


def released(tool) -> pytest.MarkDecorator:
    there = (nets.CACHE / tool.WEIGHTS[0]).exists()
    return pytest.mark.skipif(not there, reason=f"no {tool.WEIGHTS[0]}: run the command once")


@released(sharpen)
def test_sharpened_stars_are_narrow_and_keep_their_light_and_place():
    rng, v = np.random.default_rng(1), np.arange(24, 240, 28)
    at = lattice(v) + rng.uniform(-3, 3, (len(v) ** 2, 2))
    flux = 10 ** rng.uniform(2, 3.5, len(at)) / kernel(3.0).max()
    y = (200 + paint(at, flux, 3.0, size=256) + rng.normal(0, 1, (256, 256))).astype(np.float32)
    y[:6] = 0
    out = sharpen.sharpen_image(y, net=sharpen.load_net(device="cpu"))

    assert (out[:6] == 0).all()
    peaks = np.argwhere((out == maximum_filter(out, 5)) & (out > 208))
    away = np.hypot(*(peaks[:, None] - at).transpose(2, 0, 1)).min(1)
    assert len(peaks) == len(at) and away.max() < 1
    before, after = (a[tuple(peaks.T)] - 200 for a in (y, out))
    assert np.median(after / before) > 4
    disc = np.hypot(*np.mgrid[-6:7, -6:7]) <= 6
    kept = (stamps(out, at, 6) - SKY)[:, disc].sum(-1) / flux
    assert np.median(kept) == pytest.approx(1, abs=0.03) and np.abs(kept - 1)[flux > 3e3].max() < 0.1


@released(calm)
def test_calm_finds_the_sky_under_the_noise():
    sky, part = stars(1, gas=60 * np.exp(-np.arange(1024) / 200)), np.s_[:384, :384]
    out = calm.calm_image(sky.y[part], 1.0, net=calm.load_net(device="cpu"), fine=1.0, saturation=2000.0)
    miss = ((out - sky.perfect[part]) / sky.noise[part])[24:-24, 24:-24]
    assert miss.std() < 0.15  # .132 at the release
    assert abs(miss.mean()) < 0.01
