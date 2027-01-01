"""Sharpen on simulated images with known truth, with stand-ins for the net."""

import math

import numpy as np
import pytest
import torch
from scipy import ndimage
from scipy.spatial import KDTree
from skies import kernel, lattice, paint

from aletheia.files import clip_level
from aletheia.filters import blur, mad, noise_sigma
from aletheia.sharpen import colour, passes, sharpen_image
from aletheia.sharpen.measure import (
    lonely_stars,
    moffat_fwhm,
    star_centres,
    star_shape,
    star_widths,
)
from aletheia.sharpen.net import SHARPEST, compress, sky_sigma
from aletheia.sharpen.passes import among_copies, look_alikes, on_image


class Same(torch.nn.Linear):
    def forward(self, u, *_):
        return compress(u)


def white(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=shape)


def star_field(
    n: int = 384, fwhm: float = 3.0, off=(0.0, 0.0), lens=((0, 0), (0, 0)), seed: int = 0, brightest: float = 3.6
) -> np.ndarray:
    """Isolated stars at 300 or more times the noise, moved by `off` px and by `lens` px per px from the middle."""
    rng = np.random.default_rng(5)
    v = np.arange(24, n - 20, 36)
    at = lattice(v) + rng.uniform(-5, 5, (len(v) ** 2, 2))
    light = 10 ** rng.uniform(2.5, brightest, len(at)) / kernel(fwhm).max()
    clean = paint(at + off + (at - n / 2) @ np.array(lens), light, fwhm, size=n)
    return (clean + 200 + white(n, n, seed=seed)).astype(np.float32)


def test_a_bright_nebula_or_sky_is_not_burnt_out_but_a_star_beside_a_nebula_is():
    y, x = np.mgrid[-192:192, -192:192]
    core = np.exp(-(y**2 + x**2) / 2 / 11**2).astype(np.float32)
    assert clip_level(200 + white(*core.shape) + 5000 * core) == math.inf
    assert clip_level(star_field() + 2_000_000) == math.inf
    assert clip_level(star_field() + 1100 * core) == math.inf
    assert clip_level(paint(np.array([[50.5, 50.5]]), 1000, 1.7, size=101)) == math.inf
    burnt = np.minimum(star_field() + 980 * core, 1200)
    assert clip_level(burnt) == 1200
    burnt[10:13, 10:13] = 1300  # one odd star does not set the level
    assert clip_level(burnt) == 1200
    hills = 20_000 * (1 + np.sin(x / 40) * np.sin(y / 40))  # gas all over the image
    assert clip_level(np.minimum(50 * star_field() + hills, 50_000)) == pytest.approx(50_000, rel=0.01)


def test_the_brightest_grain_of_an_image_without_stars_is_not_burnt_out():
    grain = [ndimage.gaussian_filter(white(512, 512, seed=seed), 1) for seed in range(8)]
    assert [clip_level(500 + g) for g in grain] == [math.inf] * 8


def test_the_burnt_out_level_is_found_in_a_stack_of_moved_frames():
    """Shifts by part of a px make the edges of flat tops overshoot, here by 6 %."""
    offs = np.random.default_rng(0).uniform(-0.5, 0.5, (8, 2))
    frames = [ndimage.shift(np.minimum(star_field(off=off), 1000), -off, order=3, mode="nearest") for off in offs]
    stack = np.mean(frames, axis=0)
    assert clip_level(stack) == pytest.approx(1000, rel=0.01)


def test_burnt_out_is_counted_from_the_sky():
    def net(u, burnt, *_):
        told.append(burnt)
        return compress(u)

    told, y = [], torch.from_numpy(np.minimum(star_field(256), 1200))[None]
    for level in 0, 30_000:
        passes.on_tiles(net, y + level, 0.9, 1200 + level, 3.0)
    assert torch.equal(*told) and 0 < told[0].sum() < 1000


def test_star_width_through_noise_and_burnt_out_stars():
    y = star_field(fwhm=3.4, brightest=4.5)
    assert moffat_fwhm(np.minimum(y, 5000)) == pytest.approx(3.5, abs=0.15)  # 3.4 and the px itself


def test_star_width_among_brighter_and_broader_knots():
    """As in the middle of a galaxy, where few bright points are stars."""
    at = lattice(np.arange(40, 400, 60))
    star = np.arange(len(at)) % 3 == 0
    y = paint(at, np.where(star, 3e4, 6e5), np.where(star, 3.0, 9.0), size=400)
    y[200, 200] = 2e5
    assert moffat_fwhm(y + white(*y.shape)) == pytest.approx(3.1, abs=0.15)


def test_star_width_beside_a_galaxy_that_fills_the_image():
    y, x = np.mgrid[-500:500, -500:500]
    image = 3e4 * np.exp(-np.hypot(y, x) / 120) + white(*y.shape)
    image[:384, :384] += star_field() - 200
    assert moffat_fwhm(image) == pytest.approx(3.1, abs=0.15)


def test_star_width_in_a_small_crop_of_a_galaxy():
    at = lattice(np.arange(24, 250, 42))
    stars = paint(at, 10 * np.geomspace(40, 250, len(at)), 3.0, size=256)
    galaxy = 3000 * np.exp(-np.hypot(*np.mgrid[-128:128, -128:128]) / 40)
    assert moffat_fwhm(stars + galaxy + white(256, 256)) == pytest.approx(3.1, abs=0.15)


def test_blobs_of_a_nebula_are_no_stars():
    blobs = ndimage.gaussian_filter(white(600, 600), 16)
    assert math.isnan(moffat_fwhm(300 * blobs / blobs.std() + white(600, 600, seed=1)))


def test_a_colour_without_clear_stars_is_as_sharp_as_the_others(caplog):
    y = np.stack([star_field(fwhm=3.0), star_field(fwhm=4.0), 200 + white(384, 384)])
    assert star_widths(y) == pytest.approx([3.1, 4.1, 3.6], abs=0.15) and "as sharp as the others" in caplog.text
    with pytest.raises(ValueError, match="--fwhm"):
        star_widths(y[2:])


@pytest.mark.parametrize("shape", [(384, 300), (200, 384), (3, 384, 384)])
def test_a_net_that_changes_nothing_changes_nothing(shape):
    y = np.stack([star_field(seed=k) for k in range(3)])[..., : shape[-2], : shape[-1]]
    y = y if len(shape) == 3 else y[0]
    y[..., :9] = 0
    out = sharpen_image(y, net=Same(1, 1))
    assert (out[..., :9] == 0).all()
    assert np.abs(out - y).max() < 0.03 * y.max() and np.abs(out - y).mean() < 0.2


def test_the_net_is_told_the_burnt_out_px_and_both_star_widths():
    told, net, y = [], Same(1, 1), np.minimum(star_field(), 1000)
    net.forward = lambda u, *rest: told.append([v[0] for v in rest]) or compress(u)
    sharpen_image(y, sharpness=0.5, fwhm=4.0, net=net)
    burnt, wanted, there = told[0]
    assert burnt.any() and np.array_equal(burnt, y[:256, :256] >= 200 + 0.98 * 800) and (wanted, there) == (2, 4)


def test_no_window_sees_a_mirrored_rim():
    seen = []

    def net(u, *_):
        seen.append(u)
        return compress(u)

    on_image(net, torch.arange(300 * 410.0).reshape(300, 410), 1.5, 1e9, 3.0)
    u = torch.cat(seen)
    assert (u.diff(dim=1) > 0).all() and (u.diff(dim=2) > 0).all()


def test_doubles_at_a_seam_have_look_alikes_and_a_real_pair_has_none():
    """On the left every star has a twin at the same place, on the right only one has."""
    rng, v = np.random.default_rng(5), np.arange(24, 580, 36)
    at = lattice(v) + rng.uniform(-5, 5, (len(v) ** 2, 2))
    light, left, pair = 10 ** rng.uniform(2.5, 3.6, len(at)) / kernel(3.0).max(), at[:, 1] < 150, at[137]
    twins = np.r_[at[left] + [1.5, 2.0], [pair + [-2.0, 1.5]]]
    clean = paint(np.r_[at, twins], np.r_[light, 0.6 * light[left], 0.6 * light[137]], 3.0, size=600)
    y = (200 + clean + rng.normal(size=clean.shape)).astype(np.float32)
    s = lonely_stars(y, 3.1)
    seam, like = s.at[:, 1] < 153, [look_alikes(s, i, 3.1) for i in range(len(s.at))]
    assert seam.sum() > 30 and all(len(k) == 3 and seam[k].all() for i, k in enumerate(like) if seam[i])
    assert not any(map(len, [k for k, left in zip(like, seam, strict=True) if not left]))

    oval = lambda widths: paint(at, light, widths, long=1.4, angle=0.5, size=600) + 200 + rng.normal(size=(600, 600))
    ovals = lonely_stars(oval(np.where(np.arange(len(at)) % 40 == 20, 3.3, 3.0)).astype(np.float32), 3.1)
    galaxy = np.array([np.hypot(*(at[20::40] - a).T).min() < 3 for a in ovals.at])
    has = np.array([len(look_alikes(ovals, i, 3.1)) > 0 for i in range(len(ovals.at))])
    assert galaxy.sum() > 1 and has[~galaxy].mean() > 0.8 and not has[galaxy].any()

    i = int(np.flatnonzero(seam)[20])
    window, (a, b) = among_copies(y, s, i, like[i], KDTree(s.found), 3.1, rng)
    more, (row, column) = window - y[a : a + len(window), b : b + len(window)], s.at[i] - (a, b)
    assert ((more == ndimage.maximum_filter(more, 5)) & (more > 20)).sum() == 10
    assert abs(more[row - 3 : row + 4, column - 3 : column + 4]).max() < 1


def test_colours_out_of_register_are_laid_together():
    off, lens = ((0.3, -0.2), (0, 0), (-0.1, 0.4)), np.array([[1e-3, 5e-4], [-5e-4, 1e-3]])
    apart = np.stack([star_field(600, off=o, lens=(k - 1) * lens, seed=k) for k, o in enumerate(off)])
    laid, moved, left = colour.align_colours(apart, [3.1] * 3)
    assert moved == pytest.approx(0.85, abs=0.05) and left < 0.05
    at = lonely_stars(apart[1], 3.1).at
    middle = star_centres(laid[1], at, 3.1)
    assert all(np.median(np.hypot(*(star_centres(laid[k], at, 3.1) - middle).T)) < 0.05 for k in (0, 2))
    together = np.stack([star_field(600, seed=k) for k in (0, 1, 1)])  # H-alpha, and OIII twice
    assert (colour.align_colours(together, [3.1] * 3)[0] == together).all()


def test_a_colour_without_stars_is_not_called_shifted():
    there, empty = star_field(600), np.float32(1000 + 5 * white(600, 600, seed=5))
    planes = np.stack([there, there, empty])
    laid, moved, _ = colour.align_colours(planes, [3.1] * 3)
    assert (laid == planes).all() and moved < colour.SHIFTED


def test_a_colour_two_px_off_leaves_no_ghost():
    there = star_field(600)
    laid, *_ = colour.align_colours(np.stack([star_field(600, off=(2.5, 1.0)), there, there]), [3.1] * 3)
    assert np.abs(laid[0] - there)[20:-20, 20:-20].max() < 0.02 * there.max()


def test_sharpen_lays_colours_together():
    y = np.stack([star_field(600, off=o, seed=k) for k, o in enumerate(((0.3, -0.2), (0, 0), (-0.1, 0.4)))])
    out = sharpen_image(y, net=Same(1, 1))
    at = lonely_stars(out[1], 3.1).at
    red, green, blue = (np.median(star_centres(p, at, 3.1), 0) for p in out)
    assert np.hypot(*(red - green)) < 0.05 and np.hypot(*(blue - green)) < 0.05


def test_a_shift_that_too_few_stars_show_is_not_called_corrected():
    v = np.arange(30, 270, 42)
    at, light = lattice(v), np.r_[2e5, np.full(35, 3e4)]
    off = np.where(np.arange(36)[:, None] % 3, (0.4, 0), (2.4, -2))
    sky = lambda at, seed: paint(at, light, 3.0, size=300) + 200 + white(300, 300, seed=seed)
    planes = np.float32([sky(at + off, 0), sky(at, 1), sky(at, 2)])
    laid, moved, left = colour.align_colours(planes, [3.1] * 3)
    assert (laid == planes).all() and moved > colour.SHIFTED and left > 0.1


def test_a_star_has_one_shape_in_all_colours_and_the_sky_keeps_its_noise():
    y, x = np.mgrid[-60:60, -60:60]
    light, narrow = np.array([3000.0, 2000.0, 1000.0]), [0.85, 0.95, 1.1]
    r2 = [(y - d) ** 2 + x**2 for d in (0.1, 0, -0.1)]
    spots = np.stack([np.exp(-r / 2 / (w / 2.355) ** 2) for r, w in zip(r2, narrow, strict=True)])
    spots *= light[:, None, None] / spots.sum((1, 2), keepdims=True)
    sharp = spots + white(3, 120, 120) + 50
    after = colour.one_shape(sharp, np.ones((3, 1, 1)), 3.3, narrow)
    tint = [p[61, 60] / p[59, 60] for p in after - 50]  # below over above: 4.6, 1 and .4 before
    assert max(tint) < 1.2 * min(tint)
    assert (after - sharp)[:, np.hypot(y, x) < 5].sum(1) / light == pytest.approx(0, abs=0.05)
    assert np.allclose(after[:, 5:25, 5:25], sharp[:, 5:25, 5:25], atol=0.5)


def test_stars_keep_their_colour_if_the_net_leaves_other_widths_than_asked(monkeypatch):
    at, widths = lattice(np.arange(20, 380, 24)), [1.9, 1.35, 1.2]
    light = np.geomspace(3e3, 1e5, len(at))
    sky = lambda w: (paint(at, light, w, size=384) + 200 + white(384, 384)).astype(np.float32)
    monkeypatch.setattr(colour, "sharpen_plane", lambda *_: sky(1.0))
    out = colour.sharpen_colours(Same(1, 1), np.stack([sky(w) for w in widths]), 0.7, widths, 1)
    inside = np.min([np.hypot(*(np.mgrid[:384, :384] - np.reshape(a, (2, 1, 1)))) for a in at], 0) < 6
    assert (out - 200)[:, inside].sum(1) / light.sum() == pytest.approx(1, abs=0.02)


def test_the_sharpest_colour_sets_the_limit_and_no_px_falls_below_the_darkest(monkeypatch):
    asked, clips, widths = {}, (1200, 1000, 1100), np.array([4.0, 2.5, 3.0])
    y = np.stack([np.minimum(star_field(600, fwhm=w, seed=1), clip) for w, clip in zip(widths, clips, strict=True)])
    plane = lambda net, a, t, clip, w, *_: asked.update({a.max(): (t / w, clip, w)}) or a - 50
    monkeypatch.setattr(colour, "sharpen_plane", plane)
    out = sharpen_image(y, sharpness=0.1, net=Same(1, 1))
    for clip, wide in zip(clips, (widths**2 + 0.46) ** 0.5, strict=True):
        assert asked[clip] == pytest.approx((SHARPEST / 2.6, clip, wide), rel=0.03)
    assert np.allclose(out.min((1, 2)), y.min((1, 2)))


def test_each_colour_gets_its_share_of_what_the_sum_gains(monkeypatch):
    """Faint stars gain from the sum, bright ones from each colour. The colours lie .1 px apart."""
    sharper = lambda net, y, t, clip, w, *_: y + (w / t - 1) * (y - blur(y, w / 2.355))
    monkeypatch.setattr(colour, "sharpen_plane", sharper)
    rng, noise, part = np.random.default_rng(0), np.array([1, 2, 5]), np.array([1, 0.8, 0.6])
    v = np.arange(24, 480, 36)
    at, bright = lattice(v), np.arange(len(v) ** 2) % 4 == 0
    stars = lambda light: np.stack([paint(at + (d, 0), light, 3.0, size=500) for d in (-0.1, 0, 0.1)])
    clean = stars(np.where(bright, 9000, 90)) * (part * noise)[:, None, None]
    planes = np.float32([a + rng.normal(0, n, a.shape) for a, n in zip(clean, noise, strict=True)])
    out = colour.sharpen_colours(Same(1, 1), planes, 0.5, [3.0] * 3, 1)
    gain, due = out - planes, [sharper(None, a, 1.5, 0, 3.0) for a in clean]
    core = lambda a, some: sum(a[y - 1 : y + 2, x - 1 : x + 2] for y, x in at[some])
    for k in range(3):
        for some in (bright, ~bright):
            assert core(gain[k], some).sum() == pytest.approx(core(due[k] - clean[k], some).sum(), rel=0.3)
    tint = lambda colours: np.ptp([np.log(core(p, bright)[2, 1] / core(p, bright)[0, 1]) for p in colours])
    assert tint(out) < 0.5 * tint(sharper(None, a, 1.5, 0, 3.0) for a in planes)


def test_only_a_star_that_is_clear_in_all_colours_keeps_their_own_answers(monkeypatch):
    at, near = np.array([[60, 60], [60, 140]]), np.hypot(*np.mgrid[-60:140, -60:140]) < 6
    marks = 50.0 * (near | np.roll(near, 80, 1))  # each colour's own answer has more light on both stars, the sum's not
    own = lambda net, y, t, clip, w, turns, name: y + marks * name.startswith("colour")
    monkeypatch.setattr(colour, "sharpen_plane", own)
    light = np.array([[9000, 9000], [9000, 9000], [9000, 20]])
    noise = white(3, 200, 200)
    planes = np.float32([200 + paint(at, a, 3.0, size=200) for a in light] + noise)
    gain = (colour.sharpen_colours(Same(1, 1), planes, 0.5, [3.0] * 3, 1) - planes).sum(0)
    assert gain[60, 60] == pytest.approx(150, abs=5) and gain[60, 140] == pytest.approx(0, abs=5)


def test_a_star_too_faint_in_each_colour_is_sharpened_by_what_the_sum_shows(monkeypatch):
    def sharper(net, y, t, clip, w, *_):
        over = blur(y, 1.3) - np.median(y)
        return y + over * (over > 7 * mad(over))

    monkeypatch.setattr(colour, "sharpen_plane", sharper)
    at = lattice([40, 80, 120, 160])
    stars = paint(at, np.full(16, 2.4 / kernel(3.0).max()), 3.0, size=200)
    for red in (1, 10):
        planes = np.float32([k * stars + white(*stars.shape, seed=i) for i, k in enumerate((red, 1, 1))])
        alone = np.stack([sharper(None, p, 1.5, 0, 3.0) for p in planes])
        together = colour.sharpen_colours(Same(1, 1), planes, 0.5, [3.0] * 3, 1)
        gain = [(a - planes)[1:, *at.T].mean(1) for a in (alone, together)]
        assert (gain[0] < 0.6).all() and (gain[1] > 0.6).all()


def test_a_star_that_came_out_long_or_double_gets_a_second_look_and_no_other(monkeypatch):
    v = np.arange(24, 490, 36)
    at, rng = lattice(v), np.random.default_rng(0)
    light = np.where(np.arange(len(at)), 2000, 9000)
    y = paint(at, light, 3.0, long=1.2, angle=0.5, size=512) + rng.normal(0, 1, (512, 512))
    long = np.full(len(at), 1.15)  # too little to be doubted, though the second answer is rounder
    long[5] = 2  # near the left rim: not in the middle of its window
    first = paint(at, light, 2.0, long=long, size=512) + paint(at[[30]] + 4, 300, 2.0, size=512)
    # answers of the net: `first` for the image, and what it sees in windows of single stars, a little rounder
    second = lambda seen: np.stack([blur(window, 1.2) for window in seen.numpy()])
    monkeypatch.setattr(passes, "mean_of_turns", lambda _, seen, *turns: first if seen.ndim == 2 else second(seen))
    look = lambda: passes.sharpen_plane(Same(1, 1), y, 2.0, math.inf, 3.0, 4)
    changed = np.argwhere(np.abs(look() - first) > 1)
    near = np.abs(changed[:, None] - at[[5, 30]]).max(2) < 9
    assert near.any(0).all() and near.any(1).all()
    first = paint(at, light, 8.0, long=long, size=512)
    assert np.array_equal(look(), first)


def test_long_and_double_stars_are_told_by_their_shape():
    middle, r = np.array([[12, 12]]), np.hypot(*np.mgrid[-12:13, -12:13])
    star = lambda **how: paint(middle, 1e4, 3.0, size=25, **how)
    one, long = star(), star(long=1.8, angle=0.5)
    single, oval, double = (star_shape(s, r, 3.0) for s in (one, long, one + 0.5 * np.roll(one, (4, 3), (0, 1))))
    assert single[:2] == pytest.approx((1, 0), abs=0.01) and double.second == pytest.approx(0.5, abs=0.03)
    assert oval.length > 1.3 and oval.width < 0.9 * single.width


def test_no_direction_is_preferred():
    leans = lambda a: a + torch.arange(6.0)
    added = passes.mean_of_turns(leans, torch.zeros(6, 6))
    assert np.array_equal(added, np.rot90(added))


@pytest.mark.parametrize("colours", [1, 3])
def test_quick_asks_the_net_once_and_not_four_times(caplog, colours):
    caplog.set_level("INFO", "aletheia")
    asked, net, y = [], Same(1, 1), np.stack([star_field(seed=k) for k in range(colours)])
    net.forward = lambda u, *_: asked.append(len(u)) or compress(u)
    for quick in (False, True):
        sharpen_image(y, fwhm=3.0, net=net, quick=quick)
        asked.append(0)
    slow = asked.index(0)
    assert sum(asked[:slow]) == 4 * sum(asked[slow:]) > 0
    assert [m[:6] for m in caplog.messages if "looks" in m] == ["1 of 4", "2 of 4", "3 of 4"] * (
        1 if colours == 1 else 4
    )


def test_windows_blend_without_a_seam():
    """A net that answers 0 leaves each window at its own sky, here 96 apart."""
    y = torch.arange(700.0).expand(300, 700) + torch.randn(300, 700, generator=torch.manual_seed(0))
    out = on_image(lambda u, *_: 0 * u, y, 1.0, math.inf, 3.0)
    assert out.diff(dim=1).abs().max() < 3


def test_the_rim_of_a_window_is_used_only_at_the_images_own():
    middle = torch.zeros(256, 256)
    middle[32:-32, 32:-32] = 1
    y = torch.randn(600, 700, generator=torch.manual_seed(0))
    out = on_image(lambda u, *_: compress(u) * middle, y, 1.0, math.inf, 3.0)
    assert torch.allclose(out[32:-32, 32:-32], y[32:-32, 32:-32], atol=1e-4)


def test_all_windows_share_the_images_noise():
    seen = []
    y = torch.randn(256, 900, generator=torch.manual_seed(0)) * (1 + 3 * (torch.arange(900) > 600))
    on_image(lambda u, *_: seen.append(u) or compress(u), y, 1.0, math.inf, 3.0)
    noise = torch.cat(seen).std((1, 2))
    assert noise[-1] / noise[0] == pytest.approx(4, rel=0.1)


def test_sky_and_noise_are_those_of_the_dark_part():
    y = 200 + torch.randn(1, 512, 512, generator=torch.manual_seed(0))
    y[:, :300] += 50 + 3 * torch.randn(1, 300, 512, generator=torch.manual_seed(1))
    assert [float(v) for v in sky_sigma(y)] == [pytest.approx(200, abs=0.2), pytest.approx(1, abs=0.05)]


def test_noise_and_places_of_stars_are_measured():
    slope = 0.05 * np.arange(400)
    assert noise_sigma(slope + 3 * white(400, 400)) == pytest.approx(3, rel=0.02)
    clear = lonely_stars(np.minimum(star_field(brightest=4.5), 5000), 3.0)
    assert (clear.light * clear.stamps.max((1, 2)) < 0.5 * 4800).all()
    stamps = lonely_stars(star_field(), 3.0).stamps
    v = np.arange(stamps.shape[1]) - stamps.shape[1] // 2
    core = stamps * (np.hypot(v[:, None], v) < 4)
    for along in (1, 2):
        assert np.abs((core.sum(along) * v).sum(1) / core.sum((1, 2))).max() < 0.1


def test_the_glow_of_a_narrow_burnt_out_star_keeps_its_colour_near_the_core():
    r = np.hypot(*np.mgrid[-60:61, -60:61])
    seen = lambda *colour: np.stack([np.where(r < 2, 3e5, 100 + 1000 * k * np.exp(-r / 5)) for k in colour])
    red, green, _ = colour.keep_glow_colour(seen(1, 1, 1), seen(0.6, 1, 1), 1.6)[:, (r > 6) & (r < 9)] - 100
    assert red.sum() / green.sum() > 0.85  # .6 after the net


def test_the_glow_of_a_star_that_fills_the_image_stays():
    star = paint(np.array([[128, 128]]), 1.5e7, 8.0, size=256)
    image = np.stack([np.minimum(k * star + 200, 20_000) for k in (1, 0.8, 0.6)])
    assert np.abs(colour.keep_glow_colour(image, image, 8.0) - image).max() < 1


@pytest.mark.parametrize("core", [4, 0.6])  # px; .6 are the 2 px of a narrow star
def test_the_glow_of_a_burnt_out_star_keeps_its_colour(monkeypatch, core):
    y, x = np.mgrid[-100:101, -100:101]
    r = np.hypot(y - 0.5, x)
    glow, sky = 1000 * np.exp(-r / 15), 100 + white(*r.shape)
    seen = lambda *colour: np.stack([np.where(r < core, 3000, sky + k * glow) for k in colour]).astype(np.float32)
    monkeypatch.setattr("aletheia.sharpen.sharpen_colours", lambda *a: seen(1, 0.7, 0.7))
    after, ring = sharpen_image(seen(1, 1, 1), fwhm=3.0, net=Same(1, 1)), (r > 13) & (r < 40)
    assert [(p - 100)[ring].sum() / glow[ring].sum() for p in after] == pytest.approx([0.8] * 3, abs=0.03)


def test_a_narrow_burnt_out_star_gets_no_dark_ring():
    core = np.hypot(*np.mgrid[-60:61, -60:61]) < 3
    before, after = (
        np.stack([100 + white(121, 121) + k * core for k in tops]) for tops in ([2e5] * 3, (6e5, 2e5, 1e5))
    )
    assert colour.keep_glow_colour(before, after, 1.35).min() > 80  # -460 if it began 1.35 px away


def test_the_hole_around_a_burnt_out_star_stays_dark():
    r = np.hypot(*np.mgrid[-150:151, -150:151])
    red, blue = (np.where(r < 4, 3000, 100 + k / (1 + np.exp((60 - r) / 8))) for k in (30, 10))
    image = np.stack([red, blue, blue]).astype(np.float32)
    assert np.abs(colour.keep_glow_colour(image, image, 3.0) - image).max() < 1


def test_beside_blue_knots_a_yellow_glow_stays_yellow():
    rng, (y, x) = np.random.default_rng(0), np.mgrid[:200, :200]
    glow = 1000 * np.exp(-((y - 100) ** 2 + (x - 100) ** 2) / 2 / 40**2)
    knots = sum(300 * np.exp(-((y - a) ** 2 + (x - b) ** 2) / 2 / 0.6**2) for a, b in rng.normal(100, 25, (150, 2)))
    true = np.stack([k * glow + b * knots for k, b in ((1, 0.6), (0.8, 0.8), (0.6, 1))])
    after = colour.one_shape(true + rng.normal(0, 3, true.shape), np.full((3, 1, 1), 3.0), 3.0, [0.9] * 3)
    assert abs(after / after.sum(0) - true / true.sum(0))[:, 60:140, 60:140].max() < 0.03
