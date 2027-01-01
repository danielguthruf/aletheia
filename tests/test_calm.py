"""Calm on simulated images with known truth, with a crude stand-in for the net."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from astropy.io import fits
from scipy import ndimage
from skies import paint

from aletheia import calm
from aletheia.calm import finish, measure, passes
from aletheia.calm.finish import add_others, drop_doubtful, give_back, share_colour, share_stars
from aletheia.calm.net import BOX, Net, background
from aletheia.filters import binned, mad
from aletheia.sharpen.measure import moffat_fwhm

torch.set_num_threads(4)  # more are slower on images this small

FWHM = 3.0
EVEN = np.ones(3, np.float32)
GRID = np.array([(y, x) for y in range(60, 500, 60) for x in range(50, 560, 60)])  # 72 isolated stars


class Crude(Net):
    """Mean of 5 x 5 px, except where something clearly stands out."""

    def __init__(self):
        super().__init__((8, 16, 32, 64))

    def forward(self, x: torch.Tensor, noise: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        mean = F.avg_pool2d(F.pad(x, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
        return torch.where(F.max_pool2d(mean, 5, stride=1, padding=2) > 2, x, mean)


def noise(*shape: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def stars(shape: tuple[int, int], at: np.ndarray, light: np.ndarray | float, fwhm: float = FWHM) -> np.ndarray:
    points = np.zeros(shape, np.float32)
    points[tuple(at.T)] = light
    return ndimage.gaussian_filter(points, fwhm / 2.355)


def light_at(image: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.array([image[y - 5 : y + 6, x - 5 : x + 6].sum() for y, x in at])


def test_a_wide_border_and_two_equal_colours():
    y = 1000 + 10 * noise(2, 512, 530) + stars((512, 530), GRID[(GRID < 480).all(1)], 1e4)
    image = y[[0, 1, 1]]
    image[..., :240] = 0
    out = calm.calm_image(image, 1.0, fwhm=FWHM, net=Crude())
    assert (out[..., :240] == 0).all() and np.isfinite(out).all()
    assert mad(out[..., 260:] - ndimage.gaussian_filter(out[..., 260:], (0, 8, 8))) < 0.5 * 10


@pytest.mark.parametrize(("shape", "colours"), [((301, 337), [1.0]), ((531, 607), [1.0, 0.6, 1.5])])
def test_noise_goes_and_light_stays(shape, colours):
    """The whole tool on odd sides, with a black border, a hole and saturated stars."""
    at = GRID[(GRID < np.array(shape) - 20).all(1)]
    truth = 1000 + stars(shape, at, np.geomspace(1e3, 3e5, len(at)))
    image = np.stack([c * truth + 10 * noise(*shape, seed=i) for i, c in enumerate(colours)]).astype(np.float32)
    burnt = image > 9000
    image[burnt] = 9000
    image[:, :20], image[:, 200, 25] = 0, np.nan
    out = calm.calm_image(image if len(colours) > 1 else image[0], 1.0, net=Crude()).reshape(image.shape)
    assert (out[:, :20] == 0).all() and np.isnan(out[:, 200, 25]).all() and np.isnan(out).sum() == len(colours)
    assert np.abs(out - image)[burnt].max() < 20
    sky = stars(shape, at, 1e6) < 0.01
    sky[:40] = sky[195:206, 20:31] = False
    whole = light_at(burnt.any(0), at) == 0
    for i, c in enumerate(colours):
        assert out[i][sky].std() < 0.35 * 10 and abs(out[i][sky].mean() - 1000 * c) < 1
        assert light_at(out[i] - c * truth, at)[whole] == pytest.approx(0, abs=4 * 10 * 11)


def test_star_width_among_brighter_knots_of_a_nebula():
    knots = stars((560, 600), GRID[::2] + 30, 1e5, 9)
    sky = 1000 + stars(knots.shape, GRID, 5e3) + 10 * noise(*knots.shape)
    for image in (sky, sky + knots):
        assert measure.gaussian_fwhm(image, 10) == pytest.approx(FWHM, rel=0.04)
    light = np.where(np.arange(len(GRID)) % 3, 4e4, 2e3)  # two of three stars are saturated, and so wider
    burnt = np.minimum(1000 + stars(knots.shape, GRID, light) + 10 * noise(*knots.shape), 1800)
    assert measure.gaussian_fwhm(burnt, 10, 1800) == pytest.approx(FWHM, rel=0.04)


@pytest.mark.parametrize("wide", [0.9, 1.6, 3.0, 6.0])
def test_both_tools_find_the_same_star_width(wide):
    at, light = GRID + np.random.default_rng(0).uniform(-0.5, 0.5, GRID.shape), np.geomspace(1e3, 1e4, len(GRID))
    image = np.float32(100 + paint(at, light, wide, size=560) + noise(560, 560))
    ours = np.interp(measure.gaussian_fwhm(image, 1), measure.AS_GAUSSIAN, measure.AS_MOFFAT)
    assert ours == pytest.approx(moffat_fwhm(image), rel=0.03)


def test_the_sky_is_what_lies_beside_the_nebula():
    nebula = 300 / (1 + np.exp((200 - np.arange(512)) / 20))
    assert measure.sky_level(1000 + nebula + 10 * noise(256, 512)) == pytest.approx(1000, abs=5)


def test_the_net_is_told_the_scale_the_star_width_and_the_noise_of_bright_px(monkeypatch):
    seen, sky, light = [], 100, np.zeros((256, 256))
    light[100:140, 100:140] = 300
    net = Crude()
    monkeypatch.setattr(net, "forward", lambda *told: seen.extend(told) or 0 * told[0])
    out = passes.one_pass(net, sky + light, 2, sky, 0.5, 3.87, saturation=sky + 310, ground=np.full((256, 256), sky))
    x, noise_there, cond = seen
    assert cond[0].tolist() == pytest.approx([-1, np.log2(3.5 / 3)])  # a Moffat of 3.5 px measures 3.87
    assert (x[0, 0, 120, 120], x[0, 0, 9, 9]) == (150, 0)
    assert (noise_there[0, 0, 120, 120], noise_there[0, 0, 9, 9]) == (2, 1)
    assert out[120, 120] == sky + 300 and out[9, 9] == sky  # saturated from 95 % of the level on, else the net's
    kept = passes.one_pass(net, sky + light, 2, sky, 0.5, 4.0, saturation=sky + 330, ground=np.full((256, 256), sky))
    assert kept[120, 120] == sky


def test_every_pass_gets_what_was_measured(monkeypatch):
    """Noise per colour and of the guide, the saturation level, and a scale that the net knows."""
    seen, planes = [], 1000 + np.array([1, 2, 5])[:, None, None] * noise(3, 512, 512)
    planes += stars((512, 512), GRID[(GRID < 500).all(1)], 9000)
    planes[:, 100:103, 100:103] = 9e3
    wide = []

    def blurred(net, *told):
        seen.append((*told, ndimage.gaussian_filter(told[0], 3)))
        return seen[-1][-1]

    monkeypatch.setattr(calm, "all_passes", blurred)
    monkeypatch.setattr(calm, "finished", lambda net, x, f, *more: wide.append(more[-1]) or f)
    calm.calm_image(planes, 8.0, fwhm=3.5, others=[planes[0]], net=Crude())
    *colours, guide = [told[1] for told in (*seen[1:4], seen[0])]
    assert colours == pytest.approx([1, 2, 5], rel=0.03)
    assert guide == pytest.approx((1 + 1 / 4 + 1 / 25) ** -0.5, rel=0.03)
    assert all(told[3:6] == (3.0, 3.86, pytest.approx(9e3, rel=1e-3)) for told in seen[:4])  # Gaussian width of 3.5 px
    assert len(seen) == 5 and wide[0] is seen[4][-1]

    monkeypatch.setattr(calm, "give_back", lambda x, f, noise, *how: seen.append(how) or f)
    calm.calm_image(planes, 1.0, fwhm=FWHM, saturation=8e3, net=Crude(), fine=0.1, coarse=0.2, colour=0.3)
    assert seen[5][5] == 8e3 and seen[-1] == (0.1, 0.2, 0.3)

    seen.clear()
    calm.calm_image(planes - 2000, 1.0, fwhm=FWHM, saturation=0.0, net=Crude())
    assert seen[0][5] == 0


def test_noise_that_differs_by_place_is_levelled_and_put_back(caplog):
    shape = (640, 640)
    in_the_border = np.array([[16, 320]])
    truth = 1000 + stars(shape, GRID, 1e4) + stars(shape, in_the_border, 1e5)
    by = np.linspace(1, 2.5, shape[1]) * np.where(np.arange(shape[0]) < 32, 4, 1)[:, None]
    image = (truth + 10 * by * noise(*shape)).astype(np.float32)
    image[300:304, 300:304] = 5000
    other = (2 * truth + 10 * noise(*shape, seed=1)).astype(np.float32)
    with caplog.at_level("INFO", "aletheia"):
        out = calm.calm_image(image, 1.0, fwhm=FWHM, others=[other], net=Crude())
    assert sum("uneven" in r.message for r in caplog.records) == 2
    assert np.abs(out - image)[300:304, 300:304].max() < 20
    assert light_at(out - 1000, in_the_border) == pytest.approx(1e5, rel=0.05)
    for part in np.s_[:32], np.s_[64:, :200], np.s_[64:, -200:]:
        assert abs(np.median(out[part]) - np.median(truth[part])) < 1.5 * by[part].mean()
        assert mad(out[part] - truth[part]) < 0.5 * mad(image[part] - truth[part])


def test_levelling_moves_the_burnt_out_level_along():
    planes, by = 1000 + 10 * noise(1, 256, 256), np.linspace(0.5, 2, 256) * np.ones((256, 1))
    planes[:, 100, ::9] = 5000
    skies = np.full((1, 1, 1), 1000.0)
    field = calm.level(calm.Field(planes, np.array([10.0]), skies, [5000.0], ()), by)
    assert np.array_equal(field.planes >= field.saturations[0] - 1e-3, planes == 5000)


@pytest.mark.parametrize("level", [np.nan, -5.0, 0.0, 99.0])
def test_a_burnt_out_level_under_the_sky_is_refused(level):
    with pytest.raises(ValueError, match="over the sky"):
        calm.calm_image(100 + noise(200, 200), 1.0, fwhm=FWHM, saturation=level, net=Crude())


def test_bright_gas_is_not_taken_for_uneven_noise():
    """Its photon noise is already in the net's noise map."""
    level = np.where(np.arange(1024) > 700, 4000, 1000).astype(np.float32) * np.ones((512, 1), np.float32)
    image = level + np.sqrt(level / 1000) * noise(*level.shape)
    assert measure.uneven_noise(image, level, 1, 1000) is None
    assert measure.noisy_borders(image, 1, 1000) is None


def test_a_galaxy_across_the_middle_is_not_a_noisy_border():
    """Also in the middle one of an odd number of strips."""
    for rows in 512, 520:
        image = 1000 + noise(rows, 512)
        image[rows // 2 - 16 : rows // 2 + 16] += 20 * noise(32, 512, seed=1)
        assert measure.noisy_borders(image, 1, 1000) is None


def test_the_noise_is_measured_through_a_crowd_of_stars(monkeypatch):
    """Crowded stars look like noise in the image, but not in what the net takes away."""
    truth, told = np.full((500, 500), 100, np.float32), []
    truth[tuple(np.random.default_rng(0).integers(0, 500, (2, 18000)))] += 30
    image = truth + noise(*truth.shape)
    monkeypatch.setattr(passes, "one_pass", lambda net, image, sigma, *a: told.append(sigma) or truth)
    assert measure.noise_sigma(image) > 1.15
    passes.all_passes(Crude(), image, 1.5, 100, 1, 2)
    assert told == [1.5, pytest.approx(1.1, abs=0.03)]


def test_the_noise_is_measured_on_the_slopes_of_a_galaxy():
    r = np.hypot(*np.indices((200, 200)) - 100)
    assert measure.noise_sigma(2000 * np.exp(-r / 50) + 10 * noise(200, 200)) == pytest.approx(10, rel=0.1)


def test_the_noise_of_a_resampled_stack_counts_in_full():
    shared = ndimage.gaussian_filter(noise(512, 512), 0.8)
    assert measure.noise_sigma(shared / shared.std()) == pytest.approx(1, rel=0.05)


def test_doubtful_dots_go_and_likely_stars_get_their_light():
    """The net keeps .15, .5 and all of the raw light of a third of the stars each."""
    group, shape = np.arange(len(GRID)) % 3, (531, 607)
    light, believed = np.array([26, 26, 900])[group], np.array([0.15, 0.5, 1])[group]
    raw = 50 + stars(shape, GRID, light) + noise(*shape, seed=2)
    net = 50 + stars(shape, GRID, light * believed)
    left = drop_doubtful(raw, net, FWHM, 0.3)
    assert np.allclose(drop_doubtful(-raw, -net, FWHM, 0.3), -left)
    out = share_stars(raw[None], left[None], raw, net, FWHM, 0.3)[0]
    assert out.mean(dtype=float) == pytest.approx(left.mean(dtype=float), abs=1e-4)
    dots, faint, clear = (np.mean((light_at(out - 50, GRID) / light)[group == i]) for i in range(3))
    assert dots < 0.08 and faint > 0.64 and clear == pytest.approx(1, abs=0.01)


def test_small_dots_are_doubted_more_than_wide_ones():
    """The net keeps a quarter of their light."""
    kept = []
    for fwhm in (2.0, 3.2):
        dots = stars((531, 607), GRID, 7.5 * fwhm, fwhm)
        raw, net = 50 + dots + noise(*dots.shape), 50 + 0.26 * dots
        out = finish.finished(Crude(), raw[None], net[None], raw, net, EVEN[:1], fwhm, None)[0]
        kept.append(light_at(out - 50, GRID).mean() / light_at(net - 50, GRID).mean())
    assert kept[0] < 0.7 and kept[1] > 0.8


def test_a_red_star_beside_a_blue_one_keeps_its_colour():
    red, blue = (stars((512, 600), GRID + (0, x), 600) for x in (0, 4))
    sky = np.stack([red, (red + blue) / 2, blue])
    raw = sky + noise(3, 512, 600)
    out = share_stars(raw, sky, raw.sum(0) / 3**0.5, sky.sum(0) / 3**0.5, FWHM, 0.3)
    redder = lambda a: np.median((a[0] - a[2])[tuple(GRID.T)])
    assert redder(out) == pytest.approx(redder(sky), rel=0.02)


def test_colour_noise_goes_and_clouds_of_one_colour_stay():
    clouds = ndimage.gaussian_filter(noise(3, 512, 512, seed=1), (0, 10, 10))
    clouds *= 5 / clouds.std()
    left = ndimage.gaussian_filter(noise(3, 512, 512, seed=2), (0, 6, 6))
    grey = 0.2 * clouds[0] * np.array([1, 0.5, 2], np.float32)[:, None, None]
    for truth, most in (clouds, 0.02 * clouds.std()), (0 * clouds, 0.5 * left.std()), (grey, 0.6 * left.std()):
        out = share_colour(truth + noise(3, 512, 512, seed=3), truth + left, truth.mean(0), EVEN, FWHM)
        assert np.std(out - truth) < most


def test_an_image_in_colour_goes_through_both_colour_steps(monkeypatch):
    """With a net that finds no colour."""
    monkeypatch.setattr(passes, "all_passes", lambda net, a, *_: np.full_like(a, np.median(a)))
    left = ndimage.gaussian_filter(noise(3, 512, 512, seed=1), (0, 10, 10))
    clouds = 40 * ndimage.gaussian_filter(noise(4, 512, 512, seed=4), (0, 12, 12))
    clouds = clouds[:3] + 4 * clouds[3]

    def colour_left(planes: np.ndarray, guide: np.ndarray) -> float:
        raw = 100 + planes + noise(3, 512, 512, seed=3)
        out = finish.finished(Crude(), raw, 100 + planes, raw.sum(0) / 3**0.5, 100 + guide, EVEN, FWHM, None)
        return np.std(out - out.mean(0)) / np.std(planes - planes.mean(0))

    assert colour_left(left, 0 * left[0]) < 0.4
    assert colour_left(clouds, clouds.mean(0)) < 0.6


def test_the_colour_step_moves_colour_only_and_no_star(monkeypatch):
    """With a net that finds no colour, the clouds lose theirs, but brightness and a faint red star stay."""
    monkeypatch.setattr(passes, "all_passes", lambda net, a, *_: np.full_like(a, np.median(a)))
    clouds = ndimage.gaussian_filter(noise(4, 512, 512, seed=4), (0, 12, 12))
    clouds = 100 + 10 * clouds[:3] + 60 * clouds[3] * np.array([1, 0.5, 2], np.float32)[:, None, None]
    three_times = np.float32([1, 1, 3])[:, None, None]
    red_star = np.stack([stars((512, 512), np.array([[200, 300]]), light) for light in (40, 0, 0)])
    change, with_star = (
        passes.recolour(Crude(), truth + noise(3, 512, 512, seed=5) * three_times, truth, three_times[:, 0, 0], FWHM)
        - truth
        for truth in (clouds, clouds + red_star)
    )
    assert change.std() > 0.1 and np.tensordot(np.array([9, 9, 1]) / 19, change, 1).std() < 0.1 * change.std()
    assert np.abs((with_star - change)[:, 180:221, 280:321].sum((1, 2))).max() < 0.1 * 40


def test_other_images_count_by_what_they_show_and_must_lie_on_this_one(caplog):
    sky = 300 * ndimage.gaussian_filter(noise(512, 512, seed=6), 6)
    this, twice = 100 + sky + noise(512, 512), 7 + 2 * sky + noise(512, 512, seed=1)
    out = add_others(this, sky, [twice, 0.1 * noise(512, 512, seed=2)], np.ones_like(sky))
    assert np.std(out - sky) == pytest.approx(5**-0.5, rel=0.05)  # 1 + 2 x 2 of the light; none from the empty one
    field = 100 + stars((640, 640), GRID, 300) + noise(640, 640)
    assert len(calm.registered(field, [2 * field, np.stack([field] * 3)])) == 4
    with pytest.raises(ValueError, match=r"image 2 lies \(0, 5\) px"):
        calm.registered(field, [field, np.roll(field, 5, 1)])
    assert "too few stars" not in caplog.text
    apart = 100 + stars((640, 640), np.array([(90, 401)]), 300) + noise(640, 640, seed=1)
    assert len(calm.registered(field, [apart])) == 1
    assert "too few stars" in caplog.text


def test_a_stack_that_was_binned_and_laid_on_this_one_counts_less():
    """Its px share their noise by fours, twice that of this one in structures."""
    sky = 300 * ndimage.gaussian_filter(noise(512, 512, seed=6), 6)
    this, binned = noise(512, 512), noise(256, 256, seed=1).repeat(2, 0).repeat(2, 1)
    out = add_others(100 + sky + this, 100 + sky, [100 + sky + binned], np.ones_like(sky))
    broad = [ndimage.gaussian_filter(a, 8).std() for a in (out - 100 - sky, this)]
    assert broad[0] < 1.15 * broad[1]


@pytest.mark.parametrize("n", [512, 513])
def test_an_image_that_shows_nothing_of_the_sky_does_not_count(n):
    """Also if the sides are no multiple of the bins: padding must not leave a step."""
    sky = 300 * ndimage.gaussian_filter(noise(n, n, seed=6), 6)
    this, empty = 100 + sky + noise(n, n), 1000 + noise(n, n, seed=1)
    out = add_others(this, 100 + sky, [empty], np.ones_like(sky))
    assert np.polyfit(sky.ravel(), out.ravel(), 1)[0] == pytest.approx(1, abs=0.02)


def test_other_images_bring_out_what_this_one_hides():
    clouds = ndimage.gaussian_filter(noise(1, 512, 512, seed=1), (0, 10, 10))
    clouds *= 0.3 / clouds.std()
    raw, hidden = clouds + noise(1, 512, 512, seed=2), 0 * clouds
    alone, helped = (share_colour(raw, hidden, hidden[0], EVEN[:1], FWHM, wide) for wide in (None, clouds[0]))
    assert np.std(helped - clouds) < 0.5 * np.std(alone - clouds)


def test_a_faint_star_that_the_other_images_lack_stays():
    star = stars((512, 600), GRID, 30)  # peak at 2.9 sigma
    out = share_colour((star + noise(512, 600))[None], star[None], star, EVEN[:1], FWHM, wide=0 * star)[0]
    assert light_at(out, GRID).mean() > 0.8 * 30


def test_binned_passes_take_out_coarse_noise_and_move_nothing():
    image, coarse = 1000 + 10 * noise(1024, 1024), lambda a: ndimage.gaussian_filter(a, 6)[60:-60, 60:-60].std()
    once, all_ = (run(Crude(), image, 10, 1000, 1.0, FWHM) for run in (passes.one_pass, passes.all_passes))
    assert coarse(all_) < 0.96 * coarse(once)  # .943; .989 without the pass on px binned 4 x 4
    slope = np.add.outer(np.arange(96.0), 2 * np.arange(130.0))
    for k in (2, 4):
        large = passes.enlarge(binned(slope, k), k, slope.shape)
        assert np.allclose(large[k:-k, k : -2 * k], slope[k:-k, k : -2 * k])


def test_strength_1_takes_all_noise_and_0_none():
    raw, clean = noise(3, 256, 256), np.zeros((3, 256, 256), np.float32)
    raw[:, 100, 100] = 20
    assert np.allclose(give_back(raw, clean, EVEN, fine=0, coarse=0, colour=0), raw, atol=1e-5)
    assert np.allclose(give_back(raw, clean, EVEN, fine=1, coarse=1, colour=1), clean, atol=1e-5)
    assert np.abs(give_back(raw, clean, EVEN, fine=0.9, coarse=1, colour=0.9)[:, 100, 100]).max() < 0.4


def test_fine_and_coarse_noise_have_a_strength_each():
    fine, coarse = noise(1, 256, 256), np.full((1, 256, 256), 5 * np.sin(np.arange(256) / 30), np.float32)
    left = lambda *how: give_back(fine + coarse, 0 * fine, EVEN[:1], *how, 1)
    assert (left(1, 0) - coarse).std() < 0.3 and (left(0, 1) - fine).std() < 0.3


def test_colour_noise_goes_and_grey_grain_stays():
    each = np.float32([1, 1, 3])
    raw = noise(3, 256, 256).clip(-2, 2) * each[:, None, None]
    out = give_back(raw, np.zeros_like(raw), each, fine=0, coarse=0, colour=1)
    grey = np.tensordot(np.array([9, 9, 1]) / 19, raw, 1)  # weights 1 / noise²
    assert np.allclose(out, grey, atol=0.1) and out.std() > 0.5


def test_an_image_without_its_sky_is_told(caplog):
    image = 10 * noise(256, 256) + stars((256, 256), GRID[(GRID < 240).all(1)], 1e4)
    calm.calm_image(1000 + image, 1.0, fwhm=FWHM, net=Crude())
    assert "hardly brighter than 0" not in caplog.text
    calm.calm_image(image, 1.0, fwhm=FWHM, net=Crude())
    assert "hardly brighter than 0" in caplog.text


def test_the_unit_of_the_image_does_not_matter():
    image = 1000 + 10 * noise(3, 531, 607) * np.array([1, 2, 5])[:, None, None] + stars((531, 607), GRID, 1e4)
    out, small = (calm.calm_image(k * image, 1.0, fwhm=FWHM, net=Crude()) / k for k in (1, 1e-5))
    assert np.abs(out - small).max() < 0.1 * 10


def test_tiles_leave_no_seam(monkeypatch):
    image = 100 + noise(700, 700)
    tiled = passes.one_pass(Crude(), image, 1, 100, 1, 3)
    monkeypatch.setattr(passes, "TILE", 1024)
    assert np.abs(tiled - passes.one_pass(Crude(), image, 1, 100, 1, 3)).max() < 1e-3


def test_a_tile_has_all_that_the_net_sees():
    """Which px change a 16 x 16 px cell in the middle."""
    net, x = Net((2, 4, 8, 16)), torch.zeros(1, 1, 512, 512, requires_grad=True)
    for p in net.parameters():
        torch.nn.init.constant_(p, 0.1)
    net(x, torch.ones_like(x), torch.ones(1, 2))[..., 256:272, 256:272].sum().backward()
    seen = x.grad[0, 0].nonzero()
    assert max(256 - seen.min(), seen.max() - 271) <= passes.MARGIN and passes.MARGIN % 16 == 0


@pytest.mark.filterwarnings("ignore::astropy.io.fits.verify.VerifyWarning")
def test_the_scale_of_a_binned_camera():
    """XPIXSZ already includes XBINNING."""
    header = fits.Header({"XPIXSZ": 7.52, "XBINNING": 2, "FOCALLEN": 800.0})
    assert measure.pixel_scale(header) == pytest.approx(1.939, abs=0.001)
    for useless in "0.0", "NaN", "'long'":
        header = fits.Header.fromstring(f"XPIXSZ  = 3.76\nFOCALLEN= {useless}", sep="\n")
        assert measure.pixel_scale(header) is None


@pytest.mark.parametrize(
    "wrong", [{"CUNIT1": "degree"}, {"CDELT1": 0.0}, {"CTYPE2": None, "CRPIX2": None, "CDELT2": None}, {"CDELT1": 1.0}]
)
def test_broken_coordinates_leave_the_scale_to_the_camera(wrong):
    sky = {"CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "CRPIX1": 5.0, "CRPIX2": 5.0, "CDELT1": -3e-4, "CDELT2": 3e-4}
    camera = {"XPIXSZ": "3.76", "FOCALLEN": 800.0}
    assert measure.pixel_scale(fits.Header(sky | camera)) == pytest.approx(1.08)
    used = {k: v for k, v in (sky | camera | wrong).items() if v is not None}
    assert measure.pixel_scale(fits.Header(used)) == pytest.approx(0.969, abs=0.001)


def test_the_background_is_right_on_a_slope_with_stars():
    slope = np.add.outer(-0.002 * np.arange(6 * BOX), 0.004 * np.arange(6 * BOX)).astype(np.float32)
    at = np.random.default_rng(0).integers(20, 6 * BOX - 20, (60, 2))
    image = torch.from_numpy(slope + noise(*slope.shape) + stars(slope.shape, at, 3e3))
    off = (background(image[None, None])[0, 0].numpy() - slope)[BOX:-BOX, BOX:-BOX]
    assert np.abs(off).max() < 0.015 and off.std() < 0.005


def test_the_background_does_not_lie_far_over_a_dark_cloud():
    r = np.hypot(*np.mgrid[-256:256, -256:256])
    cloud = torch.from_numpy(80 / (1 + np.exp((50 - r) / 6))).float()[None, None]
    y = cloud + torch.randn(cloud.shape, generator=torch.Generator().manual_seed(0))
    under = background(y)
    assert (under - cloud)[0, 0, 236:276, 236:276].max() < 7
    assert (under - cloud)[0, 0, :60].abs().max() < 1
    star = torch.from_numpy(stars(r.shape, np.array([[256, 256]]), 3e4)).float()
    assert (background(y + star) - under).abs().max() < 3  # else it steps up in a square around the star
