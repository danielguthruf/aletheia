"""Test the measures: the best answer scores as such, and each fault moves its own number.

Run: uv run --no-sync pytest eval"""

import math
import sys
from functools import cache, partial

import both
import calm
import numpy as np
import pytest
import run
import sharpen
from run import make, score, verdict
from scipy.ndimage import affine_transform, gaussian_filter, shift
from skies import SKY, N, paint, structure

sharp, noisy = (cache(partial(make, tool)) for tool in ("sharpen", "calm"))
MIDDLE = np.array([[N / 2, N / 2]])


@pytest.mark.parametrize("name", ["stars", "burnt", "pairs", "corners", "colour", "galaxy"])
def test_the_best_answer_scores_as_such(name):
    sky = sharp(name, 0)
    best = score("sharpen", name, sky, sky.perfect)
    seen = "pairs under 1 width seen as two", "pairs of 1 to 2 widths"
    for what in ("light", "burnt-out stars' light", "faint stars found", *seen):
        assert best.get(what, 1) > 0.97
    for what in ("distance", "invented", "long stars in the corners", "star colour off", "colours' noise alike"):
        assert abs(best.get(what, 0)) < 0.01
    assert best.get("coloured specks", 0) < 5


def test_lost_light_shows_in_the_light():
    sky = sharp("stars", 0)
    assert sharpen.light(sky, sky.perfect - 0.1 * sky.truth)["light"] == pytest.approx(0.9, abs=0.01)
    sky = sharp("burnt", 0)
    away = np.hypot(*(np.mgrid[:N, :N] - sky.at[0][:, None, None])) > 4 * sky.fwhm
    one_gone = np.where(away, sky.perfect, SKY)
    assert sharpen.guessed(sky, one_gone)["burnt-out stars' light"] == pytest.approx(5 / 6, abs=0.03)


def test_a_few_stars_too_bright_and_all_a_little_wide_show():
    sky = sharp("stars", 0)
    few = paint(sky.at[::5], 20 * sky.snr[::5], sharpen.asked(3))
    assert sharpen.light(sky, sky.perfect + few)["light off, worst 5 %"] > 0.2
    at, light = np.argwhere(np.ones((9, 9))) * 50 + 40.3, np.full(81, 1e4)
    sky = sharpen.show(paint(at, light, 3), paint(at, light, 2), np.zeros((N, N)), at, light, 3)
    assert 1.15 < sharpen.light(sky, SKY + paint(at, light, 2.4))["star width"] < 1.2  # 1.2, less with the px itself


def test_smoothed_noise_shows():
    sky = sharp("empty", 0)
    assert sharpen.noise(sky, sky.perfect)["noise"] == pytest.approx(1, abs=0.02)
    assert sharpen.noise(sky, gaussian_filter(sky.perfect, 1))["noise"] < 0.5


def test_a_point_is_invented_and_a_glow_or_a_brighter_star_is_not():
    sky = sharp("empty", 0)
    assert sharpen.invented(sky, sky.perfect + paint(MIDDLE, 40, 1.0))["invented"] == 1
    assert sharpen.invented(sky, sky.perfect + paint(MIDDLE, 1e5, 60))["invented"] == 0
    sky = sharp("stars", 0)
    assert sharpen.invented(sky, sky.perfect + 0.5 * sky.truth)["invented"] == 0


def test_drowned_stars_and_soft_gas_show():
    sky = sharp("stars", 0)
    drowned = sky.perfect + np.random.default_rng(0).normal(0, 20, sky.perfect.shape)
    assert sharpen.faint(sky, drowned)["faint stars found"] < 0.7
    sky = sharp("nebula", 0)
    soft = structure(sky, gaussian_filter(sky.perfect, 1.5))
    assert soft["contrast"] < 0.8 and soft["false structure"] > 0.1


def test_a_number_that_moves_away_from_the_best_is_worse():
    assert verdict([1.0] * 5, [0.8] * 5, best=1.0) == "worse" and verdict([0.8] * 5, [1.0] * 5, best=1.0) == "better"
    assert verdict([1.0] * 5, [1.0] * 4 + [math.nan], best=1.0) == "worse"
    assert verdict([1, 1.2, 0.9, 1.1, 1], [0.8, 1.3, 0.9, 1.2, 0.9], best=0) == ""  # by chance
    assert verdict([0.0] * 5, [1000, 1000, 1000, 1000, 0], best=0) == "worse"
    assert verdict([0.02, 0.03] * 2 + [0], [0.02, 0.03] * 2 + [0.4], best=0) == "worse"  # one seed is enough
    assert verdict([0.0] * 5, [0, 0, 1, 0, 0], best=0, least=1) == ""  # one more false star is chance
    assert verdict([0.0] * 5, [0, 0, 2, 0, 0], best=0, least=1) == "worse"
    assert verdict([0.10] * 5, [0.105] * 5, best=0) == "worse" and verdict([0.10] * 5, [0.102] * 5, best=0) == ""


@pytest.mark.parametrize(
    ("off", "against", "end"), [(0, "0.1", 0), (9, "0.1", "3 numbers got worse"), (0, "O.1", 2), (0, "sharp", 2)]
)
def test_a_worse_net_ends_with_an_error_and_so_does_a_name_without_numbers(off, against, end, monkeypatch):
    every = run.read() | {("sharpen", "empty", "noise", "sharp"): [1.0] * 5}
    stored = {key[:3]: v for key, v in every.items() if key[:2] == ("calm", "empty") and key[3] == "0.1"}
    now = {(*key, "now"): [v + off for v in numbers] for key, numbers in stored.items()}
    monkeypatch.setattr(run, "measure", lambda *_: now)
    monkeypatch.setattr(run, "read", lambda: every)
    monkeypatch.setattr(run.logging, "disable", lambda: None)
    monkeypatch.setattr(sys, "argv", ["run.py", "calm", "empty", "--against", against])
    with pytest.raises(SystemExit) as ended:
        run.main()
    assert ended.value.code == end


@pytest.mark.parametrize(("tool", "name"), [("sharpen", "empty"), ("calm", "empty"), ("both", "stars")])
def test_a_version_of_a_sky_is_the_same_in_every_run(tool, name):
    first, second = make(tool, name, 3), make(tool, name, 3)
    assert np.array_equal(first.y, second.y) and not np.array_equal(first.y, make(tool, name, 4).y)


@pytest.mark.parametrize("name", ["stars", "pairs", "corners", "colour", "galaxy", "nebula"])
def test_sharpens_best_answer_has_the_light_of_the_sky(name):
    sky = sharp(name, 0)
    assert sky.truth.sum() == pytest.approx((sky.y - SKY).sum(dtype=float), rel=0.02)


def test_bright_light_has_noise_of_its_own():
    for sky, image in (sharp("stars", 0), "perfect"), (noisy("stars", 0), "y"):
        noise = getattr(sky, image) - SKY - sky.truth
        assert noise[sky.truth > 200].std() > 1.5 * noise[sky.truth < 1].std()


def test_merged_pairs_are_seen_as_one():
    sky = sharp("pairs", 0)
    assert sharpen.parted(sky, gaussian_filter(sky.perfect, 1.3))["pairs under 1 width seen as two"] < 0.3


def test_a_star_that_came_out_double_shows():
    sky = sharp("corners", 0)
    double = lambda light: SKY + paint(sky.at, 1e4, 1.3) + paint(sky.at + [0, 2.5], light, 1.3)
    assert [sharpen.doubled(sky, double(light))["doubled stars"] for light in (1e4, 0)] == [1, 0]


def test_the_classic_methods_are_no_straw_men():
    sky, noise = sharp("stars", 0), noisy("stars", 0)
    sharper, calmer = sharpen.classic(sky), calm.classic(noise)
    assert sharpen.light(sky, sharper)["light"] == pytest.approx(1, abs=0.03)
    assert sharpen.light(sky, sharper)["star width"] < 1.5 and sharpen.invented(sky, sharper)["invented"] < 15
    assert calm.light(noise, calmer)["light"] == pytest.approx(1, abs=0.01)
    assert calm.distance(noise, calmer)["distance"] < 0.4 and calm.invented(noise, calmer)["invented"] < 5


def test_long_stars_are_long():
    sky = sharp("corners", 0)
    long = np.where(np.hypot(*(sky.at - N / 2).T) > 0.75 * N / 2**0.5, 1.5, 1)
    assert sharpen.long(sky, SKY + paint(sky.at, 1e4, 1.3, long=long))["long stars in the corners"] > 0.95
    assert sharpen.long(sky, SKY + paint(sky.at, 1e4, 1.3, long=2.5 - long))["long stars in the corners"] < 0.05
    assert sharpen.length(paint(MIDDLE, 1e4, 3.0, long=1.45)[N // 2 - 8 : N // 2 + 9, N // 2 - 8 : N // 2 + 9]) > 1.35


def test_a_grey_sky_and_a_wrong_tint_show():
    sky = sharp("colour", 0)
    grey = np.broadcast_to(sky.perfect.mean(0), sky.perfect.shape)
    assert sharpen.tints(sky, grey)["colours' noise alike"] > 0.99
    red = SKY + (sky.perfect - SKY) * np.array([1.2, 1, 1])[:, None, None]
    assert sharpen.tints(sky, red)["star colour off"] == pytest.approx(0.1, abs=0.03)
    assert sharpen.tints(sky, red)["faint stars' colour off"] == pytest.approx(0.2, abs=0.03)
    moved = shift(sky.perfect[0], (0, 0.2), mode="nearest")
    larger = affine_transform(sky.perfect[0], [1, 1 - 1 / N], (0, 0.5), mode="nearest")
    aside = [np.stack([red, *sky.perfect[1:]]) for red in (sky.perfect[0], moved, larger)]
    rims = [sharpen.tints(sky, a)["one side against the other"] for a in aside]
    assert rims[0] < 0.02 and min(rims[1:]) > 1


def test_a_coloured_speck_on_a_galaxy_shows():
    sky = sharp("galaxy", 0)
    blue = sky.truth[2] * paint(MIDDLE, 1.0, 2.0) * 10
    specks = sharpen.specks(sky, sky.perfect - blue * np.array([0, 0, 1])[:, None, None])["coloured specks"]
    assert 5 < specks < 15


def best(what: str) -> float:
    return float(what.startswith(("light", "contrast", "colour kept")) and "off" not in what)


@pytest.mark.parametrize("name", ["stars", "linked noise", "nebula", "colour"])
def test_calms_best_answer_scores_as_such(name):
    sky = noisy(name, 0)
    perfect, untouched = (score("calm", name, sky, out) for out in (sky.perfect, sky.y))
    for what, number in perfect.items():
        assert number == pytest.approx(best(what), abs=1e-6), what
    assert untouched["distance"] == pytest.approx(1) and untouched.get("invented", 100) > 50


@pytest.mark.parametrize("name", both.SKIES)
def test_the_best_answer_of_both_scores_as_such(name):
    sky = make("both", name, 0)
    assert np.array_equal(sky.perfect, SKY + sky.truth)
    for what, number in score("both", name, sky, sky.perfect).items():
        assert number == pytest.approx(best(what), abs=1e-6), what


def test_faint_stars_that_turn_grey_lose_their_colour():
    sky = noisy("colour", 0)
    pale = calm.tints(sky, (sky.perfect + sky.perfect.mean(0)) / 2)
    assert pale["colour kept, S/N 4 to 10"] == pytest.approx(0.5, abs=0.03)


def test_calms_wrong_tints_show():
    sky, red = noisy("colour", 0), np.array([1, 0, 0])[:, None, None]
    gradient = 5 * np.linspace(-1, 1, calm.N)
    assert calm.tints(sky, sky.perfect + gradient)["sky colour"] < 0.01
    assert calm.tints(sky, sky.perfect + gradient * red)["sky colour"] > 1
    redder = SKY + (sky.perfect - SKY) * (1 + 0.2 * red)
    assert calm.tints(sky, redder)["star colour off"] == pytest.approx(0.1, abs=0.02)  # mean of 20 % and 0


def test_colour_noise_left_in_the_gas_shows():
    sky = noisy("colour", 0)
    left = calm.tints(sky, sky.perfect + (sky.y - sky.perfect) / 5)
    assert left["sky colour, 4 to 8 px"] == pytest.approx(0.2, abs=0.01)


def test_stripes_are_noise_and_not_part_of_the_best_answer():
    sky, plain = noisy("stripes", 0), noisy("stars", 0)
    rows = np.median(sky.y - plain.y, 1)
    assert rows.std() == pytest.approx(0.4, abs=0.03) and np.array_equal(sky.perfect, plain.perfect)


def test_calms_faults_move_their_own_number():
    sky = noisy("nebula", 0)
    dim = score("calm", "nebula", sky, SKY + 0.9 * (sky.perfect - SKY))
    assert dim["light off, worst 5 %"] == pytest.approx(0.1, abs=0.01)
    for what in ("light", "light, S/N 4 to 5", "light, S/N 5 to 10", "contrast"):
        assert dim[what] == pytest.approx(0.9, abs=0.01), what
    assert dim["invented"] == 0
    soft = score("calm", "nebula", sky, gaussian_filter(sky.perfect, 2))
    assert soft["contrast"] < 0.8 and soft["false structure"] > 0.2


def test_stars_that_are_too_bright_are_off_too():
    sky = noisy("stars", 0)
    some = calm.alone(sky, 50, 1e4)[::5]
    more = paint(some, calm.within(sky, sky.perfect, some), sky.fwhm, size=calm.N)
    assert calm.light(sky, sky.perfect + more)["light off, worst 5 %"] > 0.5


def test_a_point_between_the_stars_is_invented():
    sky = noisy("empty", 0)
    star = paint(np.array([[calm.N / 2, calm.N / 2]]), 1, sky.fwhm, size=calm.N)
    assert calm.invented(sky, sky.perfect + 8 * star / star.max())["invented"] == 1
    assert calm.invented(sky, sky.perfect + 0.1 * star / star.max())["invented"] == 0
