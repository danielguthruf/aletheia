"""The training batches on small files: the targets are right, the losses know it, and both nets learn from them."""

import json
import sys
from itertools import islice, repeat

import numpy as np
import pytest
import torch
from astropy.table import Table
from safetensors.torch import load_file
from scipy.ndimage import center_of_mass
from skies import stamps

from aletheia import calm, sharpen, training
from aletheia.calm import pairs, sim, train
from aletheia.calm.windows import DEPTH, WIDE, P, Tiles, Window, draw_windows
from aletheia.sharpen import optics
from aletheia.sharpen import sim as sharpen_sim
from aletheia.sharpen import train as sharpen_train
from aletheia.sharpen.net import SHARPEST, compress, sky_sigma
from aletheia.simulation import moffat

torch.set_num_threads(4)


def table(path, **columns) -> None:
    Table(columns).write(path)


def star(n: int, fwhm: float) -> np.ndarray:
    v = torch.arange(n) - n // 2
    return moffat(v[:, None], v, fwhm, 4.0).numpy()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    here, rng = tmp_path_factory.mktemp("data"), np.random.default_rng(0)
    wave = np.sin(np.arange(512) / 40)
    clouds = (0.5 + 0.2 * wave[:, None] * wave).astype(np.float16)
    white = lambda *shape: rng.normal(size=shape).astype(np.float32)

    np.save(here / "scenes.npy", np.stack([clouds[:320, :320]] * 2))
    table(here / "scenes.csv", noise=[0.01, 0.02], share=[0.5, 0.5])
    np.save(here / "shapes.npy", np.stack([star(121, w) for w in (3.0, 4.0)]))
    table(here / "shapes.csv", fwhm=[3.0, 4.0])
    (here / "noise").mkdir()
    np.save(here / "noise/a.npy", white(400, 400))
    np.save(here / "noise/a.corners.npy", np.array([[40, 40]]))

    np.save(here / "img.npy", np.stack([100 * clouds * k for k in (1, 10, 100)]))
    np.save(here / "valid.npy", np.full((3, 512, 64), 255, np.uint8))
    np.save(here / "hard.npy", np.zeros((3, 512, 64), np.uint8))
    table(
        here / "meta.csv",
        scale=[1.0, 0.3, 0.5],
        noise=[1.0, 10, 100],
        fwhm=[0.1, 0.11, 0.12],
        extended=[1, 0, 1],
        field=["a", "b", "b"],
    )
    np.save(here / "stars.npy", np.stack([star(257, w) for w in (1.0, 1.5)]))
    table(here / "stars.csv", kind=["measured", "computed"], scale=[1.0, 1.0], fwhm=[1.0, 1.5])
    np.save(here / "noise.npy", white(8, 128, 128))

    light = 20 * wave[:300, None] * np.linspace(0, 1, 300)
    half = lambda: np.float16([white(P, P) + light[:P, :P], white(P, P) + light[:P, :P], np.ones((P, P))])
    (here / "pairs").mkdir()
    np.save(here / "pairs/m1.npy", np.stack([half(), half()]))
    table(here / "pairs.csv", name=["m1"], night=["one"], scale=[1.0], fwhm=[3.0], q=[100.0])
    (here / "r2r").mkdir()
    ones = np.ones((300, 300), np.float32)
    for kind, a in {"y": np.float16(white(300, 300) + light), "var": ones, "ok": ones > 0, "sat": ones < 0}.items():
        np.save(here / f"r2r/m1.{kind}.npy", a)
    np.save(here / "r2r/m1.nps.npy", np.ones((128, 128), np.float32))
    table(here / "r2r.csv", name=["m1"], rig=["one"], scale=[1.0], fwhm=[3.0], q=[100.0])
    return here


def numbers(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(loss) for name, loss in losses.items()}


def test_sharpens_target_is_the_sharp_sky_with_the_same_noise(data):
    skies = sharpen_sim.batches(data, 2, 3, "cpu")
    some = [next(skies) for _ in range(8)]
    for b in some:
        assert numbers(sharpen_train.losses(compress(b.target), b)) == pytest.approx({"px": 0, "light": 0, "stars": 0})
        off = numbers(sharpen_train.losses(compress(b.u), b))
        assert min(off.values()) > 0 and off["px"] <= 1
        assert (b.t < b.width).all()
        told = (b.fwhm / b.width)[b.fwhm > 0]
        assert ((told > 0.84) & (told < 1.19)).all()
    assert 0.75 < max(sharpen_train.star_error(compress(b.u), b) for b in some) <= 1
    more = [(b.target - b.u).mean((1, 2))[b.u.amax((1, 2)) < 300] for b in some]
    assert abs(float(torch.cat(more).median())) < 0.01  # flux is conserved, except in saturated px
    noise = [sky_sigma(b.target)[1] / sky_sigma(b.u)[1] for b in some]
    assert float(torch.cat(noise).median()) == pytest.approx(1, abs=0.2)
    at = [b.stars > 0 for b in some]
    sharper = torch.cat([b.target[s] / b.u[s] for b, s in zip(some, at, strict=True)])
    assert len(sharper) > 20 and sharper.median() > 1.5
    told = [
        u[clipped].min() / u.max() for b in some for u, clipped in zip(b.u, b.clipped, strict=True) if clipped.any()
    ]
    assert told and min(told) > 0.8


def test_sharpens_input_and_target_have_the_very_same_noise(data):
    skies, off = sharpen_sim.batches(data, 2, 5, "cpu"), []
    for b in (next(skies) for _ in range(4)):
        dark = b.u < b.u.flatten(1).median(1).values[:, None, None]  # the wings of stars differ by more than noise
        off.append((b.target - b.u)[dark].abs().median() / (b.u - b.u.roll(1, 2))[dark].abs().median())
    assert min(off) < 0.1  # independent noise would give 1


@pytest.mark.parametrize(("wide", "ratio", "narrow"), [(4, 3, 4 / 3), (2, 4, SHARPEST)])
def test_sharpened_stars_are_as_narrow_as_the_net_is_told(wide, ratio, narrow):
    g = optics.Grid(0, "cpu")
    star = optics.unit(moffat(g.y, g.x, torch.full((1, 1, 1), float(wide)), 3.0))
    fine, fwhm, t = optics.narrowed(g, star, torch.tensor([float(ratio)]))
    _, at, level = optics.profile(g, optics.to_grid(fine))
    found = [float(v) for v in (fwhm, t, optics.full_width(at, level))]
    assert found == pytest.approx([wide, narrow, narrow], rel=0.03)


def test_stored_stars_are_as_wide_as_told(data):
    g = optics.Grid(1, "cpu")
    shapes, fwhm = sharpen_sim.Stock(data, "cpu").bank.pick(g, 4)
    _, at, level = optics.profile(g, shapes)
    assert optics.full_width(at, level).numpy() == pytest.approx(fwhm.flatten().numpy(), rel=0.05)


def test_stars_shall_become_as_narrow_as_the_net_is_told_and_the_px_themselves(data):
    g = optics.Grid(1, "cpu")
    shapes = optics.draw_shapes(g, sharpen_sim.Stock(data, "cpu").bank, 8)
    _, at, level = optics.profile(g, optics.to_grid(shapes.fine))
    wide = optics.full_width(at, level) / (shapes.t**2 + 0.46).sqrt()
    assert float(wide.median()) == pytest.approx(1.05, abs=0.1)


def test_what_spoils_a_star_leaves_its_light_in_its_place():
    """Slipped frames, misaligned optics, and the interpolation of stacking programs."""
    g, wide = optics.Grid(1, "cpu"), torch.full((6,), 4.0)
    star, spot = torch.fft.rfft2(optics.unit(moffat(g.y, g.x, 4.0, 6.0))) * g.box, torch.full((6, 2), 100.3)
    at = g.splat(optics.Points(torch.arange(6), spot, torch.full((6,), 1e3)), 6) * star
    for spoilt in (at * optics.slipped(g, 6, wide), at * optics.traced(g, 6, 0.4 * wide[:, None]) * g.edge):
        for a in optics.to_px(spoilt):
            assert a.sum() == pytest.approx(1e3, rel=0.01)
            assert center_of_mass(a.numpy()) == pytest.approx([100.3, 100.3], abs=0.1)
    stacked = optics.stack(g, optics.subs(at), torch.full((6,), 1e3))
    assert abs(stacked - optics.to_px(at)).max() < 0.02 * optics.to_px(at).max()


def test_frames_slip_only_where_four_stars_show_it_and_noise_counts_1(data):
    g, b = optics.Grid(1, "cpu"), 8
    shapes = optics.draw_shapes(g, sharpen_sim.Stock(data, "cpu").bank, b)
    across, ramp = sharpen_sim.slope(g, b)

    def slips(n: int) -> bool:
        stars = optics.Points(torch.arange(b).repeat(n), torch.full((n * b, 2), 160.0), torch.full((n * b,), 1e5))
        bad = [sharpen_sim.slip_some(g, shapes, across, ramp, stars)[0].bad for _ in range(4)]
        return not all(torch.equal(k, shapes.bad) for k in bad)

    assert slips(4) and not slips(3)
    assert sharpen_sim.grain(g, [], b)[:, 32:-32, 32:-32].std((1, 2)) == pytest.approx(np.ones(b), abs=1e-3)


def test_a_narrow_corner_star_has_no_cross():
    g = optics.Grid(0, "cpu")
    star = optics.corner_shapes(g, 4, torch.full((4, 1, 1), 0.8), torch.full((4, 1, 1), 4.0))
    far = star * (torch.hypot(g.y, g.x) > 20)
    assert (far.amax((1, 2)) < 1e-6 * star.amax((1, 2))).all()


def test_calm_is_asked_for_what_can_be_known(data, monkeypatch):
    """A star that drowns in the noise is blurred, a clear one stays."""
    v = torch.arange(P)
    stars = [light * moffat(v[:, None] - P // 2, v - x, 3.0, 4.0) for light, x in ((0.8, 60), (30, 190))]
    noise = torch.randn(1, P, P, generator=torch.manual_seed(0))
    known = sim.knowable(sum(stars)[None], noise, sum(stars)[None], torch.tensor([3.0]))[0]
    faint, clear = (
        (known[:, half].max() / star.max(), known[:, half].sum() / star.sum())
        for star, half in zip(stars, (slice(0, 120), slice(120, P)), strict=True)
    )
    assert faint == pytest.approx((0.1, 1), abs=0.1) and clear == pytest.approx((1, 1), abs=0.03)
    monkeypatch.setattr(sim, "knowable", lambda clean, *_: torch.zeros_like(clean))
    b = next(sim.made(data, sim.Stock(data, "cpu"), 2, np.random.default_rng(1), giants=False, workers=0))
    assert float(b.target.diff(dim=3).abs().max()) < 0.02  # no more than the slope of the background


@pytest.mark.parametrize("giants", [False, True])
def test_calms_target_is_the_sky_without_noise(data, giants):
    skies = sim.made(data, sim.Stock(data, "cpu"), 2, np.random.default_rng(4), giants, workers=0)
    some = [next(skies) for _ in range(sim.TOGETHER)]
    b = next(b for b in some if len(b.stars))
    right = numbers(train.losses(b.target, b))
    assert right == pytest.approx(dict.fromkeys(("px", "band", "coarse", "light", "size"), 0))
    assert train.losses(b.x, b)["px"] == pytest.approx(1, abs=0.2)
    if giants:  # the light has its own noise
        noise = torch.cat([((b.x - b.target) / b.var.sqrt())[b.var > 4] for b in some])
        assert float(noise.std()) == pytest.approx(1, abs=0.15)
    r, light = sim.APERTURE, []
    near = np.hypot(*np.mgrid[-r : r + 1, -r : r + 1]) <= r
    for b in some:
        patch, place, listed = b.stars[:, 0].long().numpy(), b.stars[:, 1:3].numpy(), b.stars[:, 3].numpy()
        seen = stamps(b.target[:, 0].numpy(), place, r)[patch, np.arange(len(patch))]
        far = np.hypot(*(place[:, None] - place).transpose(2, 0, 1)) + 1e3 * (patch[:, None] != patch)
        alone = (far <= 2 * r).sum(1) == 1
        light += list(((seen * near).sum((1, 2)) / listed)[alone])
    assert np.median(light) == pytest.approx(1, abs=0.1)  # gas adds a little


def test_calm_is_told_the_scale_and_the_star_width_and_gaps_do_not_count(data, monkeypatch):
    monkeypatch.setattr(sim, "COARSER", 0)
    monkeypatch.setattr(sim, "BLANK", 0)
    monkeypatch.setattr(sim, "FWHM", (3.0, 3.0))
    valid, none = np.ones((2, WIDE, WIDE), np.float32), np.array([-1, -1])
    valid[:, WIDE // 2 - 9 : WIDE // 2 + 9, WIDE // 2 - 9 : WIDE // 2 + 9] = 0
    w = Window(100 + 0 * valid, valid, np.array([0.5, 2.0]), np.array([0.1, 0.1]), none)
    b = sim.simulate(w, sim.Stock(data, "cpu"), np.random.default_rng(0), False)
    assert b.cond.tolist() == [pytest.approx([-1, 0]), pytest.approx([1, 0])]  # .5 and 2"/px
    middle = np.s_[:, 0, P // 2 - 6 : P // 2 + 6, P // 2 - 6 : P // 2 + 6]
    assert not b.var[middle].any() and (b.var > 0).float().mean() > 0.9
    for told, var in zip(b.noise**2 - 1, b.var - 1, strict=True):
        assert told.median() > 0.02 and 0.4 < var.median() / told.median() < 1.1


def test_what_calm_can_know_ends_without_an_edge():
    """Light around a clear star stays, faint gas farther out is blurred."""
    rng, v, width = torch.Generator().manual_seed(0), torch.arange(P) - P // 2, torch.tensor([3.0])
    star = 300 * moffat(v[:, None], v, 3.0, 4.0)[None]
    noise, gas = (torch.randn(1, P, P, generator=rng) for _ in range(2))
    clean = star + 1.5 * sim.blurred(gas, torch.tensor([2.0]))
    changed = (sim.knowable(clean, noise, star, width) - clean)[0]
    near = changed[P // 2 - 9 : P // 2 + 9]
    steps = near.diff(dim=1).abs().mean(0)
    assert near[:, P // 2 - 3 : P // 2 + 4].abs().max() < 0.02 and steps[:80].mean() > 0.02
    assert steps[P // 2 + 9 : P // 2 + 16].max() < 1.5 * steps[:80].mean()


def test_each_window_is_cut_from_the_tile_that_its_numbers_belong_to(data):
    stored, meta = Tiles(data), Table.read(data / "meta.csv")
    small, large = stored.weight[2], stored.weight[1]
    assert small == pytest.approx(2**0.5 * large) and stored.weight[0] < 0.5 * large
    tiles = draw_windows(stored, 30, np.random.default_rng(0), False)
    fwhm = tiles.own * tiles.scale
    j = abs(fwhm[:, None] - meta["fwhm"]).argmin(1)
    assert fwhm == pytest.approx(np.asarray(meta["fwhm"])[j]) and len(set(j)) == 3
    depth = np.median(tiles.image, (1, 2)) / 50 / (tiles.scale / meta["scale"][j])
    assert (depth > 0.8 * DEPTH[0]).all() and (depth < 1.2 * DEPTH[1]).all()


@pytest.mark.parametrize("real", [pairs.half_stacks, pairs.noisier])
def test_a_real_target_shows_the_same_sky_with_noise_of_its_own(data, real):
    rng = np.random.default_rng(2)
    b = pairs.batch(islice(real(data, rng, "cpu"), 6), rng)
    off = ((b.x - b.target) / (1 + b.var).sqrt())[b.var > 0]
    assert float(off.var()) == pytest.approx(1, abs=0.05)
    both = b.cond[:, 0] + b.cond[:, 1]
    assert both.numpy() == pytest.approx(float(both[0]), abs=0.1)
    assert "real px" in train.losses(b.target, b)
    large = pairs.batch([(*torch.ones(3, P, P), 100.0, 5.5, 3.0)], rng)
    assert float(large.cond[0, 0]) == pytest.approx(np.log2(3))  # limited to 3"/px, as in the tool


def test_a_part_of_the_noise_is_real(data):
    stock, rng = sim.Stock(data, "cpu"), np.random.default_rng(0)
    stock.noise[:] = torch.nan
    frames = [(torch.full((400, 400), torch.nan), np.array([[40, 40]]))]
    windows = draw_windows(Tiles(data), 8, rng, False)
    for noisy in (sharpen_sim.grain(optics.Grid(0, "cpu"), frames, 30), sim.simulate(windows, stock, rng, False).x):
        assert 0.1 < noisy.isnan().flatten(1).any(1).float().mean() < 0.9


def test_an_error_like_the_noise_counts_1_and_a_tenth_of_a_stars_light_01():
    y, x = np.meshgrid(np.arange(40, P - 30, 40), np.arange(40, P - 30, 40))
    r, n = sim.APERTURE, y.size
    at = np.arange(-r, r + 1)
    one = star(len(at), 3.0) * (np.hypot(at[:, None], at) <= r)
    light, light_r2 = one.sum(), (one * (at[:, None] ** 2 + at**2)).sum()
    columns = [np.zeros(n), y.ravel(), x.ravel(), *(np.full(n, v) for v in (light, light_r2, 7))]
    stars = torch.tensor(np.stack(columns, 1))
    image = torch.zeros(1, 1, P, P)
    for i, j in zip(y.ravel(), x.ravel(), strict=True):
        image[0, 0, i - r : i + r + 1, j - r : j + r + 1] += torch.tensor(one)
    b = sim.Batch(image, image, image, image, torch.full_like(image, 4), stars.float())

    noise = 2 * torch.randn(image.shape, generator=torch.manual_seed(0))
    terms = numbers(train.losses(image + noise, b))
    assert (terms["px"], terms["band"], terms["coarse"]) == pytest.approx((1, train.BAND, train.COARSE), rel=0.15)
    terms = numbers(train.losses(0.9 * image, b))
    assert (terms["light"], terms["size"]) == pytest.approx((0.01 * train.LIGHT, 0), abs=1e-6)


def test_a_square_is_turned_and_mirrored_in_eight_ways():
    a = torch.arange(9).view(3, 3)
    assert len(sim.turned([a] * 8, np.arange(8)).unique(dim=0)) == 8


def learnt(tool, net: torch.nn.Module, losses, b, out) -> torch.nn.Module:
    """The net's file after six steps on one batch. The loss has to fall and every weight to move."""

    def error() -> float:
        torch.manual_seed(0)
        return sum(losses(b).values()).item()

    start, before = {k: v.clone() for k, v in net.state_dict().items()}, error()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0)
    training.fit(net, lambda first: repeat(b), losses, opt, torch.optim.lr_scheduler.ConstantLR(opt, 1), 6, out, {})
    assert error() < before
    assert [k for k, v in net.state_dict().items() if torch.equal(v, start[k])] == []
    again, stored = tool.load_net(out / "net_6.safetensors", "cpu"), load_file(out / "net_6.safetensors")
    assert again.config == net.config and all(torch.equal(again.state_dict()[k], v) for k, v in stored.items())
    return again


def test_sharpens_net_learns_and_its_file_sharpens(data, tmp_path):
    torch.manual_seed(0)
    net, b = sharpen.Net(4, (1, 1, 1, 1), 1, (1, 1, 1, 1)), next(sharpen_sim.batches(data, 2, 3, "cpu"))
    see = lambda b: net(b.u, b.clipped, b.t, b.fwhm)
    assert torch.equal(see(b), compress(b.u))  # untrained, it changes nothing
    again = learnt(sharpen, net, lambda b: sharpen_train.losses(see(b), b), b, tmp_path)
    y = 100 + np.random.default_rng(0).normal(size=(256, 256))
    assert np.isfinite(sharpen.sharpen_image(y, fwhm=3.0, net=again)).all()


def test_calms_net_learns_and_its_file_calms(data, tmp_path):
    torch.manual_seed(0)
    net, rng = calm.Net((4, 8, 16, 32)), np.random.default_rng(1)
    b = next(sim.made(data, sim.Stock(data, "cpu"), 2, rng, giants=False, workers=0))
    again = learnt(calm, net, lambda b: train.losses(net(b.x, b.noise, b.cond), b), b, tmp_path)
    assert np.isfinite(calm.calm_image(100 + rng.normal(size=(256, 256)), 1.0, fwhm=3.0, net=again)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the training needs a card")
@pytest.mark.parametrize(("tool", "script"), [(sharpen, sharpen_train), (calm, train)])
def test_a_training_goes_on_after_a_stop_as_if_there_was_none(tool, script, data, tmp_path, monkeypatch):
    monkeypatch.setattr(training, "SAFE", 20)
    monkeypatch.setattr(training, "LOG", 1)
    monkeypatch.setattr(torch, "compile", lambda net: net)  # takes a minute
    monkeypatch.setattr(sys, "argv", ["train.py", str(data), str(tmp_path), "--steps", "40", "--batch", "2"])

    def rates() -> list[float]:
        script.main()
        return [json.loads(row)["rate"] for row in (tmp_path / "log.jsonl").read_text().splitlines()]

    batches, seeds = script.batches, []
    monkeypatch.setattr(script, "batches", lambda *a: seeds.append(a[2]) or batches(*a))
    with monkeypatch.context() as power:
        power.setattr(script, "batches", lambda *a: seeds.append(a[2]) or islice(batches(*a), 25))
        stopped = rates()
    whole = rates()  # steps 21 to 25 again
    assert seeds[0] != seeds[1]
    assert len(whole) == 40 and whole[:25] == stopped and len(set(whole[20:25])) == 5
    assert tool.load_net(tmp_path / "net_40.safetensors", "cpu").config == tool.Net().config
