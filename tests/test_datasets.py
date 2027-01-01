"""The dataset scripts on simulated images with known truth."""

import gzip
import io
from itertools import islice

import calm_tiles
import halves
import numpy as np
import products
import pytest
import scenes
import shapes
import tiles
from astropy.io import fits
from astropy.table import Table
from products import Tile

from aletheia.calm.measure import AS_GAUSSIAN, AS_MOFFAT
from aletheia.calm.pairs import batch, half_stacks, noisier
from aletheia.filters import mad

TELESCOPES = products.rows(products.HERE / "telescopes.csv", shapes.Telescope)


def dot(shape: tuple[int, int], y: float, x: float, fwhm: float) -> np.ndarray:
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-4 * np.log(2) * ((yy - y) ** 2 + (xx - x) ** 2) / fwhm**2).astype(np.float32)


def width(star: np.ndarray) -> float:
    """At half maximum."""
    return 2 * (np.count_nonzero(star > star.max() / 2) / np.pi) ** 0.5


def test_an_interrupted_download_goes_on(tmp_path, monkeypatch):
    whole, asked = bytes(range(200)), []

    def urlopen(request, timeout):
        a, b = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        asked.append((a, b))
        # the first answer is cut off, the second is empty
        answer = io.BytesIO(whole[a : (a + 20, a, b + 1)[min(len(asked), 3) - 1]])
        answer.status = 206
        return answer

    monkeypatch.setattr(products.urllib.request, "urlopen", urlopen)
    file = "https://archive/x.fits#bytes=0-49,100-149", 100, "", tmp_path / "x.fits"
    with pytest.raises(OSError, match="sends nothing more"):
        products.download(*file)
    assert products.download(*file).read_bytes() == whole[:50] + whole[100:150]
    assert asked == [(0, 49), (20, 49), (20, 49), (100, 149)]
    with pytest.raises(OSError, match="not the file that the table names"):
        products.download(file[0], 100, "0" * 64, tmp_path / "y.fits")


def test_from_an_image_of_an_archive_to_what_the_nets_train_on(tmp_path, monkeypatch, capsys):
    """One of the two products in the table: gas under noise, a listed star, and a gap."""
    monkeypatch.setattr(products, "HERE", tmp_path)
    monkeypatch.setattr(tiles, "HERE", tmp_path)
    row = {"field": "f", "url": "f", "size": 0, "sha256": "", "url2": "", "size2": 0, "sha2562": "", "bin": 1}
    row |= {"scale": 0.5, "fwhm": 0.1, "to_ujy": 2, "gain": 0.5, "pedestal": 10, "rim": 2, "limit": 1e6, "burnt": "inf"}
    row |= {"floor": 0, "rays": 0, "share": 1, "calm": 1, "licence": "", "credit": ""}
    Table([{"product": name} | row for name in ("here", "not yet")]).write(tmp_path / "products.csv")
    tile = {"y": 100, "x": 130, "noise": 1.0, "structure": 1.0, "state": "good", "trails": "0:-150", "lines": ""}
    Table([{"product": name} | tile for name in ("here", "not yet")]).write(tmp_path / "tiles.csv")
    with gzip.open(tmp_path / "stars.csv.gz", "wt") as f:
        f.write("product,x,y,r,star\nhere,340,300,12,1\nhere,520,250,16,1\n")
    monkeypatch.setattr(tiles, "released", lambda name, _: tmp_path / name)

    gas = 50 + 200 * dot((800, 800), 400, 400, 300)
    burnt = np.minimum(1e5 * dot(gas.shape, 250, 520, 6), 9000)
    image = 5 + gas + 3000 * dot(gas.shape, 300, 340, 4) + burnt + np.random.default_rng(0).normal(size=gas.shape)
    image[450:480, 500:530] = np.nan
    (tmp_path / "raw").mkdir()
    fits.writeto(tmp_path / "raw/here.0.fits", image.astype(np.float32))
    tiles.main(tmp_path / "raw", tmp_path / "tiles", ["here"])
    assert "times the noise" not in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not in products.csv: her"):
        tiles.main(tmp_path / "raw", tmp_path / "tiles", ["her"])
    scenes.main(tmp_path / "tiles", tmp_path)
    calm_tiles.main(tmp_path / "tiles", tmp_path)

    (clean,), *bits = (np.load(tmp_path / f"tiles/here/{name}.npy") for name in ("image", "valid", "star"))
    (valid, star), true = (np.unpackbits(b[0], axis=-1) > 0 for b in bits), gas[100:612, 130:642]
    assert not valid[350:380, 370:400].any() and valid.mean() > 0.98
    assert star[200, 210] and not star[210, 190:200].any()
    assert not valid[145:156, 385:396].any()  # saturated
    assert not valid[:, 104:109].any() and valid[:, 101].mean() > 0.95  # trail
    away = valid & (dot(valid.shape, 200, 210, 30) + dot(valid.shape, 150, 390, 60) < 1e-3)
    assert np.square(clean - true)[away].mean() ** 0.5 < 0.3  # sigma
    assert abs((clean - true)[:, [101, 102, 110, 111]][away[:, [101, 102, 110, 111]]].mean()) < 0.2  # beside the trail
    assert clean[200, 210] == pytest.approx(3000 + true[200, 210], rel=0.02)
    (scene,) = np.load(tmp_path / "scenes.npy")
    assert scene.shape == (320, 320) and scene[125, 131] < 1
    meta = Table.read(tmp_path / "meta.csv")
    assert set(meta["product"]) == {"here"} and max(meta["level"]) > 1
    for name, of_the_tile in (("scale", 0.5), ("noise", 1.0)):
        assert np.asarray(meta[name]) == pytest.approx(of_the_tile * np.asarray(meta["level"]))
    assert {"noise", "share"} <= set(Table.read(tmp_path / "scenes.csv").colnames)
    assert {"scale", "noise", "fwhm", "extended"} <= set(meta.colnames)


def test_a_star_behind_a_telescope_is_a_little_wider_than_the_air_makes_it():
    t = next(t for t in TELESCOPES if t.net == "sharpen" and t.track == "none")
    star = shapes.shape(t)
    assert star.sum() == pytest.approx(1) and star.argmax() == star.size // 2
    assert t.seeing < width(star) < 1.4 * t.seeing


def test_without_air_a_star_is_as_wide_as_the_aperture_makes_it_and_vanes_take_light():
    t = next(t for t in TELESCOPES if t.colour == "G")
    none = dict.fromkeys(("hole", "blades", "cable", "seeing", "scatter", "defocus"), 0)
    none |= {f"{error}_{axis}": 0 for error in ("astig", "coma", "trefoil") for axis in "yx"}
    t = t._replace(net="sharpen", scale=0.1, aperture=100, vanes="", **none)
    airy = 1.03 * 530e-9 / 0.1 * 206265 / 0.1  # wavelength over aperture
    assert width(shapes.shape(t)) == pytest.approx(airy, rel=0.05)


def test_larger_pixels_keep_the_light():
    image = np.random.default_rng(0).random((2, 512, 512)).astype(np.float16)
    row = lambda x: Tile("p", 0, x, 1.0, 1.0, "good", "", "")
    whole = tiles.paste(image, [row(0), row(512)], 0, 0, 768)
    assert np.array_equal(whole[:512, 512:], image[1][:, :256]) and not whole[512:].any()
    small = tiles.shrink(whole, 320)
    assert small.sum() == pytest.approx(whole.sum(), rel=1e-5)
    assert small[0, 300] > 0 and not small[300].any()
    assert small[0, 0] == pytest.approx(np.kron(whole[:3, :3], np.ones((5, 5)))[:12, :12].sum() / 25, rel=1e-5)


def test_the_noise_of_an_image_is_measured_beside_its_gas_and_gaps():
    image = 3 * np.random.default_rng(0).normal(size=(640, 640)) + 900 * dot((640, 640), 100, 100, 200)
    image[300:, 200:260] = np.nan
    assert tiles.noise_in(image, np.isfinite(image)) == pytest.approx(3, rel=0.05)


def test_a_tile_loses_its_noise_and_keeps_its_gas():
    gas = 100 * dot((512, 512), 200, 300, 60)
    left = tiles.denoise(gas + np.random.default_rng(0).normal(0, 2, gas.shape).astype(np.float32), np.float32(2))
    assert (left - gas)[300:].std() < 0.15 * 2 and left.max() == pytest.approx(100, abs=3)


def test_a_cut_adds_up_px_and_knows_gaps_and_burnt_out_stars():
    image = np.ones((400, 400), np.float32)
    image[100:110, 200:210], image[300, 300] = 5000, np.nan
    p = products.rows(products.HERE / "products.csv", products.Product)[0]
    p = p._replace(bin=2, to_ujy=3, rim=0, floor=0, limit=np.inf, rays=0)
    raw = products.Raw(image, None, products.reach(image, 1000), 1)
    seen = products.cut(raw, p, 20, 60, 160)
    assert seen.light[0, 0] == 4 * 3 and seen.good[0, 0]
    assert not seen.good[130, 90] and not seen.burnt[130, 90]  # the gap
    assert not seen.good[32, 42] and seen.burnt[32, 42]  # the star, and 10 px beside it
    assert seen.burnt[32, 52] and not seen.burnt[32, 70]
    assert not seen.good[:, 140:].any() and seen.good[:, 100:140].mean() > 0.99

    flags, exposure = np.zeros(image.shape, np.int32), np.full(image.shape, 2, np.float32)
    flags[50:52, 140:142], flags[50:52, 180:182], exposure[50:52, 140:142] = 1, 1 << 4, 0.5  # broken, sound, short
    seen = products.cut(raw._replace(second=flags), p, 20, 60, 160)
    assert not seen.good[5, 10] and seen.good[5, 30] and seen.good[5, 20]
    seen = products.cut(raw._replace(second=exposure), p._replace(floor=1), 20, 60, 160)
    assert not seen.good[5, 10] and seen.good[5, 30]


def test_a_cosmic_ray_is_no_light_and_a_star_is():
    image = 10 + 500 * dot((128, 128), 40, 60, 3) + np.random.default_rng(0).normal(size=(128, 128))
    image[80, 20] = 500
    ray = products.cosmic_rays(image, np.ones_like(image), np.ones(image.shape, bool))
    assert ray[80, 20] and not ray[40, 60] and ray.mean() < 0.01


def test_a_trail_lies_where_the_table_says():
    """Its normal is at 30 degrees and 100 px long."""
    along, middle = np.arange(-200, 201, 50), tiles.WINDOW // 2
    y, x = middle + 100 * 0.5 + along * 0.866, middle + 100 * 0.866 - along * 0.5
    trail = tiles.near_lines("30:100", 3)
    assert trail[np.rint(y).astype(int), np.rint(x).astype(int)].all() and trail.mean() < 0.02


def test_scenes_have_no_stars():
    gas = 1 + dot((512, 512), 200, 300, 200)
    star, unlisted = dot((512, 512), 256, 256, 6), dot((512, 512), 100, 100, 4)
    found, _, spots = scenes.scene(gas + 50 * star + 5 * unlisted, star < 1e-4)
    wanted, _, _ = scenes.scene(gas, np.ones_like(gas, bool))
    assert 0 < spots < 0.01
    assert abs(found - wanted).max() < 0.05


def test_stars_that_differ_between_the_halves_are_no_noise():
    rng, shape = np.random.default_rng(0), (768, 768)
    light, differs = 200 * dot(shape, 384, 384, 384), np.zeros(shape)
    for y, x in rng.uniform(30, 738, (60, 2)):
        near = 1000 * 10 ** rng.uniform(0, 1) * np.stack([dot(shape, y, x, 9), 0.81 * dot(shape, y, x, 10)])
        light, differs = light + near[0], differs + near[0] - near[1]
    noise = rng.normal(size=shape) * np.sqrt(1 + light / 100)
    var = halves.variance(noise + differs, light, np.ones(shape, bool))
    gas = (abs(differs) < 0.1) & (light > 100)
    assert np.median(var[gas] / (1 + light[gas] / 100)) < 1.5  # 45 if the light of the stars counts


@pytest.mark.parametrize("level", [100, -3])  # with and without its sky
def test_noise_and_pairs_of_two_halves(level, tmp_path, monkeypatch):
    monkeypatch.setattr(halves, "WINDOWS", 20)
    rng, shape = np.random.default_rng(0), (1024, 1024)
    sky = 100 + 20 * dot(shape, 500, 500, 400)
    changed = {"a": 0, "b": 15 + np.linspace(0, 20, 1024)}
    for y, x in rng.uniform(40, 984, (60, 2)):
        sky += rng.uniform(100, 400) * dot(shape, y, x, 3)
    for name, weight in (("a", 1), ("b", 4)):
        noise = rng.normal(size=shape) * np.sqrt(sky / 100 / weight)
        header = fits.Header({"XPIXSZ": 3.76, "FOCALLEN": 800})
        planes = [
            fits.PrimaryHDU(np.float32(7 * (sky - 100 + level + changed[name] + noise)), header),
            fits.ImageHDU(np.full(shape, weight, np.float32), name="WEIGHT"),
        ]
        fits.HDUList(planes).writeto(tmp_path / f"{name}.fits")
    row = {"name": "33", "night": "n", "rig": "r", "a": str(tmp_path / "a.fits"), "b": str(tmp_path / "b.fits")}
    Table([row]).write(tmp_path / "halves.csv")
    halves.main(tmp_path / "halves.csv", tmp_path)

    calm = tmp_path / "calm"
    (night,), (both,) = (Table.read(calm / name) for name in ("pairs.csv", "r2r.csv"))
    assert np.interp(night["fwhm"], AS_GAUSSIAN, AS_MOFFAT) == pytest.approx(3, rel=0.05)
    assert night["q"] == pytest.approx(level, abs=3)
    z = np.load(tmp_path / "sharpen/noise/33.npy").astype(np.float32)
    assert z.std() == pytest.approx(1, abs=0.01)
    assert len(np.load(tmp_path / "sharpen/noise/33.corners.npy")) > 500 and len(np.load(calm / "noise.npy")) > 500
    a, b, var = np.moveaxis(np.load(calm / "pairs/33.npy").astype(np.float32), 1, 0)
    assert np.median(var[var > 0]) == pytest.approx(0.25, rel=0.1)
    assert ((a - b)[var > 0] / np.sqrt(1 + var[var > 0])).std() == pytest.approx(1, abs=0.1)
    assert both["q"] == pytest.approx(5**0.5 * night["q"], rel=0.05)
    y, var, ok = (np.load(calm / f"r2r/33.{key}.npy") for key in ("y", "var", "ok"))
    miss = (y - (sky - 100) * 5**0.5)[ok] / np.sqrt(var.astype(np.float32)[ok])
    assert mad(miss) == pytest.approx(1, abs=0.1)
    for learn in (half_stacks, noisier):
        b = batch(islice(learn(calm, rng, "cpu"), 2), rng)
        assert b.x.isfinite().all() and b.noise.isfinite().all()
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="no noise"):
        halves.read(row["a"], row["a"])
