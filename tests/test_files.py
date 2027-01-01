"""Reading and writing files, the command line, and fetching the weights."""

import math
from email.message import Message
from urllib.error import HTTPError

import numpy as np
import pytest
from astropy.io import fits
from scipy import ndimage

from aletheia import cli, files, nets
from aletheia.calm import calm_image
from aletheia.filters import blur, highest
from aletheia.sharpen import load_net, sharpen_image


def save(path, data, **header):
    fits.writeto(path, data, fits.Header(header))
    return path


def sky(noise: float = 1, level: float = 100, shape: tuple[int, int] = (200, 200)) -> np.ndarray:
    return np.random.default_rng(0).normal(level, noise, shape)


@pytest.fixture
def tool(monkeypatch):
    """The command with a tool that returns the image unchanged."""
    monkeypatch.setattr("aletheia.sharpen.load_net", lambda *a: None)
    monkeypatch.setattr("aletheia.sharpen.sharpen_image", lambda image, **k: image)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["aletheia", "sharpen", *map(str, args)])
        cli.main()

    return run


@pytest.mark.parametrize("shape", [(200, 300), (3, 200, 300)])
def test_a_file_keeps_its_shape_and_header(tmp_path, tool, shape):
    y = np.random.default_rng(0).random(shape, np.float32)
    tool(save(tmp_path / "in.fits", y, OBJECT="M 51", CRVAL1=202.5, CHECKSUM="old", DATAMAX=9.0), tmp_path / "out.fits")
    out, header = fits.getdata(tmp_path / "out.fits", header=True)
    assert out.dtype.kind == "f" and out.itemsize == 4 and np.allclose(out * header["HEADROOM"], y)
    assert (header["OBJECT"], header["CRVAL1"]) == ("M 51", 202.5) and "sharpen" in str(header["HISTORY"])
    assert not {"CHECKSUM", "DATAMAX"} & set(header)


def test_sharpening_twice_is_told_and_the_header_stays_true(tmp_path, tool, caplog):
    y = np.random.default_rng(0).random((200, 300), np.float32)
    tool(save(tmp_path / "in.fits", y), tmp_path / "once.fits")
    assert not caplog.messages
    tool(tmp_path / "once.fits", tmp_path / "twice.fits")
    out, header = fits.getdata(tmp_path / "twice.fits", header=True)
    assert np.allclose(out * header["HEADROOM"], y) and "sharpened before" in caplog.text


def test_sharpening_after_calm_is_told(tmp_path, tool, caplog):
    header = {"HISTORY": f"aletheia {cli.VERSION} calm in.fits out.fits"}
    tool(save(tmp_path / "in.fits", np.ones((200, 300)), **header), tmp_path / "out.fits")
    assert "sharpen first" in caplog.text


def test_a_wrong_shape_is_told_before_the_weights_are_fetched(tmp_path, tool, monkeypatch):
    monkeypatch.setattr("aletheia.sharpen.load_net", lambda *a: pytest.fail("fetched"))
    with pytest.raises(SystemExit, match="in.fits is too small"):
        tool(save(tmp_path / "in.fits", np.ones((90, 90))), tmp_path / "out.fits")


@pytest.mark.parametrize("kind", ["uint16", ">f4", ">f8", "int32"])
def test_every_number_format_gives_the_same_image(tmp_path, kind):
    y = np.arange(60000).reshape(200, 300)
    got, _ = files.read(save(tmp_path / "in.fits", y.astype(kind)))
    assert got.dtype == np.float32 and np.array_equal(got, y)


def test_an_image_laid_on_its_side_can_be_measured():
    assert files.fill(sky(shape=(200, 210)).T)[0].flags.c_contiguous


def test_an_image_in_an_extension_keeps_the_main_header(tmp_path):
    y = np.arange(60000, dtype=np.float32).reshape(200, 300)
    main = fits.PrimaryHDU(header=fits.Header({"FOCALLEN": 800.0, "OBJECT": "field"}))
    fits.HDUList([main, fits.ImageHDU(y, fits.Header({"OBJECT": "M 51"}))]).writeto(tmp_path / "in.fits")
    files.write(tmp_path / "out.fits", *files.read(tmp_path / "in.fits"))
    out, header = fits.getdata(tmp_path / "out.fits", header=True)
    assert np.array_equal(out, y) and (header["FOCALLEN"], header["OBJECT"]) == (800, "M 51")


def test_calm_asks_for_a_scale_that_the_header_lacks(tmp_path, monkeypatch):
    image = save(tmp_path / "in.fits", np.ones((200, 300)))
    monkeypatch.setattr("sys.argv", ["aletheia", "calm", str(image), str(tmp_path / "out.fits")])
    with pytest.raises(SystemExit, match="--scale"):
        cli.main()


def test_every_option_and_the_header_reach_the_tools(tmp_path, monkeypatch):
    seen, there = [], {"XPIXSZ": 3.76, "FOCALLEN": 800.0, "SATURATE": 0.9}
    image = save(tmp_path / "in.fits", np.ones((3, 200, 300)), **there)
    other = save(tmp_path / "other.fits", np.full((3, 200, 300), 2))
    for tool in ("sharpen", "calm"):
        monkeypatch.setattr(f"aletheia.{tool}.load_net", lambda path, device: (path, device))
        monkeypatch.setattr(f"aletheia.{tool}.{tool}_image", lambda y, *a, **k: seen.append((*a, *k.values())) or y)

    def told(tool: str, *options: str) -> tuple:
        monkeypatch.setattr("sys.argv", ["aletheia", tool, str(image), str(tmp_path / f"{len(seen)}.fits"), *options])
        cli.main()
        return seen[-1]

    assert told("sharpen") == (0.28, None, (None, None), False)
    assert told("sharpen", "--sharpness", ".5", "--fwhm", "4", "--quick") == (0.5, 4, (None, None), True)
    assert told("sharpen", "--net", str(other), "--device", "cpu")[2] == (other, "cpu")
    # not the header's SATURATE: stacks often keep that of a single exposure
    assert told("calm") == (pytest.approx(0.969, abs=1e-3), None, None, [], (None, None), 0.9, 1, 1)
    assert told("calm", "--fine", "0")[5] == 0
    assert "calm in.fits 4.fits --fine 0" in str(fits.getheader(tmp_path / f"{len(seen) - 1}.fits")["HISTORY"])
    numbers = {"scale": 2, "fwhm": 3, "saturation": 0.5, "fine": 0.1, "coarse": 0.2, "colour": 0.3}
    options = [text for name, number in numbers.items() for text in (f"--{name}", str(number))]
    scale, fwhm, level, others, *rest = told("calm", *options, "--net", str(other), "--with", str(image), str(other))
    assert (scale, fwhm, level, *rest) == (2, 3, 0.5, (other, None), 0.1, 0.2, 0.3)
    assert [o.max() for o in others] == [1, 2]


def test_each_colour_has_its_own_headroom(tmp_path, tool, monkeypatch, caplog):
    y = np.ones((3, 200, 300)) * np.array([1, 10, 100])[:, None, None]
    y[:, 0] = 0
    monkeypatch.setattr("aletheia.sharpen.sharpen_image", lambda image, **k: 10 * image)
    image = save(tmp_path / "in.fits", y, SATURATE=100.0)
    tool(image, tmp_path / "whole.fits", "--headroom", "10")
    assert np.allclose(fits.getdata(tmp_path / "whole.fits"), y) and "peaks cut" not in caplog.text
    tool(image, tmp_path / "out.fits")
    out, header = fits.getdata(tmp_path / "out.fits", header=True)
    assert np.allclose(out, y) and "SATURATE" not in header  # cut at 4 times the old peak, then divided by 4
    assert header["HEADROOM"] == 4 and "--headroom 10 keeps them" in caplog.text


@pytest.mark.filterwarnings("ignore:File may have been truncated")
@pytest.mark.parametrize(
    ("args", "why"),
    [
        (("in.fits", "in.fits"), "in.fits exists"),
        (("in.fits", "out.png"), "has to end with .fits"),
        (("in.jpg", "out.fits"), "in.jpg is damaged or not a FITS file"),
        (("half.fits", "out.fits"), "half.fits is damaged"),
        (("no_type.fits", "out.fits"), "no_type.fits is damaged"),
        (("gone.fits", "out.fits"), "no file gone.fits"),
        (("in.fits", "out.fits", "--net", "."), "no file ."),
        (("in.fits", "gone/out.fits"), "no folder gone to write to"),
        (("in.fits", "out.fits", "--headroom", "0"), "0 is not 1 to 1000"),
    ],
)
def test_what_cannot_work_is_refused(tmp_path, monkeypatch, capsys, tool, args, why):
    monkeypatch.chdir(tmp_path)
    save(tmp_path / "in.fits", np.ones((200, 300)))
    (tmp_path / "in.jpg").touch()
    whole = (tmp_path / "in.fits").read_bytes()
    (tmp_path / "half.fits").write_bytes(whole[:3000])
    (tmp_path / "no_type.fits").write_bytes(whole.replace(b"BITPIX  =", b"COMMENT  "))
    with pytest.raises(SystemExit) as refused:
        tool(*args)
    assert why in f"{capsys.readouterr().err} {refused.value.code}"
    assert not list(tmp_path.glob("out*")) and (tmp_path / "in.fits").read_bytes() == whole


def test_the_highest_px_is_looked_for_as_far_to_every_side():
    point = np.zeros((200, 300))
    point[9, 14] = 1
    for size in (4, 4.8, 5):
        assert highest(point, size).sum() == highest(point, size)[7:12, 12:17].sum() == 25


def test_only_borders_holes_and_nan_are_empty():
    noise = blur(sky(level=0), 0.8)  # smeared by registration
    y = (noise / noise.std() + 0.7).clip(0)  # a quarter is cut off at 0
    y[:, :20], y[-1], y[60:70, 60:70], y[100, 100] = 0, 0, 0, np.nan
    (filled,), (empty,) = files.fill(y)
    assert empty[:, :20].all() and empty[-1].all() and empty[60:70, 60:70].all() and empty[100, 100]
    assert empty.sum() < 20 * 200 + 180 + 100 + 1 + 40
    assert np.isfinite(filled).all()


@pytest.mark.parametrize(("border", "level"), [(40, 0), (120, 0), (120, 5)])
def test_a_border_gets_the_noise_of_the_sky(border, level):
    y = sky(3)
    y[:, :border] = level
    (filled,), (empty,) = files.fill(y)
    assert empty.sum() == 200 * border and (filled[~empty] == y[~empty].astype(np.float32)).all()
    assert (filled[empty].mean(), filled[empty].std()) == pytest.approx((100, 3), rel=0.03)


def test_a_border_is_found_after_a_gradient_tool():
    """Such a border is no longer black, but has no noise."""
    y, x = np.mgrid[:400, :400] / 400
    image = sky(3, shape=(400, 400)) + 5000 * np.exp(-((y - 0.6) ** 2 + (x - 0.6) ** 2) * 900)
    image = np.minimum(image, 3000)
    image[:60], image[:, -30:] = 0, 0
    _, (empty,) = files.fill(image - 40 * x + 30 * y**2 - 20 * x * y)
    border = np.zeros((400, 400), bool)
    border[:60], border[:, -30:] = True, True
    assert np.array_equal(empty, border)


def test_a_narrow_black_rim_beside_nan_belongs_to_the_border():
    y = sky(3)
    y[:5], y[5:8] = np.nan, 0
    _, (empty,) = files.fill(y)
    assert empty[:8].all() and empty.sum() == 8 * 200


def test_noise_lost_in_whole_numbers_is_refused():
    y = sky()
    for lost in (y.round(), y.round() / 65535, 0 * y):
        with pytest.raises(ValueError, match="32-bit"):
            files.fill(lost)
    files.fill((3 * y).round())
    files.fill(y)


def test_odd_entries_in_the_header_do_no_harm(tmp_path, tool):
    path = save(tmp_path / "in.fits", np.ones((200, 300), np.float32), AIRMASS=1.5, SITELAT=12.5)
    path.write_bytes(path.read_bytes().replace(b"         1.5", b"         NaN").replace(b"12.5", b"12,5"))
    (net := tmp_path / "Gr\u00fcn\x7f.safetensors").touch()  # allowed on Windows, unlike a tab
    tool(path, tmp_path / "out.fits", f"--net={net}")
    assert " --net=Gr?n?.safetensors" in str(fits.getheader(tmp_path / "out.fits")["HISTORY"])


def test_a_stretched_image_and_a_sky_cut_off_at_0_are_warned_about(caplog):
    y = sky(level=0)
    y[50:53, 50:53] = 9000
    files.fill(np.pad(y, 20))
    assert not caplog.records
    files.fill(np.arcsinh((y + 10) / 5))
    files.fill(y.clip(np.quantile(y, 0.1)))
    stretched, cut_off = caplog.messages
    assert "stretched" in stretched and "cut off" in cut_off
    with pytest.raises(ValueError, match="sky is cut off"):
        files.fill(y.clip(0))


def test_a_frame_of_a_colour_camera_has_no_border():
    red = np.zeros((400, 400))
    red[::2, ::2] = (sky(5, 300, red.shape) + np.linspace(0, 60, 400))[::2, ::2]  # the others are means of these
    assert files.fill(ndimage.convolve(red, np.outer([1, 2, 1], [1, 2, 1]) / 4))[1].sum() < 20


def test_a_gap_is_filled_with_the_sky_beside_it():
    slope = np.add.outer(np.linspace(0, 60, 400), np.linspace(0, 40, 400))
    y = slope + sky(level=200, shape=slope.shape)
    y[:, :50] = y[-20:] = y[150:170, 300:330] = 0
    (filled,), (empty,) = files.fill(y)
    rim = empty & (highest(~empty * 1.0, 7) > 0)
    assert (filled - 200 - slope)[rim] == pytest.approx(0, abs=12)


def test_px_missing_everywhere_are_filled_with_the_sky():
    y = sky(level=200, shape=(300, 300))
    y[np.random.default_rng(1).random(y.shape) < 0.6] = np.nan
    (filled,), (empty,) = files.fill(y)
    assert filled[empty] == pytest.approx(200, abs=6)


def test_numbers_too_small_to_calculate_with_are_refused():
    y = sky()
    files.fill(1e-6 * y)
    with pytest.raises(ValueError, match="multiply"):
        files.fill(1e-15 * y)  # physical units


def test_an_infinite_px_holds_no_data(tmp_path):
    y = np.ones((200, 300), np.float32)
    y[0, :2] = np.inf, -np.inf
    got, _ = files.read(save(tmp_path / "in.fits", y))
    assert np.isnan(got[0, :2]).all() and (got[0, 2:] == 1).all()


@pytest.mark.parametrize("shape", [(20, 30, 3), (2, 20, 30), (20,)])
def test_a_strange_image_gets_a_plain_answer(shape):
    with pytest.raises(ValueError, match="neither mono"):
        files.fill(np.zeros(shape))


@pytest.mark.parametrize(
    "wrong", [{"scale": None}, {"scale": math.nan}, {"fwhm": -3}, {"fine": 90}, {"coarse": math.nan}]
)
def test_calm_refuses_numbers_that_make_no_sense(wrong):
    with pytest.raises(ValueError, match="have to be"):
        calm_image(np.zeros((200, 200)), **{"scale": 1.0} | wrong)


@pytest.mark.parametrize("wrong", [{"sharpness": 0}, {"sharpness": 28}, {"sharpness": math.nan}, {"fwhm": -3}])
def test_sharpen_refuses_numbers_that_make_no_sense(wrong):
    with pytest.raises(ValueError, match="has to be"):
        sharpen_image(np.zeros((200, 200)), **wrong)


def test_a_broken_download_is_not_used(tmp_path, monkeypatch):
    (tmp_path / "net").write_bytes(b"half of it")
    monkeypatch.setattr(nets, "SOURCE", tmp_path.as_uri())
    monkeypatch.setattr(nets, "CACHE", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="yourself"):
        nets.fetch("net", "0" * 64)
    assert not (tmp_path / "cache" / "net").exists()
    (tmp_path / "cache" / "net").write_bytes(b"half of it")
    with pytest.raises(ValueError, match="damaged"):
        nets.fetch("net", "0" * 64)


def test_a_net_that_is_not_released_is_told(tmp_path, monkeypatch):
    def missing(url, *_, **options):
        raise HTTPError(url, 404, "Not Found", Message(), None)

    monkeypatch.setattr("torch.hub.download_url_to_file", missing)
    monkeypatch.setattr(nets, "CACHE", tmp_path)
    with pytest.raises(RuntimeError, match="not released yet"):
        nets.fetch("net", "0" * 64)


def test_the_slow_processor_is_used_only_when_asked_for(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    with pytest.raises(RuntimeError, match="--device cpu"):
        load_net()
    with pytest.raises(RuntimeError, match="--device cpu"):
        load_net(device="cuda")


def test_a_file_that_is_no_net_gets_a_plain_answer(tmp_path):
    (tmp_path / "net").write_bytes(b"something else")
    with pytest.raises(ValueError, match="not a net of this tool"):
        load_net(tmp_path / "net", "cpu")


def test_ctrl_c_ends_without_a_traceback(tmp_path, tool, monkeypatch):
    def stopped(*_, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr("aletheia.sharpen.sharpen_image", stopped)
    with pytest.raises(SystemExit, match="stopped"):
        tool(save(tmp_path / "in.fits", np.ones((200, 300), np.float32)), tmp_path / "out.fits")


def test_a_file_that_came_up_meanwhile_is_left_alone(tmp_path):
    (tmp_path / "out.fits").write_bytes(b"theirs")
    with pytest.raises(FileExistsError):
        files.write(tmp_path / "out.fits", np.ones((200, 300)), fits.Header())
    assert (tmp_path / "out.fits").read_bytes() == b"theirs"


def test_a_stopped_write_leaves_no_file(tmp_path, monkeypatch):
    def stopped(path, *_, **__):
        path.write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(files.fits, "writeto", stopped)
    with pytest.raises(KeyboardInterrupt):
        files.write(tmp_path / "out.fits", np.ones((200, 300)), fits.Header())
    assert not list(tmp_path.iterdir())
