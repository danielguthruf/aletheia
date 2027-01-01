"""The training loop learns, stops and resumes, and its helpers are right."""

import json
from itertools import repeat

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from scipy.ndimage import center_of_mass
from torch import nn

from aletheia import training
from aletheia.average import average
from aletheia.calm import sim
from aletheia.calm.windows import P

torch.set_num_threads(4)


def scene(fwhm: float) -> sim.Scene:
    point = torch.zeros(1, 257, 257)
    point[0, 128, 128] = 1
    air = tuple(torch.full((1, 1, 1), v) for v in (fwhm, 4.0, 0.9, 0.5))
    return sim.Scene(torch.zeros(1, P, P), torch.ones(1, P, P) > 0, point, air, np.array([fwhm]))


@pytest.mark.parametrize("size", [sim.WHOLE, sim.SMALL])
def test_calms_stars_have_their_light_and_place(size):
    at = np.array([[100.3, 160.75]])
    (star,) = sim.star_image(scene(3.0), size, np.array([0]), at, np.array([500.0]))
    assert float(star.sum()) == pytest.approx(500, rel=0.01)
    assert center_of_mass(star.numpy()) == pytest.approx(at[0], abs=0.1)


def test_noise_has_unit_variance():
    noise = sim.made_noise(16, np.random.default_rng(0), "cpu")
    assert noise.var((1, 2)).numpy() == pytest.approx(1, abs=0.06)


class Line(nn.Linear):
    def __init__(self):
        super().__init__(1, 1)
        self.config = {}


def test_a_training_learns_stops_and_goes_on(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "LOG", 50)
    monkeypatch.setattr(training, "SAFE", 100)
    x = torch.linspace(-1, 1, 64)[:, None]

    def run(stop: int, steps: int = 400, out=tmp_path / "stopped", **other) -> list[int]:
        torch.manual_seed(0)
        net, started = Line(), []

        def batches(first: int):
            started.append(first)
            yield from [x] * (stop - first)

        opt = torch.optim.AdamW(net.parameters(), lr=0.05, weight_decay=0)
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.995**step)
        off = lambda x: {"px": (net(x) - 3 * x + 1).square().mean()}
        training.fit(net, batches, off, opt, schedule, steps, out, {"seed": 7, "out": stop} | other)
        return started

    log = tmp_path / "stopped/log.jsonl"
    log.parent.mkdir()
    log.write_text('{"step": 50, "px": 9}\n')  # from before the first saved state
    assert run(170) == [0]
    with open(log, "a") as f:
        f.write('{"step": 2')  # the power went
    assert run(400) == [100]
    assert run(400, out=tmp_path / "at once") == [0]
    with pytest.raises(ValueError, match="begun with {'seed': '7'}"):
        run(400, seed=8)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(50, 401, 50)) and rows[-1]["px"] < 0.01 * rows[0]["px"]
    assert rows[-1]["rate"] < 0.5 * rows[0]["rate"]
    whole, last = load_file(tmp_path / "at once/net_400.safetensors"), torch.load(tmp_path / "stopped/last.pt")
    assert torch.equal(last["mean"]["weight"], whole["weight"])
    assert not torch.equal(last["net"]["weight"], whole["weight"])
    monkeypatch.setattr(training, "commit", lambda: "other")
    run(450, steps=450)
    with safe_open(tmp_path / "stopped/net_450.safetensors", "pt") as f:
        assert f.metadata()["code"].endswith(", from step 401 on other")
    with safe_open(tmp_path / "stopped/net_400.safetensors", "pt") as f:
        assert json.loads(f.metadata()["training"]) == {"seed": "7"} and "code" in f.metadata()
        assert torch.equal(f.get_tensor("weight"), whole["weight"])
        assert float(whole["weight"]) == pytest.approx(3, abs=0.1)


def go(net: Line, steepness: float, steps: int, out) -> None:
    """Down a loss that falls the same way everywhere: each step moves the net alike."""
    opt = torch.optim.SGD(net.parameters(), lr=1.0)
    loss = lambda x: {"px": steepness * net(x).sum()}
    schedule = torch.optim.lr_scheduler.ConstantLR(opt, 1)
    training.fit(net, lambda first: repeat(torch.ones(1, 1)), loss, opt, schedule, steps, out, {})


@pytest.mark.filterwarnings("ignore:Detected call of `lr_scheduler.step")
def test_a_training_without_a_loss_stops(tmp_path):
    net = Line()
    before = net.weight.item()
    with pytest.raises(RuntimeError, match="step 100"):
        go(net, torch.nan, 300, tmp_path)
    assert net.weight.item() == before


def test_a_wild_loss_moves_the_net_by_one_step_only_and_the_result_is_the_mean_over_many(tmp_path):
    net = Line()
    before = net.weight.item()
    go(net, 1e6, 100, tmp_path)
    way, mean = (before - net.weight.item()) / 100, load_file(tmp_path / "net_100.safetensors")["weight"].item()
    assert 0 < way < 1.01 and 5 < (mean - net.weight.item()) / way < 15  # steps behind the last one


def test_the_mean_of_nets(tmp_path):
    for i in (1, 2, 6):
        save_file({"w": torch.full((2,), float(i))}, tmp_path / f"{i}.safetensors", {"net": '{"width": 2}'})
    average([tmp_path / f"{i}.safetensors" for i in (1, 2, 6)], tmp_path / "mean.safetensors")
    assert load_file(tmp_path / "mean.safetensors")["w"].tolist() == [3, 3]
    with safe_open(tmp_path / "mean.safetensors", "pt") as f:
        assert f.metadata()["net"] == '{"width": 2}'  # without it nobody can load the net
        assert str(tmp_path) not in f.metadata()["mean_of"]  # the net may be published
