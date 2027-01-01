"""The training loop of both nets."""

import argparse
import json
import subprocess
import time
from collections.abc import Callable, Iterator
from copy import deepcopy
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

MEMORY = 0.999  # decay of the running mean of the weights, which is the result
LOG, SAFE, KEEP = 100, 1000, 5000  # steps between log lines, saved states and saved nets


def options(about: str | None, steps: int, batch: int, rate: float) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=about)
    ap.add_argument("data", type=Path, help="the folder of the training files, see datasets/")
    ap.add_argument("out", type=Path, help="the folder for the nets and the log")
    ap.add_argument("--start", type=Path, help="weights to begin with, instead of random ones")
    ap.add_argument("--steps", type=int, default=steps)
    ap.add_argument("--batch", type=int, default=batch)
    ap.add_argument("--rate", type=float, default=rate, help="the highest learning rate")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def commit() -> str:
    """Version of this code, for the weights file."""
    ask = ["git", "describe", "--always", "--dirty"]
    try:
        return subprocess.check_output(ask, text=True, cwd=Path(__file__).parent, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def go_on(out: Path, state: dict, settings: dict) -> tuple[int, str]:
    """Load out/last.pt into `state`, if it exists, and cut the log back to it. Returns the step and the versions of the
    code so far."""
    log = out / "log.jsonl"
    if not (out / "last.pt").exists():
        log.write_text("")
        return 0, commit()
    device = next(state["net"].parameters()).device
    saved = torch.load(out / "last.pt", map_location=device, weights_only=True)
    if other := {k: v for k, v in saved["settings"].items() if settings.get(k) != v}:
        raise ValueError(f"{out} was begun with {other}: go on with that, or take another folder")
    for name, part in state.items():
        part.load_state_dict(saved[name])
    rows = [r for r in log.read_text().splitlines() if r.endswith("}")]  # the last may be cut after a power failure
    log.write_text("".join(f"{r}\n" for r in rows if json.loads(r)["step"] <= saved["step"]))
    print(f"{out}: on from step {saved['step']}", flush=True)
    code = saved["code"]
    if code.split()[-1] != commit():
        print(f"warning: begun with the code {code}, on with {commit()}", flush=True)
        code += f", from step {saved['step'] + 1} on {commit()}"
    return saved["step"], code


def fit[B](
    net: nn.Module,
    batches: Callable[[int], Iterator[B]],
    losses: Callable[[B], dict[str, torch.Tensor]],
    opt: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    steps: int,
    out: Path,
    settings: dict,
) -> None:
    """Train the net on batches(first step) by the sum of the losses, resuming from out/last.pt if it exists.

    Writes out/log.jsonl and out/net_STEP.safetensors, the running mean of the weights."""
    out.mkdir(parents=True, exist_ok=True)
    where = "data", "out"  # may change between runs
    settings = {k: str(getattr(v, "name", v)) for k, v in settings.items() if k not in where}
    mean = deepcopy(net)
    state = {"net": net, "mean": mean, "opt": opt, "schedule": schedule}
    done, code = go_on(out, state, settings)
    weights, means = list(net.parameters()), list(mean.parameters())
    about = {"net": json.dumps(net.config), "training": json.dumps(settings), "code": code}
    since, seen, skipped = time.time(), {}, 0
    for step, batch in zip(range(done + 1, steps + 1), batches(done), strict=False):
        terms = losses(batch)
        torch.stack([*terms.values()]).sum().backward()
        terms["gradient"] = nn.utils.clip_grad_norm_(weights, 1.0)
        if terms["gradient"].isfinite():
            opt.step()
            for name, term in terms.items():
                seen.setdefault(name, []).append(term.detach())
        else:
            skipped += 1
        opt.zero_grad(set_to_none=True)
        schedule.step()
        get_ema_multi_avg_fn(min(MEMORY, step / (step + 10)))(means, weights, None)  # shorter at first
        if step % LOG == 0 or step == steps:
            if not seen:
                raise RuntimeError(f"stopped at step {step}: no loss was a number since the last line of the log")
            row = {"step": step, "rate": float(schedule.get_last_lr()[0]), "seconds": round(time.time() - since, 1)}
            row |= {k: float(f"{torch.stack(v).mean():.5g}") for k, v in seen.items()} | {"skipped": skipped}
            since, seen, skipped = time.time(), {}, 0
            print(json.dumps(row), flush=True)
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
        if step % KEEP == 0 or step == steps:
            result = {k: v.contiguous() for k, v in mean.state_dict().items()}
            save_file(result, out / f"net_{step}.safetensors", about)
        if step % SAFE == 0 or step == steps:
            now = {k: part.state_dict() for k, part in state.items()}
            torch.save(now | {"step": step, "settings": settings, "code": code}, out / "last.new")
            (out / "last.new").replace(out / "last.pt")  # atomic, in case of a power failure
