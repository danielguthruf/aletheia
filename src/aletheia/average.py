"""Averages the weights of nets trained on from the same start: the mean has less error than any of them.

python -m aletheia.average OUT.safetensors A.safetensors B.safetensors ..."""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def average(paths: list[Path], out: Path) -> None:
    nets = [load_file(p) for p in paths]
    with safe_open(paths[0], "pt") as f:
        about = f.metadata() | {"mean_of": json.dumps(["/".join(p.parts[-2:]) for p in paths])}
    save_file(
        {k: torch.stack([n[k].double() for n in nets]).mean(0).to(v.dtype) for k, v in nets[0].items()}, out, about
    )


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    target, *parts = map(Path, sys.argv[1:])
    if target.exists():
        sys.exit(f"{target} exists: the first name is that of the new net")
    average(parts, target)
