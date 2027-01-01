"""Download, check and load the weights."""

import ctypes
import hashlib
import json
import logging
import sys
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

log = logging.getLogger("aletheia")

SOURCE = "https://github.com/danielguthruf/aletheia/releases/download/v0.1"
CACHE = Path.home() / ".cache" / "aletheia"


def fetch(name: str, sha256: str) -> Path:
    """Path of the released weights file `name`, downloaded if missing."""
    path = CACHE / name
    if not path.exists():
        url = f"{SOURCE}/{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("fetching %s, once, to %s (CC BY-NC 4.0: not for commercial use)", name, path.parent)
        try:
            torch.hub.download_url_to_file(url, str(path), hash_prefix=sha256)
        except (OSError, RuntimeError) as e:
            if getattr(e, "code", 0) == 404:
                raise RuntimeError(f"{name} is not released yet; a net of your own goes with --net") from e
            raise RuntimeError(f"{e}: try again later, or put {url} into {path.parent} yourself") from e
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"{path} is damaged: delete it and it is fetched again")
    return path


def load[N: torch.nn.Module](
    kind: type[N], released: tuple[str, str], path: str | Path | None, device: str | None
) -> N:
    """A net of this kind with the weights from `path`, or the released ones; on the NVIDIA card by default."""
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            "no NVIDIA card that PyTorch can use. The processor works too, but slowly: --device cpu, "
            "or in Python load_net(device='cpu')"
        )
    path = path or fetch(*released)
    try:
        with safe_open(path, "pt") as f:
            net = kind(**json.loads(f.metadata()["net"]))
            net.load_state_dict({k: f.get_tensor(k) for k in f.keys()})  # noqa: SIM118
    except (SafetensorError, TypeError, KeyError, RuntimeError) as e:
        raise ValueError(f"{path} is not a net of this tool") from e
    return net.to(device or "cuda").to(memory_format=torch.channels_last).eval()


def half_precision(device: torch.device) -> torch.autocast:
    """bf16 on the GPU; on a CPU it is many times slower than fp32."""
    return torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")


def reuse_memory() -> None:
    """Keep freed memory in the process. Linux takes arrays above 32 MB back at once, which makes Calm's last steps 4
    times slower on large images."""
    if sys.platform == "linux":
        libc = ctypes.CDLL(None)
        for option, size in ((-3, 2**30), (-1, 2**31 - 1)):  # M_MMAP_THRESHOLD, M_TRIM_THRESHOLD
            libc.mallopt(option, size)
