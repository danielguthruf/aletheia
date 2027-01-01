"""Runs a tool on its skies and compares every number with the one in results.csv.

uv run --no-sync eval/run.py                                     all tools and skies
uv run --no-sync eval/run.py sharpen pairs corners               some of them
uv run --no-sync eval/run.py sharpen --net new.safetensors       another net
uv run --no-sync eval/run.py sharpen --save 0.2                  keep the numbers under this name
uv run --no-sync eval/run.py sharpen --baselines                 also the untouched image, a classic one and the best

Each sky comes in five versions, the same ones every time, so old and new are compared one by one. "worse" or "better"
is a number that moved away from the best answer's or towards it by more than chance does. Ends with an error if
anything got worse."""

import argparse
import csv
import logging
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType

import both
import calm
import numpy as np
import sharpen
from skies import Sky

RESULTS = Path(__file__).with_name("results.csv")
TOOLS: dict[str, ModuleType] = {"sharpen": sharpen, "calm": calm, "both": both}
SEEDS = range(5)
BASELINES = "untouched", "classic", "perfect"
COUNTED = "invented", "coloured specks"  # one more is chance

Table = dict[tuple[str, str, str, str], list[float]]  # tool, sky, measure, whose answer -> one number per seed


def make(tool: str, name: str, seed: int) -> Sky:
    return TOOLS[tool].SKIES[name][0](seed)


def score(tool: str, name: str, sky: Sky, out: np.ndarray) -> dict[str, float]:
    return {k: float(v) for measure in TOOLS[tool].SKIES[name][1] for k, v in measure(sky, out).items()}


def score_all(tool: str, name: str, sky: Sky, answers: dict[str, np.ndarray], baselines: bool) -> dict[str, dict]:
    if baselines:
        answers = {"untouched": sky.y, "classic": TOOLS[tool].classic(sky), "perfect": sky.perfect} | answers
    return {who: score(tool, name, sky, out) for who, out in answers.items()}


def measure(tool: str, names: list[str], net: list[Path], who: str, baselines: bool) -> Table:
    module, table = TOOLS[tool], {}
    loaded, jobs = module.load_net(*net), [(name, seed) for name in names for seed in SEEDS]
    with ProcessPoolExecutor(4, multiprocessing.get_context("spawn")) as pool:
        skies = [pool.submit(make, tool, *job) for job in jobs]
        scores = []
        for (name, _), sky in zip(jobs, skies, strict=True):
            answers = {who: module.run(sky.result(), loaded)}
            scores.append(pool.submit(score_all, tool, name, sky.result(), answers, baselines))
        for (name, _), found in zip(jobs, scores, strict=True):
            for whose, numbers in found.result().items():
                for what, number in numbers.items():
                    table.setdefault((tool, name, what, whose), []).append(number)
    return table


def read() -> Table:
    with open(RESULTS, newline="") as f:
        rows = list(csv.reader(f))[1:]
    return {(tool, sky, what, who): [float(v) for v in numbers] for tool, sky, what, who, *numbers in rows}


def write(table: Table) -> None:
    with open(RESULTS, "w", newline="") as f:
        rows = ([*key, *(f"{v:.4g}" for v in numbers)] for key, numbers in table.items())
        csv.writer(f, lineterminator="\n").writerows([["tool", "sky", "measure", "answer", *SEEDS], *rows])


def verdict(old: list[float], new: list[float], best: float, least: float = 0.05) -> str:
    """Compare with the best answer, seed by seed. One seed is enough if it moves by more than `least` and twice the old
    spread; else the mean has to move by 3 standard errors."""
    farther = np.abs(np.subtract(new, best)) - np.abs(np.subtract(old, best))
    if not farther.max() <= max(least, 2 * np.ptp(old)):  # also for NaN
        return "worse"
    if abs(farther.mean()) < max(0.003, 3 * farther.std(ddof=1) / len(farther) ** 0.5):
        return ""
    return "worse" if farther.mean() > 0 else "better"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tool", nargs="?", choices=TOOLS)
    ap.add_argument("skies", nargs="*")
    ap.add_argument("--net", type=Path, nargs="+", default=[], help="another weights file; for both: Sharpen's, Calm's")
    ap.add_argument("--against", default="0.1", help="the stored numbers to compare with")
    ap.add_argument("--save", metavar="NAME", help="store the numbers under this name")
    ap.add_argument("--baselines", action="store_true")
    a = ap.parse_args()
    logging.disable()
    if a.skies and (unknown := set(a.skies) - TOOLS[a.tool].SKIES.keys()):
        ap.error(f"{a.tool} has no sky named {'; '.join(sorted(unknown))}, only: {'; '.join(TOOLS[a.tool].SKIES)}")
    stored, worse = read() if RESULTS.exists() else {}, 0
    tools = [a.tool] if a.tool else list(TOOLS)
    if stored and (missing := [t for t in tools if (t, a.against) not in {(tool, who) for tool, *_, who in stored}]):
        ap.error(f"{RESULTS.name} has no numbers named {a.against} for {', '.join(missing)}")
    for tool in tools:
        names = a.skies or list(TOOLS[tool].SKIES)
        new = measure(tool, names, a.net, a.save or "now", a.baselines)
        known = stored | new
        print(f"\n{tool:42}" + "".join(f"{who:>11}" for who in (*BASELINES, a.against, "now")))
        for (_, name, what, who), numbers in new.items():
            if who in BASELINES:
                continue
            *others, perfect = (known.get((tool, name, what, w)) for w in BASELINES)
            old = stored.get((tool, name, what, a.against))
            say = verdict(old, numbers, np.mean(perfect or 0), 1 if what in COUNTED else 0.05) if old else "new"
            worse += say == "worse"
            row = (*others, perfect, old, numbers)
            print(f"{name + ': ' + what:42}" + "".join(f"{np.mean(v):11.3f}" if v else " " * 11 for v in row), say)
        stored |= new if a.save else {k: v for k, v in new.items() if k[3] in BASELINES}
    if a.save or a.baselines:
        write(stored)
    sys.exit(f"{worse} numbers got worse" if worse else 0)


if __name__ == "__main__":
    main()
