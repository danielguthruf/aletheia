# Aletheia

Two neural networks for linear astrophotos (stacked, not yet stretched):

- **Sharpen** makes stars smaller and rounder and brings out finer detail. It leaves the noise alone.
- **Calm** takes out noise and keeps stars and structures. Its net comes later, the code is here.

Both are trained to keep the light of the stars. What still goes wrong is under [Limits](#limits). More examples and
tests: [astrostats.ch/tools/aletheia](https://astrostats.ch/tools/aletheia).

![M51: the stack, after Sharpen, after Sharpen and Calm](docs/m51.jpg)

*M51, pixel for pixel. Both nets learned from this very night, so other images may turn out a little less well.*

## Install

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and an NVIDIA RTX card with at least 8 GB and
driver 580 or newer. The download is about 3 GB.

```sh
git clone https://github.com/danielguthruf/aletheia
cd aletheia
uv sync
```

Without such a card, or on a Mac with Apple silicon, use `uv sync --no-group cu132 --group cpu` and add `--device cpu`
to the commands below. That is slow: 4 to 16 minutes per megapixel for Sharpen, so try a crop first.

## Use

Sharpen first, then Calm:

```sh
uv run --no-sync aletheia sharpen stack.fits sharp.fits
uv run --no-sync aletheia calm sharp.fits done.fits --net calm.safetensors
```

Sharpen downloads its net on the first run (156 MB). Calm's comes later: until then, Calm needs one that you
[trained yourself](#train). On an RTX 3090, a colour image of 9 megapixels takes four minutes to sharpen and one to
calm.

- **Input:** linear FITS (not XISF), mono or RGB, at least 192 px a side. Align the colours and crop ragged
  borders first; black borders may stay. You can also remove gradients and calibrate the colours before, but don't clip
  the background at 0.
- **Output:** a new 32-bit FITS. After Sharpen it looks darker, because everything is divided by 4 to make room for the
  higher star peaks.

| Option | |
|---|---|
| `sharpen --sharpness .28` | star width afterwards, as a share of the width before. Looks harsh? Try `.4` |
| `sharpen --headroom 4` | what the result is divided by. More keeps more of the brightest stars' peaks |
| `sharpen --quick` | three to four times as fast, with up to a tenth more error |
| `calm --fine .9 --coarse 1 --colour 1` | how much of each kind of noise to remove. Too smooth? Try `--fine .7` |
| `calm --with r.fits g.fits` | aligned stacks of the same field that help to tell stars from noise |
| `calm --scale .97` | arcseconds per px. Needed if the header has no pixel size and focal length |
| `--fwhm 3.2` | star width in px, if a crop has too few stars to measure it |

In Python, with arrays of shape (H, W) or (3, H, W):

```python
from astropy.io import fits
from aletheia import calm, sharpen

image = fits.getdata("stack.fits")
sharp = sharpen.sharpen_image(image)  # not divided by 4
clean = calm.calm_image(sharp, scale=0.97, net=calm.load_net("calm.safetensors"))
```

Without a card, pass `net=sharpen.load_net(device="cpu")`, and add `device="cpu"` for Calm.

## Limits

- The results are pictures. Measure brightness and positions on the stack.
- Sharpen adds a few false stars. In our tests at least one in 430 of the clear points in its results was false, in the
  worst field one in 115. In the stacks themselves it was one in 2,000.
- Two stars closer than one star width can stay one: one pair in five in our tests.
- The core of a burnt-out star is a guess. If stars are under 2 px wide, the colour of its glow can be off by a tenth.
- In an image with few stars, long stars in the corners often stay long.
- Calm dims the faintest stars, to two thirds of their light at S/N 4 to 5. About a quarter of the faintest dots that it
  leaves are noise, some 100 per megapixel.
- Calm is made for .35 to 3 arcseconds per px. It made the sky slightly worse on one night with very small stars
  (1.2 px) and on one image from a smart telescope.
- Hot pixels, stripes and walking noise stay.

## Train

```sh
uv run --no-sync python -m aletheia.sharpen.train data/sharpen runs/sharpen
uv run --no-sync python -m aletheia.calm.train data/calm runs/calm
uv run --no-sync eval/run.py sharpen --net runs/sharpen/net_300000.safetensors
```

The training images are not included. The scripts in `datasets/` fetch the public ones, of Euclid, Hubble and Webb, from
their archives (IRSA and MAST, 316 GB); in place of the real nights behind Calm, use your own. `eval/` measures a net on
skies whose true light is known.

Sharpen took 300,000 steps from scratch and then 100,000 more, about 16 hours on an RTX 5090. After each part, four copies
trained on for 10,000 steps with different seeds, and their weights were averaged (`aletheia.average`). Calm grew over
several versions; trained from scratch it comes out slightly worse.

## Contribute

If a result looks wrong, open an issue with a crop of the input and the `HISTORY` lines of the output's header. Before a
pull request, run `ruff format`, `ruff check`, `ty check` and `pytest`, each with `uv run --no-sync` in front.

## Licence

The code is under Apache 2.0. Sharpen's net is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), not for
commercial use, because it learned from Euclid's images. [CREDITS.md](CREDITS.md) names all sources and methods.
