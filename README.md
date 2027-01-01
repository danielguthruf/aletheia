# Aletheia

Two neural networks for linear astrophotos (stacked, not yet stretched):

- **Sharpen** makes stars smaller and rounder and brings out finer detail. It leaves the noise alone.
- **Calm** takes out noise and keeps stars and structures. Its net comes later, the code is here.

Both are trained to keep the light of the stars. What still goes wrong is under [Limits](#limits). More examples and
tests: [astrostats.ch/tools/aletheia](https://astrostats.ch/tools/aletheia).

![M51: the stack, after Sharpen, after Sharpen and Calm](docs/m51.jpg)

*M51. Calm learned from this very night, Sharpen from its noise, so others may turn out a little less well.*

## Install

You need git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and an NVIDIA RTX card with at least 8 GB
and driver 580 or newer. The download is about 3 GB.

```sh
git clone https://github.com/danielguthruf/aletheia
cd aletheia
uv sync
```

Without such a card, or on a Mac with Apple silicon, use `uv sync --no-group cu132 --group cpu` and add `--device cpu`
to the commands below. That is slow, for Sharpen 4 to 16 minutes per megapixel in mono and four times that in
colour: try a crop first.

## Use

Sharpen first, then Calm, in the folder `aletheia`:

```sh
uv run --no-sync aletheia sharpen stack.fits sharp.fits
uv run --no-sync aletheia calm sharp.fits done.fits --net calm.safetensors
```

Sharpen downloads its net on the first run (156 MB). Calm's comes later: until then, Calm needs one that you
[trained yourself](#train). On an RTX 3090, a colour image of 9 megapixels takes four minutes to sharpen and one to
calm. Both need about .2 GB of memory per megapixel of colour, and 2 GB more.

- **Input:** linear FITS (not XISF), mono or RGB, at least 192 px a side. Align the colours and crop ragged
  borders first; black borders may stay. You can also remove gradients and calibrate the colours before, but don't clip
  the background at 0.
- **Output:** a new 32-bit FITS. After Sharpen it looks darker, because everything is divided by 4 to make room for the
  higher star peaks.

| Option | |
|---|---|
| `sharpen --sharpness .28` | star width to aim at, as a share of the one before, but at least .8 px. Looks harsh? Try `.4` |
| `sharpen --headroom 4` | what the result is divided by. More keeps more of the brightest stars' peaks |
| `sharpen --quick` | three to four times as fast, with up to a tenth more error |
| `calm --fine .9 --coarse 1 --colour 1` | how much of each kind of noise to remove. Too smooth? Try `--fine .7` |
| `calm --with r.fits g.fits` | goes last: aligned stacks of the same field that help to tell light from noise |
| `calm --scale .97` | arcseconds per px, if the header does not tell |
| `--fwhm 3.2` | star width in px, if a crop has too few stars to measure it. After Sharpen about `1.2` |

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

The results are pictures: measure brightness and positions on the stack. Hot pixels, stripes and walking noise stay.

**Sharpen**

- adds a few false stars. In our tests at least one in 430 of the clear points in its results was false, in the worst
  field one in 115. In the stacks themselves it was one in 2,000.
- often leaves two close stars as one: of pairs .7 to 1 star width apart one in five if the stars are 3 px wide, more if
  they are narrower.
- guesses the cores of burnt-out stars.
- can change the colour of stars under 2 px wide by up to a tenth, and that of the glow around burnt-out ones more.
- can split a wide spike into two lines, and often leaves long stars in the corners long if the image has few stars.
- puts faint stars into a colour that has none: sharpen such a colour alone.
- takes noise that is smooth over more than 3 px for stars, as in images enlarged four times: make them smaller first.

**Calm**

- dims the faintest stars, to two thirds of their light at S/N 4 to 5, and fades the colour of faint ones.
- leaves some 100 false dots per megapixel, about a quarter of its faintest dots.
- smears small crops that are full of stars or of a galaxy: calm the whole image, then crop.
- is made for .35 to 3 arcseconds per px. It hardly helped one night with very small stars (1.2 px) and made one image
  from a smart telescope slightly worse.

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
trained on for 10,000 steps with different seeds, and their weights were averaged:

```sh
uv run --no-sync python -m aletheia.sharpen.train data/sharpen runs/a --start NET.safetensors --steps 10000 --seed 1
uv run --no-sync python -m aletheia.average mean.safetensors runs/{a,b,c,d}/net_10000.safetensors
```

Calm trains for 50,000 steps, a bit over an hour. Ours grew over several versions; from scratch it comes out slightly
worse.

## Contribute

If a result looks wrong, open an issue with a crop of the input and the `HISTORY` lines of the output's header. Take
your name and place out of the header first. Before a pull request, run `ruff format`, `ruff check`, `ty check` and
`pytest`, each with `uv run --no-sync` in front.

## Licence

The code is under Apache 2.0. Sharpen's net is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), not for
commercial use, because it learned from Euclid's images. [CREDITS.md](CREDITS.md) names all sources and methods.
