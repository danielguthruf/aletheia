# Training data

Scripts, run in this order as `uv run --no-sync python datasets/NAME.py ...`:

| Script | Makes | From |
|---|---|---|
| `tiles.py RAW TILES` | 17,235 tiles of 512 px (11 GB, 10 to 17 hours plus the download) | 785 public images of Euclid, Hubble and Webb, listed in `products.csv` (316 GB, unpacked 380) |
| `scenes.py TILES DATA/sharpen` | scenes with their stars painted over (2.5 GB, 4 hours) | TILES |
| `calm_tiles.py TILES DATA/calm` | clean skies at six pixel sizes (8 GB, half an hour) | TILES |
| `shapes.py DATA` | star shapes for both nets (.1 GB, 20 minutes) | the telescopes in `telescopes.csv` |
| `halves.py HALVES.csv DATA` | real noise for both nets, image pairs for Calm | your own nights |

`tiles.py` can be stopped and started again. At the end it lists what an archive did not send. Images that have changed
in their archive since are left out.

**Your own nights.** Half stacks are two stacks of the same night and filter, each from half of the exposures: what they
share is sky, what differs is noise. Sharpen can do without them, Calm can't. Ours are not included, so your nets will
differ from ours. List yours in `HALVES.csv`, one pair per line:

```
name,night,rig,a,b
m33_l,2025-01-01,refractor,m33_even.fits,m33_odd.fits
```

**A quick trial.** Two images (185 MB) show that everything runs, in about half an hour on a card with 15 GB:

```sh
uv run --no-sync python datasets/tiles.py data/raw data/tiles carina-wfpc2-33-f502n carina-wfpc2-33-f673n
uv run --no-sync python datasets/scenes.py data/tiles data/sharpen
uv run --no-sync python datasets/shapes.py data
uv run --no-sync python -m aletheia.sharpen.train data/sharpen runs/trial --steps 2000
```

The loss `px` in the log falls by about a fifth. Images don't get visibly sharper yet.

**Known gap.** The star table, which `tiles.py` downloads, lacks some bright stars in Euclid's images. Their spikes and
glow are still there in 15 of 56 scenes that we looked at.

The images keep the licence of their archive (see `products.csv` and `CREDITS.md`). What is made from Euclid's is not
for commercial use.
