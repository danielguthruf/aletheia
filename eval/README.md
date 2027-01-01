# Evaluation

Runs the tools on made skies whose true light is known and compares every number with `results.csv`, which holds those
of our nets. It needs an NVIDIA card and about a quarter of an hour. Calm's net comes later, so Calm's skies need
one of your own.

```sh
uv run --no-sync eval/run.py sharpen                                  # all skies of one tool
uv run --no-sync eval/run.py sharpen pairs corners                    # some of them
uv run --no-sync eval/run.py calm --net calm.safetensors              # your own net
uv run --no-sync eval/run.py both --net s.safetensors c.safetensors   # Sharpen, then Calm
```

Each sky comes in five fixed versions. A run marks numbers that got better or worse. Some of that is chance: two equally
good nets differ in 5 to 15 of Sharpen's 71 numbers, so check how big a change is.

Beside ours, `results.csv` has three more answers: the **untouched** image, a **classic** method (Richardson-Lucy for
Sharpen, a wavelet filter for Calm) and the **perfect** one.

| tool: sky | number | untouched | classic | **ours** | perfect |
|---|---|---|---|---|---|
| Sharpen: stars | distance | 1 | .84 | **.18** | 0 |
| Sharpen: stars | star width | 2.34 | 1.33 | **1.01** | 1 |
| Sharpen: stars | light | .95 | 1.01 | **.99** | 1 |
| Sharpen: stars | invented | 0 | 4.2 | **0** | 0 |
| Sharpen: pairs | pairs .7 to 1 width apart seen as two | .07 | .03 | **.79** | 1 |
| Sharpen: corners | long stars in the corners | 1 | 1 | **.06** | 0 |
| Sharpen: corners, few stars | long stars in the corners | 1 | 1 | **.76** | 0 |
| Sharpen: nebula | false structure | .31 | .7 | **.18** | 0 |
| Calm: stars | distance | 1 | .28 | **.1** | 0 |
| Calm: stars | light, S/N 4 to 5 | 1.02 | .33 | **.68** | 1 |
| Calm: stars | light, S/N 5 to 10 | .99 | .55 | **.97** | 1 |
| Calm: stars | invented | 387 | .2 | **0** | 0 |
| Calm: nebula | contrast | 1 | .73 | **.9** | 1 |
| Calm: nebula | false structure | 1.21 | .46 | **.33** | 0 |
| both: stars | invented | 371 | 16 | **1.2** | 0 |
| both: nebula | invented | 406 | 152 | **56** | 0 |

*distance*: 0 is the perfect answer, 1 the untouched image. *light*: of a typical star, over the true one. *invented*:
points per image where there is no star, at least 5 times the noise for Sharpen and 3 times for Calm. *false structure*:
the wrong part of a nebula's detail. The functions in `sharpen.py`, `calm.py` and `both.py` say how each sky is made and
each number is measured; a new one is a function and a line in `SKIES`. `uv run --no-sync pytest eval` checks the
measures themselves.

What this can't show: only the nebulae are real, from Hubble images. On real nights Calm also leaves some 100 false dots
per megapixel. Neither net trained within 1 degree of these nebulae, but we did compare versions of Sharpen on them.
