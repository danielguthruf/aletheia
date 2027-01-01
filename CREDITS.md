# Credits

Both nets learned from images of space telescopes, and from real nights (below). Which image of a space telescope comes
from where, and under which licence, stands row by row in `datasets/products.csv`. We cut them into tiles, filled gaps
and burnt-out stars, took out noise, and changed their px size.

## Euclid: 98 images, [CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/)

- Data from ESA Euclid/Euclid Consortium/NASA/DR1-2026, https://doi.org/10.57780/esa-d079c51
- Data from ESA Euclid/Euclid Consortium/NASA/Q1-2025, https://doi.org/10.57780/esa-2853f3b
- Data from ESA/Euclid/Euclid Consortium/NASA/ERO2024, https://doi.org/10.57780/esa-qmocze3. Image processing by J.-C.
  Cuillandre (CEA Paris-Saclay), G. Anselmi.

This research has made use of the NASA/IPAC Infrared Science Archive, which is funded by the National Aeronautics and
Space Administration and operated by the California Institute of Technology.

[ESA's terms](https://www.cosmos.esa.int/web/esdc/terms-and-conditions) ask for a written permission before any commercial
use.

## Hubble and Webb

Based on observations made with the NASA/ESA Hubble Space Telescope and the NASA/ESA/CSA James Webb Space Telescope,
obtained from the Mikulski Archive for Space Telescopes (MAST) at the Space Telescope Science Institute, which is operated
by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS 5-26555 for Hubble and NAS
5-03127 for Webb. The numbers of the programmes, or of the sky cells that join several, are in `datasets/products.csv`.

High Level Science Products in MAST, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), by their creators:

| | |
|---|---|
| LEGUS | Calzetti et al. 2015, AJ 149, 51; https://doi.org/10.17909/T9J01Z |
| PHANGS-HST | Lee et al. 2022; https://doi.org/10.17909/t9-r08f-dq31 |
| M83 mosaics | Blair et al. 2014, ApJ 788, 55; https://doi.org/10.17909/T96888 |
| Carina | Mutchler et al., with support by NASA grant 11765; https://doi.org/10.17909/t93k59 |
| STScI outreach images (WOW) | Mutchler et al.; https://doi.org/10.17909/T9RM3S |
| Hubble Heritage | Noll, Levay et al.; https://doi.org/10.17909/t9s88j |

The nebulae of `eval/` come from the Hubble Heritage images of the Veil and the Bubble (CC BY 4.0), and from Hubble's sky
cells p1164x16y14 (Orion) and p1253x06y09 (Horsehead). The stars in them are painted over. The file of these scenes,
`nebula-scenes.npy`, is under CC BY 4.0.

## Gaia

This work has made use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia),
processed by the Gaia [Data Processing and Analysis Consortium](https://www.cosmos.esa.int/web/gaia/dpac/consortium)
(DPAC). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in
the Gaia Multilateral Agreement. The stars are those of Gaia DR3 (Gaia Collaboration et al. 2016, A&A 595, A1, and
2023, A&A 674, A1). Gaia's data, and with them our table of stars `stars.csv.gz`, which holds their places in the images
and their radii beside those of burnt-out stars that we found, are under
[CC BY-NC 3.0 IGO](https://creativecommons.org/licenses/by-nc/3.0/igo/).

## Real nights

Sharpen learned the noise of a camera from our own nights only. Calm learned from real nights in half of its steps, and
much of its noise comes from them. Besides ours of M 51 and NGC 1499, Calm's are:

| | |
|---|---|
| NGC 7000 | [Moana Project](https://erellaz.com/moana/open-datasets/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Sh2-124 | Telescope Live, for subscribers and personal use |
| Sh2-157 | Rick Bohart / AstrophotoMarket.com; marked CC0 1.0 there, while the site's terms forbid passing it on |
| M 51, the Leo Triplet and the Rosette, with a DSLR | © Santiago Rodriguez, [SR Astrophysics](https://amor.cms.hu-berlin.de/~rodrigus/datasets.html); free for personal use, public use with written permission |
| NGC 6946, with an Apogee camera | Wei-Hao Wang, whose name is in the files, [shared on AstroBin](https://app.astrobin.com/forum/topic/2891/all-my-raw-files-are-or-will-be-public-online); free to download, with limits on the use |

These images are not passed on here.

## Ours

`docs/m51.jpg` and the measured star shapes, `measured.npz`: CC BY 4.0, The Aletheia project.

## Methods

- Sharpen's net: NAFNet, Chen et al. 2022, https://arxiv.org/abs/2204.04676
- Calm's net: U-Net, Ronneberger et al. 2015, https://arxiv.org/abs/1505.04597, told about the image as in FiLM, Perez et
  al. 2018, https://arxiv.org/abs/1709.07871
- Calm's real pairs: Noise2Noise, Lehtinen et al. 2018, https://arxiv.org/abs/1803.04189, and Recorrupted-to-Recorrupted,
  Pang et al. 2021, https://doi.org/10.1109/cvpr46437.2021.00208
- The mean of several nets: Wortsman et al. 2022, https://arxiv.org/abs/2203.05482
- Noise taken out of the training tiles: starlet transform, Starck, Fadili and Murtagh 2007,
  https://doi.org/10.1109/TIP.2006.887733
- Finding stars: SEP, Barbary 2016, https://doi.org/10.21105/joss.00058, after SExtractor, Bertin and Arnouts 1996,
  https://doi.org/10.1051/aas:1996164
