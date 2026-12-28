# COVIDEn

**Sorting chest X-rays into normal, pneumonia and COVID-19 with fifteen pretrained networks, then combining them.**

This was my MSc dissertation at Queen Mary University of London, written in the summer of 2020. I adapted fifteen ImageNet networks to the COVIDx chest X-ray dataset and combined them by voting and by stacking. The version I proposed, COVIDEn, is a stacking ensemble of five. It classified 88.2% of the 1,579 test images correctly and found 86 of the 100 COVID-19 images.

In 2026 the original notebooks were turned into a small, tested Python package. The method and the 2020 results are unchanged.

> This is a student research project. It is not for clinical use.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img alt="Overall accuracy against the share of COVID-19 images found, for fifteen single networks and ten ensembles. COVIDEn has 88.2% and 86%." src="docs/images/results-light.svg">
</picture>

## What came out of it

| System | Overall | Normal | Pneumonia | COVID-19 |
|---|--:|--:|--:|--:|
| **COVIDEn**, stacking of 5 | 88.2% | 87.7% | 89.4% | 86.0% |
| Most accurate ensemble, stacking of 15 | 90.6% | 90.4% | 92.8% | 80.0% |
| Most accurate single network, DenseNet169 | 90.6% | 94.7% | 87.5% | 72.0% |
| Most COVID-19 images found, VGG19 | 73.4% | 77.6% | 63.8% | 93.0% |

- **Overall accuracy hides the class that matters.** COVID-19 is only 6% of the test images. DenseNet169 looks as good as anything here and still misses 28 of the 100.
- **COVIDEn was the most even, not the most accurate.** Its best and worst classes are 3 points apart, the smallest gap of all 25 systems.
- **Stacking found more COVID-19 than voting**, 82.6% against 78.2% on average. Voting was slightly better overall, 89.8% against 89.1%.

All 25 results, with the places where the dissertation and the code disagree, are in [docs/results.md](docs/results.md).

## Try it

You need [uv](https://docs.astral.sh/uv/). The environment takes about 1.5 GB because of TensorFlow.

```sh
uv sync
uv run coviden results    # every 2020 result, worked out from its confusion matrix
uv run coviden demo       # the whole pipeline on made-up images, about 20 seconds
```

The demo needs no dataset and downloads nothing. It draws simple shapes, trains two small networks on them, and runs voting and stacking. The networks start from random weights, so the scores are guesses. `--pretrained` downloads ImageNet weights (26 MB) for a start they can learn from.

## How it works

```mermaid
flowchart LR
    X[Chest X-rays] --> P[Crop, resize<br>and augment]
    P --> N[15 frozen ImageNet networks,<br>each with a small trained head]
    N --> V[Voting<br>add the probabilities]
    N --> S[Stacking<br>logistic regression]
    V --> R[Normal, pneumonia<br>or COVID-19]
    S --> R
```

1. **Images.** The top 8% is cut off, where scanners print text. The central square is resized to 480 x 480. Training images are also rotated, shifted, zoomed, flipped and brightened a little.
2. **Balance.** COVID-19 was rare in the data, so 30% of every training batch is COVID-19 images and a mistake on one costs six times as much.
3. **Networks.** Each network keeps its ImageNet weights frozen. Only a small head on top is trained.
4. **Voting** adds up the class probabilities. **Stacking** trains a logistic regression on them.

## Run it on COVIDx

The images are not included. COVIDx is built from five public sources, each with its own terms. [notebooks/2020/create_COVIDx.ipynb](notebooks/2020/create_COVIDx.ipynb) is the script that built it. Those sources have changed since 2020, so a new build may not match the image lists in `data/`.

Put the images in `data/images/train` and `data/images/test`, then:

```sh
uv run coviden train MobileNetV2             # one network, or all fifteen if you name none
uv run coviden ensemble stacking --size 5    # COVIDEn, once its five networks are trained
uv run coviden ensemble both --size 3 5 7 10 15
```

Each network runs once per set of images and its predictions are kept, so the last command reuses them for all ten ensembles. Settings are in [configs/2020.toml](configs/2020.toml), and `--help` lists what can be changed on the command line.

## Limits

- **The full training has not been repeated since 2020.** The tests show that the new code does the same steps, not that it reaches the same numbers.
- **There are only 100 COVID-19 test images**, so one image is a whole point.
- **The classes come from different places.** Nearly all normal and pneumonia images are from one source and the COVID-19 images are from others. A network may learn the source instead of the disease. [Later research](https://doi.org/10.1038/s42256-021-00338-7) found exactly this in COVID-19 X-ray models.
- **The COVID-19 images came from very ill patients.** Early and mild cases were not tested.

## What is where

| Path | What it is |
|---|---|
| `src/coviden/` | The package |
| `tests/` | The tests, including one that checks every result against the 2020 notebooks |
| `results/` | The 25 confusion matrices, the 2020 plots and an early experiments sheet |
| `dissertation/` | The [dissertation](dissertation/coviden-dissertation-2020.pdf) and its LaTeX source |
| `notebooks/2020/` | The original notebooks with their output |
| `docs/` | [All results](docs/results.md) and [what changed since 2020](docs/changes.md) |

To work on it, run `uv run pytest` and `uv run ruff check`.

## Licence and credits

GPL-3.0, except the parts adapted from [COVID-Net](https://github.com/lindawangg/COVID-Net) by Linda Wang, Zhong Qiu Lin and Alexander Wong, which are AGPL-3.0. Those are the image preprocessing and balancing in `src/coviden/data.py`, the dataset notebook and the image lists. [NOTICE](NOTICE) has the details.
