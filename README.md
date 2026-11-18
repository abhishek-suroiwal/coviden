# COVIDEn: COVID-19 detection in chest X-rays with a CNN ensemble

The code, dissertation and recorded results of "COVIDEn: Detecting COVID-19 in Chest X-Rays using an Ensemble of Pre-Trained Deep Learning Models", Abhishek Suroiwal's MSc dissertation project (MSc Artificial Intelligence with Industrial Experience, Queen Mary University of London, module ECS751P, supervised by Dr Matthew Huntbach), written in August and September 2020.

Fifteen pretrained Keras convolutional networks are trained to sort chest X-rays from the COVIDx dataset into three classes (normal, pneumonia, COVID-19) and then combined into ensembles by voting and by stacking. The dissertation proposes the stacking ensemble of five members as COVIDEn.

The 2020 code was Jupyter notebooks on Python 3.6 and 3.8 with TensorFlow 2. It was refactored in November 2026 so that it installs and runs on current Python and TensorFlow. The method and the 2020 results are unchanged.

Not for clinical use. The dissertation itself says COVIDEn is not a replacement for existing screening methods.

## What it does

1. **Members.** Each of the fifteen networks below is loaded from `tf.keras.applications` with ImageNet weights and without its classification top. The backbone is frozen. A small head is trained on top: 4x4 average pooling, flatten, dense 64 (ReLU), dropout 0.5, dense 3 (softmax), with L2 (1e-4) on the dense kernels.
   DenseNet121, DenseNet169, DenseNet201, InceptionResNetV2, InceptionV3, MobileNet, MobileNetV2, NASNetLarge, NASNetMobile, ResNet50V2, ResNet101V2, ResNet152V2, VGG16, VGG19, Xception.
2. **Data.** Images are cropped (top 8% removed, then a central square), resized to 480 x 480 and scaled to 0..1. Training images are augmented (rotation, shift, zoom, flip, brightness, random aspect squash). In every training batch 30% of the places go to COVID-19 images, and the loss weights COVID-19 six times. `train_split.txt` is split 67/33 (random state 42) into training and validation parts.
3. **Training.** Adam, learning rate 2e-4, batch size 8 (VGG16: 32), up to 15 epochs, early stopping on validation AUC with patience 2. The best epoch by validation AUC is saved.
4. **Voting.** The saved members' class probabilities on the test split are added up and the largest wins (3, 5, 7, 10 or 15 members).
5. **Stacking.** The members' probabilities are placed side by side and a logistic regression (class weights 1, 2.5, 30) is fitted on the training part, then scored on the validation part and on the test split.

The data generators and the COVIDx build notebook are adapted from [COVID-Net](https://github.com/lindawangg/COVID-Net) by Linda Wang, Zhong Qiu Lin and Alexander Wong (2020), which is under AGPL-3.0. See `NOTICE`.

## Layout

```
covid_dnns/          the package
  registry.py        the fifteen backbones, the shared head, ensemble member orders
  data.py            split files, preprocessing, augmentation, the two generators (AGPL-3.0)
  train.py           train one member; run voting or stacking
  ensemble.py        soft voting and stacking
  metrics.py         accuracy, confusion matrix, COVID-19 sensitivity and specificity
  synthetic.py       small synthetic dataset for the quick check and the tests
  cli.py             python -m covid_dnns ...
configs/             default.toml (the 2020 settings), quickcheck.toml
tests/               pytest
notebooks/original/  the 2020 notebooks, outputs kept as the record of the results
dissertation/
  thesis/            the dissertation (9 pages) and the presentation (23 slides), PDF
  paper-latex/       LaTeX source of the dissertation (Draft.tex) and its bibliography
  figures/           figures made for the dissertation
  results/           confusion matrices, training plots, Master.xlsx (early experiments)
train_split.txt      the 2020 COVIDx training list (13,925 images)
test_split.txt       the 2020 COVIDx test list (1,579 images)
```

The PDF is the finished dissertation; `dissertation/paper-latex/Draft.tex` is its LaTeX source as archived, which may differ in places. It refers to three images that are not included (two diagrams that contain a chest X-ray, and a chart of ImageNet accuracies), so it does not compile as it is.

## Install

Tested on macOS 27.2 on an Apple M4, CPU only, with Python 3.12.15 and TensorFlow 2.21.0 (Keras 3.15.1). These are the commands that were run:

```
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt
```

`requirements.txt` pins every package. `pyproject.toml` lists the direct dependencies, so `uv pip install -e .` also works and adds a `covid-dnns` command. The environment takes about 1.4 GB.

## Quick check (no dataset needed)

```
.venv/bin/python -m covid_dnns quickcheck
```

This writes 122 synthetic images (generated shapes in three classes, 200 x 180 pixels) to `runs/quickcheck/`, then runs the whole pipeline on them: the generators, MobileNetV2 and MobileNet for one epoch at 128 x 128 with random weights (nothing is downloaded), the voting ensemble, the stacking ensemble and the metrics. It took 17 seconds here. Output, shortened:

```
[quickcheck] synthetic data in runs/quickcheck/data; members ['MobileNetV2', 'MobileNet']; input 128px, 1 epoch(s), weights=None
[quickcheck] trained MobileNetV2 in 4s
...
stacking ensemble (test)  (n=26)
  accuracy           0.2308
  ...
[quickcheck] finished in 10s; results in runs/quickcheck/results
```

With random weights a frozen backbone outputs features close to zero, so every model predicts one class and gets 6 of 26 right. That shows the code runs, not that it learns. To see it learn, fetch the ImageNet backbones (about 26 MB for these two, from Google's Keras storage):

```
.venv/bin/python -m covid_dnns quickcheck --weights imagenet --out runs/quickcheck-imagenet
```

That run took 17 seconds after the download. After one epoch the stacking ensemble got 19 of the 26 synthetic test images right and the voting ensemble 6. These are synthetic shapes and say nothing about X-rays.

## Tests

```
.venv/bin/python -m pytest -q
```

20 tests, about 40 seconds: the registry (all fifteen backbones, member orders, frozen backbone, head), the generators on synthetic images (crops, augmentation, batch order, COVID-19 share per batch, the shipped split files), voting, stacking (including that the features match the notebooks' `numpy.dstack` layout), metrics, and the quick check end to end.

## Running on COVIDx

The dataset is not included. COVIDx is assembled from five public sources (the covid-chestxray-dataset, the Figure 1 and Actualmed COVID-19 sets, the COVID-19 Radiography Database, and the RSNA Pneumonia Detection Challenge on Kaggle), each under its own terms. `notebooks/original/create_COVIDx.ipynb` is the COVID-Net script that builds it; it needs those sources and COVID-Net's `rsna_test_patients_*.npy` files. The sources have changed since 2020, so a rebuild may not match the shipped split files exactly.

Put the images in `data/train/` and `data/test/` (flat folders, file names as in the split files), then:

```
.venv/bin/python -m covid_dnns list-models
.venv/bin/python -m covid_dnns train --model MobileNetV2            # saved_models/MobileNetV2.keras, results/MobileNetV2.json
.venv/bin/python -m covid_dnns ensemble --method voting --size 5    # first 5 members in the 2020 voting order
.venv/bin/python -m covid_dnns ensemble --method stacking --models Xception,VGG16,VGG19
```

Settings come from `configs/default.toml`. Any of them can be changed with flags (`--input-size`, `--epochs`, `--batch-size`, `--weights none`, `--data-dir` and so on) or with `--config my.toml`. The full pipeline was not run here: the RSNA part needs a Kaggle account and the dataset is several gigabytes.

## Recorded results (2020)

These are the results as recorded in 2020. Nothing here was re-run or recalculated. Sources: the dissertation (`dissertation/thesis/COVIDEn-dissertation-2020.pdf`, Section V on pages 5 and 6, Tables II and III on page 6), the saved outputs of the notebooks in `notebooks/original/`, and `dissertation/results/`.

The test split has 1,579 images: 885 normal, 594 pneumonia, 100 COVID-19 (dissertation Table I). "Accuracy" for a class is the share of that class's test images classified correctly, which is the class recall. Confusion matrices are copied from the notebook outputs: rows are the true class, columns the predicted class, in the order normal, pneumonia, COVID-19.

The dissertation proposes the stacking ensemble of five members as COVIDEn: 88.22% overall and 86% COVID-19 accuracy on the test split (abstract and Table III). Its best overall accuracy is the 15-member stacking ensemble, 90.63% with 80% for COVID-19 (Section V).

### Ensemble members (dissertation Table II)

| Network | Overall | COVID-19 | Normal | Pneumonia | Confusion matrix (notebook output) |
|---|---|---|---|---|---|
| DenseNet169 | 90.56 | 72 | 95 | 88 | [838 47 0] [66 520 8] [11 17 72] |
| DenseNet201 | 89.87 | 76 | 97 | 81 | [861 22 2] [104 482 8] [14 10 76] |
| DenseNet121 | 89.3 | 82 | 93 | 86 | [819 56 10] [61 509 24] [8 10 82] |
| MobileNet | 89.23 | 80 | 97 | 80 | [856 28 1] [113 473 8] [14 6 80] |
| MobileNetV2 | 88.85 | 57 | 95 | 84 | [845 40 0] [92 501 1] [17 26 57] |
| ResNet101V2 | 88.6 | 80 | 96 | 79 | [848 32 5] [102 471 21] [12 8 80] |
| InceptionV3 | 88.35 | 80 | 95 | 80 | [842 37 6] [92 473 29] [12 8 80] |
| ResNet152V2 | 88.28 | 75 | 94 | 81 | [836 37 12] [84 483 27] [11 14 75] |
| Xception | 88.03 | 83 | 91 | 81 | [827 45 13] [76 480 38] [10 7 83] |
| ResNet50V2 | 87.78 | 76 | 94 | 80 | [832 47 6] [99 478 17] [13 11 76] |
| InceptionResNetV2 | 86.83 | 71 | 97 | 74 | [859 23 3] [133 441 20] [16 13 71] |
| NASNetLarge | 85.12 | 74 | 96 | 71 | [849 30 6] [140 421 33] [18 8 74] |
| VGG16 | 82.2 | 90 | 87 | 74 | [769 83 33] [69 439 86] [8 2 90] |
| NASNetMobile | 80.81 | 79 | 59 * | 95 * | [844 22 19] [179 353 62] [20 1 79] |
| VGG19 | 73.4 | 93 | 78 | 64 | [687 91 107] [61 379 154] [5 2 93] |

\* As printed in Table II. The NASNetMobile notebook output and its confusion matrix give normal 0.95 and pneumonia 0.59, so these two values look swapped in the table.

Member scores are from the model after its last training epoch. The ensembles below load each member's best epoch by validation AUC.

### Ensembles (dissertation Table III)

"meta" is stacking (logistic regression on the members' outputs); the others are voting. In the code, voting adds the members' class probabilities (soft voting); the dissertation describes it as picking the class with the most votes.

| Ensemble | Overall | COVID-19 | Normal | Pneumonia | Confusion matrix (notebook output) |
|---|---|---|---|---|---|
| meta(3) | 88.79 | 86 | 90 | 87 | [797 81 7] [46 519 29] [6 8 86] |
| meta(5), COVIDEn | 88.22 | 86 | 88 | 89 | [776 102 7] [46 531 17] [7 7 86] |
| meta(7) | 88.41 | 82 | 88 | 90 | [781 93 11] [46 533 15] [7 11 82] |
| meta(15) | 90.63 | 80 | 90 | 93 | [800 79 6] [33 551 10] [7 13 80] |
| voting(10) | 90.12 | 79 | 94 | 86 | [833 50 2] [75 511 8] [10 11 79] |
| voting(7) | 89.99 | 79 | 95 | 85 | [840 43 2] [85 502 7] [10 11 79] |
| voting(5) | 89.8 | 79 | 94 | 85 | [836 46 3] [81 503 10] [11 10 79] |
| meta(10) | 89.61 | 79 | 90 | 91 | [794 85 6] [44 542 8] [7 14 79] |
| voting(3) | 89.23 | 78 | 95 | 83 | [837 45 3] [84 494 16] [10 12 78] |
| voting(15) | 89.99 | 76 | 94 | 87 | [831 52 2] [73 514 7] [10 14 76] |

Members, in the order the notebooks took them: voting uses the first N of VGG16, DenseNet121, Xception, VGG19, MobileNet, InceptionV3, ResNet101V2, DenseNet201, ResNet50V2, ResNet152V2 (15 is all fifteen); stacking uses the first N of Xception, VGG16, VGG19, ResNet50V2, ResNet101V2, ResNet152V2, InceptionV3, InceptionResNetV2, MobileNet, MobileNetV2, DenseNet121, DenseNet169, DenseNet201, NASNetMobile, NASNetLarge. The stacking notebooks also printed accuracy on the 33% validation part of `train_split.txt` (4,596 images): 0.8740, 0.8864, 0.8864, 0.8945 and 0.8986 for 3, 5, 7, 10 and 15 members.

### Early experiments (`dissertation/results/Master.xlsx`)

An earlier set of runs on the same test split (the sheet was last saved on 14 August 2020), comparing four variants for two networks. These runs ordered the classes alphabetically, COVID-19 first.

| Network | Variant | Overall accuracy | COVID-19 accuracy |
|---|---|---|---|
| VGG16 | Baseline | 0.8379 | 0.03 |
| VGG16 | Class weights | 0.7929 | 0.70 |
| VGG16 | Image augmentation | 0.8214 | 0.02 |
| VGG16 | Image augmentation + class weights | 0.7992 | 0.34 |
| ResNet152V2 | Baseline | 0.5966 | 0 |
| ResNet152V2 | Class weights | 0.5915 | 0 |
| ResNet152V2 | Image augmentation | 0.5731 | 0 |
| ResNet152V2 | Image augmentation + class weights | 0.63339 † | 0.01 |

† As in the sheet; the printed output in the same row says 0.6339.

### Notes on the recorded figures

- The notebooks printed lines called "COVID Sensitivity" and "COVID Specificity". The formula reads row and column 0. In the early runs above, row 0 was COVID-19; in the final runs it is normal, so in the final notebooks those two lines describe the normal class. They are left out of the tables above (`metrics.notebook_sensitivity_specificity` reproduces them).
- Three images in `dissertation/results/confusion_matrices/` do not match Table II or the notebook outputs: InceptionV3 (accuracy 0.8626 against 88.35), InceptionResNetV2 (0.8651 against 86.83) and ResNet50V2 (0.8721 against 87.78). They seem to come from other runs. The other eight match.
- The dissertation describes the crop as 15% from the top; the code that produced the results crops 8%. It also describes the meta-learner as trained with cross-validation; the notebooks fit it once on the 67% training part.

## What changed in the refactor

- The fifteen member notebooks differed only in the backbone name (and VGG16's batch size of 32). They are now one registry and one `train` command. The four generator scripts, two of them copies of the other two, are now `covid_dnns/data.py`. The ten ensemble notebooks are now `ensemble.py` and the `ensemble` command.
- Python 3.12, TensorFlow 2.21 and Keras 3.15, with every version pinned. The TensorFlow 1-style sessions and multiprocessing flags are gone.
- Keras 3 no longer has `ImageDataGenerator`, so its random transform is re-implemented in `data.py` with the same settings, including the min-max rescale that Keras 2 applied before changing brightness.
- The L2 penalty is set on the two trainable dense layers. The 2020 code also attached it to the frozen backbone layers, where it only added a constant to the reported loss.
- At small input sizes some backbones' feature maps are smaller than 4x4, so the pooling window is capped at the map size. At 480 pixels nothing changes.
- Fixed: the 480-pixel check in the aspect-ratio augmentation now follows the input size, and the last training batch is no longer padded with blank images labelled "normal".
- Paths and settings are in `configs/*.toml` and command-line flags, not hard-coded.
- Models are saved in the `.keras` format instead of `.h5`.
- Removed `scripts/sort_dataset.py`, which moved images into class folders that the generators never read. The original files are in the first commit.
- Added `dissertation/`: the dissertation and presentation, their figures and the recorded results, from the author's archive copy (see `PUBLIC-READINESS.md` for what was left out and why).
- The notebooks are kept in `notebooks/original/` with their outputs. A home-directory path in some warning output was removed, along with TensorFlow warning lines.

## Known limits

- The full COVIDx pipeline was not run after the refactor, only the synthetic quick check and the tests. The refactored training has not been shown to reproduce the 2020 numbers.
- The stacking regression is fitted on member outputs for the same images the members were trained on, where the members are more confident than on unseen images. The "validation" part is also the one used for early stopping. The 2020 notebooks did it this way and it is kept.
- As in 2020, a member's test scores come from its last epoch while the ensembles use its best-epoch checkpoint.
- The validation split is not stratified, and there are only 100 COVID-19 test images, so the COVID-19 figures are uncertain.
- All normal images and almost all pneumonia images come from one source (RSNA) and the COVID-19 images from others, so a network can learn differences between sources rather than disease.
- Only CPU was tested. ImageNet weights are downloaded from Google's Keras storage on first use.

## Licence

The project is under the GNU General Public License v3.0 (`LICENSE`), as in 2020; `NOTICE` lists what comes from elsewhere. `covid_dnns/data.py` and `notebooks/original/create_COVIDx.ipynb` are adapted from COVID-Net and are under the GNU Affero General Public License v3.0 (`LICENSE-AGPL-3.0`); section 13 of each licence allows the two to be combined. The `plot_confusion_matrix` function in the original notebooks is credited there to a Kaggle notebook by grfiv4. The COVIDx images are not included and each source has its own terms. The dissertation and presentation PDFs contain images from other sources, some of them uncredited; `PUBLIC-READINESS.md` lists them.
