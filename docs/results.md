# Results

Every figure here is worked out from a confusion matrix that the 2020 notebooks printed. The matrices are in [results/2020/recorded.json](../results/2020/recorded.json) and `uv run kedro run --pipelines report` makes this table. Nothing was trained again.

The test set has 1,579 images, of which 885 are normal, 594 pneumonia and 100 COVID-19. The three class columns are recall, the share of that class classified correctly.

| System | Overall | Normal | Pneumonia | COVID-19 | Gap between classes |
|---|--:|--:|--:|--:|--:|
| DenseNet169 | 90.6% | 94.7% | 87.5% | 72.0% | 23 points |
| DenseNet201 | 89.9% | 97.3% | 81.1% | 76.0% | 21 points |
| DenseNet121 | 89.3% | 92.5% | 85.7% | 82.0% | 11 points |
| MobileNet | 89.2% | 96.7% | 79.6% | 80.0% | 17 points |
| MobileNetV2 | 88.9% | 95.5% | 84.3% | 57.0% | 38 points |
| ResNet101V2 | 88.6% | 95.8% | 79.3% | 80.0% | 17 points |
| InceptionV3 | 88.3% | 95.1% | 79.6% | 80.0% | 16 points |
| ResNet152V2 | 88.3% | 94.5% | 81.3% | 75.0% | 19 points |
| Xception | 88.0% | 93.4% | 80.8% | 83.0% | 13 points |
| ResNet50V2 | 87.8% | 94.0% | 80.5% | 76.0% | 18 points |
| InceptionResNetV2 | 86.8% | 97.1% | 74.2% | 71.0% | 26 points |
| NASNetLarge | 85.1% | 95.9% | 70.9% | 74.0% | 25 points |
| VGG16 | 82.2% | 86.9% | 73.9% | 90.0% | 16 points |
| NASNetMobile | 80.8% | 95.4% | 59.4% | 79.0% | 36 points |
| VGG19 | 73.4% | 77.6% | 63.8% | 93.0% | 29 points |
| voting 10 | 90.1% | 94.1% | 86.0% | 79.0% | 15 points |
| voting 7 | 90.0% | 94.9% | 84.5% | 79.0% | 16 points |
| voting 15 | 90.0% | 93.9% | 86.5% | 76.0% | 18 points |
| voting 5 | 89.8% | 94.5% | 84.7% | 79.0% | 15 points |
| voting 3 | 89.2% | 94.6% | 83.2% | 78.0% | 17 points |
| stacking 15 | 90.6% | 90.4% | 92.8% | 80.0% | 13 points |
| stacking 10 | 89.6% | 89.7% | 91.2% | 79.0% | 12 points |
| stacking 3 | 88.8% | 90.1% | 87.4% | 86.0% | 4 points |
| stacking 7 | 88.4% | 88.2% | 89.7% | 82.0% | 8 points |
| **stacking 5 (COVIDEn)** | 88.2% | 87.7% | 89.4% | 86.0% | 3 points |

"Voting 5" is a voting ensemble of five networks. The dissertation calls the stacking ensembles "meta". `ORDER` in [networks.py](../src/coviden/networks.py) lists which networks are in each one.

## What COVIDEn got wrong

COVIDEn missed 14 of the 100 COVID-19 images. It called seven normal and seven pneumonia. It also called 24 other images COVID-19, so 86 of the 110 images it flagged really were.

## Where the dissertation and the record disagree

The dissertation is kept as it was written. These are its slips, found while checking it against the notebooks and the code.

| In the dissertation | In the notebooks and code |
|---|---|
| Table II gives NASNetMobile 59% on normal and 95% on pneumonia | The two are swapped. It got 95% on normal and 59% on pneumonia |
| Table II gives Xception 91% on normal | It got 93%. The table has its precision, not its recall |
| Most networks mistook COVID-19 for pneumonia | Eleven of the fifteen more often called it normal, 189 images against 143 over all fifteen |
| Voting counts votes | The code adds up probabilities |
| The top 15% of each image is cut off | The code that made these results cuts off 8% |
| Stacking was trained with cross-validation | It was fitted once, on the training part |
| The conclusion quotes 90.63% and 80% | Those belong to the stacking ensemble of fifteen, not to COVIDEn |

Three pictures in `results/2020/confusion_matrices/` (InceptionV3, InceptionResNetV2 and ResNet50V2) come from other runs and do not match the table above.

## How the scores were made

- **Single networks and ensembles are not quite like for like.** A single network was scored after its last epoch. The ensembles used each network's best epoch.
- **Stacking was fitted on images the networks had already trained on**, where they are more confident than on new ones.
- **The hold-out part of the training list did two jobs.** It decided when training stopped and it was used to check the stacking.

## One network, run again in 2026

The networks trained in 2020 were kept, but they are too large for this repository. In December 2026 the saved MobileNetV2 was run with the new code on the 1,474 test images from RSNA. That is every normal image and 589 of the 594 pneumonia images. The COVID-19 images come from other sources and were not run.

| | Saved network, 2026 | Notebook, 2020 |
|---|--:|--:|
| Normal | 830 of 885 | 845 of 885 |
| Pneumonia | 532 of 589 | 501 of 594 |

The most likely reason for the difference is the epoch. The notebook saved the network after epoch 6, its best, and went on to print the scores of epoch 8.

The same network gave exactly the same probabilities before and after the move to Kedro.

## Early experiments

`results/2020/early-experiments.xlsx` has eight runs from August 2020, before the training batches were balanced. VGG16 reached 84% overall and found 3 of the 100 COVID-19 images. The later runs balance every training batch.
