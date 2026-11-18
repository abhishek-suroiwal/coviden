# SPDX-License-Identifier: AGPL-3.0-only
"""COVIDx split files, image preprocessing and the two data generators.

The preprocessing (crop_top, central_crop, process_image_file,
random_ratio_resize, the augmentation settings) and the COVID-19
oversampling generator are adapted from COVID-Net's data.py
(https://github.com/lindawangg/COVID-Net, AGPL-3.0). This file is therefore
under the GNU Affero General Public License v3.0; see LICENSE-AGPL-3.0.

Changes from the 2020 scripts: the four near-identical generator files are
one module; Keras 3 removed ImageDataGenerator, so its random transform is
re-implemented below with the same settings; the 480-pixel check in
random_ratio_resize now follows the input size; the last batch is no longer
padded with blank images labelled "normal".
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import keras
import numpy as np
from scipy import ndimage

CLASSES = ("normal", "pneumonia", "COVID-19")
MAPPING = {name: i for i, name in enumerate(CLASSES)}


@dataclass(frozen=True)
class Record:
    """One line of a COVIDx split file: `id file_name class dataset`."""

    patient_id: str
    filename: str
    label: str
    source: str = ""

    @property
    def y(self) -> int:
        return MAPPING[self.label]


def read_split(path: str | os.PathLike) -> list[Record]:
    """Read train_split.txt / test_split.txt (space separated, optional header)."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] == "id":
                continue
            records.append(Record(*parts[:4]))
    return records


def write_split(path: str | os.PathLike, records: list[Record]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("id file_name class dataset\n")
        for r in records:
            f.write(f"{r.patient_id} {r.filename} {r.label} {r.source}\n")


# --- Image preprocessing (from COVID-Net) ----------------------------------

def crop_top(img: np.ndarray, percent: float = 0.15) -> np.ndarray:
    offset = int(img.shape[0] * percent)
    return img[offset:]


def central_crop(img: np.ndarray) -> np.ndarray:
    size = min(img.shape[0], img.shape[1])
    offset_h = int((img.shape[0] - size) / 2)
    offset_w = int((img.shape[1] - size) / 2)
    return img[offset_h:offset_h + size, offset_w:offset_w + size]


def process_image_file(filepath: str | os.PathLike, top_percent: float, size: int) -> np.ndarray:
    img = cv2.imread(str(filepath))
    if img is None:
        raise FileNotFoundError(f"Could not read image {filepath}")
    img = crop_top(img, percent=top_percent)
    img = central_crop(img)
    return cv2.resize(img, (size, size))


def random_ratio_resize(img: np.ndarray, prob: float = 0.3, delta: float = 0.1,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    """With probability `prob`, squash the aspect ratio and pad back to shape."""
    rng = rng or np.random.default_rng()
    if rng.random() >= prob:
        return img
    h, w = img.shape[:2]
    ratio = h / w
    ratio = rng.uniform(max(ratio - delta, 0.01), ratio + delta)

    if ratio * w <= w:
        size = (int(w * ratio), w)
    else:
        size = (h, int(h / ratio))

    dh = h - size[1]
    top, bot = dh // 2, dh - dh // 2
    dw = w - size[0]
    left, right = dw // 2, dw - dw // 2

    img = cv2.resize(img, size)
    img = cv2.copyMakeBorder(img, top, bot, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    if img.shape[:2] != (h, w):
        raise ValueError(img.shape, size)
    return img


# --- Augmentation --------------------------------------------------------
# The 2020 code used keras.preprocessing.image.ImageDataGenerator with:
#   rotation_range=10, width_shift_range=0.1, height_shift_range=0.1,
#   horizontal_flip=True, brightness_range=(0.9, 1.1),
#   zoom_range=(0.85, 1.15), fill_mode='constant', cval=0.
# Keras 3 no longer ships it, so this follows its random_transform.

AUGMENTATION = dict(
    rotation_range=10.0,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    brightness_range=(0.9, 1.1),
    zoom_range=(0.85, 1.15),
    cval=0.0,
)


def _affine(img: np.ndarray, theta: float, tx: float, ty: float, zx: float, zy: float,
            cval: float) -> np.ndarray:
    t = np.deg2rad(theta)
    rotation = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
    shift = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
    zoom = np.array([[zx, 0, 0], [0, zy, 0], [0, 0, 1]])
    matrix = rotation @ shift @ zoom
    h, w = img.shape[:2]
    o_x, o_y = h / 2 - 0.5, w / 2 - 0.5
    offset = np.array([[1, 0, o_x], [0, 1, o_y], [0, 0, 1]])
    reset = np.array([[1, 0, -o_x], [0, 1, -o_y], [0, 0, 1]])
    matrix = offset @ matrix @ reset
    channels = [
        ndimage.affine_transform(img[..., c], matrix[:2, :2], matrix[:2, 2],
                                 order=1, mode="constant", cval=cval)
        for c in range(img.shape[-1])
    ]
    return np.stack(channels, axis=-1)


def random_transform(img: np.ndarray, rng: np.random.Generator | None = None,
                     params: dict = AUGMENTATION) -> np.ndarray:
    rng = rng or np.random.default_rng()
    img = img.astype("float32")
    h, w = img.shape[:2]
    theta = rng.uniform(-params["rotation_range"], params["rotation_range"])
    tx = rng.uniform(-params["height_shift_range"], params["height_shift_range"]) * h
    ty = rng.uniform(-params["width_shift_range"], params["width_shift_range"]) * w
    zx, zy = rng.uniform(*params["zoom_range"], 2)
    flip = params["horizontal_flip"] and rng.random() < 0.5
    brightness = rng.uniform(*params["brightness_range"])

    img = _affine(img, theta, tx, ty, zx, zy, params["cval"])
    if flip:
        img = img[:, ::-1, :]
    # Keras 2 applied brightness through PIL: the array was min-max scaled
    # to 0..255, multiplied by the factor and clipped.
    lo, hi = img.min(), img.max()
    if hi > lo:
        img = (img - lo) / (hi - lo) * 255.0
    return np.clip(img * brightness, 0, 255).astype("float32")


def apply_augmentation(img: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    img = random_ratio_resize(img, rng=rng)
    return random_transform(img, rng=rng)


# --- Generators ----------------------------------------------------------

def _load(data_dir: Path, folder: str, record: Record, size: int, top_percent: float) -> np.ndarray:
    return process_image_file(data_dir / folder / record.filename, top_percent, size)


class ProcessedGenerator(keras.utils.PyDataset):
    """Plain, ordered batches with no augmentation (validation and test).

    Images are read from `data_dir/<folder>/<file_name>`, where folder is
    "train" for records from train_split.txt and "test" for test_split.txt.
    """

    def __init__(self, data_dir, records: list[Record], folder: str = "test",
                 batch_size: int = 8, input_size: int = 480, top_percent: float = 0.08,
                 **kwargs):
        super().__init__(**kwargs)
        self.data_dir = Path(data_dir)
        self.records = list(records)
        self.folder = folder
        self.batch_size = batch_size
        self.input_size = input_size
        self.top_percent = top_percent

    @property
    def labels(self) -> np.ndarray:
        return np.array([r.y for r in self.records])

    def __len__(self) -> int:
        return math.ceil(len(self.records) / self.batch_size)

    def __getitem__(self, idx: int):
        batch = self.records[idx * self.batch_size:(idx + 1) * self.batch_size]
        x = np.stack([
            _load(self.data_dir, self.folder, r, self.input_size, self.top_percent)
            for r in batch
        ]).astype("float32") / 255.0
        y = keras.utils.to_categorical([r.y for r in batch], num_classes=len(CLASSES))
        return x, y


class BalancedGenerator(keras.utils.PyDataset):
    """Training batches with augmentation and COVID-19 oversampling.

    An epoch walks the normal and pneumonia images once. In every batch a
    share (`covid_percent`, at least one image) of the slots is replaced by
    COVID-19 images drawn at random, so the rare class appears in each batch.
    """

    def __init__(self, data_dir, records: list[Record], batch_size: int = 8,
                 input_size: int = 480, top_percent: float = 0.08,
                 covid_percent: float = 0.3, augment: bool = True, seed: int | None = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.data_dir = Path(data_dir)
        self.batch_size = batch_size
        self.input_size = input_size
        self.top_percent = top_percent
        self.covid_percent = covid_percent
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.non_covid = [r for r in records if r.label != "COVID-19"]
        self.covid = [r for r in records if r.label == "COVID-19"]
        if not self.non_covid or not self.covid:
            raise ValueError("BalancedGenerator needs both COVID-19 and non-COVID-19 records")
        self.on_epoch_end()

    def __len__(self) -> int:
        return math.ceil(len(self.non_covid) / self.batch_size)

    def on_epoch_end(self):
        self.rng.shuffle(self.non_covid)
        self.rng.shuffle(self.covid)

    def batch_records(self, idx: int) -> list[Record]:
        batch = self.non_covid[idx * self.batch_size:(idx + 1) * self.batch_size]
        covid_size = max(int(len(batch) * self.covid_percent), 1)
        covid_size = min(covid_size, len(batch), len(self.covid))
        slots = self.rng.choice(len(batch), size=covid_size, replace=False)
        picks = self.rng.choice(len(self.covid), size=covid_size, replace=False)
        for slot, pick in zip(slots, picks):
            batch[slot] = self.covid[pick]
        return batch

    def __getitem__(self, idx: int):
        batch = self.batch_records(idx)
        xs = []
        for r in batch:
            x = _load(self.data_dir, "train", r, self.input_size, self.top_percent)
            if self.augment:
                x = apply_augmentation(x, rng=self.rng)
            xs.append(x)
        x = np.stack(xs).astype("float32") / 255.0
        y = keras.utils.to_categorical([r.y for r in batch], num_classes=len(CLASSES))
        return x, y
