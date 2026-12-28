# SPDX-License-Identifier: AGPL-3.0-only
"""COVIDx image lists, image preprocessing, augmentation and batches.

The preprocessing, the augmentation settings and the COVID-19 oversampling are
adapted from COVID-Net's data.py (https://github.com/lindawangg/COVID-Net,
AGPL-3.0), so this file is under the GNU Affero General Public License v3.0.
See NOTICE and LICENSE-AGPL-3.0. Changed for this project in 2020 and 2026;
docs/changes.md lists what differs.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import keras
import numpy as np
from sklearn.model_selection import train_test_split

from . import CLASSES, COVID


@dataclass(frozen=True)
class Record:
    """One line of a COVIDx split file: `id file_name class dataset`."""

    patient_id: str
    filename: str
    label: str
    source: str = ""

    @property
    def y(self) -> int:
        return CLASSES.index(self.label)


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


def holdout_positions(count: int, holdout: dict) -> tuple[np.ndarray, np.ndarray]:
    """Which images train and which are kept back: a third, with a fixed seed, as in 2020."""
    return train_test_split(
        np.arange(count), test_size=holdout["fraction"], random_state=holdout["seed"]
    )


def split_holdout(records: list[Record], holdout: dict) -> tuple[list[Record], list[Record]]:
    train, val = holdout_positions(len(records), holdout)
    return [records[i] for i in train], [records[i] for i in val]


# --- Preprocessing (from COVID-Net) ----------------------------------------


def crop(img: np.ndarray, top_percent: float) -> np.ndarray:
    """Cut the top strip, where scanners print text, then the central square."""
    img = img[int(img.shape[0] * top_percent) :]
    h, w = img.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return img[top : top + side, left : left + side]


def load_image(path: str | os.PathLike, top_percent: float, size: int) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"Could not read image {path}")
    return cv2.resize(crop(img, top_percent), (size, size))


class Images:
    """One folder of images. `images(name, size)` reads, crops and resizes one."""

    def __init__(self, folder: str | os.PathLike, top_percent: float):
        self.folder = Path(folder)
        self.top_percent = top_percent

    def __call__(self, filename: str, size: int) -> np.ndarray:
        return load_image(self.folder / filename, self.top_percent, size)


def random_ratio_resize(
    img: np.ndarray, rng: np.random.Generator, prob: float = 0.3, delta: float = 0.1
) -> np.ndarray:
    """With probability `prob`, squash one side and pad back to the same shape."""
    if rng.random() >= prob:
        return img
    h, w = img.shape[:2]
    ratio = rng.uniform(max(h / w - delta, 0.01), h / w + delta)
    new_w, new_h = (int(w * ratio), w) if ratio <= 1 else (h, int(h / ratio))
    pad_y, pad_x = h - new_h, w - new_w
    return cv2.copyMakeBorder(
        cv2.resize(img, (new_w, new_h)),
        pad_y // 2,
        pad_y - pad_y // 2,
        pad_x // 2,
        pad_x - pad_x // 2,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )


# --- Augmentation ----------------------------------------------------------
# The 2020 code used Keras 2's ImageDataGenerator. Keras 3 no longer ships it,
# so this follows its random_transform with the same settings. The geometry is
# one OpenCV warp of the whole image instead of one SciPy call per channel.


@dataclass(frozen=True)
class Augmentation:
    rotation: float = 10.0  # degrees, either way
    shift: float = 0.1  # share of the height and width, either way
    zoom: tuple[float, float] = (0.85, 1.15)
    brightness: tuple[float, float] = (0.9, 1.1)
    flip: bool = True


def warp(
    img: np.ndarray, degrees: float, shift_y: float, shift_x: float, zoom_y: float, zoom_x: float
) -> np.ndarray:
    """Rotate, shift and zoom about the image centre, with black outside."""
    h, w = img.shape[:2]
    cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    linear = np.array([[cos * zoom_y, -sin * zoom_x], [sin * zoom_y, cos * zoom_x]])
    centre = np.array([h / 2 - 0.5, w / 2 - 0.5])
    rotated_shift = np.array([[cos, -sin], [sin, cos]]) @ np.array([shift_y, shift_x])
    offset = centre + rotated_shift - linear @ centre
    # `linear` and `offset` map output (row, column) to input (row, column).
    # OpenCV wants (x, y), so both axes are swapped.
    matrix = np.column_stack([linear[::-1, ::-1], offset[::-1]])
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def random_transform(
    img: np.ndarray, rng: np.random.Generator, settings: Augmentation = Augmentation()
) -> np.ndarray:
    h, w = img.shape[:2]
    img = warp(
        img.astype("float32"),
        rng.uniform(-settings.rotation, settings.rotation),
        rng.uniform(-settings.shift, settings.shift) * h,
        rng.uniform(-settings.shift, settings.shift) * w,
        *rng.uniform(*settings.zoom, size=2),
    )
    if settings.flip and rng.random() < 0.5:
        img = img[:, ::-1]
    # Keras 2 stretched the image to 0..255 before changing its brightness.
    low, high = img.min(), img.max()
    if high > low:
        img = (img - low) * (255.0 / (high - low))
    return np.clip(img * rng.uniform(*settings.brightness), 0, 255).astype("float32")


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return random_transform(random_ratio_resize(img, rng), rng)


# --- Batches ---------------------------------------------------------------


class Batches(keras.utils.PyDataset):
    """Ordered batches with no augmentation, for validation and predictions.

    `images(name, size)` gives one image. Keras loads several batches at once,
    on `workers` threads.
    """

    def __init__(
        self,
        records: list[Record],
        images: Callable[[str, int], np.ndarray],
        size: int,
        batch_size: int,
        workers: int = 1,
    ):
        super().__init__(workers=workers)
        self.records = list(records)
        self.images = images
        self.size = size
        self.batch_size = batch_size

    def __len__(self) -> int:
        return math.ceil(len(self.records) / self.batch_size)

    def _slice(self, items: list[Record], idx: int) -> list[Record]:
        return items[idx * self.batch_size : (idx + 1) * self.batch_size]

    def _load(self, records: list[Record]) -> list[np.ndarray]:
        return [self.images(r.filename, self.size) for r in records]

    @staticmethod
    def _arrays(images: list[np.ndarray], records: list[Record]) -> tuple[np.ndarray, np.ndarray]:
        x = np.stack(images).astype("float32") / 255.0
        y = np.eye(len(CLASSES), dtype="float32")[[r.y for r in records]]
        return x, y

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        records = self._slice(self.records, idx)
        return self._arrays(self._load(records), records)


class BalancedBatches(Batches):
    """Training batches with augmentation and extra COVID-19 images.

    An epoch walks the normal and pneumonia images once. In every batch a
    share of the places (`covid_percent`, at least one) goes to COVID-19
    images drawn at random, so the rare class is always there.

    Each batch has its own random generator, made from the seed, the epoch and
    the batch number. Threads therefore cannot change what a seed gives.
    """

    def __init__(
        self,
        records: list[Record],
        images: Callable[[str, int], np.ndarray],
        size: int,
        batch_size: int,
        workers: int = 1,
        covid_percent: float = 0.3,
        augment: bool = True,
        seed: int | None = None,
    ):
        super().__init__(records, images, size, batch_size, workers)
        self.covid = [r for r in records if r.y == COVID]
        self.others = [r for r in records if r.y != COVID]
        if not self.covid or not self.others:
            raise ValueError("training needs both COVID-19 and other images")
        self.covid_percent = covid_percent
        self.augment = augment
        self.seed = seed if seed is not None else np.random.SeedSequence().entropy
        self.epoch = -1
        self.on_epoch_end()

    def __len__(self) -> int:
        return math.ceil(len(self.others) / self.batch_size)

    def on_epoch_end(self) -> None:
        self.epoch += 1
        order = np.random.default_rng([self.seed, self.epoch]).permutation(len(self.others))
        self.epoch_order = [self.others[i] for i in order]

    def rng(self, idx: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.epoch, idx])

    def pick(self, idx: int, rng: np.random.Generator) -> list[Record]:
        batch = self._slice(self.epoch_order, idx)
        n_covid = max(int(len(batch) * self.covid_percent), 1)
        n_covid = min(n_covid, len(batch), len(self.covid))
        places = rng.choice(len(batch), size=n_covid, replace=False)
        images = rng.choice(len(self.covid), size=n_covid, replace=False)
        for place, image in zip(places, images, strict=True):
            batch[place] = self.covid[image]
        return batch

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rng = self.rng(idx)
        records = self.pick(idx, rng)
        images = self._load(records)
        if self.augment:
            images = [augment(img, rng) for img in images]
        return self._arrays(images, records)
