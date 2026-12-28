"""Small synthetic stand-in for COVIDx, for the demo and the tests.

The images are generated shapes, not X-rays: each class has its own pattern
so the pipeline has something to learn, but nothing measured on them says
anything about chest X-rays.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import CLASSES
from .images import Record


def _image(label: str, rng: np.random.Generator, height: int, width: int) -> np.ndarray:
    img = rng.normal(60, 15, (height, width)).astype("float32")
    # two "lung fields"
    for cx in (width // 3, 2 * width // 3):
        cv2.ellipse(img, (cx, height // 2), (width // 8, height // 4), 0, 0, 360, 120, -1)
    if label == "pneumonia":  # one dense patch low on one side
        cx = int(rng.choice([width // 3, 2 * width // 3]))
        cv2.circle(img, (cx, int(height * 0.62)), width // 12, 230, -1)
    elif label == "COVID-19":  # haze on both sides
        for cx in (width // 3, 2 * width // 3):
            cv2.ellipse(img, (cx, int(height * 0.6)), (width // 9, height // 7), 0, 0, 360, 190, -1)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return np.clip(img, 0, 255).astype("uint8")


def make_images(
    folder: str, counts: list[int], height: int, width: int, seed: int
) -> tuple[list[Record], dict[str, np.ndarray]]:
    """`counts` images of each class: their list, and the images by file name."""
    rng = np.random.default_rng([seed, len(folder)])
    records, images = [], {}
    for label, count in zip(CLASSES, counts, strict=True):
        for i in range(count):
            name = f"{folder}-{label.lower()}-{i:03d}.png"
            images[name] = _image(label, rng, height, width)
            records.append(Record(f"{folder}{len(records)}", name, label, "synthetic"))
    return records, images
