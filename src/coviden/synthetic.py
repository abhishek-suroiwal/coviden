"""Small synthetic stand-in for COVIDx, for the demo and the tests.

The images are generated shapes, not X-rays: each class has its own pattern
so the pipeline has something to learn, but nothing measured on them says
anything about chest X-rays.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import CLASSES
from .data import Record, write_split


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


def make_dataset(
    out_dir: str | Path,
    train_counts=(40, 40, 16),
    test_counts=(10, 10, 6),
    height: int = 200,
    width: int = 180,
    seed: int = 0,
) -> tuple[Path, Path, Path]:
    """Write <out>/images/{train,test}/*.png and COVIDx-style split files.

    Returns (image_dir, train_split_path, test_split_path).
    """
    out = Path(out_dir)
    rng = np.random.default_rng(seed)
    image_dir = out / "images"
    paths = {}
    for folder, counts in (("train", train_counts), ("test", test_counts)):
        (image_dir / folder).mkdir(parents=True, exist_ok=True)
        records = []
        for label, n in zip(CLASSES, counts, strict=True):
            for i in range(n):
                name = f"{folder}-{label.lower()}-{i:03d}.png"
                cv2.imwrite(str(image_dir / folder / name), _image(label, rng, height, width))
                records.append(Record(f"syn{len(records)}", name, label, "synthetic"))
        paths[folder] = out / f"{folder}_split.txt"
        write_split(paths[folder], records)
    return image_dir, paths["train"], paths["test"]
