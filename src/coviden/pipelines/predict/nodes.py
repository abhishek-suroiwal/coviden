"""Run a trained network over a list of images.

This is the slow part of an ensemble. Each network runs once per list, and all
ten ensembles share the answers.
"""

from __future__ import annotations

import keras
import numpy as np

from ...images import Batches, Images, Record


def predict(
    model: keras.Model, records: list[Record], images: Images, prediction: dict
) -> np.ndarray:
    """One row per image: the probability of normal, pneumonia and COVID-19."""
    size = model.input_shape[1]
    batches = Batches(records, images, size, prediction["batch_size"], prediction["workers"])
    return model.predict(batches, verbose=0)
