"""Voting and stacking over the networks' class probabilities.

* Voting adds the probabilities up and takes the largest (soft voting).
* Stacking puts the probabilities side by side and fits a logistic
  regression on them, with class weights normal 1, pneumonia 2.5, COVID-19 30.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sklearn.linear_model import LogisticRegression

STACKING_CLASS_WEIGHT = {0: 1, 1: 2.5, 2: 30}


def _together(probs: Sequence[np.ndarray]) -> np.ndarray:
    """(networks, images, classes)"""
    if len(probs) == 0:
        raise ValueError("an ensemble needs at least one network's predictions")
    arr = np.stack([np.asarray(p, dtype="float64") for p in probs])
    if arr.ndim != 3:
        raise ValueError("each network's predictions must be shaped (images, classes)")
    return arr


def vote(probs: Sequence[np.ndarray]) -> np.ndarray:
    return _together(probs).sum(axis=0).argmax(axis=1)


def stack_features(probs: Sequence[np.ndarray]) -> np.ndarray:
    """One row per image: class 0 from every network, then class 1, then class 2.

    This is the column order the notebooks got from numpy.dstack.
    """
    by_image = np.moveaxis(_together(probs), 0, -1)
    return by_image.reshape(len(by_image), -1)


def fit_stacker(probs: Sequence[np.ndarray], y: Sequence[int]) -> LogisticRegression:
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(class_weight=STACKING_CLASS_WEIGHT)
    return model.fit(stack_features(probs), np.asarray(y))


def stacked_predict(model: LogisticRegression, probs: Sequence[np.ndarray]) -> np.ndarray:
    return model.predict(stack_features(probs))
