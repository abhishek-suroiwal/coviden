"""Voting and stacking ensembles over member softmax outputs.

Both follow the 2020 notebooks:

* voting (notebooks/original/voting): add the members' class probabilities
  and take the largest (soft voting);
* stacking (notebooks/original/stacking): put the members' probabilities
  side by side and fit a logistic regression on them, with class weights
  normal 1, pneumonia 2.5, COVID-19 30.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

STACKING_CLASS_WEIGHT = {0: 1, 1: 2.5, 2: 30}


def _check(probs: Sequence[np.ndarray]) -> np.ndarray:
    if len(probs) == 0:
        raise ValueError("need at least one member's predictions")
    arr = np.stack([np.asarray(p, dtype="float64") for p in probs])
    if arr.ndim != 3:
        raise ValueError("each member's predictions must be shaped (samples, classes)")
    return arr


def soft_vote(probs: Sequence[np.ndarray]) -> np.ndarray:
    """Class index with the largest summed probability across members."""
    return np.argmax(_check(probs).sum(axis=0), axis=1)


def stack_features(probs: Sequence[np.ndarray]) -> np.ndarray:
    """(samples, classes * members) features, in the notebooks' column order.

    The notebooks built this with numpy.dstack, giving (samples, classes,
    members), then flattened the last two axes.
    """
    arr = _check(probs)  # (members, samples, classes)
    stacked = np.transpose(arr, (1, 2, 0))  # same as dstack
    return stacked.reshape(stacked.shape[0], -1)


def fit_stacker(probs: Sequence[np.ndarray], y: Sequence[int],
                class_weight: dict | None = None) -> LogisticRegression:
    model = LogisticRegression(class_weight=class_weight or STACKING_CLASS_WEIGHT)
    model.fit(stack_features(probs), np.asarray(y))
    return model


def stacked_predict(model: LogisticRegression, probs: Sequence[np.ndarray]) -> np.ndarray:
    return model.predict(stack_features(probs))
