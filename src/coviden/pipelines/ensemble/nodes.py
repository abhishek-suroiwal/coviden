"""Combine the networks' predictions and score the result."""

from __future__ import annotations

import logging

import numpy as np

from ... import ensembling, metrics
from ...images import Record, holdout_positions

log = logging.getLogger(__name__)


def _labels(records: list[Record]) -> np.ndarray:
    return np.array([r.y for r in records])


def voting(names: list[str], test_list: list[Record], *test: np.ndarray) -> dict:
    scores = metrics.score_predictions(_labels(test_list), ensembling.vote(test))
    log.info(metrics.as_text(f"voting of {len(names)}, test", scores))
    return {"method": "voting", "networks": names, "test": scores}


def stacking(
    names: list[str],
    train_list: list[Record],
    test_list: list[Record],
    settings: dict,
    holdout: dict,
    *predictions: np.ndarray,
) -> dict:
    """Fit on the training part of the training list, check on the part kept back.

    `predictions` has the networks' answers for the training list, then their
    answers for the test list.
    """
    train, test = predictions[: len(names)], predictions[len(names) :]
    y = _labels(train_list)
    fit, check = holdout_positions(len(y), holdout)
    stacker = ensembling.fit_stacker([p[fit] for p in train], y[fit], settings["class_weight"])
    result: dict = {"method": "stacking", "networks": names}
    for part, probs, truth in (
        ("validation", [p[check] for p in train], y[check]),
        ("test", test, _labels(test_list)),
    ):
        result[part] = metrics.score_predictions(truth, ensembling.stacked_predict(stacker, probs))
        log.info(metrics.as_text(f"stacking of {len(names)}, {part}", result[part]))
    return result
