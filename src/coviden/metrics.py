"""Scores, all computed from one confusion matrix (rows true, columns predicted)."""

from __future__ import annotations

import numpy as np

from . import CLASSES, COVID


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    n = len(CLASSES)
    cells = np.asarray(y_true) * n + np.asarray(y_pred)
    return np.bincount(cells, minlength=n * n).reshape(n, n)


def _share(part, whole) -> float:
    return float(part / whole) if whole else 0.0


def score(matrix) -> dict:
    """Accuracy, precision and recall per class, and the COVID-19 figures.

    "Sensitivity" and "specificity" are for COVID-19 against the other two.
    """
    cm = np.asarray(matrix)
    total, hits = cm.sum(), np.diag(cm)
    true_counts, predicted_counts = cm.sum(axis=1), cm.sum(axis=0)
    false_alarms = predicted_counts[COVID] - hits[COVID]
    not_covid = total - true_counts[COVID]
    return {
        "n": int(total),
        "accuracy": _share(hits.sum(), total),
        "confusion_matrix": cm.tolist(),
        "covid_sensitivity": _share(hits[COVID], true_counts[COVID]),
        "covid_specificity": _share(not_covid - false_alarms, not_covid),
        "per_class": {
            name: {
                "precision": _share(hits[i], predicted_counts[i]),
                "recall": _share(hits[i], true_counts[i]),
                "n": int(true_counts[i]),
            }
            for i, name in enumerate(CLASSES)
        },
    }


def score_predictions(y_true, y_pred) -> dict:
    return score(confusion_matrix(y_true, y_pred))


def as_text(title: str, s: dict) -> str:
    lines = [
        f"{title} ({s['n']} images)",
        f"  accuracy              {s['accuracy']:.4f}",
        f"  COVID-19 sensitivity  {s['covid_sensitivity']:.4f}",
        f"  COVID-19 specificity  {s['covid_specificity']:.4f}",
        f"  {'true / predicted':18s}" + "".join(f"{c:>11s}" for c in CLASSES),
    ]
    for name, row in zip(CLASSES, s["confusion_matrix"], strict=True):
        lines.append(f"  {name:18s}" + "".join(f"{v:11d}" for v in row))
    return "\n".join(lines)
