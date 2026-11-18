"""Metrics reported for members and ensembles."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from .data import CLASSES

COVID = CLASSES.index("COVID-19")


def summarise(y_true, y_pred) -> dict:
    """Accuracy, confusion matrix, per-class report and COVID-19 sensitivity
    and specificity (COVID-19 against the other two classes)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report = classification_report(y_true, y_pred, labels=labels, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    tp = cm[COVID, COVID]
    fn = cm[COVID].sum() - tp
    fp = cm[:, COVID].sum() - tp
    tn = cm.sum() - tp - fn - fp
    return {
        "n": int(cm.sum()),
        "accuracy": float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0,
        "confusion_matrix": cm.tolist(),
        "covid_sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "covid_specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "per_class": {c: {k: float(v) for k, v in report[c].items()} for c in CLASSES},
    }


def notebook_sensitivity_specificity(cm) -> tuple[float, float]:
    """The figures the 2020 notebooks printed as "COVID Sensitivity" and
    "COVID Specificity".

    Kept only to explain those numbers: the formula uses row and column 0,
    which is the *normal* class, so they are the recall of "normal" and the
    specificity of "normal" against the rest, not COVID-19 figures.
    """
    cm = np.asarray(cm)
    sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 1] + cm[0, 2])
    tn = cm[1, 1] + cm[1, 2] + cm[2, 1] + cm[2, 2]
    fp = cm[1, 0] + cm[2, 0]
    return float(sensitivity), float(tn / (tn + fp))


def format_summary(title: str, s: dict) -> str:
    lines = [f"{title}  (n={s['n']})",
             f"  accuracy           {s['accuracy']:.4f}",
             f"  COVID-19 sensitivity {s['covid_sensitivity']:.4f}",
             f"  COVID-19 specificity {s['covid_specificity']:.4f}",
             "  confusion matrix (rows true, columns predicted: normal, pneumonia, COVID-19)"]
    lines += [f"    {row}" for row in s["confusion_matrix"]]
    return "\n".join(lines)
