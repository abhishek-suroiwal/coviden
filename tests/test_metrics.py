import numpy as np
import pytest

from covid_dnns import metrics

# MobileNetV2 confusion matrix as printed in the 2020 notebook
CM = np.array([[845, 40, 0], [92, 501, 1], [17, 26, 57]])


def _labels(cm):
    y_true, y_pred = [], []
    for i in range(3):
        for j in range(3):
            y_true += [i] * cm[i, j]
            y_pred += [j] * cm[i, j]
    return y_true, y_pred


def test_notebook_formula_reproduces_printed_figures():
    sens, spec = metrics.notebook_sensitivity_specificity(CM)
    assert sens == pytest.approx(0.9548, abs=1e-4)
    assert spec == pytest.approx(0.8429, abs=1e-4)


def test_summary_reports_covid_figures():
    s = metrics.summarise(*_labels(CM))
    assert s["confusion_matrix"] == CM.tolist()
    assert s["accuracy"] == pytest.approx(0.8885, abs=1e-4)
    assert s["covid_sensitivity"] == pytest.approx(0.57)
    # COVID-19 against the rest: 1 false positive among 1479 non-COVID images
    assert s["covid_specificity"] == pytest.approx(1478 / 1479)
    assert s["per_class"]["COVID-19"]["recall"] == pytest.approx(0.57)
