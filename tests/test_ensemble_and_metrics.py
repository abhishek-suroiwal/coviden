import numpy as np
import pytest

from coviden import ensembling, metrics


def test_voting_adds_probabilities():
    a = np.array([[0.4, 0.6, 0.0], [0.1, 0.2, 0.7]])
    b = np.array([[0.9, 0.1, 0.0], [0.3, 0.3, 0.4]])
    assert ensembling.vote([a, b]).tolist() == [0, 2]


def test_stacking_uses_the_notebooks_column_order():
    probs = list(np.random.default_rng(0).dirichlet([1, 1, 1], size=(4, 10)))
    stacked = np.dstack(probs)
    expected = stacked.reshape(stacked.shape[0], -1)
    np.testing.assert_array_equal(ensembling.stack_features(probs), expected)


def test_stacking_learns_which_network_to_trust():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    good = np.eye(3)[y] * 0.8 + 0.2 / 3
    noise = rng.dirichlet([1, 1, 1], size=300)
    model = ensembling.fit_stacker([noise, good], y, class_weight=[1, 2.5, 30])
    assert (ensembling.stacked_predict(model, [noise, good]) == y).mean() > 0.95


def test_an_ensemble_needs_predictions():
    with pytest.raises(ValueError, match="at least one"):
        ensembling.vote([])


def test_scores_of_the_coviden_matrix():
    s = metrics.score([[776, 102, 7], [46, 531, 17], [7, 7, 86]])
    assert s["n"] == 1579
    assert s["accuracy"] == pytest.approx(0.8822, abs=1e-4)
    assert s["covid_sensitivity"] == pytest.approx(0.86)
    assert s["covid_specificity"] == pytest.approx(1 - 24 / 1479)
    assert s["per_class"]["COVID-19"]["precision"] == pytest.approx(86 / 110)


def test_confusion_matrix_rows_are_the_truth():
    assert metrics.confusion_matrix([0, 0, 2], [0, 1, 2]).tolist() == [
        [1, 1, 0],
        [0, 0, 0],
        [0, 0, 1],
    ]


def test_an_empty_class_does_not_divide_by_zero():
    s = metrics.score([[3, 0, 0], [0, 2, 0], [0, 0, 0]])
    assert s["accuracy"] == 1 and s["covid_sensitivity"] == 0
