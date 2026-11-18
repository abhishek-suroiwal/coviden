import numpy as np

from covid_dnns import ensemble


def test_soft_vote_sums_probabilities():
    a = np.array([[0.6, 0.3, 0.1], [0.1, 0.2, 0.7]])
    b = np.array([[0.1, 0.8, 0.1], [0.2, 0.2, 0.6]])
    c = np.array([[0.5, 0.4, 0.1], [0.5, 0.4, 0.1]])
    # sums: [1.2, 1.5, 0.3] -> 1 ; [0.8, 0.8, 1.4] -> 2
    np.testing.assert_array_equal(ensemble.soft_vote([a, b, c]), [1, 2])
    np.testing.assert_array_equal(ensemble.soft_vote([c, b, a]), [1, 2])


def test_soft_vote_is_not_majority_vote():
    # two members weakly prefer class 0, one strongly prefers class 2
    weak = np.array([[0.40, 0.30, 0.30]])
    strong = np.array([[0.00, 0.05, 0.95]])
    assert ensemble.soft_vote([weak, weak, strong])[0] == 2


def test_stack_features_match_numpy_dstack():
    rng = np.random.default_rng(0)
    probs = [rng.random((5, 3)) for _ in range(4)]
    expected = np.dstack(probs).reshape(5, 12)  # the notebooks' construction
    np.testing.assert_allclose(ensemble.stack_features(probs), expected)


def test_stacker_learns_which_member_to_trust():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    good = np.eye(3)[y] * 0.8 + 0.2 / 3          # right every time
    noise = rng.dirichlet(np.ones(3), size=300)  # no information
    model = ensemble.fit_stacker([noise, good], y)
    assert (ensemble.stacked_predict(model, [noise, good]) == y).mean() > 0.95
    assert model.class_weight == {0: 1, 1: 2.5, 2: 30}
