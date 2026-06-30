"""Pytest suite for the matrix factorization recommender.

Covers: training convergence, prediction bounds, recommendation
correctness (no already-rated items leak through), train/test split
integrity, and the evaluate() metric calculations against a tiny
hand-computed example.
"""

import math

import numpy as np
import pytest

from data import generate_synthetic_ratings
from recommender import MatrixFactorization, evaluate, train_test_split


@pytest.fixture(scope="module")
def synthetic_data():
    ratings, item_names = generate_synthetic_ratings(
        n_users=40, n_items=15, density=0.4, seed=3
    )
    return ratings, item_names


def test_training_reduces_rmse(synthetic_data):
    ratings, item_names = synthetic_data
    n_users = max(u for u, _, _ in ratings) + 1
    n_items = len(item_names)

    model = MatrixFactorization(n_factors=6, n_epochs=40, seed=1)
    model.fit(ratings, n_users=n_users, n_items=n_items)

    assert len(model.history_) == 40
    # RMSE should be lower at the end of training than at the start.
    assert model.history_[-1] < model.history_[0]
    # And it shouldn't be wildly off (the synthetic data is learnable).
    assert model.history_[-1] < 1.0


def test_predictions_are_clipped_to_star_range(synthetic_data):
    ratings, item_names = synthetic_data
    n_users = max(u for u, _, _ in ratings) + 1
    n_items = len(item_names)

    model = MatrixFactorization(n_factors=4, n_epochs=10, seed=2)
    model.fit(ratings, n_users=n_users, n_items=n_items)

    for u in range(n_users):
        for i in range(n_items):
            pred = model.predict(u, i)
            assert 1.0 <= pred <= 5.0


def test_recommend_top_n_excludes_rated_items(synthetic_data):
    ratings, item_names = synthetic_data
    n_users = max(u for u, _, _ in ratings) + 1
    n_items = len(item_names)

    model = MatrixFactorization(n_factors=5, n_epochs=10, seed=4)
    model.fit(ratings, n_users=n_users, n_items=n_items)

    rated = {0, 1, 2}
    recs = model.recommend_top_n(0, rated, n=100)
    rec_items = {item_id for item_id, _ in recs}

    assert rec_items.isdisjoint(rated)
    # Should return every unrated item since n=100 exceeds the catalog.
    assert len(recs) == n_items - len(rated)
    # Results must be sorted descending by predicted score.
    scores = [score for _, score in recs]
    assert scores == sorted(scores, reverse=True)


def test_recommend_top_n_respects_n(synthetic_data):
    ratings, item_names = synthetic_data
    n_users = max(u for u, _, _ in ratings) + 1
    n_items = len(item_names)

    model = MatrixFactorization(n_factors=5, n_epochs=5, seed=5)
    model.fit(ratings, n_users=n_users, n_items=n_items)

    recs = model.recommend_top_n(1, rated_items=set(), n=3)
    assert len(recs) == 3


def test_train_test_split_is_disjoint_and_complete():
    ratings = [(u, i, 3.0) for u in range(10) for i in range(5)]
    train, test = train_test_split(ratings, test_fraction=0.3, seed=0)

    assert len(train) + len(test) == len(ratings)
    assert set(train).isdisjoint(set(test))
    # Roughly 30% held out (split is deterministic given the seed).
    assert math.isclose(len(test) / len(ratings), 0.3, abs_tol=0.05)


def test_evaluate_matches_hand_computed_rmse_and_mae():
    # Build a tiny fitted-looking model by hand: 1 user, 1 item,
    # global_mean + biases + factors all zero except a known dot
    # product, so predict() is fully deterministic.
    model = MatrixFactorization(n_factors=2, n_epochs=1, seed=0)
    model.user_factors_ = np.array([[1.0, 0.0]])
    model.item_factors_ = np.array([[2.0, 0.0]])
    model.user_bias_ = np.array([0.0])
    model.item_bias_ = np.array([0.0])
    model.global_mean_ = 1.0
    model.n_users_ = 1
    model.n_items_ = 1

    # predict(0, 0) = 1.0 + 0 + 0 + dot([1,0],[2,0]) = 1.0 + 2.0 = 3.0
    assert model.predict(0, 0) == pytest.approx(3.0)

    true_ratings = [(0, 0, 5.0), (0, 0, 1.0)]
    # errors: 3-5=-2, 3-1=2 -> rmse = 2.0, mae = 2.0
    metrics = evaluate(model, true_ratings)
    assert metrics["rmse"] == pytest.approx(2.0)
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["n"] == 2


def test_evaluate_handles_empty_list():
    model = MatrixFactorization()
    metrics = evaluate(model, [])
    assert metrics["n"] == 0
    assert math.isnan(metrics["rmse"])


def test_fit_rejects_empty_ratings():
    model = MatrixFactorization()
    with pytest.raises(ValueError):
        model.fit([], n_users=1, n_items=1)
