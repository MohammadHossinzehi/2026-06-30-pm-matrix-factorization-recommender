"""Matrix factorization recommender system, implemented from scratch.

Learns latent factor vectors for users and items from a sparse set of
observed ratings via stochastic gradient descent (the same family of
technique that won the Netflix Prize), then uses the learned factors
to predict unseen ratings and produce top-N recommendations.

No scikit-learn, no surprise-lib -- just numpy for vector math, so the
SGD update rule and the regularization are fully visible and auditable
in one file.

Model:
    rating_hat(u, i) = mu + b_u + b_i + p_u . q_i

    mu   : global average rating
    b_u  : per-user bias (some users rate everything higher/lower)
    b_i  : per-item bias (some items are just better/worse on average)
    p_u  : latent taste vector for user u   (n_factors,)
    q_i  : latent attribute vector for item i (n_factors,)

Training minimizes squared error between known ratings and
rating_hat, plus L2 regularization on all learned parameters, using
per-example SGD (Funk-SVD style updates).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MatrixFactorization:
    n_factors: int = 4
    learning_rate: float = 0.015
    regularization: float = 0.15
    n_epochs: int = 100
    seed: int = 42

    # learned state, populated by fit()
    user_factors_: np.ndarray = field(default=None, repr=False)
    item_factors_: np.ndarray = field(default=None, repr=False)
    user_bias_: np.ndarray = field(default=None, repr=False)
    item_bias_: np.ndarray = field(default=None, repr=False)
    global_mean_: float = 0.0
    n_users_: int = 0
    n_items_: int = 0
    history_: list = field(default_factory=list, repr=False)

    def fit(self, ratings: list[tuple[int, int, float]], n_users: int, n_items: int):
        """Train on a list of (user_id, item_id, rating) tuples.

        Uses a fresh RNG seeded by self.seed so training is
        deterministic and reproducible.
        """
        if not ratings:
            raise ValueError("Cannot fit on an empty ratings list")

        rng = np.random.default_rng(self.seed)
        self.n_users_ = n_users
        self.n_items_ = n_items
        self.global_mean_ = sum(r for _, _, r in ratings) / len(ratings)

        scale = 0.1
        self.user_factors_ = rng.normal(0, scale, size=(n_users, self.n_factors))
        self.item_factors_ = rng.normal(0, scale, size=(n_items, self.n_factors))
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)

        data = list(ratings)
        shuffler = random.Random(self.seed)
        lr = self.learning_rate
        reg = self.regularization
        self.history_ = []

        for epoch in range(self.n_epochs):
            shuffler.shuffle(data)
            sq_error_sum = 0.0
            for u, i, r in data:
                pred = self._predict_single(u, i)
                err = r - pred

                bu = self.user_bias_[u]
                bi = self.item_bias_[i]
                pu = self.user_factors_[u].copy()
                qi = self.item_factors_[i].copy()

                self.user_bias_[u] += lr * (err - reg * bu)
                self.item_bias_[i] += lr * (err - reg * bi)
                self.user_factors_[u] += lr * (err * qi - reg * pu)
                self.item_factors_[i] += lr * (err * pu - reg * qi)

                sq_error_sum += err * err

            rmse = (sq_error_sum / len(data)) ** 0.5
            self.history_.append(rmse)

        return self

    def _predict_single(self, u: int, i: int) -> float:
        return (
            self.global_mean_
            + self.user_bias_[u]
            + self.item_bias_[i]
            + float(np.dot(self.user_factors_[u], self.item_factors_[i]))
        )

    def predict(self, u: int, i: int) -> float:
        """Predict a rating for (user, item), clipped to [1, 5]."""
        if self.user_factors_ is None:
            raise RuntimeError("Model has not been fit yet")
        raw = self._predict_single(u, i)
        return max(1.0, min(5.0, raw))

    def recommend_top_n(self, u: int, rated_items: set[int], n: int = 5) -> list[tuple[int, float]]:
        """Return up to n (item_id, predicted_rating) pairs for items
        the user has not already rated, sorted by predicted rating
        descending."""
        if self.user_factors_ is None:
            raise RuntimeError("Model has not been fit yet")
        candidates = [
            (i, self.predict(u, i))
            for i in range(self.n_items_)
            if i not in rated_items
        ]
        candidates.sort(key=lambda pair: pair[1], reverse=True)
        return candidates[:n]


def train_test_split(ratings, test_fraction: float = 0.2, seed: int = 0):
    """Split a ratings list into train/test sets by random sampling."""
    rng = random.Random(seed)
    shuffled = list(ratings)
    rng.shuffle(shuffled)
    cutoff = int(len(shuffled) * (1 - test_fraction))
    return shuffled[:cutoff], shuffled[cutoff:]


def evaluate(model: MatrixFactorization, ratings: list[tuple[int, int, float]]) -> dict:
    """Compute RMSE and MAE of model predictions against true ratings."""
    if not ratings:
        return {"rmse": float("nan"), "mae": float("nan"), "n": 0}
    errors = []
    for u, i, r in ratings:
        pred = model.predict(u, i)
        errors.append(pred - r)
    errors = np.array(errors)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return {"rmse": rmse, "mae": mae, "n": len(ratings)}


def _main():
    from data import generate_synthetic_ratings

    ratings, item_names = generate_synthetic_ratings()
    n_users = max(u for u, _, _ in ratings) + 1
    n_items = len(item_names)

    train, test = train_test_split(ratings, test_fraction=0.2, seed=1)
    print(f"Training on {len(train)} ratings, holding out {len(test)} for evaluation.")

    model = MatrixFactorization()
    model.fit(train, n_users=n_users, n_items=n_items)

    print(f"Final training RMSE: {model.history_[-1]:.4f}")
    print(f"Training RMSE trajectory (every 20 epochs): "
          f"{[round(model.history_[e], 3) for e in range(0, len(model.history_), 20)]}")

    metrics = evaluate(model, test)
    print(f"Held-out test RMSE: {metrics['rmse']:.4f}  MAE: {metrics['mae']:.4f}  (n={metrics['n']})")

    # Show sample recommendations for user 0
    rated_by_user_0 = {i for u, i, _ in train if u == 0} | {i for u, i, _ in test if u == 0}
    print(f"\nUser 0 has rated {len(rated_by_user_0)} items. Top 5 recommendations:")
    for item_id, score in model.recommend_top_n(0, rated_by_user_0, n=5):
        print(f"  {item_names[item_id]:<24} predicted rating: {score:.2f}")


if __name__ == "__main__":
    _main()
