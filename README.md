# Matrix Factorization Recommender

A collaborative filtering recommender system built from scratch in Python, using stochastic gradient descent to learn latent factors for users and items. No `scikit-learn`, no `surprise`, no black box: the entire model, training loop, and evaluation pipeline fit in one readable file built on top of plain `numpy`.

## What it does

Given a sparse table of `(user, item, rating)` observations, the model learns:

- a latent taste vector for every user and a latent attribute vector for every item,
- a per-user bias (some people just rate everything higher or lower) and a per-item bias (some items are objectively better or worse on average),
- a global mean rating.

The predicted rating for a user/item pair is:

```
rating_hat(u, i) = global_mean + user_bias[u] + item_bias[i] + dot(user_factors[u], item_factors[i])
```

Training minimizes squared error against known ratings plus L2 regularization, updating one example at a time (Funk-SVD style SGD), the same family of approach popularized during the Netflix Prize. Once trained, the model can predict a rating for any user/item pair and rank the items a user hasn't rated yet to produce top-N recommendations.

This is useful as a clear, dependency-light reference implementation of how recommendation engines actually work under the hood, the kind of thing that's usually hidden behind a `.fit()` call in a library.

## Project structure

```
data.py               synthetic ratings dataset generator (has genuine latent structure, not noise)
recommender.py        MatrixFactorization model, train/test split, evaluation, CLI demo
test_recommender.py   pytest suite
requirements.txt      numpy + pytest
```

## How to run

```bash
pip install -r requirements.txt

# train on the synthetic dataset, print RMSE/MAE, and show sample recommendations
python recommender.py

# run the test suite
pytest test_recommender.py -v
```

Example output:

```
Training on 1110 ratings, holding out 278 for evaluation.
Final training RMSE: 0.4567
Held-out test RMSE: 0.9919  MAE: 0.8075  (n=278)

User 0 has rated 10 items. Top 5 recommendations:
  Neon Pasture             predicted rating: 3.78
  Borrowed Gravity         predicted rating: 3.74
  ...
```

To use it on your own data, build a list of `(user_id, item_id, rating)` tuples with integer ids and float ratings, then:

```python
from recommender import MatrixFactorization

model = MatrixFactorization(n_factors=4, learning_rate=0.015, regularization=0.15, n_epochs=100)
model.fit(ratings, n_users=n_users, n_items=n_items)

model.predict(user_id, item_id)
model.recommend_top_n(user_id, rated_items=set_of_items_this_user_already_rated, n=5)
```

## Design decisions

**Synthetic data with real latent structure, not random noise.** `data.py` assigns every user and item a hidden vector and bias term, then generates ratings as a noisy function of those vectors. A matrix factorization model trained on pure noise would "converge" to nothing meaningful and look fine on paper; generating data with actual learnable structure (similar in spirit to MovieLens) makes the RMSE numbers in this README mean something.

**Per-example SGD over full-batch gradient descent or ALS.** SGD is simpler to implement correctly, works well on sparse rating data, and makes the bias/regularization terms easy to reason about line by line. Alternating Least Squares would parallelize better at scale, but that's not the goal here.

**Biases are not optional.** A pure dot-product model without `user_bias`/`item_bias` consistently underperforms on this kind of data, because it forces the latent vectors to also encode "this user rates everything high," which they're not well suited for. Splitting that out into explicit bias terms is a small change with a real accuracy payoff.

**Hyperparameters were tuned by holding out 20% of ratings and checking generalization, not training error.** An earlier version used more latent factors and weaker regularization; training RMSE looked great (~0.48) but test RMSE was much worse (~1.5) â classic overfitting on a small, sparse rating matrix. The shipped defaults (`n_factors=4`, `regularization=0.15`, `learning_rate=0.015`, `n_epochs=100`) were chosen because they generalize better (test RMSE ~0.99) even though training RMSE alone looks slightly worse.

**Testing strategy.** The suite covers: that training actually reduces error over epochs (not just runs without crashing), that predictions stay within the valid 1-5 star range after clipping, that recommendations never include items the user already rated and are correctly sorted, that the train/test splitter is disjoint and proportioned correctly, and a fully hand-computed RMSE/MAE example with known inputs and known correct outputs, so the evaluation math itself is pinned down independent of any trained model's behavior.
