"""Synthetic ratings dataset generator.

Generates a ratings matrix that has real latent structure (rather than
pure noise) so a matrix factorization model has something genuine to
learn. Each user and each item is given a small latent vector and a
bias term; observed ratings are a noisy function of the dot product
of those vectors plus the biases, clipped to a 1-5 star range.

This mirrors the structure of real-world datasets like MovieLens
closely enough to sanity-check a recommender, without requiring a
network download.
"""

import random

ITEM_NAMES = [
    "The Glass Orchard", "Midnight Freight", "Sundown Protocol",
    "Paper Lanterns", "Static Bloom", "The Quiet Algorithm",
    "Harbor Lights", "Crooked River", "Neon Pasture", "The Long Thaw",
    "Salt and Circuit", "Echo Valley", "The Last Cartographer",
    "Drift Theory", "Hollow Season", "Borrowed Gravity",
    "The Tin Forest", "Signal Fire", "Wax and Wire", "Low Tide City",
]


def generate_synthetic_ratings(
    n_users: int = 150,
    n_items: int = 20,
    n_factors_true: int = 4,
    density: float = 0.45,
    noise_std: float = 0.4,
    seed: int = 7,
):
    """Generate a sparse list of (user_id, item_id, rating) tuples.

    Args:
        n_users: number of synthetic users.
        n_items: number of synthetic items (capped to len(ITEM_NAMES)).
        n_factors_true: dimensionality of the hidden taste/genre
            vectors used to generate ratings. The recommender does not
            know this number and may use a different rank.
        density: fraction of the user-item matrix that is "observed".
        noise_std: standard deviation of Gaussian noise added to each
            rating before clipping/rounding.
        seed: RNG seed for reproducibility.

    Returns:
        (ratings, item_names) where ratings is a list of
        (user_id, item_id, rating) with rating a float in [1.0, 5.0],
        and item_names maps item_id -> human readable title.
    """
    rng = random.Random(seed)
    n_items = min(n_items, len(ITEM_NAMES))

    global_mean = 3.4
    user_vecs = [[rng.gauss(0, 1) for _ in range(n_factors_true)] for _ in range(n_users)]
    item_vecs = [[rng.gauss(0, 1) for _ in range(n_factors_true)] for _ in range(n_items)]
    user_bias = [rng.gauss(0, 0.5) for _ in range(n_users)]
    item_bias = [rng.gauss(0, 0.5) for _ in range(n_items)]

    ratings = []
    for u in range(n_users):
        for i in range(n_items):
            if rng.random() > density:
                continue
            dot = sum(a * b for a, b in zip(user_vecs[u], item_vecs[i]))
            raw = global_mean + user_bias[u] + item_bias[i] + dot
            raw += rng.gauss(0, noise_std)
            stars = max(1.0, min(5.0, round(raw * 2) / 2))  # snap to half-stars
            ratings.append((u, i, stars))

    item_names = {i: ITEM_NAMES[i] for i in range(n_items)}
    return ratings, item_names


if __name__ == "__main__":
    ratings, names = generate_synthetic_ratings()
    print(f"Generated {len(ratings)} ratings over {len(names)} items.")
    print("Sample:", ratings[:5])
