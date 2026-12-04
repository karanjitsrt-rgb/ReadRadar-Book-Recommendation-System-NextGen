"""Stage 05: offline evaluation on held-out ratings.

For each sampled reader, half of their liked books are hidden BEFORE training.
We query with one remaining liked book and check how many of the top-k
recommendations are among the hidden ones.
"""
import time

import numpy as np
import pandas as pd

from .recommender import Recommender, popularity_table
from .training import train_model
from .transformation import build_matrix


def evaluate(books: pd.DataFrame, ratings: pd.DataFrame, cfg: dict) -> dict:
    settings = cfg["evaluation"]
    k = settings["k"]
    rng = np.random.default_rng(settings["seed"])

    liked = ratings[ratings["Book-Rating"] >= settings["like_threshold"]]
    by_user = liked.groupby("User-ID")["ISBN"].apply(list)
    eligible = by_user[by_user.str.len() >= 3]
    if eligible.empty:
        return {"queries": 0}
    chosen = rng.choice(eligible.index.to_numpy(), min(settings["n_queries"], len(eligible)), replace=False)

    cases, hidden_rows = [], set()
    for user in chosen:
        items = list(rng.permutation(eligible[user]))
        cut = len(items) // 2
        hidden, visible = items[:cut], items[cut:]
        cases.append((visible[0], set(hidden), set(visible)))
        hidden_rows.update((user, isbn) for isbn in hidden)

    keys = pd.MultiIndex.from_frame(ratings[["User-ID", "ISBN"]])
    train = ratings[~keys.isin(list(hidden_rows))]
    pivot = build_matrix(train)
    engine = Recommender(train_model(pivot["matrix"], cfg["model"]["n_neighbors"]),
                         pivot, popularity_table(books, train))

    precision, hits, base_precision, base_hits, latency, surfaced = [], [], [], [], [], set()
    for query, hidden, visible in cases:
        start = time.perf_counter()
        recs = [isbn for isbn, _ in engine.recommend(query, k)["items"]]
        latency.append((time.perf_counter() - start) * 1000)
        baseline = engine.popular(k, {query})
        for result, p_list, h_list in ((recs, precision, hits), (baseline, base_precision, base_hits)):
            found = len(hidden.intersection(result))
            p_list.append(found / k)
            h_list.append(found > 0)
        surfaced.update(i for i in recs if i in engine.row)

    return {
        "queries": len(cases),
        f"precision_at_{k}": float(np.mean(precision)),
        f"hit_rate_at_{k}": float(np.mean(hits)),
        f"popularity_precision_at_{k}": float(np.mean(base_precision)),
        f"popularity_hit_rate_at_{k}": float(np.mean(base_hits)),
        "catalog_coverage": len(surfaced) / len(engine.isbns),
        "latency_mean_ms": float(np.mean(latency)),
        "latency_p95_ms": float(np.percentile(latency, 95)),
    }
