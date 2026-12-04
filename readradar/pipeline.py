"""Run all five stages and save the artifacts."""
import json
import pickle
import time

from .config import load_config, resolve
from .evaluation import evaluate
from .ingestion import ingest
from .recommender import Recommender, popularity_table
from .training import train_model
from .transformation import build_matrix, memory_report
from .validation import clean, filter_sparse, sparsity

ARTIFACTS = ("model.pkl", "book_pivot.pkl", "books.pkl", "metrics.json")


def run_pipeline(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    timings = {}

    def timed(name, func, *args):
        start = time.perf_counter()
        result = func(*args)
        timings[name] = round((time.perf_counter() - start) * 1000, 2)
        return result

    books, users, ratings = timed("01_ingestion", ingest, cfg)
    raw_counts = {"books": len(books), "users": len(users), "ratings": len(ratings)}

    def validate():
        valid_books, valid_ratings = clean(books, ratings)
        limits = cfg["filtering"]
        active = filter_sparse(valid_ratings, limits["min_user_ratings"], limits["min_book_ratings"])
        return valid_books, valid_ratings, active

    books, all_ratings, active = timed("02_validation", validate)
    pivot = timed("03_transformation", build_matrix, active)
    model = timed("04_training", train_model, pivot["matrix"], cfg["model"]["n_neighbors"])
    scores = timed("05_evaluation", evaluate, books, active, cfg)

    metrics = {
        "raw": raw_counts,
        "filtered": {"books": len(pivot["isbns"]), "users": len(pivot["users"]),
                     "ratings": int(pivot["matrix"].nnz)},
        "sparsity_before": sparsity(all_ratings),
        "sparsity_after": sparsity(active),
        "memory": memory_report(pivot["matrix"]),
        "evaluation": scores,
        "stage_ms": timings,
    }

    out = resolve(cfg["artifacts_dir"])
    out.mkdir(parents=True, exist_ok=True)
    table = popularity_table(books, all_ratings)
    for name, payload in (("model.pkl", model), ("book_pivot.pkl", pivot), ("books.pkl", table)):
        with open(out / name, "wb") as handle:
            pickle.dump(payload, handle)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def load_recommender(cfg: dict | None = None) -> tuple[Recommender, dict]:
    """Load saved artifacts. Only unpickle files you created yourself."""
    cfg = cfg or load_config()
    out = resolve(cfg["artifacts_dir"])
    loaded = []
    for name in ARTIFACTS[:3]:
        with open(out / name, "rb") as handle:
            loaded.append(pickle.load(handle))
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    return Recommender(*loaded), metrics
