import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from readradar.config import load_config, resolve  # noqa: E402
from readradar.pipeline import load_recommender, run_pipeline  # noqa: E402
from readradar.validation import clean, filter_sparse  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    cfg = load_config(resolve("config.sample.yaml"))
    cfg["artifacts_dir"] = str(tmp_path_factory.mktemp("artifacts"))
    metrics = run_pipeline(cfg)
    engine, _ = load_recommender(cfg)
    return engine, metrics


def test_zero_and_duplicate_ratings_are_removed():
    books = pd.DataFrame({"ISBN": ["a"], "Book-Title": ["A"], "Book-Author": ["x"]})
    ratings = pd.DataFrame({"User-ID": [1, 1, 2], "ISBN": ["a", "a", "a"], "Book-Rating": [5, 8, 0]})
    _, cleaned = clean(books, ratings)
    assert cleaned["Book-Rating"].tolist() == [8]


def test_missing_column_is_reported():
    with pytest.raises(ValueError, match="missing columns"):
        clean(pd.DataFrame({"ISBN": []}), pd.DataFrame())


def test_filter_thresholds():
    ratings = pd.DataFrame({"User-ID": [1, 1, 2], "ISBN": ["a", "b", "a"], "Book-Rating": [5, 5, 5]})
    assert set(filter_sparse(ratings, 2, 1)["User-ID"]) == {1}


def test_five_recommendations_without_the_query(built):
    engine, _ = built
    for isbn in engine.isbns:
        result = engine.recommend(isbn)
        found = [i for i, _ in result["items"]]
        assert result["method"] == "knn"
        assert len(found) == len(set(found)) == 5
        assert isbn not in found


def test_unknown_title_falls_back_to_popular(built):
    engine, _ = built
    result = engine.recommend("A book that does not exist")
    assert result["method"] == "popularity"
    assert len(result["items"]) == 5


def test_rare_book_falls_back_to_popular(built):
    engine, _ = built
    rare = [i for i in engine.books["ISBN"] if i not in engine.row]
    assert rare, "sample data should contain a below-threshold book"
    result = engine.recommend(rare[0])
    assert result["method"] == "popularity"
    assert rare[0] not in [i for i, _ in result["items"]]


def test_title_search_ignores_case(built):
    engine, _ = built
    assert engine.recommend("the blue hour")["isbn"] == "RR-0002"


def test_metrics_are_valid(built):
    _, metrics = built
    scores = metrics["evaluation"]
    assert scores["queries"] > 0
    for key in ("precision_at_5", "hit_rate_at_5", "catalog_coverage"):
        assert 0 <= scores[key] <= 1


def test_real_data_gives_five_recommendations(tmp_path):
    cfg = load_config()
    cfg["artifacts_dir"] = str(tmp_path)
    run_pipeline(cfg)
    engine, _ = load_recommender(cfg)
    result = engine.recommend("The Da Vinci Code")
    assert result["method"] == "knn"
    assert len(result["items"]) == 5
    assert result["isbn"] not in [isbn for isbn, _ in result["items"]]
