"""Reduce the full Book-Crossing CSVs to a small set that fits in GitHub.

    python scripts/prepare_book_crossing.py <folder with Books.csv, Ratings.csv, Users.csv>

Rules
  1. Editions with the same title and author are merged into one book.
  2. Active readers: more than 200 recorded interactions (explicit or implicit).
  3. Popular books: at least 50 explicit (1-10) ratings in the full dataset.
  4. Only explicit ratings are kept; 0 means "implicit", not a score.
"""
import html
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "bookcrossing"


def prepare(source: Path, out: Path = OUT, min_user: int = 201, min_book: int = 50) -> dict:
    books = pd.read_csv(source / "Books.csv", dtype=str, low_memory=False).dropna(
        subset=["ISBN", "Book-Title"]).drop_duplicates("ISBN")
    for column in ("Book-Title", "Book-Author", "Publisher"):
        books[column] = books[column].map(html.unescape, na_action="ignore")
    ratings = pd.read_csv(source / "Ratings.csv", dtype={"ISBN": str})
    users = pd.read_csv(source / "Users.csv")
    stats = {"source_books": len(books), "source_users": len(users),
             "source_interactions": len(ratings),
             "source_explicit_ratings": int((ratings["Book-Rating"] > 0).sum())}

    activity = ratings["User-ID"].value_counts()
    active = activity[activity >= min_user].index

    # One ISBN per work: the edition with the most interactions.
    key = (books["Book-Title"].str.strip().str.casefold() + "|"
           + books["Book-Author"].fillna("").str.strip().str.casefold())
    popularity = books["ISBN"].map(ratings["ISBN"].value_counts()).fillna(0)
    order = popularity.sort_values(ascending=False, kind="stable").index
    main_isbn = books.loc[order].groupby(key.loc[order], sort=False)["ISBN"].first()
    edition_map = dict(zip(books["ISBN"], key.map(main_isbn)))

    ratings["ISBN"] = ratings["ISBN"].map(edition_map)
    explicit = ratings.dropna(subset=["ISBN"])
    explicit = explicit[explicit["Book-Rating"] > 0]
    # One score per reader per work.
    explicit = explicit.groupby(["User-ID", "ISBN"], as_index=False)["Book-Rating"].max()
    per_book = explicit["ISBN"].value_counts()
    kept = explicit[explicit["ISBN"].isin(per_book[per_book >= min_book].index)
                    & explicit["User-ID"].isin(active)]

    out.mkdir(parents=True, exist_ok=True)
    books[books["ISBN"].isin(kept["ISBN"])].drop(
        columns=["Image-URL-S", "Image-URL-M"], errors="ignore").to_csv(out / "books.csv", index=False)
    users[users["User-ID"].isin(kept["User-ID"])].to_csv(out / "users.csv", index=False)
    kept.to_csv(out / "ratings.csv", index=False)
    stats.update(books=int(kept["ISBN"].nunique()), users=int(kept["User-ID"].nunique()),
                 ratings=len(kept))
    (out / "source.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(json.dumps(prepare(Path(sys.argv[1])), indent=2))
