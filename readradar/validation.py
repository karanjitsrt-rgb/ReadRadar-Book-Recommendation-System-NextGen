"""Stage 02: schema checks, cleaning and sparsity filtering."""
import pandas as pd

BOOK_COLUMNS = {"ISBN", "Book-Title", "Book-Author"}
RATING_COLUMNS = {"User-ID", "ISBN", "Book-Rating"}


def clean(books: pd.DataFrame, ratings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    for frame, required, name in ((books, BOOK_COLUMNS, "books"), (ratings, RATING_COLUMNS, "ratings")):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} file is missing columns: {sorted(missing)}")

    books = books.dropna(subset=["ISBN", "Book-Title"]).drop_duplicates("ISBN").copy()
    for column in ("Book-Author", "Publisher", "Image-URL-L", "Genre", "Synopsis", "Year-Of-Publication"):
        if column not in books.columns:
            books[column] = ""
        books[column] = books[column].fillna("")

    ratings = ratings[list(RATING_COLUMNS)].dropna().copy()
    ratings["Book-Rating"] = pd.to_numeric(ratings["Book-Rating"], errors="coerce")
    # Explicit ratings only: in Book-Crossing a 0 means "implicit", not "bad".
    ratings = ratings[ratings["Book-Rating"].between(1, 10)]
    ratings = ratings[ratings["ISBN"].isin(books["ISBN"])]
    ratings = ratings.drop_duplicates(["User-ID", "ISBN"], keep="last")
    return books.reset_index(drop=True), ratings.reset_index(drop=True)


def filter_sparse(ratings: pd.DataFrame, min_user: int, min_book: int) -> pd.DataFrame:
    """Keep active users first, then books with enough ratings from those users."""
    per_user = ratings["User-ID"].map(ratings["User-ID"].value_counts())
    ratings = ratings[per_user >= min_user]
    per_book = ratings["ISBN"].map(ratings["ISBN"].value_counts())
    return ratings[per_book >= min_book].reset_index(drop=True)


def sparsity(ratings: pd.DataFrame) -> float:
    cells = ratings["User-ID"].nunique() * ratings["ISBN"].nunique()
    return 1 - len(ratings) / cells if cells else 1.0
