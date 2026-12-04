"""Recommendation serving, with a popularity fallback for cold-start cases."""
import pandas as pd


def popularity_table(books: pd.DataFrame, ratings: pd.DataFrame) -> pd.DataFrame:
    """Book metadata plus count, mean and a Bayesian-weighted popularity score."""
    stats = ratings.groupby("ISBN")["Book-Rating"].agg(["count", "mean"])
    table = books.join(stats, on="ISBN")
    table["count"] = table["count"].fillna(0).astype(int)
    table["mean"] = table["mean"].fillna(0.0)
    prior = ratings["Book-Rating"].mean()
    weight = stats["count"].median()
    table["score"] = (table["count"] * table["mean"] + weight * prior) / (table["count"] + weight)
    table.loc[table["count"] == 0, "score"] = 0.0
    return table.sort_values(["score", "count"], ascending=False).reset_index(drop=True)


class Recommender:
    def __init__(self, model, pivot: dict, books: pd.DataFrame):
        """`books` must be the output of popularity_table()."""
        self.model = model
        self.matrix = pivot["matrix"]
        self.isbns = pivot["isbns"]
        self.row = {isbn: i for i, isbn in enumerate(self.isbns)}
        self.books = books
        self.meta = books.set_index("ISBN", drop=False)
        self.popular_isbns = books["ISBN"].tolist()

    def find_isbn(self, title: str) -> str | None:
        wanted = title.strip().casefold()
        if not wanted:
            return None
        titles = self.books["Book-Title"].astype(str).str.casefold()
        matches = self.books[titles == wanted]
        if matches.empty:
            matches = self.books[titles.str.contains(wanted, regex=False)]
        if matches.empty:
            return None
        return matches.sort_values("count", ascending=False)["ISBN"].iat[0]

    def popular(self, n: int = 5, exclude: set | None = None) -> list[str]:
        exclude = exclude or set()
        result = []
        for isbn in self.popular_isbns:
            if len(result) >= n:
                break
            if isbn not in exclude:
                result.append(isbn)
        return result

    def similar(self, isbn: str, n: int = 5) -> list[tuple[str, float]]:
        """(isbn, cosine similarity) pairs, never including the queried book."""
        row = self.row.get(isbn)
        if row is None:
            return []
        k = min(n + 1, len(self.isbns))
        distances, indices = self.model.kneighbors(self.matrix[row], n_neighbors=k)
        pairs = [(self.isbns[i], float(1 - d)) for d, i in zip(distances[0], indices[0])
                 if i != row and 1 - d > 1e-9]
        return pairs[:n]

    def recommend(self, query: str, n: int = 5) -> dict:
        """Accepts an ISBN or a title. Returns {"isbn", "method", "items"}."""
        isbn = query if query in self.meta.index else self.find_isbn(query)
        items = self.similar(isbn, n) if isbn else []
        method = "knn" if items else "popularity"
        used = {i for i, _ in items} | ({isbn} if isbn else set())
        items += [(i, None) for i in self.popular(n - len(items), used)]
        return {"isbn": isbn, "method": method, "items": items}
