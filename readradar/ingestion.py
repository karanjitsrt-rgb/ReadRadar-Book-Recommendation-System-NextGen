"""Stage 01: load the three raw CSV files."""
import pandas as pd

from .config import resolve


def ingest(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = cfg["data"]
    options = {"sep": data["sep"], "encoding": data["encoding"],
               "on_bad_lines": "skip", "low_memory": False}
    books = pd.read_csv(resolve(data["books"]), dtype={"ISBN": str}, **options)
    users = pd.read_csv(resolve(data["users"]), **options)
    ratings = pd.read_csv(resolve(data["ratings"]), dtype={"ISBN": str}, **options)
    return books, users, ratings
