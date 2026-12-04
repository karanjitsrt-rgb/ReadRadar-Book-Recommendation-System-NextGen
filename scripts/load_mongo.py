"""Copy the CSV data into MongoDB:  MONGO_URI=... python scripts/load_mongo.py"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from readradar.config import load_config  # noqa: E402
from readradar.database import connect  # noqa: E402
from readradar.ingestion import ingest  # noqa: E402
from readradar.validation import clean  # noqa: E402


def load(db) -> None:
    books, users, ratings = ingest(load_config())
    books, ratings = clean(books, ratings)
    for name, frame in (("books", books), ("users", users), ("ratings", ratings)):
        collection = db[name]
        collection.drop()
        for start in range(0, len(frame), 10_000):
            chunk = frame.iloc[start:start + 10_000].astype(object)
            collection.insert_many(chunk.where(chunk.notna(), None).to_dict("records"))
        print(f"{name}: {len(frame)} documents")
    db.books.create_index("ISBN", unique=True)
    db.ratings.create_index([("User-ID", 1), ("ISBN", 1)])


if __name__ == "__main__":
    database = connect(os.environ.get("MONGO_URI"))
    if database is None:
        raise SystemExit("Set MONGO_URI to a reachable MongoDB server.")
    load(database)
