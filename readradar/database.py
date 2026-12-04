"""Optional MongoDB layer. Without MONGO_URI the app simply uses the CSV metadata."""
import logging
from datetime import datetime, timezone

log = logging.getLogger(__name__)
DB_NAME = "readradar"


def connect(uri: str | None):
    if not uri:
        return None
    try:
        from pymongo import MongoClient

        client = MongoClient(uri, serverSelectionTimeoutMS=2000)
        client.admin.command("ping")
        return client[DB_NAME]
    except Exception as error:  # the app must keep working without the database
        log.warning("MongoDB unavailable, using CSV metadata: %s", type(error).__name__)
        return None


def fetch_books(db, isbns: list[str]) -> dict[str, dict]:
    if db is None:
        return {}
    try:
        return {doc["ISBN"]: doc for doc in db.books.find({"ISBN": {"$in": isbns}}, {"_id": 0})}
    except Exception as error:
        log.warning("MongoDB read failed: %s", type(error).__name__)
        return {}


def log_search(db, query: str, method: str) -> None:
    if db is None:
        return
    try:
        db.searchlogs.insert_one({"query": query, "method": method,
                                  "at": datetime.now(timezone.utc)})
    except Exception as error:
        log.warning("MongoDB write failed: %s", type(error).__name__)
