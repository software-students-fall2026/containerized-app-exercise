"""MongoDB access for the ML client."""

import functools
import os
from datetime import datetime, timezone

from pymongo import MongoClient

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DBNAME = os.environ.get("MONGO_DBNAME", "prkitchen")
VALID_MODES = ("line", "room")


@functools.cache
def get_db():
    """Return a handle to the application database."""
    return MongoClient(MONGO_URI)[MONGO_DBNAME]


def validate_mode(mode: str) -> None:
    """Raise ``ValueError`` unless ``mode`` is one of ``VALID_MODES``."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")


def save_result(mode: str, people_count: int, metadata: dict) -> str:
    """Save one analysis result and return its id as a string."""
    validate_mode(mode)
    if isinstance(people_count, bool) or not isinstance(people_count, int):
        raise ValueError("people_count must be an integer")
    if people_count < 0:
        raise ValueError("people_count cannot be negative")
    document = {
        "mode": mode,
        "people_count": people_count,
        "metadata": metadata,
        "created_at": datetime.now(timezone.utc),
    }
    return str(get_db().analyses.insert_one(document).inserted_id)
