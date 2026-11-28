"""Tests for saving analysis results (uses an in-memory fake MongoDB)."""

from datetime import datetime

import mongomock
import pytest
from bson import ObjectId

from ml_client import db


@pytest.fixture(name="fake_db")
def fixture_fake_db(monkeypatch):
    """Point get_db() at a mongomock database."""
    database = mongomock.MongoClient()["test"]
    monkeypatch.setattr(db, "get_db", lambda: database)
    return database


def test_save_result_stores_document(fake_db):
    """The saved document has the mode, count, metadata and a timestamp."""
    result_id = db.save_result("line", 3, {"model": "yolov8n.pt"})
    saved = fake_db.analyses.find_one({"_id": ObjectId(result_id)})
    assert saved["mode"] == "line"
    assert saved["people_count"] == 3
    assert saved["metadata"] == {"model": "yolov8n.pt"}
    assert isinstance(saved["created_at"], datetime)


def test_save_result_returns_unique_ids(fake_db):
    """Each save creates a new document."""
    first = db.save_result("room", 0, {})
    second = db.save_result("room", 0, {})
    assert first != second
    assert fake_db.analyses.count_documents({}) == 2


@pytest.mark.parametrize("mode", ["", "queue", "LINE", None])
def test_save_result_rejects_invalid_mode(fake_db, mode):
    """Only "line" and "room" are accepted."""
    with pytest.raises(ValueError, match="mode"):
        db.save_result(mode, 1, {})
    assert fake_db.analyses.count_documents({}) == 0


@pytest.mark.parametrize("count", [-1, 1.5, "3", True])
def test_save_result_rejects_invalid_count(fake_db, count):
    """The people count must be a non-negative integer."""
    with pytest.raises(ValueError, match="people_count"):
        db.save_result("line", count, {})
    assert fake_db.analyses.count_documents({}) == 0


def test_get_db_uses_configured_database(monkeypatch):
    """get_db() connects with MONGO_URI and returns MONGO_DBNAME."""
    monkeypatch.setattr(db, "MongoClient", mongomock.MongoClient)
    db.get_db.cache_clear()
    try:
        database = db.get_db()
        assert database.name == db.MONGO_DBNAME
        assert db.get_db() is database
    finally:
        db.get_db.cache_clear()
