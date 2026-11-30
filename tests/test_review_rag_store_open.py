"""Reopening a SQLite store must not take the database write lock.

Every open used to rewrite the metadata rows, so concurrent readers each ran a
write transaction, serialized on the lock, and timed out with "database is
locked" under load (tests/test_rag_store.py::TestConcurrentAccess flake).
"""

from __future__ import annotations

import sqlite3
import time

import pytest

from cyllama.rag.store import SqliteVectorStore

pytestmark = pytest.mark.skipif(
    not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason="Python built without loadable SQLite extensions",
)


def _populate(db_path: str) -> None:
    with SqliteVectorStore(dimension=4, db_path=db_path) as store:
        store.add([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], ["a", "b"])


def test_reopen_while_another_connection_holds_write_lock(tmp_path):
    db_path = str(tmp_path / "s.db")
    _populate(db_path)

    writer = sqlite3.connect(db_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")  # RESERVED lock: readers may proceed, writers wait
    try:
        t0 = time.monotonic()
        with SqliteVectorStore.open(db_path) as store:
            assert [r.text for r in store.search([1.0, 0.0, 0.0, 0.0], k=1)] == ["a"]
        assert time.monotonic() - t0 < 5  # the busy timeout is 10 s
    finally:
        writer.execute("ROLLBACK")
        writer.close()


def test_reopen_still_records_new_metadata(tmp_path):
    db_path = str(tmp_path / "s.db")
    _populate(db_path)
    with SqliteVectorStore(dimension=4, db_path=db_path, chunk_size=128):
        pass
    conn = sqlite3.connect(db_path)
    try:
        rows = dict(conn.execute("SELECT key, value FROM embeddings_meta"))
    finally:
        conn.close()
    assert rows["chunk_size"] == "128"
    assert rows["dimension"] == "4"


def test_sqlite_vec_reopen_while_write_lock_held(tmp_path):
    pytest.importorskip("sqlite_vec", reason="sqlite-vec not installed")
    from cyllama.rag.stores import SqliteVecStore

    db_path = str(tmp_path / "v.db")
    with SqliteVecStore(dimension=4, db_path=db_path) as store:
        store.add([[1.0, 0.0, 0.0, 0.0]], ["a"])

    writer = sqlite3.connect(db_path, isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    try:
        t0 = time.monotonic()
        with SqliteVecStore(dimension=4, db_path=db_path) as store:
            assert len(store) == 1
        assert time.monotonic() - t0 < 5
    finally:
        writer.execute("ROLLBACK")
        writer.close()
