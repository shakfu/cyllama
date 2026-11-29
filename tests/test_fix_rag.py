"""Regression tests for RAG fixes from docs/dev/261129-review.md.

psycopg/pgvector are not installed here, so PgVectorStore is exercised
against a fake connection; the real server path is untested.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from contextlib import contextmanager
from unittest.mock import MagicMock

import pytest

from cyllama.rag.advanced import AsyncRAG
from cyllama.rag.store import SqliteVectorStore, VectorStoreError


# ---------------------------------------------------------------------------
# AsyncRAG.close
# ---------------------------------------------------------------------------


def _async_rag(rag: MagicMock) -> AsyncRAG:
    a = AsyncRAG.__new__(AsyncRAG)
    a._rag = rag
    a._lock = asyncio.Lock()
    a._closed = False
    return a


async def _until(pred, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not pred():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached"
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_close_waits_for_in_flight_query():
    started, go = threading.Event(), threading.Event()
    rag = MagicMock()

    def query(*args):
        started.set()
        go.wait(5)
        return "answer"

    rag.query.side_effect = query
    a = _async_rag(rag)

    q = asyncio.ensure_future(a.query("q"))
    await _until(started.is_set)
    c = asyncio.ensure_future(a.close())
    await asyncio.sleep(0.05)
    assert not rag.close.called  # native objects still in use by query()
    go.set()
    assert await asyncio.wait_for(q, 2) == "answer"
    await asyncio.wait_for(c, 2)
    rag.close.assert_called_once()


@pytest.mark.asyncio
async def test_close_with_suspended_stream_waits_for_worker_and_resume_fails():
    go = threading.Event()
    gen_done = threading.Event()
    rag = MagicMock()

    def stream(*args):
        try:
            yield "a"
            go.wait(5)
            yield "b"
        finally:
            gen_done.set()

    rag.stream = stream
    rag.close.side_effect = lambda: closed_after_gen.append(gen_done.is_set())
    closed_after_gen: list[bool] = []
    a = _async_rag(rag)

    agen = a.stream("q")
    assert await agen.__anext__() == "a"  # consumer now suspended

    c = asyncio.ensure_future(a.close())
    await asyncio.sleep(0.05)
    assert not rag.close.called  # worker thread still generating
    go.set()
    # Must not deadlock on the suspended consumer.
    await asyncio.wait_for(c, 2)
    assert closed_after_gen == [True]

    with pytest.raises(RuntimeError, match="closed"):
        await agen.__anext__()
    await agen.aclose()


@pytest.mark.asyncio
async def test_query_after_finished_stream_worker_does_not_wait_for_consumer():
    rag = MagicMock()

    def stream(*args):
        yield "a"
        yield "b"

    rag.stream = stream
    rag.query.return_value = "answer"
    a = _async_rag(rag)

    agen = a.stream("q")
    assert await agen.__anext__() == "a"
    # The worker is done; the buffered chunk does not hold the lock.
    assert await asyncio.wait_for(a.query("q2"), 2) == "answer"
    await agen.aclose()
    # Stopping the drained stream must not abort another operation's generation.
    rag.generator.cancel.assert_not_called()


# ---------------------------------------------------------------------------
# PgVectorStore against a fake connection
# ---------------------------------------------------------------------------


class _SQL:
    def __init__(self, text):
        self.text = text

    def format(self, **kw):
        return _SQL(self.text.format(**{k: str(v) for k, v in kw.items()}))

    def __str__(self):
        return self.text


class _FakeSql:
    SQL = _SQL

    @staticmethod
    def Identifier(name):
        return name

    @staticmethod
    def Literal(value):
        return repr(value)


class _FakeConn:
    def __init__(self, fail: bool = False):
        self.fail = fail
        self.statements: list[str] = []
        self.commits = 0
        self.rollbacks = 0

    def execute(self, statement, params=None):
        if self.fail:
            raise Exception("boom")
        self.statements.append(str(statement))
        cur = MagicMock()
        cur.fetchone.return_value = None
        cur.fetchall.return_value = [("h",)]
        cur.rowcount = 1
        return cur

    @contextmanager
    def transaction(self):
        yield

    def commit(self):
        self.commits += 1

    def rollback(self):
        self.rollbacks += 1


def _pg_store(conn: _FakeConn):
    from cyllama.rag.stores.postgres import PgVectorStore

    s = PgVectorStore.__new__(PgVectorStore)
    s._sql = _FakeSql
    s._jsonb = lambda v: v
    s._error = VectorStoreError
    s._closed = False
    s.conn = conn
    s.table_name = "emb"
    s.dimension = 2
    s.metric = "cosine"
    return s


def test_pg_empty_add_records_source():
    conn = _FakeConn()
    store = _pg_store(conn)
    assert store.add([], [], source_hash="h", source_label="empty.txt") == []
    assert any("INSERT INTO emb_sources" in st for st in conn.statements)
    assert conn.commits == 1


def test_pg_empty_add_without_source_is_noop():
    conn = _FakeConn()
    assert _pg_store(conn).add([], []) == []
    assert conn.statements == []


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.is_source_indexed("h"),
        lambda s: s.get_source_by_label("l"),
        lambda s: s.delete([1, 2]),
        lambda s: s.list_sources(),
        lambda s: s.get(1),
        lambda s: s.get_vector(1),
        lambda s: s.clear(),
        lambda s: len(s),
        lambda s: 1 in s,
    ],
    ids=[
        "is_source_indexed",
        "get_source_by_label",
        "delete",
        "list_sources",
        "get",
        "get_vector",
        "clear",
        "len",
        "contains",
    ],
)
def test_pg_failed_statement_rolls_back(call):
    conn = _FakeConn(fail=True)
    with pytest.raises(VectorStoreError, match="boom"):
        call(_pg_store(conn))
    assert conn.rollbacks == 1


# ---------------------------------------------------------------------------
# SqliteVectorStore.open
# ---------------------------------------------------------------------------


def test_open_reports_extension_failure_as_vector_store_error(tmp_path, monkeypatch):
    if not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("Python built without SQLite extension loading")
    db = tmp_path / "s.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, text TEXT, embedding BLOB)")
    conn.execute("CREATE TABLE embeddings_meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO embeddings_meta VALUES ('dimension', '4')")
    conn.commit()
    conn.close()

    monkeypatch.setattr(SqliteVectorStore, "EXTENSION_PATH", tmp_path / "missing" / "vector")
    with pytest.raises(VectorStoreError, match="sqlite-vector extension"):
        SqliteVectorStore.open(str(db))


# ---------------------------------------------------------------------------
# HybridStore
# ---------------------------------------------------------------------------


def test_hybrid_closed_store_raises_vector_store_error():
    from cyllama.rag.advanced import HybridStore

    if not hasattr(sqlite3.Connection, "enable_load_extension"):
        pytest.skip("Python built without SQLite extension loading")
    store = HybridStore(dimension=2)
    store.close()
    with pytest.raises(VectorStoreError):
        store.search([1.0, 0.0])
