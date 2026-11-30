"""HybridStore: a whitespace-only query_text must not raise."""

from __future__ import annotations

import sqlite3

import pytest

from cyllama.rag.advanced import HybridStore


@pytest.mark.skipif(
    not hasattr(sqlite3.Connection, "enable_load_extension"),
    reason="Python built without loadable SQLite extensions",
)
def test_blank_query_text_falls_back_to_vector_results():
    with HybridStore(dimension=2) as store:
        store.add([[1.0, 0.0], [0.0, 1.0]], ["alpha beta", "gamma"])
        # "   " passed the `if not query_text` check and reached MATCH '', a syntax error.
        results = store.search([1.0, 0.0], query_text="   ", k=2)
        assert [r.text for r in results] == ["alpha beta", "gamma"]
