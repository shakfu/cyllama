"""MarkdownLoader frontmatter: a quoted scalar stays a string."""

from __future__ import annotations

import pytest

from cyllama.rag.loaders import MarkdownLoader


def _meta(tmp_path, frontmatter):
    path = tmp_path / "doc.md"
    path.write_text("---\n" + frontmatter + "\n---\nBody text.\n", encoding="utf-8")
    doc = MarkdownLoader().load(path)[0]
    assert doc.text == "Body text."
    return doc.metadata


QUOTED = [
    ('zip: "01234"', "zip", "01234"),
    ("zip: '01234'", "zip", "01234"),
    ('title: "123"', "title", "123"),
    ("title: '123'", "title", "123"),
    ('version: "1.0"', "version", "1.0"),
    ('flag: "true"', "flag", "true"),
    ('flag: "False"', "flag", "False"),
    ('n: "-3"', "n", "-3"),
    ("n: '-3'", "n", "-3"),
    ('n: "+3"', "n", "+3"),
    ("n: '+3.5'", "n", "+3.5"),
    ('n: "\u22123"', "n", "\u22123"),
    ('empty: ""', "empty", ""),
    ("empty: ''", "empty", ""),
    ('title: "Quoted String"', "title", "Quoted String"),
]


@pytest.mark.parametrize(("line", "key", "expected"), QUOTED)
def test_quoted_scalar_stays_string(tmp_path, line, key, expected):
    value = _meta(tmp_path, line)[key]
    assert value == expected
    assert isinstance(value, str)


UNQUOTED = [
    ("count: 42", "count", 42),
    ("rating: 3.14", "rating", 3.14),
    ("active: true", "active", True),
    ("disabled: false", "disabled", False),
    ("n: -3", "n", -3),
    ("n: +3", "n", 3),
    ("name: Bob", "name", "Bob"),
    ('mixed: "123', "mixed", '"123'),
    ('mixed: 123"', "mixed", '123"'),
]


@pytest.mark.parametrize(("line", "key", "expected"), UNQUOTED)
def test_unquoted_scalar_keeps_previous_type(tmp_path, line, key, expected):
    value = _meta(tmp_path, line)[key]
    assert value == expected
    assert type(value) is type(expected)
