"""MarkdownLoader frontmatter delimiters must be whole "---" lines."""

from __future__ import annotations

from cyllama.rag.loaders import MarkdownLoader


def _load(tmp_path, content):
    path = tmp_path / "doc.md"
    path.write_text(content)
    return MarkdownLoader().load(path)[0]


def test_dashes_inside_value_do_not_end_frontmatter(tmp_path):
    doc = _load(tmp_path, "---\ntitle: A---B\n---\nBody text.\n")
    assert doc.metadata["title"] == "A---B"
    assert doc.text == "Body text."


def test_longer_rule_is_not_frontmatter(tmp_path):
    content = "-----\nheading line\n---\nrest\n"
    doc = _load(tmp_path, content)
    # Split on the substring "---", "heading line" was dropped as frontmatter.
    assert doc.text == content


def test_empty_frontmatter(tmp_path):
    doc = _load(tmp_path, "---\n---\nbody\n")
    assert doc.text == "body"


def test_crlf_frontmatter(tmp_path):
    path = tmp_path / "doc.md"
    path.write_bytes(b"---\r\ntitle: T\r\n---\r\nBody\r\n")
    doc = MarkdownLoader().load(path)[0]
    assert doc.metadata["title"] == "T"
    assert doc.text == "Body"
