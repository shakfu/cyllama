"""TextSplitter: chunk size bound with overlap, and keep_separator=False joins."""

from __future__ import annotations

import random

import pytest

from cyllama.rag.splitter import TextSplitter


def test_keep_separator_false_keeps_word_boundaries():
    splitter = TextSplitter(chunk_size=20, chunk_overlap=5, keep_separator=False)
    chunks = splitter.split("alpha beta gamma delta epsilon zeta eta theta")
    # Joining split pieces with "" produced "alphabetagamma".
    assert chunks[0] == "alpha beta gamma"
    for chunk in chunks:
        for word in chunk.split(" "):
            assert word in {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"}


def test_keep_separator_false_single_chunk_round_trips():
    splitter = TextSplitter(chunk_size=100, chunk_overlap=0, separators=["\n", " ", ""], keep_separator=False)
    assert splitter.split("one\ntwo\nthree") == ["one\ntwo\nthree"]


def test_overlap_does_not_exceed_chunk_size():
    splitter = TextSplitter(chunk_size=10, chunk_overlap=6)
    chunks = splitter.split("aaaaa bbbbbbb ccccccccc d")
    # The overlap "aaaaa " plus "bbbbbbb" made a 13-character chunk.
    assert max(len(c) for c in chunks) <= 10
    assert chunks == ["aaaaa", "bbbbbbb", "ccccccccc", "d"]


@pytest.mark.parametrize("keep_separator", [True, False])
@pytest.mark.parametrize("seed", range(20))
def test_random_text_bounded_and_lossless(seed, keep_separator):
    rng = random.Random(seed)
    words = ["".join(rng.choice("abcdefgh") for _ in range(rng.randint(1, 9))) for _ in range(200)]
    text = " ".join(words)
    size = rng.randint(12, 60)
    splitter = TextSplitter(chunk_size=size, chunk_overlap=rng.randint(0, size - 1), keep_separator=keep_separator)
    chunks = splitter.split(text)
    assert max(len(c) for c in chunks) <= size
    # Every word appears, in order: walk the chunks, skipping overlap repeats.
    seen = [w for c in chunks for w in c.split(" ")]
    pos = 0
    for w in seen:
        if pos < len(words) and w == words[pos]:
            pos += 1
    assert pos == len(words)
