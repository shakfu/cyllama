"""Regressions for BatchGenerator: reuse, long prompts, per-sequence sampler state."""

from pathlib import Path

import pytest

from conftest import DEFAULT_MODEL
from cyllama import BatchGenerator, GenerationConfig

pytestmark = pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")

PROMPTS = ["The capital of France is", "One two three four"]


@pytest.fixture(scope="module")
def gen():
    with BatchGenerator(DEFAULT_MODEL, batch_size=16, n_ctx=1024, n_seq_max=2, n_gpu_layers=0) as g:
        yield g


def test_second_call_reuses_context(gen):
    # The KV cache was not cleared: the second call restarted positions at 0
    # on occupied sequences and llama_decode rejected the batch.
    cfg = GenerationConfig(max_tokens=8, temperature=0.0)
    first = [r.text for r in gen.generate_batch(PROMPTS, cfg)]
    second = [r.text for r in gen.generate_batch(PROMPTS, cfg)]
    assert first == second
    assert all(first)


def test_prompts_longer_than_batch_size(gen):
    # Prompt tokens totalling more than batch_size raised IndexError from batch.add.
    cfg = GenerationConfig(max_tokens=4, temperature=0.0)
    out = gen.generate_batch(["one two three four five six seven eight nine ten " * 3] * 2, cfg)
    assert len(out) == 2 and all(r.text for r in out)


def test_penalties_do_not_cross_sequences(gen):
    # One shared chain fed every sequence's tokens into one penalty history.
    cfg = GenerationConfig(max_tokens=12, temperature=0.0, repeat_penalty=1.8, penalty_last_n=64)
    alone = gen.generate_batch([PROMPTS[0]], cfg)[0].text
    paired = [r.text for r in gen.generate_batch([PROMPTS[0]] * 2, cfg)]
    assert paired == [alone, alone]
