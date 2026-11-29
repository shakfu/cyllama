"""build_sampler: one sampler chain for LLM, grammar generation, BatchGenerator, ServerSlot and chat."""

import gc

import pytest

import cyllama.llama.llama_cpp as cy
from cyllama.api import GenerationConfig
from cyllama.llama.generation import build_sampler


@pytest.fixture(scope="module")
def vocab(model_path):
    model = cy.LlamaModel(model_path, verbose=False)
    yield model.get_vocab()
    model.close()
    gc.collect()


def _names(sampler):
    return [sampler.chain_get(i).name() for i in range(len(sampler))]


def test_default_chain(vocab):
    names = _names(build_sampler(vocab, GenerationConfig(), 512))
    assert names[-5:] == ["top-k", "top-p", "min-p", "temp", "dist"]  # common.h order


def test_greedy(vocab):
    assert _names(build_sampler(vocab, GenerationConfig(temperature=0.0), 512))[-1] == "greedy"


def test_penalties_and_dry_come_first(vocab):
    config = GenerationConfig(repeat_penalty=1.1, dry_multiplier=0.8)
    names = _names(build_sampler(vocab, config, 512))
    assert names.index("penalties") < names.index("dry") < names.index("top-k")


def test_grammar_link_first(vocab):
    names = _names(build_sampler(vocab, GenerationConfig(), 512, grammar=('root ::= "yes"', "root")))
    assert names[0] == "grammar"


def test_mirostat(vocab):
    assert _names(build_sampler(vocab, GenerationConfig(mirostat=2), 512))[-1] == "mirostat-v2"


def test_batch_generator_honours_penalties(model_path, monkeypatch):
    # BatchGenerator built its own chain and dropped penalties, DRY and mirostat
    import cyllama.batching as batching

    seen = []
    real = batching.build_sampler
    monkeypatch.setattr(batching, "build_sampler", lambda *a, **k: seen.append(_names(real(*a, **k))) or real(*a, **k))
    with batching.BatchGenerator(model_path, n_ctx=256, batch_size=64, n_seq_max=2) as gen:
        gen.generate_batch(["Hi"], GenerationConfig(max_tokens=2, repeat_penalty=1.2))
    assert "penalties" in seen[0]
    gc.collect()


def test_top_n_sigma_runs_before_truncation(vocab):
    # upstream keeps top-k/top-p/min-p after top-n-sigma; the chain used to drop them
    names = _names(build_sampler(vocab, GenerationConfig(top_n_sigma=1.5), 512))
    assert names[-6:] == ["top-n-sigma", "top-k", "top-p", "min-p", "temp", "dist"]


def test_mirostat_skips_penalties(vocab):
    # upstream's mirostat branch adds only temp and mirostat after the logit-bias links
    config = GenerationConfig(mirostat=1, repeat_penalty=1.1, dry_multiplier=0.8)
    names = _names(build_sampler(vocab, config, 512))
    assert "penalties" not in names and "dry" not in names
    assert names[-2:] == ["temp", "mirostat"]


def test_greedy_keeps_penalties(vocab):
    names = _names(build_sampler(vocab, GenerationConfig(temperature=0.0, repeat_penalty=1.1), 512))
    assert names[-2:] == ["penalties", "greedy"]
