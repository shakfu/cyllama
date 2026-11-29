"""LLM.chat BOS handling, Response.finish_reason, config merging, OpenAI-compatible client (pre-1.0 review)."""

import gc

import pytest

from cyllama.api import LLM, GenerationConfig, _merge_config
from cyllama.integrations.openai_compat import OpenAICompatibleClient


@pytest.fixture(scope="module")
def llm(model_path):
    m = LLM(model_path, config=GenerationConfig(n_gpu_layers=0, max_tokens=4, temperature=0.0), verbose=False)
    yield m
    m.close()
    del m
    gc.collect()


def _captured_prompt(llm, monkeypatch, **chat_kwargs):
    seen = []
    monkeypatch.setattr(llm, "_generate", lambda prompt, config=None, on_token=None: seen.append(prompt))
    llm.chat([{"role": "user", "content": "Hi"}], **chat_kwargs)
    return seen[0]


def test_chat_prompt_has_one_bos(llm, monkeypatch):
    # The Llama 3 template writes <|begin_of_text|> and tokenize adds another; llama.cpp's common_chat strips it.
    prompt = _captured_prompt(llm, monkeypatch)
    tokens = llm.vocab.tokenize(prompt, add_special=True, parse_special=True)
    assert tokens.count(llm.vocab.token_bos()) == 1


def test_chat_keeps_template_bos_without_add_bos(llm, monkeypatch):
    prompt = _captured_prompt(llm, monkeypatch, config=GenerationConfig(n_gpu_layers=0, add_bos=False))
    assert prompt.startswith("<|begin_of_text|>")


def test_response_finish_reason_length(llm):
    # Response documents "length"; it was always "stop".
    r = llm("Count: 1, 2, 3,", config=GenerationConfig(n_gpu_layers=0, max_tokens=3, temperature=0.0))
    assert r.stats.generated_tokens == 3
    assert r.finish_reason == "length"


def test_response_finish_reason_stop_sequence(llm):
    config = GenerationConfig(n_gpu_layers=0, max_tokens=8, temperature=0.0, stop_sequences=["4"])
    r = llm("Count: 1, 2, 3,", config=config)
    assert "4" not in r.text
    assert r.finish_reason == "stop"


def test_merge_config_does_not_modify_callers_config():
    # complete(config=c, max_tokens=5) used setattr on c.
    base = GenerationConfig(max_tokens=50)
    merged = _merge_config(base, {"max_tokens": 5, "not_a_field": 1})
    assert (base.max_tokens, merged.max_tokens) == (50, 5)
    assert _merge_config(None, {"max_tokens": 5}).max_tokens == 5


def test_openai_client_uses_chat_template_and_reports_length(model_path):
    # The client sent "User:/Assistant:" text and always reported finish_reason "stop".
    with OpenAICompatibleClient(model_path, temperature=0.0, n_gpu_layers=0) as client:
        seen = []
        real = client.generator._generate_stream

        def spy(prompt, config=None, on_token=None):
            seen.append(prompt)
            return real(prompt, config, on_token)

        client.generator._generate_stream = spy
        messages = [{"role": "user", "content": "Count to ten."}]
        r = client.chat.completions.create(messages=messages, max_tokens=2)
        assert r.choices[0].finish_reason == "length"
        assert r.usage.completion_tokens == 2
        chunks = list(client.chat.completions.create(messages=messages, max_tokens=2, stream=True))
        assert chunks[-1].choices[0].finish_reason == "length"
        assert all("<|start_header_id|>user<|end_header_id|>" in p for p in seen)
        assert not any(p.startswith("<|begin_of_text|>") for p in seen)
    gc.collect()
