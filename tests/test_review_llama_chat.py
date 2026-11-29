"""Regression: Chat must not send two BOS tokens when the template writes one."""

from pathlib import Path

import pytest

from conftest import DEFAULT_MODEL

pytestmark = pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")


def test_run_turn_single_bos(monkeypatch):
    from cyllama.llama.chat import Chat

    chat = Chat(DEFAULT_MODEL, ngl=0, n_ctx=512, max_tokens=1)
    seen = []
    monkeypatch.setattr(chat, "generate", lambda prompt, on_token=None: seen.append(prompt) or "")
    chat.messages = [{"role": "user", "content": "hi"}]
    chat._run_turn(stream=False)
    tokens = chat.vocab.tokenize(seen[0], True, True)
    bos = chat.vocab.token_bos()
    # The Llama 3 template writes <|begin_of_text|>; tokenize adds another.
    assert tokens[0] == bos and tokens[1] != bos
