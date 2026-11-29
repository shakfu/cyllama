"""Server error statuses, defaults and slot release (pre-1.0 review regressions)."""

import gc
import http.client
import json
import signal
import socket
import threading
from unittest.mock import Mock

import pytest

import cyllama.llama.server.python as srv
from cyllama.defaults import LLAMA_DEFAULT_SEED
from cyllama.llama.server.embedded import EmbeddedServer
from cyllama.llama.server.python import (
    PythonServer,
    ServerConfig,
    ServerSlot,
    parse_chat_request,
    sse_chunks,
)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _post(port, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(
            "POST", "/v1/chat/completions", body=json.dumps(payload), headers={"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type"), resp.read()
    finally:
        conn.close()


class _NoModelPythonServer(PythonServer):
    def load_model(self):
        return True


class _NoModelEmbeddedServer(EmbeddedServer):
    def load_model(self):
        return True


def _start(kind, config):
    """Start a server; return its stop function."""
    if kind == "python":
        server = PythonServer(config) if config.model_path != "unused.gguf" else _NoModelPythonServer(config)
        assert server.start()
        return server.stop
    server = EmbeddedServer(config) if config.model_path != "unused.gguf" else _NoModelEmbeddedServer(config)
    assert server.start()
    loop = threading.Thread(target=server.wait_for_shutdown, daemon=True)
    loop.start()

    def stop():
        server._signal_handler(signal.SIGTERM, None)
        loop.join(timeout=5)
        server.stop()

    return stop


@pytest.fixture
def restore_signals():
    saved = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    yield
    signal.signal(signal.SIGINT, saved[0])
    signal.signal(signal.SIGTERM, saved[1])


@pytest.mark.parametrize("kind", ["python", "embedded"])
def test_stream_busy_slots_get_503(kind, restore_signals):
    # The slot was claimed after the 200 status line, so a busy server sent 200 and a cut-off stream.
    port = _free_port()
    stop = _start(kind, ServerConfig(model_path="unused.gguf", port=port, slot_wait_s=0.1))
    try:
        status, ctype, body = _post(port, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
    finally:
        stop()
    assert status == 503
    assert "application/json" in ctype
    assert "No available slots" in json.loads(body)["error"]["message"]


@pytest.mark.parametrize("kind", ["python", "embedded"])
@pytest.mark.parametrize("stream", [False, True])
def test_over_long_prompt_gets_400(kind, stream, model_path, restore_signals):
    # llama-server: 400 exceed_context_size_error. Before: an empty 200 ("length"), or 200 + empty stream.
    port = _free_port()
    config = ServerConfig(model_path=model_path, port=port, n_ctx=64, n_batch=64, n_gpu_layers=0)
    stop = _start(kind, config)
    try:
        status, _, body = _post(port, {"messages": [{"role": "user", "content": "word " * 200}], "stream": stream})
    finally:
        stop()
        gc.collect()
    assert status == 400
    assert "exceeds the available context size" in json.loads(body)["error"]["message"]


def test_sse_chunks_close_unstarted_releases_source():
    # sse_chunks primes its source; closing the events before iterating must still run the source's finally.
    released = []

    def pieces():
        try:
            yield "a"
            yield "b"
            return "length"
        finally:
            released.append(True)

    events = sse_chunks("m", pieces())
    assert not released
    events.close()
    assert released == [True]


def test_sse_chunks_order_and_finish_reason():
    def pieces():
        yield "a"
        return "length"

    out = [json.loads(e[6:]) for e in sse_chunks("m", pieces()) if e != b"data: [DONE]\n\n"]
    assert [c["choices"][0]["delta"] for c in out] == [{"role": "assistant"}, {"content": "a"}, {}]
    assert out[-1]["choices"][0]["finish_reason"] == "length"


def test_sse_chunks_empty_source():
    def pieces():
        return "stop"
        yield  # pragma: no cover

    out = list(sse_chunks("m", pieces()))
    assert out[-1] == b"data: [DONE]\n\n"
    assert json.loads(out[-2][6:])["choices"][0]["finish_reason"] == "stop"


def test_reset_frees_slot_only_after_kv_clear():
    # A slot marked free before kv_cache_clear could be claimed and decoded into, then cleared under the new request.
    model = Mock()
    order = []
    with pytest.MonkeyPatch.context() as mp:
        ctx = Mock()
        mp.setattr(srv, "LlamaContext", lambda *a, **k: ctx)
        mp.setattr(srv, "build_sampler", lambda *a, **k: Mock())
        slot = ServerSlot(0, model, ServerConfig(model_path="m.gguf"))
    slot.is_processing = True
    ctx.kv_cache_clear.side_effect = lambda: order.append(("clear", slot.is_processing))
    slot.reset()
    assert order == [("clear", True)]
    assert slot.is_processing is False


def test_max_tokens_defaults_to_context():
    # llama-server n_predict -1 and OpenAI both generate to end of generation; 100 cut answers short.
    config = ServerConfig(model_path="m.gguf", n_ctx=1234)
    assert parse_chat_request({"messages": [{"role": "user", "content": "x"}]}, config).max_tokens == 1234
    body = {"messages": [{"role": "user", "content": "x"}], "max_tokens": 7}
    assert parse_chat_request(body, config).max_tokens == 7


def test_default_seed_is_random(monkeypatch):
    # A fixed 1337 made identical requests return identical text; llama-server defaults to a random seed.
    seeds = []
    monkeypatch.setattr(srv, "LlamaContext", lambda *a, **k: Mock())
    monkeypatch.setattr(srv, "build_sampler", lambda vocab, config, n_ctx: seeds.append(config.seed))
    slot = ServerSlot(0, Mock(), ServerConfig(model_path="m.gguf"))
    slot._build_sampler(seed=None)
    slot._build_sampler(seed=42)
    assert seeds == [LLAMA_DEFAULT_SEED, LLAMA_DEFAULT_SEED, 42]


@pytest.mark.parametrize("n_sampled, expected", [(2, "stop"), (3, "length")])
def test_finish_reason_at_full_context(monkeypatch, n_sampled, expected):
    # Prompt 8 + 2 tokens fills n_ctx 10 exactly; an EOG then is "stop". sample_tokens yields a 3rd only when it cannot fit.
    monkeypatch.setattr(srv, "LlamaContext", lambda *a, **k: Mock())
    monkeypatch.setattr(srv, "build_sampler", lambda *a, **k: Mock())
    monkeypatch.setattr(srv, "decode_prompt", lambda *a, **k: None)
    monkeypatch.setattr(srv, "sample_tokens", lambda *a, **k: iter(range(n_sampled)))
    model = Mock()
    model.get_vocab().tokenize.return_value = list(range(8))
    model.get_vocab().token_to_bytes.return_value = b"x"
    slot = ServerSlot(0, model, ServerConfig(model_path="m.gguf", n_ctx=10))
    gen = slot.stream("p", max_tokens=100)
    with pytest.raises(StopIteration) as done:
        while True:
            next(gen)
    assert done.value.value == expected


def test_non_stream_stops_sampling_at_stop_string(monkeypatch):
    # The non-streaming path generated to max_tokens and cut the text afterwards.
    from cyllama.llama.server.python import ChatMessage, ChatRequest

    consumed = []

    def tokens(*a, **k):
        for t in range(50):
            consumed.append(t)
            yield t

    monkeypatch.setattr(srv, "LlamaContext", lambda *a, **k: Mock())
    monkeypatch.setattr(srv, "build_sampler", lambda *a, **k: Mock())
    monkeypatch.setattr(srv, "decode_prompt", lambda *a, **k: None)
    monkeypatch.setattr(srv, "sample_tokens", tokens)
    model = Mock()
    model.get_vocab().tokenize.return_value = [1, 2]
    model.get_vocab().token_to_bytes.side_effect = lambda t, *a, **k: b"STOP" if t == 3 else b"a"
    slot = ServerSlot(0, model, ServerConfig(model_path="m.gguf", n_ctx=100))
    request = ChatRequest(messages=[ChatMessage("user", "x")], stop=["STOP"])
    assert slot.process_and_generate("p", max_tokens=50, request=request) == "aaa"
    assert len(consumed) == 4
