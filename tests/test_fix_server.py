"""Regression tests for server, GenerationStats, batching, launcher and LangChain fixes (docs/dev/261129-review.md)."""

import gc
import http.client
import json
import signal
import socket
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from cyllama.llama.server.embedded import EmbeddedServer
from cyllama.llama.server.launcher import LlamaServer, ServerConfig as LauncherConfig
from cyllama.llama.server.python import (
    ChatMessage,
    ChatRequest,
    PythonServer,
    RequestError,
    ServerConfig,
    ServerSlot,
    embeddings_response,
    parse_chat_request,
    parse_embedding_input,
    sse_chunks,
)

ROOT = Path(__file__).parent.parent
EMBED_MODEL = ROOT / "models" / "bge-small-en-v1.5-q8_0.gguf"


def _drain(gen):
    out = []
    while True:
        try:
            out.append(next(gen))
        except StopIteration as done:
            return out, done.value


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# -- 1. GenerationStats timings ---------------------------------------------


def test_generation_stats_timings_set(llm):
    from cyllama.api import GenerationConfig

    stats = llm("Hello", config=GenerationConfig(max_tokens=4, temperature=0.0)).stats
    assert stats.prompt_time > 0
    assert stats.generation_time > 0
    assert stats.prompt_time + stats.generation_time <= stats.total_time + 1e-3


# -- 2. embeddings input shapes ---------------------------------------------


@pytest.mark.parametrize(
    "body, expected",
    [
        ({"input": "hi"}, ["hi"]),
        ({"input": [1, 2, 3]}, [[1, 2, 3]]),
        ({"input": [[1, 2], [3]]}, [[1, 2], [3]]),
        ({"input": ["a", [5]]}, ["a", [5]]),
    ],
)
def test_parse_embedding_input_shapes(body, expected):
    assert parse_embedding_input(body) == expected


@pytest.mark.parametrize("body", [[1, 2], "x", {"input": []}, {"input": [[]]}, {"input": [True]}, {"input": 3}, {}])
def test_parse_embedding_input_rejects(body):
    with pytest.raises(RequestError):
        parse_embedding_input(body)


def test_embeddings_response_routes_token_ids():
    info = Mock(embedding=[0.5], token_count=3)
    embedder = Mock()
    embedder.embed_tokens.return_value = info
    embedder.embed_with_info.return_value = info
    out = embeddings_response(embedder, threading.Lock(), {"input": [[7, 8, 9], "text"]}, "alias")
    embedder.embed_tokens.assert_called_once_with([7, 8, 9])
    embedder.embed_with_info.assert_called_once_with("text")
    assert [d["index"] for d in out["data"]] == [0, 1]
    assert out["usage"] == {"prompt_tokens": 6, "total_tokens": 6}


@pytest.fixture(scope="module")
def embedder():
    if not EMBED_MODEL.exists():
        pytest.skip(f"embedding model not found: {EMBED_MODEL}")
    from cyllama.rag.embedder import Embedder

    e = Embedder(str(EMBED_MODEL))
    yield e
    e.close()
    gc.collect()


def test_embed_tokens_matches_text(embedder):
    tokens = embedder._vocab.tokenize("hello world", add_special=True, parse_special=False)
    by_tokens = embedder.embed_tokens(tokens)
    by_text = embedder.embed_with_info("hello world")
    assert by_tokens.token_count == len(tokens)
    assert by_tokens.embedding == pytest.approx(by_text.embedding, abs=1e-5)


@pytest.mark.parametrize("tokens", [[], [-1], [10**9], [1.5]])
def test_embed_tokens_rejects(embedder, tokens):
    with pytest.raises(ValueError):
        embedder.embed_tokens(tokens)


@pytest.fixture(scope="module", params=["embedded", "python"])
def embed_server(request, model_path):
    if not EMBED_MODEL.exists():
        pytest.skip(f"embedding model not found: {EMBED_MODEL}")
    saved = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    port = _free_port()
    cls = EmbeddedServer if request.param == "embedded" else PythonServer
    config = ServerConfig(
        model_path=model_path, port=port, n_ctx=256, embedding=True, embedding_model_path=str(EMBED_MODEL)
    )
    server = cls(config)
    assert server.start()
    yield server, port
    server.stop()
    signal.signal(signal.SIGINT, saved[0])
    signal.signal(signal.SIGTERM, saved[1])
    gc.collect()


def _post(port, path, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        payload = body if isinstance(body, str) else json.dumps(body)
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read() or b"null")
    finally:
        conn.close()


def test_server_embeds_token_ids(embed_server, embedder):
    tokens = embedder._vocab.tokenize("hello world", add_special=True, parse_special=False)
    status, by_tokens = _post(embed_server[1], "/v1/embeddings", {"input": tokens})
    assert status == 200
    _, by_text = _post(embed_server[1], "/v1/embeddings", {"input": "hello world"})
    # Before the fix the ids were embedded as the text "[101, ...]".
    assert by_tokens["data"][0]["embedding"] == pytest.approx(by_text["data"][0]["embedding"], abs=1e-5)
    assert by_tokens["usage"]["prompt_tokens"] == len(tokens)
    status, nested = _post(embed_server[1], "/v1/embeddings", {"input": [tokens, "hello world"]})
    assert status == 200 and len(nested["data"]) == 2


@pytest.mark.parametrize("body", ["[1, 2]", '"text"', json.dumps({"input": [{"a": 1}]}), json.dumps({"input": [-5]})])
def test_server_embeddings_bad_body_is_400(embed_server, body):
    status, _ = _post(embed_server[1], "/v1/embeddings", body)
    assert status == 400


# -- 3. stream_options.include_usage ----------------------------------------


def test_parse_include_usage():
    base = {"messages": [{"role": "user", "content": "x"}], "stream": True}
    cfg = ServerConfig("m.gguf")
    assert parse_chat_request(base, cfg).include_usage is False
    assert parse_chat_request({**base, "stream_options": {"include_usage": True}}, cfg).include_usage is True
    for bad in ({"stream_options": 1}, {"stream_options": {"include_usage": "yes"}}):
        with pytest.raises(RequestError):
            parse_chat_request({**base, **bad}, cfg)


def _chunks(events):
    return [json.loads(e[6:]) for e in events if e != b"data: [DONE]\n\n"]


def test_sse_include_usage_final_chunk():
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

    def pieces():
        yield "a"
        return "length", usage

    events = list(sse_chunks("m", pieces(), include_usage=True))
    assert events[-1] == b"data: [DONE]\n\n"
    chunks = _chunks(events)
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    assert "usage" not in chunks[-2]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"] == usage


def test_sse_no_usage_without_option():
    def pieces():
        yield "a"
        return "stop", {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    chunks = _chunks(list(sse_chunks("m", pieces())))
    assert all("usage" not in c for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.fixture(scope="module")
def model(model_path):
    import cyllama.llama.llama_cpp as cy

    m = cy.LlamaModel(model_path, verbose=False)
    yield m
    del m
    gc.collect()


def test_slot_counts_generated_tokens(model):
    # O8: usage counts the tokens sampled, not a re-tokenization of the text.
    slot = ServerSlot(0, model, ServerConfig(model_path="unused.gguf", n_ctx=256, n_batch=256, n_parallel=1))
    request = ChatRequest(messages=[ChatMessage("user", "x")], temperature=0.0)
    n_prompt = len(model.get_vocab().tokenize("Count: 1, 2, 3,", add_special=True, parse_special=True))
    _, reason = _drain(slot.stream("Count: 1, 2, 3,", max_tokens=5, request=request))
    assert reason == "length"
    assert (slot.n_prompt_tokens, slot.n_generated) == (n_prompt, 5)


def test_python_stream_returns_usage():
    server = PythonServer(ServerConfig("m.gguf"))
    slot = Mock(is_processing=False, finish_reason="stop", n_prompt_tokens=4, n_generated=2)
    slot.stream.side_effect = lambda *a: (p for p in ["a", "b"])
    slot.reset.side_effect = lambda: setattr(slot, "is_processing", False)
    server.slots = [slot]
    server._messages_to_prompt = lambda messages: "p"
    request = ChatRequest(messages=[ChatMessage("user", "x")], max_tokens=10)
    pieces, value = _drain(server.stream_chat_completion(request))
    assert pieces == ["a", "b"]
    assert value == ("stop", {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6})


# -- 4. content: null --------------------------------------------------------


def test_null_content_accepted():
    body = {
        "messages": [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": None},
            {"role": "user", "content": "y"},
        ]
    }
    req = parse_chat_request(body, ServerConfig("m.gguf"))
    assert req.messages[1].content == ""


# -- 5. launcher URL ---------------------------------------------------------


@pytest.mark.parametrize(
    "host, url",
    [
        ("127.0.0.1", "http://127.0.0.1:8080/api"),
        ("0.0.0.0", "http://127.0.0.1:8080/api"),
        ("::", "http://[::1]:8080/api"),
        ("[::]", "http://[::1]:8080/api"),
        ("::1", "http://[::1]:8080/api"),
        ("fe80::1", "http://[fe80::1]:8080/api"),
        ("localhost", "http://localhost:8080/api"),
    ],
)
def test_launcher_local_url(host, url):
    server = LlamaServer.__new__(LlamaServer)
    server.config = LauncherConfig(model_path="m.gguf", host=host, port=8080, api_prefix="/api")
    assert server._local_url() == url


# -- 6. embedded default max_tokens -----------------------------------------


def test_embedded_default_max_tokens_is_n_ctx(monkeypatch):
    import cyllama.llama.decision as decision
    import cyllama.llama.llama_cpp as cy
    import cyllama.llama.server.embedded as embedded

    slot = Mock(finish_reason="stop", n_prompt_tokens=1, n_generated=0)
    slot.stream.side_effect = lambda *a: (p for p in [])
    monkeypatch.setattr(cy, "LlamaModel", Mock())
    monkeypatch.setattr(decision, "load_decision_model", lambda *a: None)
    monkeypatch.setattr(embedded, "ServerSlot", lambda *a: slot)
    server = EmbeddedServer(ServerConfig("m.gguf", n_ctx=321, port=_free_port()))
    assert server.start()
    try:
        _drain(server._generate("p", ChatRequest(messages=[], max_tokens=None)))
    finally:
        server.stop()
    assert slot.stream.call_args.args[1] == 321  # was 100


# -- 7. LangChain unknown kwargs --------------------------------------------


def test_langchain_rejects_unknown_kwargs():
    pytest.importorskip("langchain_core")
    from pydantic import ValidationError

    from cyllama.integrations.langchain import CyllamaLLM

    with pytest.raises(ValidationError):
        CyllamaLLM(model_path="m.gguf", streaming=True)
    assert CyllamaLLM(model_path="m.gguf", tags=["t"]).tags == ["t"]  # LangChain's own fields still pass


# -- 8. batching finish_reason ----------------------------------------------


def test_batching_finish_reason_length(model_path):
    from cyllama.api import GenerationConfig
    from cyllama.batching import BatchGenerator

    with BatchGenerator(model_path, n_ctx=512, n_seq_max=2) as gen:
        out = gen.generate_batch(
            ["Count: 1, 2, 3,", "Count: 4, 5, 6,"], GenerationConfig(max_tokens=3, temperature=0.0)
        )
    assert [r.finish_reason for r in out] == ["length", "length"]
    assert [r.stats.generated_tokens for r in out] == [3, 3]
