#!/usr/bin/env python3
"""
Python-based Llama.cpp Server

High-level Python wrapper that provides llama.cpp server functionality
using a pure Python HTTP server implementation. Uses the existing cyllama bindings
to provide OpenAI-compatible API endpoints through a lightweight Python HTTP server.
"""

import hmac
import ipaddress
import json
import time
import threading
import logging
from typing import TYPE_CHECKING, Any, Dict, Generator, Iterable, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from ...rag.embedder import Embedder
    from ..decision import DecisionModel
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
import uuid
from contextlib import closing

from ...utils.platform import resolve_n_threads

# Import our existing cyllama bindings
from ..llama_cpp import (
    LlamaModel,
    LlamaModelParams,
    LlamaContext,
    LlamaSampler,
    ggml_backend_load_all,
)
from ..generation import build_sampler, decode_prompt, sample_tokens
from ..token_decoder import TokenDecoder


@dataclass
class ServerConfig:
    """Configuration for the embedded server."""

    # Model configuration
    model_path: str

    # Server configuration
    host: str = "127.0.0.1"
    port: int = 8080

    # Model parameters
    n_ctx: int = 4096
    n_batch: int = 2048
    n_threads: int = -1  # per slot; -1: physical cores / n_parallel
    n_gpu_layers: int = -1  # -1: all layers

    # Server features
    embedding: bool = False
    n_parallel: int = 1  # Number of parallel slots

    # Embedding configuration (used when embedding=True)
    embedding_model_path: Optional[str] = None  # defaults to model_path if None
    embedding_n_ctx: int = 512
    embedding_n_batch: int = 512
    embedding_n_gpu_layers: int = -1
    embedding_pooling: str = "mean"
    embedding_normalize: bool = True

    # OpenAI compatibility
    model_alias: str = "gpt-3.5-turbo"

    # Security
    api_key: Optional[str] = None  # if set, require "Authorization: Bearer <key>" except on /health
    max_body_bytes: int = 2 * 1024 * 1024
    slot_wait_s: float = 60.0  # how long a request waits for a free slot before a 503


class SlotsBusy(RuntimeError):
    """No slot became free within ``ServerConfig.slot_wait_s``; answered with 503."""


# Seconds a PythonServer connection may stall between reads before it is dropped.
REQUEST_TIMEOUT_S = 30


def model_params(config: ServerConfig) -> LlamaModelParams:
    """Model load parameters for `config`."""
    params = LlamaModelParams()
    params.n_gpu_layers = config.n_gpu_layers
    return params


def _host_allowed(config: ServerConfig, host: str) -> bool:
    """True if a Host header names a loopback address or the bind address."""
    name = host.strip().lower()
    if name.startswith("["):  # [::1]:8080
        name = name[1 : name.find("]")] if "]" in name else name
    elif name.count(":") == 1:  # host:port
        name = name.split(":", 1)[0]
    bind = config.host.strip("[]").lower()
    if name in ("localhost", bind) or (bind in ("0.0.0.0", "::") and name):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def check_request(
    config: ServerConfig,
    path: str,
    authorization: Optional[str],
    content_length: int,
    host: Optional[str] = None,
) -> Optional[Tuple[int, str]]:
    """Return (status, message) if a request must be rejected before its body is handled, else None.

    `authorization` is the header as both servers decode it, latin-1, so
    re-encoding it recovers the bytes the client sent.

    Without an API key, a request whose Host is not loopback or the bind
    address is refused: a web page can otherwise reach a local server
    through DNS rebinding and read its responses. Servers bound to all
    interfaces accept any Host; a key is what protects them.
    """
    if not config.api_key and host and not _host_allowed(config, host):
        return 403, "Host not allowed"
    if config.api_key and path != "/health":
        scheme, _, token = (authorization or "").partition(" ")
        sent = token.encode("latin-1", errors="replace")
        # compare_digest runs even on a wrong scheme; the scheme is case-insensitive (RFC 7235).
        if not (hmac.compare_digest(sent, config.api_key.encode("utf-8")) and scheme.lower() == "bearer"):
            return 401, "Invalid or missing API key"
    if content_length > config.max_body_bytes:
        return 413, f"Request body exceeds {config.max_body_bytes} bytes"
    return None


def exposed_without_auth(config: ServerConfig) -> bool:
    """True if the server binds a non-loopback address with no API key."""
    if config.api_key or config.host == "localhost":
        return False
    try:
        return not ipaddress.ip_address(config.host.strip("[]")).is_loopback
    except ValueError:
        return True  # a hostname may resolve to any interface


def stop_at(pieces: Iterable[str], stop: Union[str, List[str], None]) -> Generator[str, None, bool]:
    """Yield `pieces` up to the earliest stop string, holding back text that may begin one.

    Returns True if a stop string ended the text.
    """
    stops = [s for s in ([stop] if isinstance(stop, str) else stop or []) if s]
    if not stops:
        yield from pieces
        return False
    buf = ""
    for piece in pieces:
        buf += piece
        hits = [i for i in (buf.find(s) for s in stops) if i >= 0]
        if hits:
            if min(hits):
                yield buf[: min(hits)]
            return True
        # Longest suffix of buf that is a proper prefix of some stop string.
        hold = max((k for s in stops for k in range(1, min(len(s), len(buf) + 1)) if buf.endswith(s[:k])), default=0)
        if len(buf) > hold:
            yield buf[: len(buf) - hold]
            buf = buf[len(buf) - hold :]
    if buf:
        yield buf
    return False


def resolve_finish_reason(slot_reason: str, stopped: bool) -> str:
    """OpenAI ``finish_reason``: a matched stop string wins over the slot's own reason."""
    return "stop" if stopped else slot_reason


class _Primed:
    """`gen` run to its first item; iterating yields that item, then the rest, then gen's return value."""

    def __init__(self, gen: Generator[Any, None, Any]):
        self._gen = gen
        self._first: List[Any] = []
        self._done: Optional[StopIteration] = None
        try:
            self._first.append(next(gen))
        except StopIteration as done:
            self._done = done
        except BaseException:
            gen.close()
            raise

    def __iter__(self) -> "_Primed":
        return self

    def __next__(self) -> Any:
        if self._first:
            return self._first.pop()
        if self._done is not None:
            raise StopIteration(self._done.value)
        return next(self._gen)

    def close(self) -> None:
        self._gen.close()


class _Events:
    """Iterator of SSE bytes whose close() also closes the primed source, even if never iterated."""

    def __init__(self, events: Generator[bytes, None, None], source: _Primed):
        self._events, self._source = events, source

    def __iter__(self) -> "_Events":
        return self

    def __next__(self) -> bytes:
        return next(self._events)

    def close(self) -> None:
        try:
            self._events.close()
        finally:
            self._source.close()


def split_finish(value: Any) -> Tuple[str, Optional[Dict[str, int]]]:
    """(finish_reason, usage) from a generation's return value: a reason, a (reason, usage) pair, or None."""
    if isinstance(value, tuple):
        return value[0] or "stop", value[1]
    return value or "stop", None


def slot_usage(slot: "ServerSlot") -> Dict[str, int]:
    """OpenAI ``usage`` for the slot's last generation, from the tokens it decoded and sampled."""
    n_prompt, n_gen = slot.n_prompt_tokens, slot.n_generated
    return {"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen}


def sse_chunks(model: str, pieces: Generator[str, None, Any], include_usage: bool = False) -> _Events:
    """Encode `pieces` as OpenAI chat.completion.chunk server-sent events, then [DONE]. Closing it closes `pieces`.

    Runs `pieces` to its first item before returning, so an error raised before
    any text (no free slot, prompt too long) raises here, before the 200 status
    line is sent; llama-server also answers such errors as a plain response.
    The final chunk's ``finish_reason`` comes from the value `pieces` returns (see
    :func:`split_finish`). With `include_usage`, a last chunk with empty ``choices``
    carries the usage, as OpenAI's ``stream_options.include_usage`` and llama-server do.
    """
    source = _Primed(pieces)
    return _Events(_sse_events(model, source, include_usage), source)


def _sse_events(model: str, pieces: _Primed, include_usage: bool = False) -> Generator[bytes, None, None]:
    chunk_id = f"chatcmpl-{uuid.uuid4()}"
    created = int(time.time())

    def encode(chunk: Dict[str, Any]) -> bytes:
        head = {"id": chunk_id, "object": "chat.completion.chunk", "created": created, "model": model}
        return b"data: " + json.dumps({**head, **chunk}).encode("utf-8") + b"\n\n"

    def event(delta: Dict[str, str], finish_reason: Optional[str] = None) -> bytes:
        return encode({"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})

    value = None
    with closing(pieces):
        yield event({"role": "assistant"})
        while True:
            try:
                piece = next(pieces)
            except StopIteration as done:
                value = done.value
                break
            yield event({"content": piece})
    reason, usage = split_finish(value)
    yield event({}, reason)
    if include_usage:
        yield encode({"choices": [], "usage": usage or {}})
    yield b"data: [DONE]\n\n"


_logger = logging.getLogger(__name__)


def plain_prompt(messages: List["ChatMessage"]) -> str:
    """``System:/User:/Assistant:`` lines, for a model with no usable chat template."""
    labels = {"system": "System", "user": "User", "assistant": "Assistant"}
    parts = [f"{labels[m.role]}: {m.content}" for m in messages if m.role in labels]
    parts.append("Assistant:")
    return "\n".join(parts)


def render_chat(model: Optional[LlamaModel], messages: List["ChatMessage"]) -> str:
    """The prompt for ``messages`` in the model's chat template, as ``LLM.chat`` renders it.

    Falls back to llama.cpp's built-in templates, then to :func:`plain_prompt`.
    A leading BOS the template writes is removed when tokenization adds one,
    so the prompt does not start with two.
    """
    if model is None:
        return plain_prompt(messages)
    tmpl = model.get_default_chat_template()
    if tmpl:
        from ...api import _apply_jinja_template_standalone
        from ..llama_cpp import LlamaChatMessage

        dicts = [{"role": m.role, "content": m.content} for m in messages]
        try:
            return _strip_bos(model, _apply_jinja_template_standalone(model, tmpl, dicts, True))
        except Exception:
            _logger.debug("jinja chat template failed; trying llama.cpp's built-in templates", exc_info=True)
        try:
            msgs = [LlamaChatMessage(role=m.role, content=m.content) for m in messages]
            return _strip_bos(model, model.chat_apply_template(tmpl, msgs, True))
        except Exception:
            _logger.debug("chat template not recognised; using the plain format", exc_info=True)
    return plain_prompt(messages)


def _strip_bos(model: LlamaModel, prompt: str) -> str:
    from ...api import _strip_leading_bos

    return _strip_leading_bos(model, prompt)


class RequestError(ValueError):
    """A request field has the wrong type or value; answered with 400."""


def _content_text(content: Any, i: int) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # OpenAI content parts
        texts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise RequestError(f"messages[{i}].content: only text parts are supported")
            texts.append(part["text"])
        return "".join(texts)
    raise RequestError(f"messages[{i}].content must be a string or a list of text parts")


def _number(data: Dict[str, Any], key: str, default: float, lo: float, hi: float) -> float:
    value = data.get(key, default)
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise RequestError(f"{key} must be a number in [{lo}, {hi}]")
    return float(value)


def _reject_unsupported(data: Dict[str, Any]) -> None:
    """Refuse fields that ask for a feature these servers lack; empty or default values pass.

    Ignoring them returned plain text the client could not tell from a real answer.
    """
    rf = data.get("response_format")
    demands = {
        "tools": bool(data.get("tools")),
        "functions": bool(data.get("functions")),
        "response_format": rf is not None and not (isinstance(rf, dict) and rf.get("type", "text") == "text"),
        "n": data.get("n") not in (None, 1),
        "logprobs": bool(data.get("logprobs")),
    }
    for field_name, demanded in demands.items():
        if demanded:
            raise RequestError(f"{field_name} is not supported by this server; use LlamaServer (upstream llama-server)")


def _is_token_list(value: Any) -> bool:
    return (
        isinstance(value, list) and bool(value) and all(isinstance(t, int) and not isinstance(t, bool) for t in value)
    )


def parse_embedding_input(data: Any) -> List[Union[str, List[int]]]:
    """The prompts of an embeddings body: strings, or token-id lists embedded as given (llama-server)."""
    if not isinstance(data, dict):
        raise RequestError("request body must be a JSON object")
    value = data.get("input")
    if value is None:
        raise RequestError("Missing 'input' field")
    if isinstance(value, str) or _is_token_list(value):
        return [value]
    if not isinstance(value, list) or not value:
        raise RequestError("'input' must be a string, an array of token ids, or a non-empty array of these")
    for i, item in enumerate(value):
        if not (isinstance(item, str) or _is_token_list(item)):
            raise RequestError(f"input[{i}] must be a string or a non-empty array of token ids")
    return value


def embeddings_response(embedder: "Embedder", lock: Any, data: Any, model_alias: str) -> Dict[str, Any]:
    """The OpenAI /v1/embeddings response for `data`; raises :class:`RequestError` on a bad body."""
    inputs = parse_embedding_input(data)
    model = data.get("model", model_alias)
    with lock:
        try:
            infos = [embedder.embed_tokens(x) if isinstance(x, list) else embedder.embed_with_info(x) for x in inputs]
        except ValueError as e:  # embed_tokens: token id outside the vocabulary
            raise RequestError(str(e)) from None
    total = sum(info.token_count for info in infos)
    return {
        "object": "list",
        "data": [{"object": "embedding", "embedding": info.embedding, "index": i} for i, info in enumerate(infos)],
        "model": model,
        "usage": {"prompt_tokens": total, "total_tokens": total},
    }


def parse_chat_request(data: Any, config: ServerConfig) -> "ChatRequest":
    """Validate an OpenAI chat-completion body; raise :class:`RequestError` naming the bad field."""
    if not isinstance(data, dict):
        raise RequestError("request body must be a JSON object")
    _reject_unsupported(data)
    raw = data.get("messages")
    if not isinstance(raw, list) or not raw:
        raise RequestError("messages must be a non-empty array")
    messages = []
    for i, msg in enumerate(raw):
        if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
            raise RequestError(f"messages[{i}] must be an object with a string role")
        content = msg.get("content")
        # null content is valid on an assistant message that carries tool_calls
        messages.append(ChatMessage(role=msg["role"], content="" if content is None else _content_text(content, i)))

    max_tokens = data.get("max_tokens", data.get("max_completion_tokens"))
    if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1):
        raise RequestError("max_tokens must be a positive integer")
    # Omitted: generate until end of generation or a full context, as llama-server (n_predict -1) and OpenAI do.
    max_tokens = config.n_ctx if max_tokens is None else min(max_tokens, config.n_ctx)

    stop = data.get("stop")
    if isinstance(stop, str):
        stop = [stop]
    if stop is not None and not (isinstance(stop, list) and all(isinstance(x, str) for x in stop)):
        raise RequestError("stop must be a string or an array of strings")

    stream = data.get("stream", False)
    if not isinstance(stream, bool):
        raise RequestError("stream must be a boolean")
    options = data.get("stream_options")
    if options is not None and not isinstance(options, dict):
        raise RequestError("stream_options must be an object")
    include_usage = (options or {}).get("include_usage", False)
    if not isinstance(include_usage, bool):
        raise RequestError("stream_options.include_usage must be a boolean")
    seed = data.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32 - 1):
        raise RequestError("seed must be an integer in [0, 2**32 - 1)")
    top_k = 40 if data.get("top_k") is None else data["top_k"]
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise RequestError("top_k must be a non-negative integer (0 disables it)")
    model = data.get("model", config.model_alias)
    if not isinstance(model, str):
        raise RequestError("model must be a string")

    return ChatRequest(
        messages=messages,
        model=model,
        max_tokens=max_tokens,
        temperature=_number(data, "temperature", 0.8, 0.0, 2.0),
        top_k=top_k,
        top_p=_number(data, "top_p", 0.95, 0.0, 1.0),
        min_p=_number(data, "min_p", 0.05, 0.0, 1.0),
        stream=stream,
        stop=stop,
        seed=seed,
        include_usage=include_usage,
    )


@dataclass
class ChatMessage:
    """OpenAI-compatible chat message."""

    role: str
    content: str


@dataclass
class ChatRequest:
    """OpenAI-compatible chat completion request."""

    messages: List[ChatMessage]
    model: str = "gpt-3.5-turbo"
    max_tokens: Optional[int] = None
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.95
    min_p: float = 0.05
    stream: bool = False
    stop: Optional[List[str]] = None
    seed: Optional[int] = None
    include_usage: bool = False  # stream_options.include_usage


@dataclass
class ChatChoice:
    """OpenAI-compatible chat choice."""

    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


@dataclass
class ChatResponse:
    """OpenAI-compatible chat completion response."""

    id: str
    object: str = "chat.completion"
    created: int = field(default_factory=lambda: int(time.time()))
    model: str = "gpt-3.5-turbo"
    choices: List[ChatChoice] = field(default_factory=list)
    usage: Dict[str, int] = field(default_factory=dict)


class ServerSlot:
    """Represents a processing slot for handling requests."""

    def __init__(self, slot_id: int, model: LlamaModel, config: ServerConfig):
        self.id = slot_id
        self.model = model
        self.config = config

        # Create context and sampler for this slot
        from ..llama_cpp import LlamaContextParams

        ctx_params = LlamaContextParams()
        ctx_params.n_ctx = config.n_ctx
        ctx_params.n_batch = config.n_batch
        # Slots decode concurrently; more threads in total than cores makes every slot slower.
        n_threads = resolve_n_threads(config.n_threads, config.n_parallel)
        ctx_params.n_threads = n_threads
        ctx_params.n_threads_batch = n_threads
        self.context = LlamaContext(model, ctx_params, verbose=False)

        # Sampler is rebuilt per-request to support per-request parameters
        self.sampler: Optional[LlamaSampler] = None
        self._build_sampler()

        # Slot state
        self.is_processing = False
        self.task_id: Optional[str] = None

        # Processing state
        self.generated_tokens: List[int] = []
        self.response_text = ""
        # "length" when the last stream() ran out of max_tokens or context, else "stop"
        self.finish_reason = "stop"
        # Tokens the last stream() decoded from the prompt and sampled, for usage
        self.n_prompt_tokens = 0
        self.n_generated = 0

    def _build_sampler(
        self,
        temperature: float = 0.8,
        min_p: float = 0.05,
        seed: Optional[int] = None,
        top_p: float = 0.95,
        top_k: int = 40,
    ) -> None:
        """Build (or rebuild) the sampler chain; the defaults are llama-server's."""
        from ...api import GenerationConfig

        # No seed: GenerationConfig's LLAMA_DEFAULT_SEED, a random seed per request, as llama-server.
        config = GenerationConfig(temperature=temperature, min_p=min_p, top_k=top_k, top_p=top_p)
        if seed is not None:
            config.seed = seed
        self.sampler = build_sampler(self.model.get_vocab(), config, self.config.n_ctx)

    def reset(self) -> None:
        """Reset the slot for a new request."""
        self.task_id = None
        self.generated_tokens.clear()
        self.response_text = ""
        self.finish_reason = "stop"
        self.n_prompt_tokens = self.n_generated = 0
        # Reset the context state. The next prompt decodes from position 0, which
        # llama_decode rejects while the previous request's KV entries remain.
        self.context.n_tokens = 0
        self.context.kv_cache_clear()
        # Last: once False, another request thread may claim the slot and decode.
        self.is_processing = False

    def process_and_generate(self, prompt: str, max_tokens: int = 100, request: Optional["ChatRequest"] = None) -> str:
        """Process prompt and generate response using the slot's context."""
        # Stop sampling at a stop string; the default max_tokens is the whole context.
        with closing(self.stream(prompt, max_tokens, request)) as pieces:
            response_text = "".join(stop_at(pieces, request.stop if request is not None else None))
        self.response_text = response_text
        return response_text

    def stream(
        self, prompt: str, max_tokens: int = 100, request: Optional["ChatRequest"] = None
    ) -> Generator[str, None, str]:
        """Yield generated text as it is produced. Yields nothing for an empty prompt.

        Raises :class:`RequestError` (400, as llama-server) if the prompt fills the context.

        Returns, and sets ``finish_reason`` to, "length" if generation ran out of
        ``max_tokens`` or context, else "stop".
        """
        # Rebuild sampler with per-request parameters when provided
        if request is not None:
            self._build_sampler(
                temperature=request.temperature,
                min_p=request.min_p,
                seed=request.seed,
                top_p=request.top_p,
                top_k=request.top_k,
            )

        context = self.context
        vocab = self.model.get_vocab()
        prompt_tokens = vocab.tokenize(prompt, add_special=True, parse_special=True)
        self.finish_reason = "stop"
        self.n_prompt_tokens, self.n_generated = len(prompt_tokens), 0
        if not prompt_tokens:
            return self.finish_reason
        if len(prompt_tokens) >= self.config.n_ctx:
            raise RequestError(
                f"request ({len(prompt_tokens)} tokens) exceeds the available context size "
                f"({self.config.n_ctx} tokens), try increasing it"
            )

        decode_prompt(context, prompt_tokens)
        assert self.sampler is not None
        decoder = TokenDecoder(vocab)  # a multi-byte character can span tokens
        n = 0
        for token in sample_tokens(context, self.sampler, vocab, len(prompt_tokens), max_tokens):
            n += 1
            self.n_generated = n  # also counts when a stop string closes the generator here
            piece = decoder.decode(token)
            if piece:
                yield piece
        tail = decoder.flush()
        if tail:
            yield tail
        # sample_tokens also ends on an end-of-generation token or a cancel; only these two are "length"
        # sample_tokens returns after a token decoded at the last position only if it then samples a non-EOG one
        if n >= max_tokens or len(prompt_tokens) + n > self.config.n_ctx:
            self.finish_reason = "length"
        return self.finish_reason

    def get_generated_text(self) -> str:
        """Get the generated text."""
        return self.response_text


class PythonServer:
    """
    Python-based Llama.cpp server using existing cyllama bindings.

    Provides OpenAI-compatible endpoints without requiring external binaries.
    Uses the existing libllama.a linkage through cyllama Python bindings.
    """

    def __init__(self, config: ServerConfig):
        self.config = config
        self.model: Optional[LlamaModel] = None
        self.slots: List[ServerSlot] = []
        self.embedder: Optional["Embedder"] = None  # Initialized when config.embedding is True
        self.decision: Optional["DecisionModel"] = None  # set when the model is a supported decision model

        # HTTP server
        self.httpd: Optional[ThreadingHTTPServer] = None
        self._slot_lock = threading.Condition()
        # One Embedder refuses a concurrent caller; queue requests instead of failing them.
        self._embed_lock = threading.Lock()
        self.server_thread: Optional[threading.Thread] = None
        self.running = False

        # Setup logging
        self.logger = logging.getLogger(__name__)

    def load_model(self) -> bool:
        """Load the model and initialize slots."""
        try:
            self.logger.info(f"Loading model: {self.config.model_path}")

            # Load backends
            ggml_backend_load_all()

            # Load model
            self.model = LlamaModel(path_model=self.config.model_path, params=model_params(self.config))

            from ..decision import load_decision_model

            self.decision = load_decision_model(self.model, self.config.n_ctx, self.logger)

            # Create slots
            self.slots = []
            for i in range(self.config.n_parallel):
                slot = ServerSlot(i, self.model, self.config)
                self.slots.append(slot)

            self.logger.info(f"Model loaded successfully with {len(self.slots)} slots")

            # Initialize embedder if embedding mode is enabled
            if self.config.embedding:
                from ...rag.embedder import Embedder

                emb_model = self.config.embedding_model_path or self.config.model_path
                self.embedder = Embedder(
                    model_path=emb_model,
                    n_ctx=self.config.embedding_n_ctx,
                    n_batch=self.config.embedding_n_batch,
                    n_gpu_layers=self.config.embedding_n_gpu_layers,
                    pooling=self.config.embedding_pooling,
                    normalize=self.config.embedding_normalize,
                )
                emb = self.embedder
                assert emb is not None
                self.logger.info(f"Embedder loaded: dim={emb.dimension}, pooling={emb.pooling}")

            return True

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False

    def get_available_slot(self) -> Optional[ServerSlot]:
        """Claim an idle slot (marked processing), or return None if all are busy.

        Check and claim are one step under a lock: requests run on separate threads.
        """
        with self._slot_lock:
            for slot in self.slots:
                if not slot.is_processing:
                    slot.is_processing = True
                    return slot
        return None

    def _acquire_slot(self) -> ServerSlot:
        """Claim a slot, waiting up to ``slot_wait_s`` for one to free up."""
        deadline = time.monotonic() + self.config.slot_wait_s
        with self._slot_lock:
            while True:
                slot = self.get_available_slot()
                if slot is not None:
                    return slot
                remaining = deadline - time.monotonic()
                if not self.slots or remaining <= 0:
                    raise SlotsBusy(f"No available slots (waited {self.config.slot_wait_s:g}s)")
                self._slot_lock.wait(remaining)

    def _release_slot(self, slot: ServerSlot) -> None:
        slot.reset()
        with self._slot_lock:
            self._slot_lock.notify()

    def process_chat_completion(self, request: ChatRequest) -> ChatResponse:
        """Process a chat completion request."""
        slot = self._acquire_slot()

        try:
            # Generate task ID
            task_id = str(uuid.uuid4())
            slot.task_id = task_id
            slot.is_processing = True

            # Convert messages to prompt
            prompt = self._messages_to_prompt(request.messages)

            # Use the new simplified approach
            max_tokens = request.max_tokens or self.config.n_ctx
            generated_text = slot.process_and_generate(prompt, max_tokens, request=request)
            truncated = "".join(stop_at([generated_text], request.stop))
            reason = resolve_finish_reason(slot.finish_reason, truncated != generated_text)
            generated_text = truncated

            # Create response
            choice = ChatChoice(
                index=0, message=ChatMessage(role="assistant", content=generated_text), finish_reason=reason
            )

            response = ChatResponse(
                id=task_id,
                model=request.model,
                choices=[choice],
                usage=slot_usage(slot),
            )

            return response

        finally:
            self._release_slot(slot)

    def stream_chat_completion(self, request: ChatRequest) -> Generator[str, None, Tuple[str, Dict[str, int]]]:
        """Yield generated text for `request`; return (finish_reason, usage). Closing the generator frees the slot."""
        slot = self._acquire_slot()
        try:
            slot.task_id = str(uuid.uuid4())
            slot.is_processing = True
            prompt = self._messages_to_prompt(request.messages)
            with closing(slot.stream(prompt, request.max_tokens or self.config.n_ctx, request)) as pieces:
                stopped = yield from stop_at(pieces, request.stop)
            return resolve_finish_reason(slot.finish_reason, stopped), slot_usage(slot)
        finally:
            self._release_slot(slot)

    def _messages_to_prompt(self, messages: List[ChatMessage]) -> str:
        """Render ``messages`` with the model's chat template (see :func:`render_chat`)."""
        return render_chat(self.model, messages)

    def start(self) -> bool:
        """Start the embedded server."""
        if not self.load_model():
            return False

        if exposed_without_auth(self.config):
            self.logger.warning(f"Binding {self.config.host} without an API key: any host that can reach it can use it")

        try:
            # Create HTTP server
            handler = self._create_request_handler()
            self.httpd = ThreadingHTTPServer((self.config.host, self.config.port), handler)
            self.httpd.daemon_threads = True

            # Start server in background thread
            self.running = True
            self.server_thread = threading.Thread(target=self._server_loop)
            self.server_thread.daemon = True
            self.server_thread.start()

            self.logger.info(f"Server started on http://{self.config.host}:{self.config.port}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to start server: {e}")
            return False

    def stop(self) -> None:
        """Stop the embedded server."""
        if self.running:
            self.running = False
            if self.httpd:
                self.httpd.shutdown()
                self.httpd.server_close()
            if self.server_thread:
                self.server_thread.join(timeout=5.0)
            self.logger.info("Server stopped")

    def _server_loop(self) -> None:
        """Main server loop."""
        try:
            assert self.httpd is not None
            self.httpd.serve_forever()
        except Exception as e:
            if self.running:  # Only log if we didn't shutdown intentionally
                self.logger.error(f"Server loop error: {e}")

    def _create_request_handler(self) -> type:
        """Create the HTTP request handler class."""
        server_instance = self

        class RequestHandler(BaseHTTPRequestHandler):
            # Socket timeout: a client that stalls mid-request no longer holds its thread forever.
            timeout = REQUEST_TIMEOUT_S

            def log_message(self, format: str, *args: Any) -> None:
                # Suppress default logging
                pass

            def do_GET(self) -> None:
                """Handle GET requests."""
                path = urlparse(self.path).path
                if self._reject(path, 0):
                    return

                if path == "/health":
                    self._send_json_response({"status": "ok"})
                elif path == "/v1/models":
                    self._handle_models()
                else:
                    self._send_error(404, "Not Found")

            def do_POST(self) -> None:
                """Handle POST requests."""
                path = urlparse(self.path).path

                try:
                    content_length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    self.close_connection = True
                    self._send_error(400, "Invalid Content-Length")
                    return
                if self._reject(path, content_length):
                    return

                try:
                    if content_length > 0:
                        body = self.rfile.read(content_length).decode("utf-8")
                        data = json.loads(body)
                    else:
                        data = {}

                    if path == "/v1/chat/completions":
                        self._handle_chat_completions(data)
                    elif path == "/v1/embeddings":
                        self._handle_embeddings(data)
                    elif path == "/v1/systemone":
                        from ..decision import systemone_response

                        status, payload = systemone_response(
                            server_instance.decision, data, server_instance.config.model_alias
                        )
                        self._send_json_response(payload, status)
                    else:
                        self._send_error(404, "Not Found")

                except (json.JSONDecodeError, UnicodeDecodeError):  # JSON must be UTF-8 (RFC 8259)
                    self._send_error(400, "Invalid JSON")
                except RequestError as e:
                    self._send_error(400, str(e))
                except Exception as e:
                    server_instance.logger.error(f"Request error: {e}")
                    self._send_error(500, "Internal Server Error")

            def _reject(self, path: str, content_length: int) -> bool:
                """Send an error and return True if the request fails auth or size checks."""
                rejection = check_request(
                    server_instance.config,
                    path,
                    self.headers.get("Authorization"),
                    content_length,
                    self.headers.get("Host"),
                )
                if rejection is None:
                    return False
                self.close_connection = True  # the unread body must not be parsed as the next request
                self._send_error(*rejection)
                return True

            def _send_json_response(self, data: Dict[str, Any], status: int = 200) -> None:
                """Send a JSON response."""
                response = json.dumps(data)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response.encode("utf-8"))

            def _send_error(self, status: int, message: str) -> None:
                """Send an error response."""
                error_data = {"error": {"type": "invalid_request_error", "message": message}}
                self._send_json_response(error_data, status)

            def _handle_models(self) -> None:
                """Handle /v1/models endpoint."""
                models_data: Dict[str, Any] = {
                    "object": "list",
                    "data": [
                        {
                            "id": server_instance.config.model_alias,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "cyllama",
                        }
                    ],
                }
                if server_instance.decision is not None:
                    # clients detect decision models this way, as with llama-server
                    entry: Dict[str, Any] = models_data["data"][0]
                    entry["architecture"] = {"output_modalities": ["decisions"]}
                self._send_json_response(models_data)

            def _handle_chat_completions(self, data: Dict[str, Any]) -> None:
                """Handle /v1/chat/completions endpoint."""
                try:
                    request = parse_chat_request(data, server_instance.config)

                    if request.stream:
                        self._stream(server_instance.stream_chat_completion(request), request)
                        return

                    # Process request
                    response = server_instance.process_chat_completion(request)

                    # Convert to dict for JSON serialization
                    response_data = {
                        "id": response.id,
                        "object": response.object,
                        "created": response.created,
                        "model": response.model,
                        "choices": [
                            {
                                "index": choice.index,
                                "message": {"role": choice.message.role, "content": choice.message.content},
                                "finish_reason": choice.finish_reason,
                            }
                            for choice in response.choices
                        ],
                        "usage": response.usage,
                    }

                    self._send_json_response(response_data)

                except RequestError as e:
                    self._send_error(400, str(e))
                except SlotsBusy as e:
                    self._send_error(503, str(e))
                except Exception as e:
                    # The message can carry model and filesystem paths; log it
                    # server-side and tell the client nothing specific.
                    server_instance.logger.error(f"Chat completion error: {e}")
                    self._send_error(500, "Internal Server Error")

            def _stream(self, pieces: Generator[str, None, Any], request: ChatRequest) -> None:
                """Send `pieces` as server-sent events; the connection closes at the end."""
                # Raises SlotsBusy or RequestError before the status line is sent.
                events = sse_chunks(request.model, pieces, request.include_usage)
                with closing(events):
                    self.close_connection = True  # the body has no length, so its end is the close
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                        for event in events:
                            self.wfile.write(event)
                            self.wfile.flush()
                    except OSError:
                        pass  # client disconnected; closing the events stops generation
                    except Exception as e:
                        # Headers are sent; the truncated stream is the only error signal left.
                        server_instance.logger.error(f"Stream error: {e}")

            def _handle_embeddings(self, data: Dict[str, Any]) -> None:
                """Handle /v1/embeddings endpoint."""
                if not server_instance.config.embedding or server_instance.embedder is None:
                    self._send_error(400, "Embeddings not enabled")
                    return

                try:
                    payload = embeddings_response(
                        server_instance.embedder, server_instance._embed_lock, data, server_instance.config.model_alias
                    )
                except RequestError as e:
                    self._send_error(400, str(e))
                    return
                except Exception as e:
                    server_instance.logger.error(f"Embeddings error: {e}")
                    self._send_error(500, "Internal Server Error")
                    return
                self._send_json_response(payload)

        return RequestHandler

    def __enter__(self) -> "PythonServer":
        """Context manager entry."""
        if self.start():
            return self
        else:
            raise RuntimeError("Failed to start server")

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Context manager exit."""
        self.stop()


# Convenience function
def start_python_server(model_path: str, **kwargs: Any) -> PythonServer:
    """
    Start a Python server with simple configuration.

    Args:
        model_path: Path to the model file
        **kwargs: Additional configuration parameters

    Returns:
        Started PythonServer instance
    """
    config = ServerConfig(model_path=model_path, **kwargs)
    server = PythonServer(config)

    if not server.start():
        raise RuntimeError("Failed to start Python server")

    return server


# if __name__ == "__main__":
#     # Example usage
#     import argparse

#     parser = argparse.ArgumentParser(description="Embedded Llama.cpp Server")
#     parser.add_argument("-m", "--model", required=True, help="Path to model file")
#     parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
#     parser.add_argument("--port", type=int, default=8080, help="Port to listen on")
#     parser.add_argument("--ctx-size", type=int, default=2048, help="Context size")
#     parser.add_argument("--gpu-layers", type=int, default=-1, help="GPU layers")

#     args = parser.parse_args()

#     logging.basicConfig(level=logging.INFO)

#     config = ServerConfig(
#         model_path=args.model,
#         host=args.host,
#         port=args.port,
#         n_ctx=args.ctx_size,
#         n_gpu_layers=args.gpu_layers
#     )

#     with PythonServer(config) as server:
#         print(f"Server running at http://{args.host}:{args.port}")
#         print("Press Ctrl+C to stop...")

#         try:
#             while True:
#                 time.sleep(1)
#         except KeyboardInterrupt:
#             print("\nShutting down server...")
