# Cyllama Server Usage Examples

Cyllama provides two server implementations, both offering the same OpenAI-compatible API:

## Server Types

### 1. EmbeddedServer (default)

- [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT), compiled as part of `make build`.

- Thread pool: requests beyond `--n-parallel` wait for a free slot, up to `ServerConfig.slot_wait_s` (60 s), then get 503.

- Streams chat completions as server-sent events with `"stream": true`.

### 2. PythonServer

- stdlib `http.server` with a thread per connection; requests beyond `--n-parallel` wait for a free slot, as above.

- Streams with `"stream": true`; the connection closes at the end of the stream.

## Scope

Both servers serve a model from your Python process, for local scripts and tools. They implement the core of the OpenAI chat API:

- `messages`, `max_tokens` / `max_completion_tokens`, `stop`, `stream`, `stream_options.include_usage`, `seed`

- `temperature`, `top_k`, `top_p`, `min_p`, with llama-server's defaults (0.8, 40, 0.95, 0.05). `top_k` must be an integer >= 0; 0 disables it.

- an omitted `max_tokens` generates until end of generation or a full context; an omitted `seed` is random

- `finish_reason`: `"length"` when generation ran out of `max_tokens` or context, otherwise `"stop"`

They do not implement `tools` / `tool_calls`, `functions`, `response_format` (JSON mode), `logprobs`, `n` > 1, or `/v1/completions`. A request that sets one of these fields gets 400 naming the field. `/v1/completions` returns 404. Empty or default values pass, such as `"tools": []`, `"response_format": {"type": "text"}`, `"n": 1` or `"logprobs": false`.

For a client that needs those features, run upstream `llama-server` through [`LlamaServer`](api_reference.md#llamaserver). It is a separate process with the full llama.cpp server API. cyllama does not ship the binary. Get it from one of:

- a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases) for your platform and GPU backend

- Homebrew: `brew install llama.cpp`

- `make llama-server` in a cyllama checkout (built from cyllama's pinned llama.cpp; Metal on macOS, CPU elsewhere)

`LlamaServer` looks in `thirdparty/llama.cpp/bin`, `build/llama.cpp/bin` and `build/llama-server/bin` of a cyllama checkout, then on `PATH`. `server_binary=` overrides the search.

## Basic Usage

### Start Default Embedded Server

```bash
python -m cyllama.llama.server -m models/Llama-3.2-1B-Instruct-Q8_0.gguf
```

### Start the Python Server

```bash
python -m cyllama.llama.server -m models/Llama-3.2-1B-Instruct-Q8_0.gguf --server-type python
```

### Streaming

Both servers send OpenAI `chat.completion.chunk` events, then `data: [DONE]`. Closing the connection stops generation and frees the slot.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"messages": [{"role": "user", "content": "Hi"}], "stream": true}'
```

## Advanced Configuration

### Custom Host and Port

Both servers bind `127.0.0.1` by default. Binding any other address exposes the API to the network; set an API key first (see [Authentication and Limits](#authentication-and-limits)).

```bash
CYLLAMA_API_KEY=... python -m cyllama.llama.server \
    -m models/Llama-3.2-1B-Instruct-Q8_0.gguf \
    --host 0.0.0.0 \
    --port 8080
```

### Authentication and Limits

With an API key set, every endpoint except `/health` requires `Authorization: Bearer <key>` and returns 401 otherwise. The server logs a warning when it binds a non-loopback address without a key.

- `CYLLAMA_API_KEY` environment variable, or `--api-key-file PATH`, which takes precedence. There is no `--api-key` flag: command-line arguments are visible to other local users.

- In Python: `ServerConfig(api_key=...)`.

Request bodies over `ServerConfig.max_body_bytes` (default 2 MiB) get 413. `EmbeddedServer` checks the key and `Content-Length` before it reads the body.

```bash
curl http://host:8080/v1/models -H "Authorization: Bearer $CYLLAMA_API_KEY"
```

There is no TLS. Across untrusted networks, put the server behind a TLS-terminating reverse proxy.

### Multiple Parallel Processing Slots

```bash
python -m cyllama.llama.server \
    -m models/Llama-3.2-1B-Instruct-Q8_0.gguf \
    --server-type embedded \
    --n-parallel 4 \
    --ctx-size 2048
```

### GPU Configuration

```bash
python -m cyllama.llama.server \
    -m models/Llama-3.2-1B-Instruct-Q8_0.gguf \
    --server-type embedded \
    --gpu-layers 32 \
    --ctx-size 4096
```

## API Endpoints

Both server implementations provide the same OpenAI-compatible API:

### Health Check

```bash
curl http://localhost:8080/health
```

### List Models

```bash
curl http://localhost:8080/v1/models
```

### Chat Completion

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What is 2+2?"}
    ],
    "max_tokens": 100
  }'
```

### Embeddings

The `/v1/embeddings` endpoint is available when the server is started with `embedding=True`. It accepts single strings or batches and returns OpenAI-compatible responses.

```bash
# Single text
curl -X POST http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": "hello world", "model": "nomic-embed-text"}'

# Batch input
curl -X POST http://localhost:8080/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"input": ["first text", "second text"], "model": "nomic-embed-text"}'
```

Response format:

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [0.1, 0.2, ...], "index": 0}
  ],
  "model": "nomic-embed-text",
  "usage": {"prompt_tokens": 3, "total_tokens": 3}
}
```

## Embedding Server Configuration

To serve embeddings, enable the `embedding` flag in `ServerConfig` and optionally specify a dedicated embedding model:

```python
from cyllama.llama.server.python import ServerConfig, PythonServer

config = ServerConfig(
    model_path="models/Llama-3.2-1B-Instruct-Q8_0.gguf",
    embedding=True,

    # Optional: use a dedicated embedding model (defaults to model_path)
    embedding_model_path="models/bge-small-en-v1.5-q8_0.gguf",

    # Embedding-specific parameters (same options as the Embedder class)
    embedding_n_ctx=512,          # Context size (match model training)
    embedding_n_batch=512,        # Batch size
    embedding_n_gpu_layers=-1,    # GPU layers (-1 = all)
    embedding_pooling="mean",     # Pooling: mean, cls, last, none
    embedding_normalize=True,     # L2 normalize output vectors
)

with PythonServer(config) as server:
    # Server now handles both /v1/chat/completions and /v1/embeddings
    import time
    while True:
        time.sleep(1)
```

The same configuration works with `EmbeddedServer`:

```python
from cyllama.llama.server.embedded import EmbeddedServer

with EmbeddedServer(config) as server:
    server.wait_for_shutdown()
```

### Embedding Configuration Reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `embedding` | `False` | Enable `/v1/embeddings` endpoint |
| `embedding_model_path` | `None` | Path to embedding model (uses `model_path` if `None`) |
| `embedding_n_ctx` | `512` | Context size for embedding model |
| `embedding_n_batch` | `512` | Batch size for embedding model |
| `embedding_n_gpu_layers` | `-1` | GPU layers for embedding model (-1 = all) |
| `embedding_pooling` | `"mean"` | Pooling strategy: `mean`, `cls`, `last`, `none` |
| `embedding_normalize` | `True` | L2 normalize output embeddings |

## Comparison

| | EmbeddedServer | PythonServer |
|-|-|-|
| HTTP layer | cpp-httplib thread pool | stdlib `http.server` |
| Concurrent requests | queued onto `n_parallel` slots | queued onto `n_parallel` slots |
| Streaming (`"stream": true`) | chunked SSE | SSE, connection closes at end |
| Requires compiled extension | yes | no |

`llama_decode`, sampling and tokenization release the GIL; the Python code between them was 0.07% of generation time in a CPU profile. Slots do not batch together, so throughput is bounded by memory bandwidth, not the GIL.

Each slot runs `ServerConfig.n_threads` threads, by default physical cores divided by `n_parallel`. Decode is memory-bound: with Llama-3.2-1B Q8_0 on a 16-core Ryzen 9 7940HX, 8 threads matched 16, and 32 threads (SMT siblings included) cut throughput by 45%.
