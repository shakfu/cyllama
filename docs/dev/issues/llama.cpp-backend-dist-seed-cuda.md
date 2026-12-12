# Backend `dist` sampling does not reproduce a seed on CUDA

Status: open, not reported upstream. Found 2026-12-12 at llama.cpp `b12977`, RTX 4060 (sm_89), nvcc 12.0.

## Symptom

On CUDA, a backend sampler chain (one attached to a context) can pick a different token for the same seed, prompt and logits. Ten fresh contexts with `top_k(40) -> temp(0.8) -> dist(5)` on "The capital of France is" (Llama-3.2-1B-Instruct-Q8_0), sampled with upstream's own `llama_sampler_sample`:

```text
[12366, 539, 12366, 539, 12366, 12366, 12366, 539, 25, 12366]
  ' Paris'  ' not'  ':'
```

The logits were bit-identical in all ten contexts. The CPU backend returns the same token every time.

Each draw is still a correct sample from the distribution. Only reproducibility is lost: the same seed does not give the same output.

## Cause

- `ggml_top_k` returns its k indices "in no particular order" ([ggml.h#L2254](https://github.com/ggml-org/llama.cpp/blob/b12977/ggml/include/ggml.h#L2254)).
- On CUDA, a single 128256-column row takes the radix path. Each index above the threshold goes to the slot that `atomicAdd(&state->greater_count, 1)` returns ([top-k.cu#L208](https://github.com/ggml-org/llama.cpp/blob/b12977/ggml/src/ggml-cuda/top-k.cu#L208)), so the order depends on thread scheduling. [#31084](https://github.com/ggml-org/llama.cpp/pull/31084) made tie selection deterministic and states that "order for values above the threshold isn't deterministic just as before". With CCCL >= 3.4.3 the same row goes to `cub::DeviceTopK` with `output_ordering::unsorted`, which also leaves the order unspecified.
- `llama_sampler_top_k_backend_apply` passes that order on as the candidate order ([llama-sampler.cpp#L1484-L1508](https://github.com/ggml-org/llama.cpp/blob/b12977/src/llama-sampler.cpp#L1484-L1508)).
- `llama_sampler_dist_backend_apply` takes `softmax -> cumsum` over the candidates in that order and picks the first index where the cumulative sum passes the uniform draw ([llama-sampler.cpp#L1281-L1330](https://github.com/ggml-org/llama.cpp/blob/b12977/src/llama-sampler.cpp#L1281-L1330)). The same draw then picks a different token for each permutation.

The CPU `top_k` uses `std::partial_sort` and returns the candidates in descending order, so it is not affected.

## Scope

- **cyllama:** only chains attached with `LlamaContext(..., samplers=...)` or `ctx.set_sampler()`. No high-level cyllama API attaches one. CPU sampling is not affected.
- **Upstream:** `llama-server --backend-sampling` (experimental, off by default). A check with `/opt/llama/llama-server` (b12359, older than b12977) gave the same token in 12 of 12 requests, with and without `-bs`. That check is inconclusive: the log shows a backend chain attached at startup but does not show that each request's chain ran on the GPU.
- **Other backends:** not checked. Metal and Vulkan also have radix top-k ([#28073](https://github.com/ggml-org/llama.cpp/pull/28073), [#28032](https://github.com/ggml-org/llama.cpp/pull/28032)) and may behave the same way.

## Fix options (upstream)

1. **Sort the k candidates by logit in `llama_sampler_top_k_backend_apply`.** Add `ggml_argsort` (descending) over the k gathered logits, then reorder the indices with `ggml_get_rows`. With k = 40 the cost is small, and the candidate order matches the CPU path. Equal logits could still swap if the GPU argsort is not stable.
2. **Sort by token id.** This gives a fully deterministic order, including ties, but the order then differs from the CPU path.
3. **Sort in `llama_sampler_dist_backend_apply`.** This covers every link that produces candidates, but it costs an argsort over the full vocabulary when no `top_k` precedes `dist`.

Option 1 is the smallest change. Not implemented or tested.

## cyllama status

- `tests/test_sampler_sample.py::TestMatchesUpstream::test_backend` compared two separately decoded contexts and failed in about 4 of 5 runs on CUDA. It now reads both results from one context. The second decode stays, so `ref` gets the same backend state and RNG draw as `ours`.
- `docs/api_reference.md` (Backend sampling) states that a seed does not reproduce on CUDA. Remove the note when upstream fixes this.

## Upstream search

Done 2026-12-12. Searched for "backend sampling", reproducibility, seed, and top-k order. No issue or PR reports this. Related:

- [#31084](https://github.com/ggml-org/llama.cpp/pull/31084) (merged): ties only.
- [#33819](https://github.com/ggml-org/llama.cpp/pull/33819) (open): bitonic path for small single-row top-k; does not cover a 128256-column row.

## Reproduce

Run against a CUDA build:

```python
import cyllama.llama.llama_cpp as cy

cy.ggml_backend_load_all()
model = cy.LlamaModel("models/Llama-3.2-1B-Instruct-Q8_0.gguf", verbose=False)
tokens = model.get_vocab().tokenize("The capital of France is", add_special=True, parse_special=False)
picked = []
for _ in range(10):
    chain = cy.LlamaSampler()
    chain.add_top_k(40)
    chain.add_temp(0.8)
    chain.add_dist(5)
    params = cy.LlamaContextParams()
    params.n_ctx = 256
    ctx = cy.LlamaContext(model, params, samplers={0: chain})
    ctx.decode(cy.llama_batch_get_one(tokens))
    picked.append(chain._sample_upstream(ctx, -1))
    del ctx
print(picked)  # more than one distinct token on CUDA, one on CPU
```
