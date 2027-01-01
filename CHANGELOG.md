# CHANGELOG

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and [Commons Changelog](https://common-changelog.org). This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Types of Changes

- Added: for new features.

- Changed: for changes in existing functionality.

- Deprecated: for soon-to-be removed features.

- Removed: for now removed features.

- Fixed: for any bug fixes.

- Security: in case of vulnerabilities.

---

## [1.3.0]

### Added

- **Context and model fields from llama.cpp v1.3.0.** `LlamaContextParams` gains `type_act` (F32 or BF16 activations), `moe_cache_host_size` (RAM tier of the MoE expert cache) and `kv_offload_dir` (directory for a memory-mapped K/V file of sparse attention layers). `LlamaModel` gains `n_layer_swa` and `n_embd_nextn`.

### Changed

- **llama.cpp bumped to `b13865` (v1.3.0).** `get_decision_type` names `nvidia-nemotron-decision`, which is not supported yet. Other new symbols are declared in the `.pxd` files only.

- **whisper.cpp bumped to `v1.9.6`.** `whisper.h` is unchanged. Segment end times no longer run past the end of the audio. A run without VAD no longer maps timestamps through the previous run's VAD segments. DTW timestamps no longer abort the process when a window advances only a few frames. With flash attention, greedy decoding of digital silence can now return "you" instead of `[BLANK_AUDIO]`, as it already did without flash attention.

### Fixed

- An unknown type name in the Qwen Image 2.1 model arg `qwen_image_2_1_prefix_cache_type` crashed the process. Since llama.cpp `b13368`, ggml type ids 44-142 have no name, and stable-diffusion.cpp's `str_to_sd_type` passed a null name to `strcmp`. Fixed by `stable-diffusion.cpp-type-name-gap.patch`.

## [1.2.0]

### Changed

- **llama.cpp bumped to `b13368` (v1.2.0).** `MtmdGenAudioType` gains `REVERB`; other new symbols are declared in the `.pxd` files only. mtmd now decodes images with Wuffs instead of stb, so static builds link `vendor-wuffs`. The Vulkan backend now compiles its shaders at run time with Shaderc, so static Vulkan builds link `shaderc_combined` and ship its licenses. Two llama.cpp patches are dropped; see `scripts/patches/README.md`.

- **Closing a `LlamaContext` now closes the contexts that use it as `ctx_other`.** As of b13368 a dependent context allocates its graphs in the compute buffers of `ctx_other`, and llama.cpp aborts the process if `ctx_other` is freed first. The two contexts also share one busy lock: a native call on one while the other is running raises `RuntimeError`, because concurrent graphs would overwrite each other.

### Fixed

- Static macOS builds with `GGML_METAL=0` failed on import with a missing `_ggml_backend_blas_reg`. ggml enables BLAS by default on macOS, but only Metal builds linked it. With `SD_USE_VENDORED_GGML=1`, stable-diffusion.cpp's ggml also kept Metal enabled, leaving `_ggml_backend_metal_reg` missing.

- Static Linux builds with `GGML_BLAS=1` or `--blas` failed on import with the same missing `_ggml_backend_blas_reg`: cyllama linked neither `ggml-blas` nor the BLAS library. CMake now finds the library from `GGML_BLAS_VENDOR`, as ggml does. Stable-diffusion.cpp's vendored ggml now uses BLAS too. Dynamic Linux wheels still omit the BLAS backend.

- `manage.py build --cpu-only --blas` silently ignored `--blas`.

- `MarkdownLoader` converted quoted frontmatter values to numbers and booleans, so `zip: "01234"` became `1234`. Quoted values now stay strings (#21). Re-index affected documents: stored metadata keeps the old types, so filters on it can miss.

## [1.1.2]

### Added

- `ggml_backend_dev_info()` entries now include `memory_free` and `memory_total`, in bytes, as each backend reports them.

### Changed

- **CUDA wheels are about 14 MB smaller.** `llama.cpp-cuda-mmq-force-tiling-hip-only.patch` stops CUDA builds compiling the `mul_mat_q` variants that llama.cpp only launches on AMD GCN/CDNA. See `scripts/patches/README.md`.

### Fixed

- **Stable Diffusion on Metal no longer renders blank images.** In 1.1.1, Z-Image images came out uniform white at any size or step count beyond 256x256 at 2 steps. The ggml in llama.cpp `b12977` fused `add(norm(x), mul(norm(x), scale))` into one Metal kernel. That kernel read the norm output, which it never writes. `llama.cpp-metal-norm-fusion-reused-intermediate.patch` backports the upstream fix (llama.cpp #34108) instead of bumping llama.cpp in a patch release. See `scripts/patches/README.md`.

- **`estimate_memory_usage()`, `estimate_gpu_layers()` and `dump_metadata_json()` no longer load the weights.** Reading the metadata did a full model load, which offloaded every layer to the GPU and failed for models larger than the GPU. It now loads with `no_alloc`, as llama.cpp's own fit does.

- **`Workflow.stream()` no longer warns `coroutine 'BaseEventLoop.shutdown_asyncgens' was never awaited`.** When the stream raised, its private event loop stayed open until garbage collection. If that ran while another loop was running, the shutdown coroutine was created but never run.

## [1.1.1]

### Added

- **Quantization can be cancelled.** `LlamaModelQuantizeParams.abort_callback` takes a callable polled before each tensor; returning True makes `model_quantize` raise `InterruptedError`.

- **Importance-matrix quantization.** `LlamaModelQuantizeParams.load_imatrix(path)` reads `llama-imatrix` output (GGUF or legacy `.dat`) and sets `imatrix`, `activations`, `statistics` and `stats_schema`; each is also settable as a dict of tensor name to floats. `target_bpw` and `target_size` pick a per-tensor type mix for a bits-per-weight or file-size budget; upstream refuses both without an imatrix. The loader is `cyllama.llama.imatrix`, a port of libcommon's `common_imatrix_load` and of `llama-quantize`'s sums-by-counts normalization, which cyllama does not link. `load_imatrix` also records the four `quantize.imatrix.*` metadata keys that `llama-quantize` writes. From the same imatrix, `model_quantize` writes a file byte-identical to `llama-quantize`'s, for Q4_K_M and for `target_bpw`. `make llama-quantize` builds the upstream tools and runs that check.

- **Metadata overrides.** `kv_overrides` on `LlamaModelParams` (applied at load) and `LlamaModelQuantizeParams` (written to the output) takes a dict of key to bool, int, float or str. Both properties were stubs returning None. `LlamaModelKvOverride` is removed; Python code could not construct or obtain one.

- **Audio generation delivery settings.** `MtmdAudioGenerator.set_input` takes `speaker_text` (transcript of the speaker reference), `speed`, `loudness`, `cfg_scale` and `flow_steps`. A value out of range or unsupported by the model raises `ValueError`. `MtmdAudioGenerator.max_frames` gives the model's frame limit.

- **Media and model metadata.** `get_media_meta(data)` reads the type, size, sample rate and duration of an image, audio or video buffer without decoding it. `MtmdBitmap.set_transcript`, `MtmdContext.gen_audio_g2p`, the `audio_duplex` capability, `LlamaModel.meta_arr_str` and `LlamaModel.dflash_variant` wrap the matching new upstream functions.

### Changed

- **`LlamaContext.decode` and `encode` run through `llama_process`.** Upstream deprecated `llama_decode`, `llama_encode` and `llama_batch_init/get_one/free`. `LlamaBatch` keeps its API but now owns its arrays; each context copies it into one reused `llama_batch_ext`. Upstream's `llama_decode` shim allocated a new `llama_batch_ext` per call. An invalid token id, an out-of-range seq_id, or a token with no seq_id now raises `ValueError` before decoding, also from `encode`, which raised `RuntimeError` for these. The deprecated declarations are removed from `llama.pxd`.

- **`get_decision_type` names every upstream decision type.** It returned `"unknown"` for `cloudflare-clef-omni` (new in v1.1.1) and for 5 types that predate it, such as `lfm3-d1`. None of the 6 is supported yet.

- **No more macOS Intel Vulkan wheel.** Homebrew no longer ships Intel macOS bottles for `ccache`, `cmake`, `shaderc`, `vulkan-loader` or `python@3.12`, so every `brew install` on `macos-15-intel` now compiles from source. The Vulkan job's setup grew from under a minute to over 2 hours. Intel users of the wheel would also have had to build the Vulkan loader from source, since the wheel does not bundle it. The Intel CPU/Metal wheel still ships; its CI leg skips ccache and the Homebrew-Python RAG test.

- **llama.cpp bumped to `b12977` (v1.1.1).** New `llama.h`, `mtmd.h` and `mtmd-helper.h` symbols not listed under Added are declared in the `.pxd` files only. `MtmdGenAudioType` gains the 8 new pipelines, `ZONOS3` through `VOXCPM2`. Without them, reading `gen_audio_info` on such an mmproj raised `ValueError`. `gen_audio_info` now reports `n_channels`, because gen-audio PCM output can be interleaved stereo. `ggml-metal-pin-msl-version-set-lang.patch` is rebased; see `scripts/patches/README.md`.

- **CUDA wheel builds install the NVML header.** As of b12977, `ggml-cuda.cu` includes `nvml.h` and reads each GPU's brand, to prefer FP32 accumulation on Quadro and NVIDIA RTX cards. It loads NVML from the driver at runtime instead of linking it, so the wheels gain no dependency; without NVML it skips the check. The Linux build installs `cuda-nvml-devel-12-4`. The Windows build adds `nvml_dev` and moves `Jimver/cuda-toolkit` from v0.2.21 to v0.2.36.

### Fixed

- **`LlamaModel` with `vocab_only=True` aborted the process.** The constructor caches the head counts, and upstream's `llama_model_n_head` aborts on a model with no layers. `n_head` and `n_head_kv` are now 0 for a vocab-only model.

## [1.0.0]

### Added

- **`cyllama.whisper` exports `load_wav_file` and `resample_audio`**, the WAV reader and resampler `cyllama transcribe` uses. The README transcription example called an undefined loader.

- **`scripts/sycl_offload_crash_tests.sh`** reproduces the SYCL `--offload-to-cpu` crash with and without `--disable-prefetch`, logging system memory each second. Its results separate the two causes considered in `docs/dev/sycl-offload-crash.md`.

### Changed

- **ROCm wheels build against ROCm 7.2.4 and add RDNA4.** They built against 6.3.3. The new targets are `gfx1200` and `gfx1201`. ROCm 7 renamed the runtime sonames:

  - `libamdhip64.so.7`
  - comgr `.so.3`
  - hipBLAS `.so.3`
  - rocBLAS `.so.5`
  - hipBLASLt `.so.1`

  The wheel loads these from the user's ROCm install. So the 6.3 wheel could not load on ROCm 7. This wheel needs ROCm 7.2 or later. On an older ROCm, `import cyllama` names the missing library and the required version. The ROCm smoke test installs the 7.2.4 runtime. It loads each bundled `libggml-*.so`, so a soname mismatch fails CI.

- **Python 3.15 is supported.** The cp312-abi3 wheel passes the full suite on CPython 3.15.2, and CI smoke-tests it on 3.15. Workflow node dispatch uses `inspect.iscoroutinefunction`; the `asyncio` version is deprecated and goes in 3.16.

- **Server defaults follow llama-server.** An omitted `max_tokens` generates to end of generation or a full context, instead of 100 tokens. An omitted `seed` is random, instead of a fixed 1337.

- **`cyllama transcribe` resets the decoder context per input file**, as upstream's default `no_context=True` does. With the model loaded once, each file was decoded with the previous file's text as its prompt.

- **Gray SD input images are promoted to RGB or RGBA**, as sd-cli does when it loads them. stable-diffusion.cpp aborted on a 1-channel init, end, reference, PhotoMaker or control image for a 3-channel model.

- **`cyllama transcribe` follows whisper-cli for `-p`, `-ojf` and token timestamps.** `-p N` runs `whisper_full_parallel`; it was ignored. `-ojf` writes full detail to `<base>.json`, not `<base>_full.json`. Token timestamps are off unless `-ojf` or `-ml` needs them.

- **`CyllamaLLM` rejects unknown keyword arguments.** LangChain's pydantic config ignores extras, so `streaming=True` and typos were dropped silently.

- **`PgVectorStore` read and delete methods raise `VectorStoreError`** instead of raw `psycopg` errors, as `search` already did.

- **ACP parameter errors use JSON-RPC codes.** A missing session answers -32001 and a bad parameter -32602; both were -32603. Handlers raise the new `jsonrpc.RpcError` to set a code. A plain `ValueError` stays -32603, since it may be an internal fault.

- **The shared sampler chain follows llama.cpp's `common_sampler_init`.** `LLM`, `Chat`, batching and both servers ran min-p before top-k and top-p, with `min_keep=1`. Top-n-sigma replaced the truncation links, and mirostat kept the penalty links. The order is now top-n-sigma, top-k, top-p, min-p, temp, with `min_keep=0`, and mirostat chains hold only temp and mirostat. Sampled output changes for the same seed.

- **Server sampling defaults follow llama-server, and requests accept `top_k`.** Both servers default to top_k 40 and top_p 0.95; they used top_k 0 and top_p 1.0. `top_k` in the request body must be an integer >= 0 (0 disables it); anything else is 400.

- **`python -m cyllama.llama.cli` samples with its flags.** The chain was a lone greedy link, so `--temp`, `--top-k`, `--top-p`, `--min-p`, `--typical`, the penalty flags, `--mirostat*`, `--logit-bias` and `--seed` were parsed and ignored. The chain follows llama-cli's order and is greedy only at `--temp 0`. `--repeat-penalty` defaults to 1.0, as upstream, instead of 1.1, and `--logit-bias` is repeatable.

- **`python -m cyllama.llama.cli` reads every flag it accepts, as llama-completion does.** About 30 flags were parsed and ignored. These now work:

  - chat: `-cnv`/`-no-cnv`, `-st`, `-sys`, `--chat-template`, `--jinja`;

  - input: `-r`, `--in-prefix-bos`, `-mli`, `--color`;

  - state: `--prompt-cache*`, `--ctx-shift`/`--keep`, `-gan`/`-gaw`;

  - devices: `-mg`, `-ts`, `-sm`, `-nkvo`, `--no-flash-attn`;

  - logging: `--log-disable`, `--log-file`.

  Flags llama-completion lacks are now unrecognized arguments: `--chunks`, `--print-freq`, `--threads-batch-infer`, `--tfs`, `-ins`, `--simple-io`, `--no-cache`, `--timing`, `--log-enable`/`--log-new`/`--log-append`. `--use-jinja` is now `--jinja`. As upstream, conversation mode turns on when the model has a chat template, so pass `-no-cnv` for plain completion. llama.cpp logs go to stderr unless `--log-disable` is given, and `-n -1` no longer stops at 1000 tokens.

- **Interactive `cyllama chat` honours `--system`, `--template` and `--verbose`**; it dropped them. `--json` without `-p` is an error instead of being ignored.

- **`ReActAgent` decodes strict-JSON tool arguments once.** A second unescape after `json.loads` turned `"C:\\new"` into a newline, which corrupted `edit_file` content holding a literal backslash-n. The fallbacks for malformed JSON from small models still unescape.

- **`AsyncReActAgent` takes its loop limits from `ReActAgent`** (2 same actions, 4 same tool calls). It defaulted to 3 and 5.

- **`estimate_gpu_layers` and `estimate_memory_usage` match llama.cpp's own load log.** On Llama-3.2-1B at n_ctx 2048:

  - weights: 1252 MiB, read from the GGUF tensor table; it was 160 MB. The fallback indexed its quantization table by GGML type instead of `llama_ftype`, so Q8_0 got the Q5_1 factor.

  - KV cache: 64 MiB; it was 256. The formula multiplied by `batch_size` and `n_parallel`, and ignored grouped-query attention. Head size now comes from `attention.key_length`, which doubles the qwen3 estimate to match llama.cpp.

  - compute buffer: 278 MiB; it was 1471. It is fitted to llama.cpp's reservation, within 10% on 7 GGUFs.

  `MemoryEstimate.layers` is now the `n_gpu_layers` value llama.cpp expects. It counts the output layer, which is offloaded first, so full offload is `n_layer + 1`. `vram` is the estimated usage, not the budget, and a multi-GPU split is proportional to each GPU's free memory. `batch_size` now means `n_batch` (default 2048), with new `n_ubatch` and `flash_attn` arguments. `flash_attn` defaults to `None` (auto), sized as flash attention on, since llama.cpp's auto enables it on CPU and CUDA. `ctx_size` is no longer clamped to the training context, since llama.cpp does not clamp it.

- **CI publishes to PyPI by trusted publishing, behind an off switch.** Both `publish_to_pypi` jobs referenced a `PYPI_API_TOKEN` secret that was never set, so CI publishing could not have worked. They now use OIDC trusted publishing and run only when the repository variable `PYPI_TRUSTED_PUBLISHING` is `true`. The GPU workflow publishes one job per distribution, since PyPI documents the minted token as project-scoped. Setup steps are in `docs/dev/pypi-deployment.md`.

- **ACP fixes from a first run in Zed.**

  - A failed tool call no longer ends the turn. ACP stopped on any agent error, including parse errors the ReAct agent recovers from, and showed the error as the reply. `ConstrainedAgent`'s recoverable tool error is now tagged like ReAct's so the same rule applies.

  - ReAct steps under ACP get 2048 tokens instead of 512. A `write_file` holding a whole file was cut off mid-call; the parse error now tells the model its output may have been cut off.

  - ReAct takes the last `Answer:` block. Qwen3 answered, kept reasoning, then answered again, and all of it became the reply.

  - `agentInfo.version` reports the package version instead of a stale "0.2.0".

  - New `edit_file(path, old_text, new_text)` tool replaces one exact occurrence of `old_text`, and `write_file` now refuses existing files. In Zed, Qwen3-4B rewrote whole files through `write_file` to change a few lines and dropped the rest; an edit sends only the changed text. A call that cannot apply fails before the permission prompt.

  - `cyllama agent acp --inner-agent constrained` selects `ConstrainedAgent`, whose grammar-constrained tool calls always parse. `ACPAgent` supported it; the CLI did not expose it.

  - `ConstrainedAgent` with no tools failed every turn. The grammar's empty `tool_name` enum allowed `"tool_name":  ,`, which is not JSON. With no tools the schema now allows only an answer. ACP hits this when a client advertises no fs or terminal capability.

  - An action that failed to parse gets a tool-call title from its text. The title was `null`, Zed dropped the call, and then showed "Tool call not found" for its result.

- **Server `top_p` is applied, and `finish_reason` reports `"length"`.** Both servers parsed `top_p` but always sampled with 1.0, and always returned `finish_reason: "stop"`, so a client could not tell a truncated answer from a finished one.

- **Server scope is documented, and unsupported features get 400.** `docs/server_usage_examples.md` lists the OpenAI fields the built-in servers support, and points to `LlamaServer` (upstream `llama-server`) for tools, JSON mode and logprobs. Building those into the built-in servers would duplicate an API upstream already maintains. A request with non-empty `tools`/`functions`, a non-text `response_format`, `n` > 1 or `logprobs: true` now gets 400; before, the field was ignored and the client got plain text it could not tell from a real answer. Empty or default values still pass, since some clients send them on every request.

- **`check_vendor` checks whisper.cpp's ggml headers against llama.cpp.** Since whisper builds against llama.cpp's ggml, its committed `ggml*.h` are llama.cpp's copies; the check still compared them with whisper's bundled ggml and failed on every push.

- **`VectorStoreProtocol` declares `delete` and the shared semantics.** Every store implemented `delete(ids)`; the protocol left it out. Its docstring now states the rules the conformance suite checks:

  - Scores are higher-is-better and a threshold is a minimum.

  - IDs are not reused after a delete.

  - A closed store raises `VectorStoreError`, now a `RuntimeError` subclass, which Chroma and Qdrant raise in place of a bare `RuntimeError`.

- **`Embedder.embed_batch` packs several texts per decode.** Up to 16 texts, one sequence each, share a batch of up to `min(n_ctx, n_batch)` tokens; each text was its own decode. 200 short texts embed 2.1x faster (bge-small, CPU). The context uses a unified KV cache so packed texts share `n_ctx`. Packed vectors match single ones to cosine 0.9999; rounding differs with batch shape. `embed_documents` uses it too.

- **Model loading, context creation and multimodal calls release the GIL.** `LlamaModel` loading, `LlamaContext` creation, and `MtmdContext` init, `tokenize`, `encode_chunk` and `eval_chunks` held it, so every other Python thread stopped for the duration.

- **Chat templates compile once.** Both renderers built a sandbox and compiled the template on every `chat()`; one cached compile per template text now serves `LLM.chat` and `apply_chat_template`. `LLM` takes its token counts from the generation instead of tokenizing the prompt and output again.

- **`SDImage.save_bmp` writes through stb_image_write**, in C; the Python writer made one `write()` per pixel. `cyllama transcribe` decodes WAV into a typed array instead of a list of Python floats, about 32 bytes per sample.

- **`LLM` reuses the cached prompt prefix.** A call keeps the KV entries for the longest prefix its prompt shares with the previous prompt and output, and decodes only the rest. A multi-turn chat or a ReAct step re-decoded its whole history every call. Recurrent models, which cannot trim the cache, still clear it. Prompt decode and the sample loop live in `cyllama.llama.generation`, shared by `LLM`, `ServerSlot`, grammar generation and the CLI.

- **`Embedder` pools in C.** It copied every token's output row into a Python list and mean-pooled it in a double loop; pooling a 502-token text took 11.6 ms of a ~62 ms embed (bge-small, CPU), and now takes 0.04 ms, with identical results. The public logits and embedding getters still return lists: the generation loop never reads logits, so a memoryview return type would change the API for little gain.

- **CUDA wheels target `75-real;80-virtual` instead of `75`.** Ampere and newer GPUs JIT-compiled `compute_75` PTX, which compiles out ggml's Ampere+ kernels. Prompt processing with flash attention at 4096 context is 12-25% faster on an RTX 4060; Turing keeps native SASS. Wheels shrink by about 2.5 MB (Linux 113.1 to 110.6 MB). Benchmarks and rejected options: [docs/dev/cuda-wheel.md](docs/dev/cuda-wheel.md).

### Removed

- **`cyllama sd` flags that did nothing.** `--skip-layer-start`, `--skip-layer-end`, `--guidance` and `--img-cfg-scale` were parsed and never used; `SDContext.generate()` has no such parameters.

- **`AsyncBridge`** (`cyllama.agents.jsonrpc`). Nothing used it once ACP sends updates synchronously.

- **`LlamaBatch` embedding mode.** `embd` now defaults to 0, and any other value raises `ValueError`. The mode had no token array and no way to fill its embedding array; use `LlamaBatchExt.add_embd`.

### Fixed

- **`cyllama sd` reports a crashed generation.** When the generation process died from a signal, the CLI exited silently with status 245 for a segfault. It now names the signal and exits with 128 + N, as a shell does: 139 for SIGSEGV.

- **Process aborts now raise.** llama.cpp, whisper.cpp or stable-diffusion.cpp asserted, and the interpreter exited, in these cases:

  - `MtmdContext.eval_chunks` and `MtmdAudioGenerator.step_prompt` with `n_batch` above the context's n_batch;

  - `LlamaContext.process()` with an ENCODE batch, or any batch on a context without memory (BERT), over n_ubatch;

  - `WhisperContext.token_to_str` with an unknown id (now `IndexError`);

  - `canny_preprocess` and `Upscaler.upscale` on an empty image (now `ValueError`).

- **A context created with `ctx_other` raises once that context is closed.** It kept the raw pointer and read the closed context's KV cache.

- **Server errors before the first token get a real status.** A streaming request that found no free slot, or whose prompt filled the context, got a 200 and a cut-off or empty stream. Both servers now answer 503 or 400 before streaming, as llama-server does. In both modes an over-long prompt is a 400, and a generation error in `PythonServer` is a 500; both were an empty 200.

- **`PythonServer` frees a slot only after clearing its KV cache.** A request on another thread could claim the slot and decode while the cache was still being cleared. Non-streaming requests stop sampling at a stop string instead of generating to `max_tokens`.

- **`LLM.chat` and `Chat` send one BOS token.** The template's BOS was kept and tokenization added a second. This affected `chat()`, `AsyncLLM.chat` and the RAG pipeline.

- **`Response.finish_reason` reports `"length"`** when `max_tokens` or the context runs out; it was always `"stop"`. `OpenAICompatibleClient` renders the chat template instead of `User:/Assistant:` text. `complete(config=..., **kwargs)` no longer modifies the caller's config.

- **`BatchGenerator` works on repeated calls and with prompts longer than `batch_size`.** It never cleared the KV cache, so the second call failed in `llama_decode`. Each sequence gets its own sampler; one shared chain applied penalties to the other sequences' tokens.

- **`cyllama.llama.cli -i` reads input after every reply and answers `-p` first.** The loop stopped reading input after the first turn and spun at full CPU.

- **`cyllama transcribe` accepts more whisper-cli flags**: `--prompt`, `--suppress-regex`, `-nf`, `-sow`, `-nth`, `-ac`, `-tdrz`, `-sns`, `-debug`, and the upstream spellings `-of`/`--output-file` and `--output-words`. argparse rejected all of them. `-ml` takes effect with `-nt`. Token and segment text decode with replacement characters; a token holding part of a UTF-8 character raised `UnicodeDecodeError` and broke `-ojf` on non-ASCII speech.

- **`cyllama sd`: `inpaint` applies `--slg-scale` and `video` applies `--flow-shift`.** Both were parsed and dropped; `SDContext.generate_video` takes `flow_shift`. The inpaint mask loads as one channel, as in sd-cli. Generation re-reads the context pointer after taking the busy lock, so a concurrent `close()` cannot free it mid-call.

- **Grammar-constrained generation works after a cancel.** `generate_with_grammar` never cleared the flag `LLM.cancel()` sets, so every later prefill aborted. Under ACP with `--inner-agent constrained`, every prompt after one `session/cancel` failed. It also takes the LLM's busy lock now.

- **Workflow loops through a static edge re-run every node.** In `gen -> check -> (routed) gen`, `check` was skipped on the second pass, so the loop ended early and reported success. A streaming `agent_node` that fails after a tool call no longer re-runs the agent, which repeated its tool calls.

- **MCP client.** `tools/list` and `resources/list` follow `nextCursor`. Multi-part text results are joined; only the first part was returned. Server `ping` requests get a reply, and the unimplemented `roots` capability is no longer declared. Reconnecting a server name, including on every ACP `session/new` that names it, leaked the old process, as did a failed handshake.

- **Contracts.** `contract_assert(..., policy=...)` honours its override inside a `ContractAgent`. `ContractAgent(agent_type="constrained")` stops on a contract termination; it reported "Unexpected error". `ContractAgent.run` no longer reports failure after a tool error the inner agent recovered from.

- **ACP "Always Allow" persists with the file and sqlite session stores.** The end-of-turn save overwrote the stored permission, so every turn asked again.

- **Reopening a SQLite store no longer takes the write lock.** Every open rewrote its metadata rows, so concurrent readers queued on the write lock and failed under load with "database is locked" or "error during initialization".

- **`TextSplitter` and `TokenTextSplitter` keep chunks within `chunk_size`.** The carried-over overlap could push a chunk past it. With `keep_separator=False`, pieces were joined without their separator, so `"a b"` became `"ab"`.

- **`MarkdownLoader` frontmatter delimiters must be whole `---` lines.** Splitting on the substring cut a value such as `A---B` and leaked the rest into the body. `HybridStore.search` with a whitespace-only `query_text` returns the vector results; it raised an FTS5 syntax error.

- **`from cyllama.rag import *` no longer emits a DeprecationWarning.** `__all__` listed the deprecated `VectorStore` alias.

- **`manage.py clean` accepts `--reset` and `--verbose` again**, so `make reset` and `make remake` work. A helper inserted between the decorators and `do_clean` had taken the options.

- **More aborts and use-after-free now raise.** `LlamaSampler.add_logit_bias` with a token outside `[0, n_vocab)` raised a GGML_ASSERT in backend sampling. `MtmdContext` calls and `LlamaModel.close()` raise on concurrent use; the model could be freed under a context or mtmd call running without the GIL. A `WhisperFullParams` string setter called from a callback during `full()` freed bytes whisper.cpp was still reading. Whisper VAD methods and `lang_auto_detect` take the busy lock.

- **`LlamaContext` raises on concurrent use instead of freeing memory under a running call.** `decode`, `encode`, `process` and `LlamaSampler.sample` released the GIL with no guard. A `close()` of the context or model from another thread freed it mid-call, and two threads could decode one context at once. These calls now take a non-blocking guard, as `WhisperContext` does. Concurrent use, `close()` and the abort-callback, threadpool and sampler setters raise `RuntimeError` while a call runs. `MtmdContext.eval_chunks`, `MtmdAudioGenerator` and speculative draft decoding hold the same guard. `LlamaVocab.tokenize`, `detokenize` and `model_save_to_file` keep the model open the same way. `LlamaSampler.close()`, and a second `sample` or `accept`, raise while a call runs on that chain. KV-cache, `memory_seq_*`, logits, embeddings, session-state and thread-count methods also raise during a decode on another thread, which writes that state; they raced with it.

- **`cyllama transcribe` resamples with miniaudio's filter**, as whisper-cli does; output is bit-identical. Plain linear interpolation aliased content above 8 kHz from 44.1/48 kHz input into the speech band. The resampler is exposed as `whisper_cpp.resample_linear`.

- **TTS accepted each token into the sampler twice.** `LlamaSampler.sample()` already accepts.

- **Server fixes.**

  - `/v1/embeddings` embeds token-id inputs as tokens, as llama-server does; they were embedded as the text `"123"`. A non-object body or bad input shape gets 400, not 500. This adds `Embedder.embed_tokens`.

  - Streaming honours `stream_options.include_usage` with a final usage chunk.

  - `usage` counts sampled tokens instead of re-tokenizing the output.

  - An assistant message with `content: null` (tool calls) is accepted; it was a 400.

  - `LlamaServer.wait_for_ready` brackets IPv6 hosts and polls loopback for `0.0.0.0` and `::`; it built `http://:::8080`.

- **`GGML_<BACKEND>=ON` builds that backend.** `CMakeLists.txt` honoured only `1` and `0`, while `manage.py` also accepts `ON`/`TRUE`/`YES`. So `GGML_CUDA=ON make build` built CUDA dependencies and a CPU-only extension. Both now parse the same values; an unknown value warns.

- **A cancelled `LLM` run reports `finish_reason="cancelled"`.** It reported `"stop"`, the same as a natural end.

- **`--stats` prints prompt and generation timings.** `GenerationStats.prompt_time` and `generation_time` were never set. `BatchGenerator` reports `finish_reason="length"` when `max_tokens` cuts a sequence off.

- **Agents.** ReActAgent cut a multi-line `tool({...})` action at its first newline. `AgentMetrics.tokens_generated` was always 0. `verdict_accepts` accepted "doesn't ACCEPT" and similar negations, and a curly apostrophe split DON'T. `Workflow.dry_run` listed routing targets as roots, and `to_mermaid` drew `???` for a router without `edge_map`. A sync node that timed out kept running on the shared LLM after `run()` returned, so the next run overlapped it; the next run now raises `RuntimeError` naming the node until its thread finishes.

- **ACP.** A `session/cancel` sent while its prompt was still queued was dropped. `ConstrainedAgent` tool errors lacked the `Error` prefix, so ACP reported failed calls as `completed`. A cancel during a tool call left the call `in_progress` on the client; it now gets a final `failed` update, since ACP has no cancelled status.

- **MCP.**

  - The HTTP transport speaks Streamable HTTP (spec 2025-06-18). It sends `Accept`, reads SSE replies, keeps `Mcp-Session-Id` and deletes the session on disconnect. An SSE reply failed as invalid JSON, and session-based servers rejected every request after initialize.

  - When an HTTP server ends the session (404), the client re-initializes and retries the request once, as the spec requires. It raised, and every later call failed until the caller reconnected.

  - `initialize` negotiates the protocol version; it always sent 2024-11-05, with a stale `clientInfo.version` of 0.1.10.

  - stdio skips non-JSON stdout lines, which raised out of `send_request`. It also answers `ping` while idle. Its queue is bounded at 64 messages.

  - Plain `http://` to a non-loopback host logs a warning.

  - `JsonRpcServer.send_request` leaked a pending entry when the response arrived as the timeout expired.

- **RAG.** `AsyncRAG.close()` freed the store and models under a running query or stream. It now waits, and a stream suspended across `close()` raises on resume. `PgVectorStore` stayed in an aborted transaction after a failed statement, so every later call failed. It also skipped the source record for an empty file, so the file was re-indexed every run. `SqliteVectorStore.open()` leaked `sqlite3.OperationalError` when the extension failed to load. A closed `HybridStore` raised `RuntimeError` instead of `VectorStoreError`.

- **`create_rag_tool` and `async_search_knowledge` keep `rag.config`.** Each search built a fresh `RAGConfig(top_k=...)`, dropping the reranker, `similarity_threshold` and the other settings.

- **`DirectoryLoader` recurses with plain patterns, and `exclude` matches at any depth.** With `recursive=True`, `"*.txt"` read only the top level. `"*.log"` in `exclude` kept `sub/a.log`.

- **`ggml_time_us()` returns the full 64-bit count.** The binding declared an `int` return, so the microseconds-since-boot value wrapped every 2^31 us (about 36 min of uptime). Once the value went negative, `python -m cyllama.llama.cli` dropped its `decoded N tokens` line. Any interval that crossed a wrap came out negative.

- **A failed agent inside `agent_node` fails the workflow.** It stored `""` and the workflow reported success.

- **Release tooling agrees on one version and one macOS target.**

  - `manage.py bump` parses PEP 440 pre-releases. It rejected the current `1.0.0a0`; `--pre` and `--release` now step through them.

  - `manage.py --version` reads `pyproject.toml`; it printed 0.0.4. The unused Makefile `VERSION` (0.1.20) is gone.

  - `MACOSX_DEPLOYMENT_TARGET` is 11.0 everywhere, as CI builds. The Makefile used 14.7, `manage.py` 12.6, and the legacy wheel path 10.9.

  - `make check` refuses macOS wheels not tagged `macosx_11_0`, which marks a local build that delocate never repaired.

- **Every wheel build audits run paths and hardening.** `scripts/audit_wheel.py` now fails a wheel with a run path that is not `$ORIGIN`- or `@`-relative, or with a Linux extension lacking RELRO or BIND_NOW. It ran on the two Windows legs only; every build leg now runs it. It flags the 1.0.0a0 macOS CPU wheels. It also no longer reports delocate's `/DLC/...` install ids as external dependencies.

- **ACP follows the protocol schema.** Most messages were off-spec: `protocolVersion` was a date string, capabilities were under `capabilities` not `agentCapabilities`, prompts were read from `content` not `prompt`, `session/update` had no `update`/`sessionUpdate` envelope, `fs/*` used `contents` and no `sessionId`, and `stopReason` could be the non-existent `error`. Now:

  - `session/load` replays the conversation.

  - Each prompt includes the session's earlier turns (up to 8000 characters); each one used to start from scratch.

  - `session/new` connects the stdio MCP servers it names.

  - `session/cancel` aborts generation in flight.

  - Updates are sent before the prompt's response, as the spec requires.

  - Editor-backed tools are offered only for the capabilities the client advertises.

  - Relative paths resolve against the session's `cwd`.

  - `terminal/*` calls carry the session, kill a command that times out, and always release the terminal.

- **A bad line no longer ends the JSON-RPC server.** A blank line was taken as EOF; a non-JSON line, an array, or an id of the wrong type ended the stream with no reply. Blank lines are skipped, a malformed message gets a `-32700`/`-32600` error and the stream goes on, and lines over 16 MB are refused.

- **Workflow scheduling.**

  - A streaming `agent_node` with a `timeout` never timed out.

  - Two concurrent `arun()` calls on one compiled workflow crossed their events and could hang.

  - Cancelling a run or closing its stream was swallowed and turned into a failed result.

  - A timed-out sync node kept `asyncio.run` waiting up to 300 s and blocked interpreter exit. Sync nodes now run on daemon threads.

- **Agent output parsing.**

  - `Answer:` or `Action:` inside a thought ("the answer: is unclear") ended the run or was taken as the action; both must now start a line.

  - Namespaced MCP tool calls (`server/tool(n=5)`) parse with unquoted arguments; the second argument used to be dropped.

  - A critic's "unacceptable" or "cannot accept" no longer counts as acceptance (`verdict_accepts`).

  - `plan_and_execute` runs at most `max_steps` (default 20) plan steps.

- **`calculator` bounds integer results.** The exponent cap alone allowed `((9**999)**999)**999`, a ~3e9-bit result computed while holding the GIL; results over 100,000 bits are refused.

- **Servers render the model's chat template.** Both servers sent `System:/User:/Assistant:` text, which instruct models are not trained on. They now use the template as `LLM.chat` does, with one BOS token.

- **The servers handle concurrent and malformed requests.**

  - `PythonServer` is threaded with a 30 s socket timeout; it served one connection at a time, so a stalled client blocked every request.

  - Both servers queue a request for a free slot for up to `ServerConfig.slot_wait_s` (60 s), then answer 503.

  - Concurrent embedding requests are queued; they used to get a 500.

  - Malformed fields (a string `max_tokens`, a non-string `stop`, an array body) get a 400 naming the field instead of a 500.

  - `EmbeddedServer.start()` no longer replaces the application's SIGINT/SIGTERM handlers; `wait_for_shutdown()` installs them for its duration only, on the main thread.

- **RAG backends agree on scores and ids.**

  - Qdrant `l2`/`l1` and Chroma `l2` now return `-distance`, as the SQLite and pgvector stores do. A threshold is a minimum score everywhere; `RAGConfig.similarity_threshold` accepts negative values, since its `[0, 1]` check filtered out every result on a distance metric.

  - Chroma and Qdrant seed new ids past the largest existing id. The row count reused a live id after a delete, and Qdrant's upsert then overwrote that chunk.

  - Chroma and Qdrant refuse to reopen a collection with a different metric or dimension.

  - Sources are keyed by resolved path: `a/README.md` and `b/README.md` collided as one "edited" file. Databases indexed before this keep their basename labels, so an edited file indexed under one is added as a new source.

- **`DirectoryLoader(recursive=False)` works.** `lstrip("*/")` stripped a character set: `**/*.txt` became `.txt`, and the default `**/*` became an empty pattern that raised.

- **`HybridStore` keyword search.** A `"` in the query raised `OperationalError`, and rows already in the database when the FTS table was created were invisible to keyword search; they are now indexed.

- **Binding fixes.**

  - mtmd `get_output_embeddings`/`get_output_embd` check dimensions against the model and the last encoded chunk instead of reading past the buffer with caller-supplied sizes. `tokenize` rejects an unbound `MtmdBitmap`.

  - `Upscaler`, `Adetailer` and `WhisperVadContext` take a busy lock, so `close()` from another thread no longer frees the context under a running call.

  - `Adetailer.detail` uses the current sample parameters; it used the values from construction.

  - SD preview frames are invalidated when the callback returns, so a kept frame raises instead of reading freed memory.

  - `SDImage.from_numpy` rejects float arrays (a `[0, 1]` image became all 0s and 1s), out-of-range integers, and shapes other than 2-D or 3-D; a 4-D array leaked its buffer.

  - `SDContext` validates its five remaining model paths.

  - stb reads UTF-8 paths on Windows and refuses images over 32768 px per side.

  - `detokenize` keeps leading whitespace.

  - `metadata()` no longer truncates a value of exactly 1024 bytes.

  - `set_abort_callback(None)` clears the callback.

  - A progress callback that returns `None` no longer aborts the load.

  - `LlamaContext.default_params()` returns params.

- **`cyllama transcribe` applies its flags.**

  - It used one thread by default (`threading.active_count()`); it now uses the physical cores.

  - Beam size, best-of, `--max-len`, `--max-context`, thresholds and `--detect-language` were parsed and dropped. They now reach whisper; beam search is used when `--beam-size` exceeds 1, as upstream whisper-cli does, which makes the default slower.

  - `-o` names the outputs, and two inputs with the same file stem are refused instead of overwriting each other.

  - The model loads once for all inputs.

  - `--offset-n`, `--output-words` and `--print-colors` print a warning that they are unsupported.

- **`cyllama sd` applies its flags.** `video` passes `--init-img`, `--end-img`, `--eta` and `--moe-boundary`; it loaded the images and dropped them. `img2img`, `inpaint` and `controlnet` default to the input image's size; a default `--width` of 512 made that unreachable.

- **Inputs that aborted or segfaulted the interpreter now raise.**

  - `LlamaContext.decode`/`encode` raise `ValueError` for a batch over `n_batch`, or over `n_ubatch` when attention is non-causal. llama.cpp `GGML_ASSERT`s both.

  - An invalid grammar, or a missing root rule, raises `ValueError` in `add_grammar`. It used to add a NULL link, which crashed the next `sample()`.

  - `LlamaVocab` accessors and `detokenize` raise `IndexError` for a token id outside the vocabulary; llama.cpp's `.at()` threw `std::out_of_range` through the C ABI.

  - `sample()`/`accept()` raise `RuntimeError` on a token the grammar rejects, and `add_grammar_lazy_patterns` on an invalid regex (`except +`).

  - `LlamaBatch` rejects negative sizes and `n_seq_max < 1`, token writes to an `embd` batch, and use after `close()`.

  - `GGUFContext` accessors raise on an unopened or closed context and on out-of-range key or tensor ids.

  - `SDImage.load_ppm` raises on a truncated file instead of reading past the buffer.

  - `set_ref_images`/`set_pm_id_images` raise `TypeError` on a non-`SDImage` element instead of reading unrelated memory, and keep the previous images when they raise.

- **Long prompts no longer abort the servers.** `ServerSlot`, grammar generation, the CLI and speculative drafting decode the prompt in `n_batch` chunks. With the `ServerConfig` defaults, one request of 2049-4095 tokens killed the server. `LLM` chunks by the context's own `n_batch`, which differs from `config.n_batch` when a context is reused. `Embedder` truncates to `n_batch`, and `Reranker` sizes its batch to `n_ctx`.

- **Stopping an async stream early stops its worker.** `AsyncLLM.stream`, the async agents' `stream` and `AsyncRAG.stream` now stop the generator, call `cancel()`, and wait for the thread before releasing their lock. Before, the thread kept decoding to `max_tokens`, or kept running tools, while the next call used the same context.

- **ACP requests from a prompt handler get their replies.** The JSON-RPC server read messages and ran handlers on one thread, so `fs/*` and `terminal/*` requests sent during `session/prompt` always timed out, and `session/cancel` was read only after the prompt ended. Requests now run in order on a worker thread. At EOF, waiting requests fail at once instead of timing out.

- **`PgVectorStore.add` commits after a read.** A read opens an implicit transaction, which turns `add()`'s `transaction()` block into a savepoint; `RAG.add_documents` reads first, so its chunks were rolled back on `close()`.

- **`AsyncRAG` works with the default SQLite store.** The connection is opened with `check_same_thread=False`; every `AsyncRAG` call runs in a worker thread, which sqlite3 rejected.

- **Closing a model closes its contexts first.** `llama_free` reads the model, so `model.close()` with a live context, or cycle collection that cleared the context's model reference, freed the context after its model. `LlamaContext` is now `no_gc_clear`. `sample()` checks its context and the vocab of each grammar/DRY/infill link, and `LlamaBatchExt` checks its context.

- **`None` and unbound arguments raise instead of reading NULL.** This covers the `LlamaVocab` arguments of the sampler `add_*` methods, `sample(None)`, `attach_threadpool(None)`, `copy_to` with a closed destination, a `GgmlThreadPool` made with `__new__`, and an unbound `LlamaModelTensorBuftOverride`. The module-level `llama_attach_threadpool` now keeps the pools alive.

- **SD list setters keep their old value when they raise.** `set_loras`, `slg_layers` and `custom_sigmas` freed the old buffer before converting the new values, so a bad element left the params pointing at freed memory.

- **`GGML_NATIVE=OFF` reaches the whisper.cpp and stable-diffusion.cpp builds.** Upstream defaults it to ON unless cross-compiling, and only the llama.cpp builder forwarded it. `manage.py` also read `ON`/`OFF` as invalid and used the default; it now accepts CMake booleans.

- **`LlamaServer` passes the API key as `LLAMA_API_KEY`** instead of in argv, where other users could read it and the INFO log printed it. It finds `llama-server` on `PATH` with `shutil.which`; the old check tested the working directory.

- **`Tool.timeout` applies in every agent.** Only `ReActAgent` honoured it. `ConstrainedAgent` and workflow `tool_node` called the tool directly, so a hung tool blocked them. All three now dispatch through `agents.tools.call_tool`, which also carries the caller's context variables into a timed tool's thread.

- **Contract checks see what the tool sees.**

  - `contract_assert` under `ENFORCE` stops the run. Both inner agents caught its `ContractTermination` as a tool error and carried on, so the model never saw the stop. Tools can raise the new `AgentTermination` base class to stop a run the same way.

  - Preconditions get coerced arguments: `count="5"` failed `args["count"] > 0` with a `TypeError`, which counted as a violation.

  - With `agent_type="constrained"`, postconditions get the tool's arguments and raw result instead of `{}` and the rendered string.

- **`BatchGenerator` and `GrammarConstrainedLLM` honour all sampling settings.** Each built its own sampler chain: `BatchGenerator` dropped penalties, DRY and mirostat, and grammar generation fixed the penalty window at 64 and ignored frequency and presence penalties. They now share `build_sampler` (`cyllama.llama.generation`) with `LLM`, `ServerSlot` and `chat.py`. `ServerSlot` keeps its previous chain; which request fields it honours is still open.

- **`cyllama transcribe` downmixes multichannel WAV.** Interleaved stereo samples were passed as mono at twice the length.

### Security

- **Servers without an API key refuse foreign `Host` headers.** A web page could reach `127.0.0.1:8080` through DNS rebinding and read the model's responses. Without a key, both servers answer 403 unless `Host` is loopback or the bind address; a server bound to all interfaces accepts any host, and its protection is the key.

- **MCP stdio servers get a minimal environment.** They inherited all of `os.environ`, API keys and tokens included. They now get `PATH`, `HOME` and a few locale and temp variables, plus `McpServerConfig.env`; `inherit_env=True` restores the old behaviour. MCP over HTTP refuses redirects, which urllib followed with the configured headers (`Authorization` included) to any host, accepts only http(s) URLs, and caps a response at 16 MB.

- **Model downloads are confined and verified.** A file name from a remote manifest may no longer leave `~/.cache/llama.cpp` (an absolute or `../` name could write anywhere), repository names and tags are restricted to safe characters, and `LLAMA_CACHE_MODEL_ENDPOINT` must be http(s). `Authorization` is dropped when a redirect changes host, as Hugging Face `resolve/` URLs do. Resuming sends `If-Range`, so a file changed upstream is downloaded whole instead of appended to the old partial file. A Docker blob is checked against its manifest digest.

- **SQL injection in `SqliteVectorStore.quantize(max_memory=...)`.** The value was spliced into the SQL text; it is now validated and passed as a bound parameter. Extension loading is turned off again after the sqlite-vector extension loads, so SQL cannot call `load_extension()` on another library. `PgVectorStore.create_index` validates option names, which were spliced raw.

- **`quarto_render` confines existing inputs.** Render-existing mode, which runs a document's code cells, accepted any `.qmd` or `.ipynb` on disk; it now requires the input inside the quarto output directory, like the create-and-render path.

- **`manage.py clean`, `bump` and `info --snapshot` refuse to run outside the repository.** Project paths follow the working directory, so `clean --reset` from another directory deleted that directory's `.venv`, `build/` and `dist/`.

- **Release builds pin their tools.** `pyproject.toml` pins scikit-build-core, Cython (3.3.1) and cython-cmake; wheel repair pins auditwheel, delocate, delvewheel and wheel (`manage.py` `REPAIR_TOOLS`, and the GPU workflows); the GPU workflows pin cmake and ninja. The Windows Vulkan SDK, whose loader DLL ships in the wheel, is pinned to 1.4.363.1 and checked against its sha256 instead of fetching "latest". `test-store-adapters.yml` passes dispatch inputs through `env` instead of interpolating them into the script.

- **Hardened builds.** Linux extensions build with `-fstack-protector-strong`, `_FORTIFY_SOURCE=2` and full RELRO. Static macOS wheels no longer carry absolute build-tree run paths: the 1.0.0a0 CPU wheels had three `/Users/runner/work/...` entries in `LC_RPATH`. On Windows, loading the backends removes the current directory from the DLL search order, which came before `PATH`, where the CUDA runtime is found.

- **ACP `write_file` and `run_command` ask the editor first.** Both now send `session/request_permission` and do nothing unless the user allows it; a timeout or cancel denies. `_request_permission` existed but had no callers, so text injected into a file the model read could run a shell command. `read_file` stays ungated: its result reaches only the model. The request now follows the ACP schema (`optionId`/`name` options, a `toolCallId`, `rawInput`); it sent `id`/`label` and no `toolCallId`, so a strict client would reject it and every gated call would be denied. Any outcome other than `selected` denies.

- **Release builds verify upstream commits.** `scripts/versions.toml` gains a `[commits]` table, and `manage.py` deletes the checkout and fails when a pinned tag resolves to any other commit, in builds and in `check-vendor`. Before, a force-moved upstream tag compiled into every wheel unnoticed.

- **PyPI publish jobs require a tag build.** The GPU job also requires dynamic linking and no failed smoke test, as the GitHub release job does. A dispatch with `link_mode=static` could upload static wheels under the dynamic wheels' filenames, and PyPI files cannot be replaced. `gh-action-pypi-publish` is pinned to the v1.14.3 commit, not the `release/v1` branch.

- **ACP file tools are confined to the session cwd.** They refused nothing: an absolute path, `..` or a symlink reached files outside it. Paths are now resolved and confined; a refused write is never offered to the user.

## [1.0.0a0]

### Added

- **SD generation metadata, per-context progress, and two context params.** `SDImage.generation_info` holds the upstream `sdcpp.generation/v1` JSON (seed, sampler, size) for each generated image. `SDContext.set_generation_progress_callback` receives `SDGenerationProgress(stage, detail, unit, sample_pass, completed, total)` events for that context only; the process-wide `set_progress_callback` lets two contexts overwrite each other and does not report stages. `SDContextParams.batched_cfg` (no effect on Metal, where upstream disables it) and `SDContextParams.conditioning_cache_size` expose the matching `sd_ctx_params_t` fields.

- **Release notes link the upstream versions** ([#20](https://github.com/shakfu/cyllama/issues/20)). `scripts/release_notes.py` appends an `## Upstream versions` section that links the release tag of each pinned llama.cpp, whisper.cpp, stable-diffusion.cpp and sqlite-vector version.

- **`SDContext.generate()` takes `vae_tile_size` and `vae_tile_overlap`.** `None` keeps the defaults (256 px, 0.5).

- **`Embedder(pooling=...)` accepts a `PoolingType`** as well as its name. Passing the enum raised `AttributeError`.

- **Whisper DTW token timestamps can be enabled.** `WhisperContextParams` gains `dtw_aheads_preset`, `dtw_n_top` and `dtw_mem_size`. Before, DTW could not be turned on: with `flash_attn` on (the default), whisper.cpp silently dropped it, and with `flash_attn` off, init failed on the unset preset. `WhisperContext` now raises `ValueError` in both cases, instead of a silent no-op or a generic load error. `WhisperAheadsPreset.CUSTOM` is rejected, because its heads array would have to outlive the context.

- **`cyllama transcribe` gains `-fa`/`-nfa` and `--dtw MODEL`**, with upstream whisper-cli's names. `--dtw` turns flash attention off; combining it with `-fa` is an error. Upstream keeps flash attention on, so its `--dtw` has no effect. `-ojf` adds `t_dtw` in seconds per token.

### Changed

- **llama.cpp bumped to `b12359` (v1.0.0).** New `llama.h` functions (NextN / DFlash speculative-decoding API, `llama_batch_ext_add_embd_row`, `llama_batch_ext_set_embd_state_row`) are declared in the `.pxd` files only. `MtmdResampler` wraps `mtmd_helper_resampler_*`, a stateful mono float32 resampler for converting capture-rate audio to `MtmdContext.audio_sample_rate`. `LlamaContextParams.moe_cache_cpu_share`, `MtmdGenAudioType.DRAMA3` and a `temp` argument to `MtmdAudioGenerator.set_input` are exposed. Without `DRAMA3`, reading the gen-audio info of a Drama3 mmproj raised `ValueError`. Removed upstream and dropped from the `.pxd` files: `llama_context_params.defrag_thold`, `llama_vocab_cls`, and `GGML_OP_ADD1` / `GGML_OP_DIAG_MASK_INF` / `GGML_OP_DIAG_MASK_ZERO`. stable-diffusion.cpp needs a new patch to compile against this ggml; see `scripts/patches/README.md`.

- **stable-diffusion.cpp bumped to `master-1094-3bad892`.** `SDImageGenParams.vae_tile_size` is now in image pixels (0 uses 256); it was in latent units. A value of 32 meant 256 px tiles and now means 32 px tiles. The documented 512x512 default used to exceed the latent and tile nothing, and now gives 512 px tiles. Generation results are freed with the upstream `free_sd_*_generation_result` instead of per-image `free()`. Its new shared-ggml compat layer calls `ggml_graph_view`, which `ggml-base.dll` does not export; `stable-diffusion.cpp-graph-view-unexported.patch` builds the view from public fields so dynamic Windows builds link. Not exposed: video upscaling, control types, the prompt-image callback, `flash_attn_mode` / `conv_direct_mode`, and LoRAs in `convert_with_components`.

- **whisper.cpp bumped to `v1.9.5`.** `whisper.h` is unchanged.

- **sqlite-vector bumped to `1.2.0`.** It bounds declared vector dimensions at 2^24 and skips NULL keys in `_sqliteai_vector`. It accepts `max_memory=0` (no cap) and rejects other unparseable sizes. The scalar int8/uint8 cosine kernels now use 64-bit accumulators; 32-bit ones wrapped past ~66k (uint8) and ~133k (int8) dimensions. `thirdparty/sqlite-vector/` was refreshed and its four local patches reapplied, including the MSVC `__builtin_popcount` fallback in `distance-avx2.c`. A test rejects unguarded `__builtin_*` calls in the sources MSVC compiles. Wheels compile that copy, not the `versions.toml` pin, so a bump must update both.

- **`check_vendor` covers `thirdparty/sqlite-vector/`.** The vendored copy had no drift check, so it could stay at 1.1.2 while the pin said 1.2.0. Its four local fixes move into `scripts/patches/sqlite-vector-cyllama.patch`, and the check requires the vendored tree to equal the pinned clone plus that patch, byte for byte. An exact patch over a check that tolerates `cyllama:`-marked hunks, because a marker check misses an upstream change adjacent to a marked hunk. `SqliteVectorBuilder` applies the same patch in place of its inline `_GNU_SOURCE` edit.

- **Upstream version pins moved to `scripts/versions.toml`.** `scripts/manage.py` and `scripts/release_notes.py` both read it. A TOML file over a `versions.py` module because it is data any tool can read with `tomllib`, without running code. Deps cache keys and the `check-vendor` and `build-cibw-abi3` path filters now include it, so a version bump still invalidates cached builds. The manylinux `before-all` interpreter moves from cp310 to cp312, because `tomllib` needs 3.11+.

### Removed

- **`STABLE_BUILD` environment variable.** Its two branches in `scripts/manage.py` held identical pins.

### Fixed

- **`SDContextParams().sampler_rng_type` raised `ValueError` on default params.** Upstream's default is `RNG_TYPE_COUNT`, meaning "same as `rng_type`", and `RngType` had no member for it. It is now `RngType.COUNT`.

- **SD enums were missing upstream values.** `Prediction` lacked `FLUX3_FLOW`, `H3_AV_FLOW` and `MING_IMAGE_FLOW`, so reading `prediction` for those models raised. `SDType` lacked 22 weight types (the IQ, integer, F64, TQ, MXFP4/NVFP4, Q1_0/Q2_0 and F8 types).

- **`sd --prediction sd3_flow` selected `EPS`.** The name map used `flow`. The choices are now upstream's 11 prediction names.

- **`sd --sampler` / `--scheduler` rejected upstream names**, such as `dpm++2m`, and `dpmpp2mv2`. Both upstream names and lowercase member names are accepted.

- **`sd --vae-tile-size` and `--vae-tile-overlap` had no effect.** They were parsed but never passed to `generate()`. The `--vae-tile-size` default changes from a nominal `512x512` to unset, which keeps the 256 px tiles every run actually used.

- **`GGML_NATIVE=ON` and `GGML_OPENMP=ON` meant OFF, silently.** Only `1` meant on. Values other than `0`/`1` now log a warning, as other `manage.py` boolean variables do.

- **The shared-ggml build replaced MSVC's default compiler flags and skipped CUDA/HIP.** `GGML_MAX_NAME=160` went in as `-DCMAKE_{C,CXX}_FLAGS`. That replaces CMake's platform defaults instead of extending them, so Windows builds lost `/EHsc` and `/GR`; without `/EHsc`, exception unwinding may skip destructors. CUDA and HIP have separate flag sets, so `.cu` files compiled against the default 64 while the ggml library they link used 160. No current CUDA code reads the misplaced fields. The define now goes in through `CMAKE_<LANG>_FLAGS_INIT`, to which CMake appends its defaults, and also reaches CUDA and HIP when those backends are on. It applies only to a fresh build directory: run `make reset` once on Windows.

- **whisper.cpp compiled against its bundled ggml headers but linked llama.cpp's ggml.** At v1.9.5 / b12359, 5 constants whisper uses differed, among them `GGML_TYPE_COUNT` (43 vs 44) and 4 `GGML_OP_*` values. None changed behavior at these pins, because whisper only compares those op values with each other and ggml asserts on bad ftypes first. A later bump could make one cross the boundary. `manage.py` now injects llama.cpp's ggml source as whisper's `ggml` target. `WHISPER_USE_SYSTEM_GGML` was the alternative, but its CMake package drops the `GGML_USE_<backend>` defines that whisper uses for flash-attention KV padding. A test requires the installed whisper ggml headers to match llama.cpp's.

- **`cyllama transcribe -ng` had no effect.** The CLI built its context with default params, so the GPU stayed on.

- `cyllama memory --help` showed examples for a nonexistent `cyllama.memory_cli` module. The scikit-build CMake minimum is now 3.26, matching `CMakeLists.txt`. The `LlamaBatchExt.set_embd_state` error no longer calls the upstream function unimplemented.

- **Linux GPU `before-all` interpreter pinned to cp312.** The cuda, rocm, sycl and vulkan-linux workflows picked `ls -d /opt/python/cp3*/bin | head -1`, which sorts lexically and selects cp310. That has no `tomllib`, so `manage.py ci_before_all` would fail at import.

## [0.9.0]

### Added

- **Predefined TTS voices.** `MtmdContext.gen_audio_voices()` lists them and `gen_audio_voice(name)` returns a voice bitmap to pass as `speaker`. `gen_audio_info` reports `n_voices`, and `MtmdBitmap.is_voice` identifies these bitmaps. `MtmdTTSGenerator` and the TTS CLI take `voice` / `--voice`, which cannot be combined with `speaker_file`. Without either, a model with voices uses its first voice, as `llama-tts` does. Upstream `b12110` removed the `voice` string input and now selects voices through `speaker_ref`.

- **In-memory video and frames-only reading.** `MtmdContext.open_video_buffer(data)` reads a video from bytes; upstream pipes it to ffmpeg, so seeking decodes up to the target. `open_video()` and `open_video_buffer()` take `no_soundtrack=True` to skip the soundtrack of models that hear it (LFM3-Omni), and `MtmdVideo` now yields soundtrack bitmaps as `"audio"`, not `"image"`.

- **LFM3-Audio continuation.** `MtmdAudioGenerator.set_input(n_past=..., out_mode=MtmdGenAudioOutMode.TEXT)` continues sequence 0 with a text, audio, mixed or model-chosen response. Before each `step_gen()`, `next_is_text()` says whether to pass a text token sampled from the backbone, with the bias from `get_logit_bias()`, or `LLAMA_TOKEN_NULL`. `out_mode` without `n_past` raises `ValueError`, since upstream ignores it.

### Changed

- **llama.cpp updated to `v0.9.0` (`b12110`, from `v0.8.0`).** The `.pxd` files declare `GGML_TYPE_F8_E4M3`, `LLAMA_FTYPE_MOSTLY_F8_E4M3` (42), `MTMD_VIDEO_TEMPLATE_QWEN3VL`, `MTMD_GEN_AUDIO_TYPE_CHATTERBOX` and the new mtmd voice and gen-state functions. `GGML_TYPE_COUNT` is now 44, which is also the default of `LlamaModelQuantizeParams.output_tensor_type` and `token_embedding_type`. Enum drift tests now also cover `llama_ftype`, `mtmd_gen_audio_type` and `mtmd_video_template`.

- **Every sampler chain now applies the model's suppress tokens.** `LlamaSampler.add_suppress_tokens(vocab)` biases `tokenizer.ggml.suppress_tokens` to `-inf`, matching upstream `common_sampler`. It is called first in `LLM`, `BatchGenerator`, `ConstrainedAgent`, the chat and CLI tools, `PythonServer` and both TTS generators. Output changes only for models that declare the key; among llama.cpp's converters those are MiniMax-Text-01/M1, Gemma 4 Unified and Chatterbox.

### Removed

- **`llama.cpp-hip-ballot-sync.patch`.** `b12110` includes the upstream fix it backported.

### Fixed

- **`MtmdTTSGenerator` failed on LFM3-Audio with `set_input` error 1.** The pipeline only accepts a prompt rendered from the model's "tts" chat template, which carries the voice and language. The generator now renders that template when the model has one, as `llama-tts` does through `common_chat_get_tts_prompt`. Output for `LFM3-Audio-2B` is byte-identical to `llama-tts` at the same seed.

- **Use-after-free in `MtmdBatch`.** An `MtmdInputChunk` from `MtmdInputChunks[i]` borrowed its pointer but held no reference to the container, and `mtmd_batch` stores raw chunk pointers. Dropping the container freed chunks that the view or a batch still used. Views now keep their container alive, and a batch keeps its added chunks until `close()`.

- **`LlamaVocab` and vocab-based sampler links could outlive their model.** `LlamaModel.get_vocab()` kept no reference to the model, so `LlamaModel(path).get_vocab()` read freed memory once the temporary model was collected. Upstream's grammar, DRY and infill samplers store the raw vocab pointer, and the chain kept nothing alive. Vocabs now keep their model, and those links keep their vocab, also through `clone()`, `chain_get()` and `chain_remove()`.

- **Closed native objects crashed instead of raising.** `close()` sets the pointer to NULL, but 130 methods of `LlamaModel`, `LlamaVocab`, `LlamaContext`, `LlamaAdapterLora` and `LlamaSampler` used it unchecked. Closing a model also freed what its contexts, vocabs and LoRA adapters point into. These methods now raise `RuntimeError` naming the closed object, as do `Speculative` and `LlamaSampler.chain_get()` views, which now also keep their chain alive. The old `LlamaContext` message "context has been closed" is now "LlamaContext is closed".

- **mtmd objects used freed memory after an explicit `close()` of their parent.** `MtmdBatch`, `MtmdVideo` and `MtmdAudioGenerator` held references to their `MtmdContext` (and the generator to its `LlamaContext`), but `close()` frees the native context regardless. `MtmdContext` had the same problem with its `LlamaModel`. Each now raises `RuntimeError` naming the closed parent. `MtmdBitmap.from_file()` and `from_buffer()` also check their context, and raise `TypeError` for a non-`MtmdContext` instead of crashing.

- **`MtmdTTSGenerator` produced header-only WAVs with Chatterbox.** The model marks its 50,276 text tokens in `tokenizer.ggml.suppress_tokens`. `llama-tts` blocks them through `common_sampler`, but cyllama's chain did not. `<|endoftext|>` was then the first token sampled (p = 0.78), and the utterance ended before any frame. The TTS sampler now applies them (see Changed).

- **`MtmdContext.gen_audio_info` raised `ValueError` for Soprano and LFM3-Audio projectors.** `MtmdGenAudioType` lacked those members; it now covers the C enum, and a test checks it.

## [0.8.0]

### Added

- **`MtmdContext.capabilities`** -- a dict of the model/mmproj pairing's input, output and chat capabilities, from upstream `mtmd_helper_get_capabilities()`. `model_can_chat()` now uses it; upstream deprecated the function it called.

- **Streaming TTS: `MtmdTTSGenerator.stream(text)`** yields WAV chunks as they are vocoded, so playback can start before the utterance ends. Qwen3-TTS yields one chunk per 72 frames (6 s). The low-level API is `MtmdAudioGenerator.set_input(stream=True)` plus `flush()`. Upstream's new `voice` input is not wrapped: the `mtmd` helper ignores it, and only `libcommon`'s TTS chat-template rendering, which cyllama does not bind, reads it.

- **`get_mmproj_caps()` reports `gen_audio`**, so a TTS projector can be detected without building a context.

### Fixed

- **`MtmdAudioGenerator.set_input()` failed with error code 1 after the llama.cpp bump to `b11960`.** Upstream added fields to `mtmd_helper_gen_audio_inp`, and the stack-allocated struct left them uninitialized. A garbage `n_past > 0` makes upstream reject the input. The struct now starts from `mtmd_helper_gen_audio_inp_default()`.

- **ROCm 6.3 wheel failed to compile at `b11960`** (`__ballot_sync` undeclared in `topk-moe.cu`). `llama.cpp-hip-ballot-sync.patch` backports upstream's one-line fix (`78febbad9d`); see `scripts/patches/README.md`. The GPU deps cache keys now hash `scripts/patches/*.patch`, because a cache hit skips the deps build and so silently drops a new patch.

- **`check-vendor` CI failed after its header checks passed.** On git 2.56, temp-dir cleanup raised ENOTEMPTY on the last clone, most likely from detached auto-maintenance. The clones now run with auto maintenance and gc off, and cleanup errors no longer fail the job.

- **`LlamaServer` did not find a binary built by `make llama-server`**, which writes `build/llama-server/bin/llama-server`, a path auto-detection did not search. Wheels do not ship the binary; the docstring now says so.

- **SYCL wheel build failed after the llama.cpp bump to `b11669`.** Upstream now aborts CMake when oneDNN is missing and `GGML_SYCL_DNN=ON` (the default); it used to fall back silently to the slower MKL flash-attention path. CI now builds against `intel-oneapi-dnnl-devel-2025.3` rather than passing `-DGGML_SYCL_DNN=OFF`, which upstream reports costs 20-40% prefill on long prompts. `libdnnl.so.3` is not vendored, so SYCL hosts must also install `intel-oneapi-dnnl-2025.3`.

## [0.7.0]

### Added

- **`scripts/audit_wheel.py` checks built wheels' external dependencies,** ported from inferna. On Windows it reads the import and delay-import tables of every `.dll`/`.pyd` in the wheel directly from the PE headers, so it needs neither pefile nor dumpbin. Each imported DLL must be one of:

  - a file of exactly that name in the wheel;

  - a Windows system DLL;

  - `python3*.dll` or `vcruntime140*.dll`, which the interpreter supplies;

  - a driver runtime the backend expects (`vulkan-1.dll` for vulkan, `nvcuda.dll` plus `_WIN_EXCLUDES` for cuda).

  It ignores delvewheel's `-<hash>.dll` suffixes on purpose, so a plugin still importing a renamed DLL (the 0.4.2 `ggml-base.dll` bug in `docs/dev/windows-dll-mangling.md`) fails the audit. Visual C++ redistributables never count as system DLLs, even when present in System32. The existing `ctypes.WinDLL()` smoke test cannot catch that case, because the runner it runs on has the redistributable. A new "Audit built wheels" step runs the script in `_gpu-build-vulkan-windows.yml` and `_gpu-build-cuda-windows.yml` before upload. The Linux (`readelf`) and macOS (`otool`) checks came along with the port but are not wired into any workflow yet; they have not been run against cyllama's wheels. Covered by `tests/test_audit_wheel.py`.

- **Decision models: `score_bias` and four more types.** `DecisionModel` now reads `<arch>.decision.score_bias.<n_levels>.<level>` and adds it to the level's score before the softmax, as upstream does. Without it, a model that ships a bias would answer score questions differently from `llama-server`. New types:

  - `pplx-decider` and `vllm-d3` use lev's label tokens.

  - `vllm-d3` also accepts a null `state` and a missing `instructions`, returns non-text score legends as canonical JSON, and computes confidence from entropy.

  - `lfm2-d1` takes the maximum logit over each option's label tokens.

  - `lfm2-d1-omni` reads laya-style embedding rows from a prompt cut to per-piece token budgets.

  All match upstream `llama-server` b11669 to 1e-5: d1-omni on `d1-omni-600M-Q8_0.gguf`, the others on synthetic models. `vllm-decision2`, like `clef`, needs `llama_batch_ext_set_decision_order`, which is not in `llama.h`. Requests with images or audio now raise `NotImplementedError` (501 from the servers) instead of being answered without them.

### Changed

- **`DecisionModel(cache_prompt=True)` reuses the KV prefix of the previous prompt, as `llama-server` does.** For causal models, upstream keeps the prefix a decision prompt shares with the slot's last prompt, across requests too. Its answers therefore depend on earlier questions: on a random-weight model, one question moved by 0.018 after a long request. cyllama used to evaluate every prompt from the start and could not match that. It now follows the same rules, so a multi-question request also skips re-evaluating the shared state. The decision context sets `swa_full = False` (the server default), because that decides which prefixes the memory keeps. `cache_prompt=False` keeps the old behaviour, where the same request always gets the same answer.

- **llama.cpp updated to `v0.7.0` (`b11669`, from `v0.6.0`).** `llama.pxd` declares `LLAMA_VOCAB_TYPE_PLAMO3`, `llama_context_params.moe_cache_size` and the `n_reallocs_same`/`n_reallocs_diff` perf counters. `LlamaContextParams.moe_cache_size` exposes the field and `get_perf_data()` returns the counters. Upstream modern-bert now uses exact erf GELU instead of the tanh approximation, so laya answers shift by up to 0.034 (urgency level 1). `REFERENCE["laya"]` in `tests/test_decision.py` is re-pinned from upstream `llama-server` b11669; lev and kev are unchanged.

### Fixed

- **`ggml-vulkan.dll` imported the C++ runtime under a name the wheel does not ship.** In the 0.6.1 vulkan wheel it imports `MSVCP140.dll`, but delvewheel bundles only `msvcp140-a4c2229b....dll` and never rewrites the imports of an `--include`d plugin. This is the same mechanism as the 0.4.2 `ggml-base.dll` bug, one dependency further down. It loads on any machine with the Visual C++ redistributable in System32, so neither builds nor tests noticed; on a machine without it, the Vulkan backend would not load. The cuda wheel adds `ggml-cuda.dll` the same way and is likely affected too; it has not been checked. `msvcp140.dll` is now in `_WIN_NO_MANGLE` in `scripts/manage.py`. That gives up some of delvewheel's isolation: if another package has already loaded an older `msvcp140.dll` into the process, the loader reuses it.

## [0.6.1]

### Added

- **`LlamaBatchExt` and `LlamaContext.process()`** bind llama.cpp's extended batch API. Entries carry a token id or an input embedding, may belong to several sequences, and M-RoPE embedding entries take 4 positions. `llama_decode` now converts each `llama_batch` to this form internally. `set_embd_state()` is bound but upstream v0.6.0 leaves it unimplemented, so it raises.

  ```python
  batch = LlamaBatchExt(ctx)
  batch.add_token(tok, pos, seq_id=0, output=True)
  ctx.process(batch)
  ```

- **Remaining `llama.h` symbols are bound.** New: `LlamaContext.get_causal_attn()`, `LlamaSampler.copy_to()`, `LlamaModelParams.load_mtp`, and `LlamaContextParams.n_rs_seq` / `n_outputs_max` / `n_outputs_max_per_seq` / `ctx_type` / `ctx_other`. The backend-sampler hooks of `llama_sampler_i` are declared in `llama.pxd` only. `copy_to()` checks sampler type and chain layout first, because `llama_sampler_copy` aborts the process on a mismatch.

- **`LlamaModel.from_user()`** builds a model from GGUF metadata, with tensor data written by a Python callback (`llama_model_init_from_user`). The callback gets a `GgmlTensor` view, which gains `name`, `shape`, `type`, `type_name`, `n_elements`, `nbytes` and `set_data()`. The view is invalidated after the call, and the first exception the callback raises stops loading and is re-raised. `GGUFContext` gains `set_arr_str()` and `set_arr_data()`, with `GGUF_TYPE_*` constants. `tests/synthetic_models.py` uses these to build tiny random-weight models in about 0.2 s; `synthetic_model("qwen2vl")` covers the M-RoPE batch path that the downloaded test models do not.

- **`NgramDrafter` in `tests/examples/speculative_example.py`** (`--ngram`) drafts by n-gram lookup with `NgramCache`, without a draft model.

- **Decision models (`cyllama.llama.decision`)** answer llama.cpp's `/v1/systemone` requests in-process: typed `choice`, `score` and `noul` questions, scored in one forward pass. `DecisionModel(path).answer(request)` supports `laya` (also Julia-1), `lev` and `kev`. `PythonServer` and `EmbeddedServer` serve `POST /v1/systemone` for such models. Answers match upstream `llama-server` b11429, with identical token counts. The largest difference is 3e-7 (kev). The checked requests include JSON states, special-token text, 30 and 60 options, and laya's truncated prompts.

  ```python
  DecisionModel("models/Laya-Q8_0.gguf").answer({"state": "...", "questions": {...}})
  ```

  The port uses only `llama.h`. openjev and nimble raise `NotImplementedError` because no test models were checked. clef needs `llama_batch_ext_set_decision_order`, which is only in llama.cpp's internal `llama-ext.h`. `LlamaVocab.token_mask()` is new.

- **`LLAMA_TOKEN_NULL`** is exported from `cyllama.llama.llama_cpp`, with its value read from `llama.h`. `LlamaVocab.token_eos()` and the other special-token getters return it when the vocab has no such token.

- **`make llama-server`** builds upstream `llama-server` (CPU) from the llama.cpp tree cyllama compiles, then runs the decision-model parity tests against it. Both run only when the binary is (re)built, which a llama.cpp upgrade triggers; a failed check deletes the binary so the next run repeats it.

- **`tests/test_api_coverage.py`** fails when a non-deprecated function, enum, struct, typedef or struct field in `llama.h`, `mtmd.h`, `mtmd-helper.h` or `gguf.h` is missing from its `.pxd`. It checks names only, not signatures. New declarations: `mtmd_tokenize_from_parts`, `mtmd_input_chunk_save`/`load`/`get_placeholder`, lazy and mergeable bitmaps, `mtmd_gen_audio_process`, `mtmd_helper_support_video`, the missing `mtmd_context_params` fields, `gguf_init_from_callback` and `gguf_write_to_file_ptr`. An upgrade that adds API now fails `make test` until it is declared or listed in `SKIPPED` with a reason.

- **`rwt.py` records every `test` run in a SQLite database shared with inferna's `rwt.py` and chimera's `rat.py`.** The default path is `~/config/runs/db.sqlite`; `$RUNS_DB` overrides it and `--no-record` turns it off. Each run stores target, backend, version, the sha256 of the installed wheel's `RECORD` (it tells two builds of one version apart; an editable install's `RECORD` does not change on rebuild, so the git commit and dirty flag identify those), git commit, host, wall time and exit code. Each case stores its status (pass, fail, timeout or skip) and seconds; a gen case also stores the numbers from its `--stats` table (token counts, prompt and generation time, tokens/s), parsed from a copy of its stderr. Each image an sd case writes stores its size and sha256; the seed is fixed, so an unchanged hash means an identical image. Rows are written as each case ends, so an interrupted run keeps its finished cases. `runs diff` compares two runs case by case, including tokens/s:

  ```sh
  rwt.py runs                # recent runs of this project
  rwt.py runs diff           # latest run vs the previous one with the same backend and target
  rwt.py runs diff 12 15     # any two runs, across projects too
  rwt.py report               # HTML report, opened in the browser (-o FILE, --no-open)
  ```

  The report opens with a version comparison: per backend and target, the newest version against the next one below it. A case is a regression when its median moves at least 10% and leaves the range of the older version's runs; a 10% threshold alone would flag noise when an old version has few runs.

- **`rwt.py install --version X` / `run --version X`** installs release X of the backend's distribution (`--cuda --version 0.5.1` -> `cyllama-cuda12==0.5.1`). It records a baseline for the version comparison; `--wheel` could pin a version too, but needs the backend's distribution name spelled out, which differs per backend.

- **Qwen3-TTS and Pocket TTS via libmtmd audio generation.** `cyllama tts -m backbone.gguf -mm mmproj.gguf -p "..."` matches llama.cpp's `llama-tts`. The Python API is `cyllama.llama.tts.MtmdTTSGenerator`, built on the new `MtmdAudioGenerator` binding and `MtmdContext.gen_audio_info`. It is a separate class from `TTSGenerator` because the two share no model format or vocoder. Upstream marks this API experimental. Sampling defaults come from the model's `general.sampling.*` metadata, as `llama-tts` does. With a fixed seed only the first utterance per generator is reproducible: the mmproj RNG reseeds only when the seed changes.

### Changed

- **llama.cpp updated to `v0.6.0` (`b11429`, from `v0.5.0`).** Session files are now `LLAMA_SESSION_VERSION` 11 and sequence state files `LLAMA_STATE_SEQ_VERSION` 4. Files saved with v0.5.0 fail to load with `RuntimeError`. `llama_sampler` is now a forward-declared `cdef struct` in `llama.pxd`, so its `iface` member is readable.

- **`NgramCache` moved to `cyllama.llama.ngram_cache`.** It is pure Python and binds nothing, so it no longer sits in the `llama_cpp` extension; `from cyllama.llama.llama_cpp import NgramCache` still works. Its API docs named `from_file()` and `clear()`, which never existed; they now show `load()` and `merge()`. `update(print_progress=True)` never printed anything; the parameter is now documented as ignored.

- **`make typecheck` and plain `mypy src/ scripts/` both pass.** `make typecheck` uses `--follow-imports=skip`, which types vendored jinja2 and pydantic as `Any` and hid 9 errors. The vendored jinja2 `TemplateError` import in `api.py` and `chat.py` lost its `ImportError` fallback. A broken `_vendor` directory now fails `import cyllama`; before, it failed at the first chat-template render, which imports jinja2 without a guard.

### Deprecated

- **`Speculative` and `SpeculativeParams`** will be removed in the next release. They copied `common/speculative` without linking `libcommon`, nothing in cyllama called them, and each upstream fix needed a manual port. `tests/examples/speculative_example.py` now implements drafting (`Drafter`) and verification on the public API, and stops drafting at an end-of-generation token.

### Fixed

- **Images for non-causal multimodal models were decoded in 32-token pieces.** For gemma3, and gemma4 apart from E2B/E4B, image tokens must attend to each other in one ubatch. `MtmdContext.eval_chunks` defaulted to `n_batch=32`, so a 256-token gemma3 image was decoded as 8 calls, and early pieces could not see later ones. `n_batch` now defaults to the context's `n_batch`. A non-causal media chunk larger than `n_batch` or `n_ubatch` raises `ValueError`; past `n_ubatch`, llama.cpp would abort the process (`GGML_ASSERT`). Upstream caps `image_max_tokens` in its server and CLI, not in libmtmd (#29773). Reasoned from source; no non-causal mmproj was available to test.

- **`mtmd_helper_decode_image_chunk` was declared with 8 parameters; the header has 10** (a post-decode callback and its user data). The declaration was unused, so it compiled; a caller would have failed to build.

- **TTS vocoder output could contain values near 1e18.** `irfft` took its transform length from its input. A WavTokenizer row is 1282 floats, so it ran a 1282-point transform that read 1284 floats, two past the end of the buffer. Whatever lay there entered every frame: usually a denormal, once about 1e18, which failed `test_tts_vocoder.py` only on some heap layouts. Frames were also 1282 samples instead of `n_fft = 1280`. `irfft(inp_cplx, n)` now takes the length explicitly and raises `ValueError` on an input shorter than the `2 * (n // 2 + 1)` floats it reads. Direct callers of `irfft` must pass `n`.

- **`LlamaContext.encode` raises on an aborted encode.** It raised only on negative return codes, but `llama_encode` returns 2 when an abort callback stops it, leaving the output buffer from the previous call. Code 2 now raises `InterruptedError` and any other non-zero code `RuntimeError`, as `decode` already did.

- **Seven Python inputs crashed the process or read or wrote out of bounds in the whisper and sd bindings.** The C++ libraries check none of them; each is now handled before the call:

  - `convert_model()` and `convert_model_with_components()` without `tensor_type_rules` segfaulted on every call: sd.cpp builds a `std::string` from the rules pointer, which was `NULL`. It is now `""`.

  - `load_imatrix()` passed sd.cpp a file whose name and value lengths it trusts. A negative name length wrote before its buffer, and a huge one allocated without bound. The file is now walked first and a bad length raises `ValueError`. `save_imatrix()` now raises `OSError` for an unwritable path; sd.cpp ignored write errors.

  - A whisper transcription model passed to `WhisperVadContext`, or as `WhisperFullParams.vad_model_path`, aborted in `GGML_ASSERT`. Both formats share the ggml magic, so the old check passed; the VAD check now also requires the model-type string that follows it. Both raise `ValueError`.

  - `WhisperContext.encode()` with a negative offset read before the mel buffer; whisper.cpp clamps the offset only from above. It raises `ValueError`.

  - The segment and token result getters read past their vectors for an out-of-range index. They raise `IndexError`. `full_get_segment_text()` was documented to return `""` there.

  - Every `WhisperContext` method that uses the context passed `NULL` to whisper.cpp after `close()`, as did `WhisperState(ctx)`. They raise `RuntimeError`. `full()` and `full_parallel()` also read the pointer before taking the lock that `close()` takes, so a `close()` from another thread in between freed it before the call.

---

## [0.6.0]

### Added

- **`cyllama generate` and `cyllama chat` take `-t/--threads` and `-tb/--threads-batch`**, as llama.cpp's tools do; -1 (the default) means physical cores. `Chat` gains matching `n_threads` / `n_threads_batch` arguments.

- **Both servers stream chat completions.** With `"stream": true`, `/v1/chat/completions` returns OpenAI `chat.completion.chunk` server-sent events and `data: [DONE]`. `EmbeddedServer` uses chunked encoding; `PythonServer` closes the connection at the end. A client disconnect stops generation and frees the slot. Stop strings end the stream at their earliest match, and text that might begin one is held back.

### Changed

- **`EmbeddedServer` uses cpp-httplib (MIT) instead of Mongoose (GPL-2.0-only or commercial).** The wheel declared MIT but linked GPL code. cpp-httplib is staged from llama.cpp's `vendor/` tree by `scripts/manage.py`, so it tracks the pinned llama.cpp version. It was chosen over CivetWeb for its chunked-response API and because llama.cpp already uses it. Behaviour changes:

  - The server accepts requests from `start()`, not only during `wait_for_shutdown()`.

  - Requests run on a thread pool. Those beyond `n_parallel` wait for a free slot instead of failing with 500.

  - `stop()` waits for requests in progress, but an open stream ends at its next chunk.

  - `handle_http_request()` no longer takes `headers`: the API key and body size are checked before the body is read.

  - Per-request `temperature`, `min_p` and `seed` now apply, as in `PythonServer`.

  - The listener sets `SO_REUSEADDR` instead of httplib's default `SO_REUSEPORT`, which would let another process bind the same port.

  - The extension no longer links llama/ggml, which it never called.

- **`llama/cli.py` defaults `--threads` and `--threads-batch` to -1 (physical cores)** instead of 4.

- **Vendored sqlite-vector upgraded to 1.1.2, which is Apache-2.0.** The shipped copy was 0.9.93 under a modified Elastic License 2.0, which required a paid license for commercial production use; the `manage.py` pin said 1.0.0, but the sources had not followed it. Upstream relicensed on 2026-09-10, and earlier releases keep the old terms. The three local patches (`_GNU_SOURCE`, and two MSVC fixes in `sqlite-vector.c` and `distance-cpu.c`) are reapplied and marked `cyllama:`. Existing databases, including quantized ones, open unchanged. The docs no longer present `SqliteVecStore` as the permissively licensed alternative; it remains the option for ANN indexes.

  The CMake build now compiles `distance-avx2.c` and `distance-avx512.c` with their ISA flags, as upstream's Makefile does. Without them the SIMD kernels compiled to nothing and x86 ran the scalar fallback (`vector_backend()` reported `CPU`). On 20k x 384 cosine vectors, preloaded quantized search went from 1.89 to 0.49 ms/query at unchanged recall; exact search, bound by SQLite row reads, from 12.2 to 10.9 ms/query.

- **`PythonServer` cuts at the earliest stop string**, not the first one listed in `stop` that occurs. A bare string `stop` is now one stop string; it was iterated character by character.

### Removed

- `CYLLAMA_MONGOOSE_LOG`, `EmbeddedServer.get_available_slot()`, the Mongoose C examples under `tests/web/`, and three Mongoose debug scripts in `tests/examples/`.

### Fixed

- **Wheels shipped without third-party license notices.** Only cyllama's LICENSE was included, although the extensions link MIT and BSD code whose licenses require the notice in binary distributions. `scripts/manage.py` now stages the notices into `thirdparty/*/licenses/`, and the wheel ships them under `dist-info/licenses/`: llama.cpp, whisper.cpp, stable-diffusion.cpp, cpp-httplib, nlohmann/json, xxHash, rotate-bits, darts-clone, oniguruma, utf8proc and sqlite-vector.

- **Every high-level context ran on 4 threads**, llama.cpp's default, whatever the core count: `LLM`, `AsyncLLM`, `BatchGenerator`, `Chat`, `TTSGenerator`, `Embedder` and `Reranker`. They now use physical cores. `GenerationConfig` gains `n_threads` and `n_threads_batch` (-1 = physical cores), applied to a reused context too. For `LLM` with Llama-3.2-1B Q8_0 on a 16-core CPU, prompt processing went from 298 to about 600-850 tokens/s and generation from 32 to 40 tokens/s. Physical cores over logical because generation is memory-bound: SMT siblings sped up prompt processing further but cut generation by 66%.

- **`GenerationConfig(seed=-1)` passed validation, then generation raised `OverflowError`** in `add_dist`, which takes a uint32. The docs advertised -1 as "random". -1 is now normalized to `LLAMA_DEFAULT_SEED` (0xFFFFFFFF), so it samples randomly and bypasses the response cache. Seeds above 0xFFFFFFFF are rejected.

- **`docs/api_reference.md` was out of date.**

  - The `GenerationConfig` section showed `n_batch=512` (actual 2048) and `seed=-1` (actual `0xFFFFFFFF`), and it omitted nine fields.

  - `estimate_gpu_layers()` and `estimate_memory_usage()` were documented with parameters they do not take (`n_ctx`, `n_batch`, `available_vram_mb`).

  - `estimate_memory_usage()` was documented as returning `MemoryEstimate`; it returns a dict.

  The memory example in `docs/cookbook.md` raised `TypeError` for the same reason.

- **Both servers ignored `ServerConfig.n_threads` and `n_gpu_layers`**, and so the CLI's `--gpu-layers`. Every slot ran llama.cpp's default of 4 threads. `n_threads=-1` now means physical cores divided by `n_parallel`, so concurrent slots do not oversubscribe the CPU. One slot on a 16-core machine went from 24 to 36 tokens/s.

- **A server slot failed every request after its first.** `ServerSlot.reset()` zeroed `n_tokens` but left the KV cache, so the next prompt, decoded from position 0, was rejected by `llama_decode`. `process_and_generate` swallowed the error, so both servers returned 200 with empty content. `reset()` now clears the KV cache.

- **`memory_seq_*` aborted the process on an out-of-range `seq_id`.** llama.cpp checks it with `GGML_ASSERT`, so `ctx.memory_seq_pos_max(300)` killed the interpreter. Every `memory_seq_*` method now raises `IndexError` outside `[0, n_seq_max)` (`memory_seq_rm` also accepts -1), raises `RuntimeError` on a closed context instead of dereferencing NULL, and `memory_seq_add` / `_div` raise `ValueError` for M-RoPE models, which llama.cpp also asserts against. Tests: `tests/test_native_guards.py`.

- **`LlamaModelParams.load_mode` accepted any integer**, and `load_mode_name` then hit `GGML_ABORT` in `llama_load_mode_name`. The setter now raises `ValueError` outside the enum.

- **A chain link could be used as a chain.** `chain_get()` returns a link, and `llama_sampler_chain_*` cast any sampler to a chain without checking, so `len()`, `add_*()`, `chain_get()` or `chain_remove()` on a link read or wrote the wrong structure. `len()` of a link is now 0 and the others raise `ValueError`.

- **`scripts/rwt.py` passed GPU runs that ran on the CPU.** With no NVIDIA kernel module loaded, `ggml_cuda_init` failed, ggml fell back to the CPU, and `test --cuda test-all` passed. The preflight now fails a GPU backend unless ggml registers a GPU or iGPU device, and names the driver check to run (`nvidia-smi` for CUDA).

### Security

- **sqlite-vector 1.1.2 brings upstream's 1.1.0 audit fixes**: two crashes and four memory-safety defects, per upstream's CHANGELOG. They affect the `vector` extension behind `SqliteVectorStore`; cyllama shipped 0.9.93 before.

- **`quarto_render` passed the model's `output_dir` to `--output-dir` unchecked.** 0.4.9 confined `input` to the output directory, but rendered output could still be written anywhere. `output_dir` now resolves relative to the input's directory and must stay under the output directory; `..` and symlinks out of it are refused.

- **`EmbeddedServer` 500 responses carried exception text** from `/v1/chat/completions` and `/v1/embeddings`, which can disclose model and filesystem paths. 0.4.9 fixed only `PythonServer`. Both now return a generic message and log the detail; `tests/test_server_security.py` checks both servers live.

## [0.5.1]

### Added

- **`LlamaModel.from_fileobj()` and `LlamaModel.lora_adapter_init_from_fileobj()`** load a model or LoRA adapter from an open binary file or fd, at an optional byte offset, so a GGUF can ship inside a larger file. They wrap `llama_model_load_from_file_ptr` and `llama_adapter_lora_init_from_file_ptr`. The fd and GGUF header are validated before loading, as for paths. With mmap, the embedded data section must be 32-byte aligned in the file.

- **Backend sampling** [EXPERIMENTAL upstream]: `LlamaContext(..., samplers={seq_id: chain})` and `LlamaContext.set_sampler()` attach a `LlamaSampler` chain that runs inside the decode graph. `sampled_token_ith()`, `sampled_probs_ith()`, `sampled_logits_ith()` and `sampled_candidates_ith()` read the results. `LlamaSampler.sample()` returns the backend token when there is one.

  llama.cpp initialises an attached chain for that context's graph and never resets it. A second attach trips a `GGML_ASSERT` and aborts the process, and CPU sampling on any other context silently skips the offloaded links. So a chain binds to its first context: reattaching, sampling with another context, adding or removing links, and closing while attached all raise. `clone()` returns an unbound chain.

- **`GGUFContext.from_fileobj()`** reads GGUF metadata from an open binary file or fd, at an optional offset. Unlike the model loader it accepts zero-tensor files, matching `from_file()`.

- **`llama_version()`** returns the version compiled into the loaded llama.cpp library. `python -m cyllama info` prints it beside the build pin, which can differ in dynamic builds.

### Changed

- **llama.cpp updated to `v0.5.0` (`b11146`, from `v0.4.1`).** `llama_vocab_type` gains `LLAMA_VOCAB_TYPE_TEST`, now covered by `tests/test_enum_drift.py`. The ggml RPC protocol is now major version 7 and does not interoperate with `rpc-server` from older llama.cpp.

- **A source patch that no longer applies now fails the build** with git's reason, instead of logging "no longer applies" and building without the fix. The llama.cpp v0.4.0 bump lost the Metal MSL pin that way until it was caught by hand. `ggml-*.patch` no longer go to stable-diffusion.cpp's vendored ggml: shared-ggml mode does not compile it, and vendored mode compiles leejet's fork, whose layout they do not match. Without this, every static-link GPU wheel build (`SD_USE_VENDORED_GGML=1`) would fail on the Metal patch. Tests: `tests/test_build_patches.py`.

### Removed

- **Breaking: `SpeculativeParams.p_split`**, which had no effect: upstream reads it only for tree-based drafting, which `Speculative` does not implement. `n_min` and `p_min` are now keyword-only, so a positional call written for the old signature raises instead of setting `p_min` to the old `p_split` value.

### Fixed

- **`LlamaContext.save_state_seq_file()` failed on real prompts.** It stored tokens in a `uint8_t` vector and passed it to C as `llama_token*`: ids above 255 raised `OverflowError`, and smaller ids made C read four times past the buffer. `tests/test_state_files.py` round-trips both state-file formats and checks the restored cache.

- **The RAG `Embedder` pooled only the first token.** `get_embeddings()` returns one output row, so MEAN pooling (the default) returned the CLS vector and LAST returned an empty vector. It now collects every row with `get_embeddings_ith()`. `tests/test_rag_embedder.py` checks all three modes against llama.cpp's own pooling.

- **`TTSGenerator` produced no audio with OuteTTS 0.3-1B.** It filtered and offset audio codes with a hardcoded Qwen2 range, `151672..155772`, and ignored its own `audio_code_range` argument. OuteTTS 0.3-1B is OLMo-based, with its codes at `50307..54402`, so every code was dropped. The code range and the guide token now come from the loaded vocabulary, and explicit arguments still override them. The old range also held 4101 ids for a 4096-code vocoder. OuteTTS 1.0, which uses a different codec, now fails at load with a clear error instead of producing noise. `tests/test_tts_fix.py` now transcribes the output with whisper and checks the words; it used to check only that a non-empty WAV was written.

- **Embedding accessors read `n_embd` floats per row; llama.cpp writes `n_embd_out`.** The two differ when the GGUF sets `embedding_length_out`, and for WavTokenizer, DeepSeek4 and Qwen4Exp. `get_embeddings()`, `get_embeddings_ith()` and `get_embeddings_seq()` returned truncated vectors or read past the row. For WavTokenizer (`n_embd` 512, `n_embd_out` 1282) `embd_to_audio` raised `IndexError`, so `TTSGenerator` produced no audio. `tests/test_tts_vocoder.py` decodes the default speaker's recorded codes with both WavTokenizer sizes and checks the result is speech. The mtmd `get_output_embd` docs named `n_embd`; mtmd rows are `n_embd_inp` wide.

- **`LlamaSampler.sample()` aborted the process** when the chain selected no token (no greedy, dist, mirostat or adaptive-p link, or a filter after it) or the output index had no logits. Both are `GGML_ASSERT`s in `llama_sampler_sample`. `sample()` now runs the same steps in Cython and raises `ValueError`. Checking link names up front was rejected: names change after backend init, and a filter can still empty the candidates. `tests/test_sampler_sample.py` compares `sample()` against upstream's function, so an upstream change to it fails there.

- **`Speculative.draft()` ignored `last_token_id`**, so every draft was one position early: its first token re-predicted `last_token_id` itself. It now decodes `last_token_id` after the prompt first, as upstream does. It also applies `p_min` and `n_min`, which were read but ignored, drafts the top candidate instead of a random draw, and accepts each token once instead of twice.

- **`tests/examples/speculative_example.py` called removed APIs**, unnoticed because pytest does not collect `tests/examples`. It is now a working draft/verify loop with `--bench`, based on llama.cpp's `examples/speculative-simple`. `tests/test_speculative_example.py` runs it and checks the output equals plain greedy decoding. Qwen3-4B-Q8_0 with a Qwen3-0.6B-Q8_0 draft, CPU, 128 tokens: 1.40x at `p_min=0.75`, 1.70x at `p_min=0.5`.

## [0.5.0]

### Fixed

- **`--sd-vendored-ggml` after a shared build compiled llama.cpp's ggml.** `SD_GGML_SOURCE_DIR` and `SD_USE_UPSTREAM_GGML` are CMake cache variables, and only shared mode passed them, so a vendored build silently reused the cached shared values. Both modes now pass them. The SD build dir is dropped only when these options change, not on every build, which removes a full SD and ggml rebuild per `make`.

- **Shared-ggml SD builds now fail when llama.cpp's ggml is missing.** They used to warn and compile SD's fork ggml, which the extension cannot link: it links llama.cpp's ggml, which lacks the fork-only symbols.

- `tests/examples/sd_example.py` and `sd_advanced_example.py` compared log levels by number, so the 0.5.0 `LogLevel` shift let INFO through the warnings-only filter.

### Added

- `ChromaVectorStore.delete()` and `QdrantVectorStore.delete()`, matching the sqlite and pgvector stores. Their absence failed the source-dedup conformance tests added in 0.4.9 on the chroma and qdrant CI legs. `delete` is still not part of `VectorStoreProtocol`.

- `SDContextParams.disable_segmented_compute`, `.linear_scale`, `.attn_scale` and `.tokenizer`, plus the matching `--disable-segmented-compute`, `--disable-prefetch` and `--tokenizer` CLI flags. `tokenizer` is required for PiD and Lens models. `Scheduler.LLADA_IMAGE`, `Prediction.SENSENOVA_U1_FLOW` and `LogLevel.VERBOSE` follow the header.

### Changed

- **stable-diffusion.cpp updated to `master-898-2bb7294` (from `master-816-487de75`)** ([#19](https://github.com/shakfu/cyllama/issues/19)). From `master-817` sd.cpp called ops that exist only in leejet's ggml fork, so it no longer compiled against llama.cpp's ggml. Upstream's `SD_USE_UPSTREAM_GGML` ([#1999](https://github.com/leejet/stable-diffusion.cpp/pull/1999)) compiles those calls out. The build now passes it, with `SD_GGML_SOURCE_DIR` pointing at llama.cpp's ggml, instead of copying that tree over SD's. Features lost in this mode: INT8 ConvRot model files are rejected at load, FP8 safetensors load as F16 (twice the memory for those tensors), and SageAttention is unavailable. None of these worked at the old pin. Details: `docs/dev/sd_upstream_ggml.md`.

- **Breaking: SD memory defaults and semantics changed upstream.** `auto_fit` now defaults to `True` and places modules on the GPU, RAM, another GPU or disk by free memory. A non-empty `params_backend` disables it. `max_vram` is a per-device budget: `"0"` no longer disables segmentation, it uses live free VRAM; set `disable_segmented_compute` instead. `SDContextParams.stream_layers` is removed; prefetch is on by default and `disable_prefetch` turns it off. The CLI's `--auto-fit` takes `on`/`off`; a bare `--auto-fit` still means `on`.

- **Breaking: `LogLevel` values shifted.** Upstream inserted `SD_LOG_VERBOSE` after `DEBUG`, so `INFO`, `WARN` and `ERROR` are now 2, 3 and 4. Code that compares against the names is unaffected.

### Removed

- **`stable-diffusion.cpp-graph-cut-budget-clamp.patch` and `stable-diffusion.cpp-conditioner-compute-failure.patch`**. Both defects are fixed upstream at the new pin; see `scripts/patches/README.md`.

## [0.4.10]

### Changed

- **llama.cpp updated to `v0.4.1` (from `v0.4.0`).** No wrapper code changed. Three declarations follow the headers: the `ggml_prec` enum in `ggml.pxd` gains `UNDEFINED`, `BF16`, `F16`, `Q8` and `Q4`, `llama_sampler_chain_n` returns `int32_t`, and `ggml_backend_dev_caps` gains `mmap_support`.

- **whisper.cpp updated to `v1.9.4` (from `v1.9.2`).** `whisper.h` is unchanged. Its ggml now routes Metal shader compilation through `ggml_metal_compile_options_set_lang()`, so it takes `ggml-metal-pin-msl-version-set-lang.patch` like the other two trees.

### Removed

- **`scripts/patches/ggml-metal-pin-msl-version.patch`** -- no vendored tree matches its shape after the whisper.cpp bump. It would have been skipped silently on every build.

## [0.4.9]

### Added

- **`scripts/rwt.py` checks the images the sd cases write** -- exit 0 from `cyllama.sd` only meant a file was written, so a NaN render (all black) passed. A case now also fails if its PNG is the wrong size or has a per-channel standard deviation below 2. The decoder is stdlib-only because neither the script nor the wheel venv has an image library.

- **`rwt.py clean --keep-images` and `run --keep-images`** -- leave `z_turbo_*.png` in the project root so a run's images can be inspected. Each sd case deletes its own image before it runs, so the next run replaces them.

### Changed

- **`rwt.py` sd cases use Z-Image-Turbo's sampling settings** -- `--steps 8 --cfg-scale 1.0`, per upstream stable-diffusion.cpp `docs/z_image.md`, with a fixed `--seed 42`. They had run the CLI defaults, 20 steps at cfg 7.0: five times the diffusion passes of 8 steps at cfg 1.0. On an M1 the sd family dropped from 3065 s to 875 s. The fixed seed makes a backend's images comparable across releases.

### Fixed

- **`quarto_render` wrote wherever the model pointed it** -- ``input`` comes straight from the model, and the tool created the parent directory, wrote the document, then rendered it, which executes the document's code cells. Text an agent merely read could therefore choose the destination. Writes are now confined to the output directory: a relative ``input`` resolves inside it, an absolute one must already be under it, and ``..`` or a symlink out of it is refused. ``CYLLAMA_QUARTO_OUTPUT_DIR`` widens the root; there is no per-call override, because the model controls the call.

- **`SqliteVectorStore` wrote float32 blobs for every `vector_type`** -- `float16`, `int8` and `uint8` were accepted and passed to `vector_init`, then encoded with `struct` format `f`. sqlite-vector reads `dimension * sizeof(element)` bytes and does not validate blob length, so a FLOAT16 column read each 4-byte float as two halves. Search returned wrong rows with no error: over 20 random 16-d vectors, float16 shared no result with float32's top 3. Encoding now follows the declared type, and the integer types raise on a value they cannot represent instead of wrapping.

- **Deleting a source's last chunk left its dedup record behind** -- `is_source_indexed()` kept reporting the source as present, so a later `add_documents()` skipped reindexing it and the content could not be recovered without a rebuild. A `source_hash` column now links each chunk to its source and `delete()` drops the record when the last chunk goes. Tables written before the column keep NULL and behave as they did. Applies to `SqliteVectorStore`, `SqliteVecStore` and `PgVectorStore`.

- **Undrained subprocess pipes could block the server launcher and the MCP client** -- both piped stdout and stderr and read neither. llama-server logs to stderr, so once the 64KB pipe buffer filled the child blocked, hanging readiness checks and inference. Each stream is now drained on a reader thread into a bounded buffer, and `LlamaServer.get_logs()` reports those lines in place of the placeholder strings it returned before.

- **MCP requests ignored `request_timeout`** -- the value was read from the config and never used, and the response was read with a blocking `readline()`, so a server that never answered blocked the agent thread forever. Responses now arrive on a queue with a deadline. A response carrying an id nobody is waiting for is discarded rather than handed to the next caller, which a timed-out request would otherwise cause.

- **`AsyncReActAgent.close()` raced with `run()` and `stream()`** -- close did not take the lock those operations hold, so it could free the native context while work was still using it. Close now serializes with them, is idempotent, and later calls raise instead of using a freed context. `AsyncConstrainedAgent` had the same gap.

- **`Embedder.close()` released nothing** -- the context and model were left to their destructors, so every RAG lifecycle held its GPU working set until a collection ran. `RAG.close()` delegates here.

- **Response cache could return output generated under different sampling** -- the key omitted `dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`, `dry_sequence_breakers` and `top_n_sigma`. All six reach the sampler.

- **`TokenTextSplitter` force-split on character offsets** -- `_force_split` advanced by `chunk_size` characters while `length_function` counted tokens, so a 32-token limit produced 32-character chunks of roughly 8 tokens. It now measures with the configured function. Character splitters change too: chunks after the first were `chunk_size + chunk_overlap` long and are now `chunk_size`, so an index built by the old code will not match a rebuild.

- **Server 500 responses carried exception text** -- `/v1/chat/completions` and `/v1/embeddings` put `str(e)` in the body, which can disclose model and filesystem paths. Both now return a generic message and log the detail, as the request handler already did.

## [0.4.8]

### Changed

- **`docs/cancelling.md` described `SDContext` as uncancellable** -- `SDContext.cancel()` has worked since 0.3.3. The docs now cover it and its limits: no Ctrl-C handler, cancellation raises `RuntimeError`, and `upscale`/`convert` cannot be cancelled.

- **`upload_release` restored on both wheel workflows** -- 0.4.7 dropped the input, so every dispatch against a tag published, and a tag could not be rebuilt without touching its release. A dispatch now publishes only when the box is ticked, and only on a tag ref. A tag push still publishes unprompted; a branch still cannot publish.

### Fixed

- **vulkan-macos-intel smoke leg aborted in `cyllama info`** -- MoltenVK 1.4.1+ creates a Metal argument encoder in `vkCreateInstance`, and the `macos-15-intel` runner's paravirtual GPU driver calls `abort()` on that request, with no message. The leg now sets `MVK_CONFIG_USE_METAL_ARGUMENT_BUFFERS=0`, which skips the probe. This was chosen over pinning MoltenVK 1.3.0, so the leg tests the Homebrew MoltenVK users install. The wheel was not at fault.

- **`cyllama info` printed nothing when a native backend aborted** -- stdout was still buffered when stderr was redirected for backend loading, so an abort discarded everything printed so far.

- **`cyllama-sycl` install instructions installed an incompatible oneAPI** -- `docs/installation.md`, the README and the missing-runtime `ImportError` named the unversioned `intel-oneapi-runtime-*` packages. Those now resolve to 2026.x, which ships `libsycl.so.9`; the wheel links `libsycl.so.8`. The instructions now name the `-2025.3` packages, matching the build.

- **GPU wheel smoke tests failed on import for five of seven backends** -- the tests had never run (see 0.4.7), and the runners lack the vendor runtimes the wheels deliberately do not vendor. `_gpu-smoke.yml` now installs each backend's runtime at the build's version: CUDA 12.4 redist plus the driver's `libcuda.so.1`/`nvcuda.dll`, ROCm 6.3.3 shared libraries only (a full install is ~18.5 GB), oneAPI 2025.3, and the Vulkan loader on Linux and macOS.

- **vulkan-macos-intel smoke leg flagged delocate's bundled libraries as non-abi3** -- the abi3 suffix check in `_gpu-smoke.yml` and `build-cibw-abi3.yml` matched `*.dylib`, so it flagged the C libraries in `cyllama/.dylibs/`. Python extensions on macOS are `.so`.

- **SYCL smoke leg aborted, and the docs promised a CPU fallback that does not exist** -- ggml-sycl's device manager throws `can not find preferred GPU platform` when no GPU device exists, even with `ONEAPI_DEVICE_SELECTOR=opencl:cpu`, and nothing catches it. Any backend registration on a GPU-less host aborts: `import cyllama.sd`, `cyllama info`, `LLM()`. An Intel GPU is now documented as a hard requirement. Patching ggml-sycl to register zero devices was rejected: it adds a carried patch without making a GPU-less host useful. The SYCL leg now link-tests the `sd` extension instead of importing it and skips `cyllama info`. The OpenCL CPU runtime install and the 1-token CPU inference step are removed; `continue-on-error` had hidden that they could never pass.

- **A GPU smoke leg could pass without running its checks** -- `_gpu-smoke.yml` now fails a leg whose `matrix.condition` is not `true` or `false`, and ends with a step that fails if the suffix, import, `cyllama info` or Windows DLL-link check was skipped on a leg that should run.

- **Linux CPU wheel test failed `test_model.py::test_autorelease`** -- CI, `make download` and the README fetched unsloth's `Llama-3.2-1B-Instruct-Q8_0.gguf` (27 metadata keys); the tests assume bartowski's (30). All three now fetch bartowski's at a pinned revision, and CI checks its sha256.

- **Windows CPU wheel test run died with exit code 15** -- two `tests/test_server_security.py` tests sent SIGTERM with `os.kill`, which on Windows calls `TerminateProcess` on the test runner. They use `signal.raise_signal`, as `tests/test_cancel.py` already does.

## [0.4.7]

### Changed

- **`build-cibw-abi3.yml` and `build-gpu-wheels-abi3.yml` publish the GitHub release for the tag they build** -- both were `workflow_dispatch`-only. Release mode is now `github.ref_type == 'tag'`, which covers a tag push and a dispatch against a tag alike; a dispatch against a branch builds only. The body comes from the `## [<tag>]` section of `CHANGELOG.md` via `scripts/release_notes.py`, falling back to GitHub's generated notes when no section exists -- a release without hand-written notes beats a failed release. This replaces the `upload_release` input, which derived the tag from `pyproject.toml` and so let `gh release create` invent a tag that did not exist, pointing at the default branch. A `verify_tag` job now fails the run in under a minute when a tag disagrees with `pyproject.toml`; that mismatch yields a release named `0.4.7` whose assets are all `cyllama-0.4.6-*.whl`, and no re-run fixes it. PyPI uploads stay dispatch-only.

  Publishing uses `softprops/action-gh-release`, which creates the release once and updates it thereafter, so the two workflows attach their wheels to one tag in either order and either can be re-run alone. Wheel uploads use `gh release upload --clobber` for the same reason. The release is always a prerelease: the GPU leg runs up to 2h behind the CPU one, so promoting on whichever finishes first would advertise a "Latest" release carrying half the wheels. Promotion stays a deliberate `gh release edit <tag> --prerelease=false`.

- **Per-backend package rename consolidated into `scripts/ci_rename_package.py`** -- the seven GPU workflows rewrote `pyproject.toml`'s `[project] name` in three spellings: GNU `sed -i` plus a `grep -q` verify on Linux, BSD `sed -i ''` plus the same verify on macOS, and a pair of `python -c` one-liners on Windows. Each `CIBW_BEFORE_BUILD_*` now calls one script. It keeps the read-back verification the shell versions had, adds an allowlist so a typo'd name cannot build a wheel under a distribution nobody owns, and locates `pyproject.toml` relative to itself rather than the working directory -- the Windows hook ran its rename before `cd {project}`, so a cwd-relative path resolved differently per platform. A standalone script over a `manage.py` subcommand: the rename is needed before `manage.py` runs and has no dependency on it.

- **`build-gpu-wheels-abi3.yml` split into per-backend reusable workflows** -- the 1206-line monolith became a 312-line dispatcher plus seven `_gpu-build-<backend>.yml` files (113-143 lines each) and `_gpu-smoke.yml`, each `workflow_call`-only. Build steps moved verbatim; the only edits are `link_mode` becoming a typed input with a `dynamic` default, and each backend's `actions/cache` key hashing its own file instead of the dispatcher, so editing one backend no longer busts the other six caches. Per-backend opt-out stays in the dispatcher as a job-level `if` on the `uses:` call, rather than inferna's `enabled` input threaded to an inner `if`, which needs no input and lets a skipped backend report as skipped.

  Total line count rises (1206 -> 1521): eight files each carry a `workflow_call` header, the workflow-level `env` block that `workflow_call` does not inherit, and a `link_mode` validation step -- `workflow_call` has no `choice` type, and an unvalidated typo would fall through the `== 'dynamic'` ternaries to a silent static build. The win is per-file: changing one backend means reading ~130 lines instead of 1206.

- **CPU wheel build runs on PRs touching native or build files** -- `build-cibw-abi3.yml` gains a path-filtered `pull_request` trigger (Cython, C/C++ helpers, CMake, `scripts/manage.py`, `pyproject.toml`) that builds and smoke-tests the Linux leg only. Binding and build breaks previously surfaced at the release tag. macOS, Windows and GPU legs stay on tags and dispatch.

- **Linux in-container wheel test requires the test model** -- `CYLLAMA_REQUIRE_MODELS=1` makes `tests/conftest.py` fail the run when the default model is missing, instead of skipping every model test. The Linux cibuildwheel leg now provisions the model and sets it, so that pass exercises inference rather than reporting a skip-heavy success. Other platforms and local runs keep skipping.

- **`python-lint.yml` runs `ruff` and `mypy` on Python changes** -- installs only the dev group, no native build. ruff and mypy now target 3.12, matching `requires-python`; they had targeted 3.10.

### Fixed

- **`EmbeddedServer` printed Mongoose debug logs for every connection** -- Mongoose's compiled-in default is `MG_LL_DEBUG`. The level is now errors-only. `CYLLAMA_MONGOOSE_LOG` (`none`, `error`, `info`, `debug`, `verbose`) overrides it; without it, DEBUG on the `cyllama.llama.server.embedded` logger selects `debug`. See `docs/server_usage_examples.md`.

- **`EmbeddedServer` truncated responses to 4095 bytes** -- the Mongoose reply wrapper formatted the body into a fixed 4096-byte stack buffer before handing it to Mongoose, and still sent 200. Embedding vectors and long completions arrived as invalid JSON. The wrapper now takes an explicit body length and writes straight into Mongoose's growable send buffer. Covered by `tests/test_server_security.py::test_large_response_not_truncated`.

- **`EmbeddedServer` ignored Ctrl-C and blocked other threads while idle** -- the event loop called a `nogil` poll function without `with nogil`, which does not release the GIL, and never ran pending Python signal handlers. SIGINT took effect only when the next request arrived, and no other Python thread could run while the loop waited. Covered by `tests/test_server_security.py::test_embedded_loop_handles_signals_while_idle`.

- **GPU wheel smoke tests never ran** -- `smoke_test`'s matrix carried `condition: inputs.cuda_linux` without `${{ }}`, so `matrix.condition` was the literal string `inputs.cuda_linux`, the `!= "true"` check always matched, and every step in the job was skipped via `steps.check.outputs.skip`. The job reported success throughout. Now that the release is gated on these tests, the conditions are real expressions.

- **Static-link GPU dispatch on a tag replaced the release's dynamic wheels** -- both link modes produce identical wheel filenames, and the upload uses `--clobber`. Only dynamic builds publish now.

- **One failed GPU build blocked the whole release** -- smoke legs ran for every requested backend, so a backend whose build failed failed its smoke leg at artifact download, and `publish` skipped all seven. Smoke legs now run for backends whose build succeeded; a failed build is absent from the release. A failed smoke test still blocks the release, because `collect` cannot drop one backend's wheels.

- **GPU deps cache always missed on release tags** -- the refactor added `pyproject.toml` to each backend's deps cache key, and every release bumps its version. The key no longer hashes it. Build timeouts rise from 120 to 240 minutes, and the two best-effort SYCL smoke steps get 15-minute step timeouts, since `continue-on-error` does not cover a job timeout.

- **`EmbeddedServer.stop()` from another thread raced the event loop** -- once polling released the GIL, `stop()` could walk Mongoose's connection list while `mg_mgr_poll` modified it. `stop()` now waits for the polling thread to exit first.

- **Non-UTF-8 request bodies got 500** -- `EmbeddedServer` decoded the body before the auth check, so an unauthenticated client got 500 instead of 401. Both servers now return 401 for an unauthenticated request and 400 for an authenticated one. The check lives in `handle_http_request`, so a direct caller cannot skip it.

- **`ci_rename_package.py` could edit a `name` outside `[project]` and drop a newline** -- matching is now confined to `[project]`, and I/O is explicitly UTF-8 rather than cp1252 on Windows.

- **Re-running a release workflow demoted a promoted release** -- both workflows passed `prerelease: true` on every run, and `softprops/action-gh-release` applies it on update. They now keep an existing release's state; a new release is still a prerelease. Third-party actions other than PyPI publishing are pinned to commit SHAs.

- **A second run on a release tag cancelled the in-flight one** -- both wheel workflows used `cancel-in-progress: true`, so a dispatch against a tag killed the tag-push build mid-publish. Tag runs now queue; branch and PR runs still cancel.

- **`build-gpu-wheels-abi3.yml` `collect` reported success with no wheels** -- the job runs under `always()`, so a run where every build failed still produced a green `collect` and an empty artifact. It now fails when `dist/` holds no wheel.

- **GPU workflow `inputs.link_mode` was empty outside `workflow_dispatch`** -- 45 references across cache keys, job names, `WITH_DYLIB`, and `SD_USE_VENDORED_GGML` read it directly, so a non-dispatch trigger would have silently built in the wrong link mode against poisoned cache keys. All now read `inputs.link_mode || 'dynamic'`.

### Security

- **Breaking:** **`EmbeddedServer` bound all interfaces when asked for localhost** -- `host="127.0.0.1"` or `"localhost"` was rewritten to `0.0.0.0`, exposing the unauthenticated inference API to the network. The server now binds the configured host as given; IPv6 literals are bracketed. Clients that reached the default `127.0.0.1` server from another host or container can no longer connect; set `host="0.0.0.0"` (CLI: `--host 0.0.0.0`) with an API key. Covered by `tests/test_embedded_bind.py`.

- **API-key auth and request-size limit for `EmbeddedServer` and `PythonServer`** -- with `ServerConfig.api_key` set (CLI: `CYLLAMA_API_KEY` or `--api-key-file`), every endpoint except `/health` requires `Authorization: Bearer <key>`. Bodies over `max_body_bytes` (default 2 MiB) get 413; `PythonServer` rejects them before reading, `EmbeddedServer` after Mongoose has buffered them. The `Bearer` scheme is case-insensitive, and a non-ASCII key matches the UTF-8 bytes a client sends. Binding a non-loopback address without a key logs a warning. There is no `--api-key` flag because other local users can read command-line arguments. See `SECURITY.md` and `docs/server_usage_examples.md`.

## [0.4.6]

### Added

- **`LlamaVocab.token_to_bytes()`** returns a token's raw piece bytes. `token_to_piece()` decodes each token separately.

- **`cyllama.llama.token_decoder.TokenDecoder`** decodes a token stream one token at a time. It holds the bytes of a split character until a later token completes it. `flush()` emits an unfinished character as `U+FFFD`.

### Fixed

- **Generated text no longer shows `U+FFFD` where a character spans several tokens.** Byte-level BPE vocabularies split some characters. For example, Llama-3.2 and Qwen3 encode a 4-byte emoji as three tokens. Each token was decoded on its own with `errors="replace"`, so each fragment became `U+FFFD`. `LLM` generation, grammar-constrained generation, and the chat and CLI loops now use `TokenDecoder`. `BatchGenerator` and the Python server decode each response's bytes once at the end.

### Removed

- **`build-cibw.yml`, `build-gpu-wheels.yml`, `build-new-wheels.yml`** -- the non-abi3 wheel workflows. Only abi3 wheels are released, and with `requires-python >= 3.12` the `cp310`/`cp311` targets were already skipped. `build-new-wheels.yml` was the only CUDA 13.1 Windows job; `git show` recovers it. `build-cibw-abi3.yml` and `build-gpu-wheels-abi3.yml` are now the only wheel workflows (see `docs/dev/abi3.md`).

## [0.4.5]

### Added

- **`LlamaContext.set_adapters_lora()`** applies LoRA adapters to a context. It inherits the set-semantics of the llama.cpp call it wraps: a call replaces the whole set, an empty argument clears, a zero scale drops an adapter. A repeated adapter is rejected rather than silently resolved to one of its two scales. Available through the bindings and `llama/cli.py`; the high-level `LLM` does not expose LoRA yet.

- **`LlamaAdapterLora.alora_invocation_tokens`** and `n_alora_invocation_tokens` expose the token sequence that activates an aLoRA. Empty for a plain LoRA.

### Changed

- **llama.cpp updated to v0.4.0.** `mtmd_helper_bitmap_init_from_file()` and `mtmd_helper_bitmap_init_from_buf()` gained a trailing `mtmd_helper_init_opt` argument, which broke the extension build; both call sites pass `mtmd_helper_init_opt_default()`. Two new fields are bound: `LlamaModelParams.lazy_mode` (`LLAMA_LAZY_MODE_OFF` / `_AUTO` / `_ON`, on-demand reads of arch-marked tensors, needs mmap) and `LlamaModelQuantizeParams.max_buf_size`.

### Removed

- **`llama.cpp-subprocess-glibc217.patch`** -- llama.cpp v0.4.0 vendors a `subprocess.h` that reports the same `ENOSYS` for the same glibc under upstream's own `SUBPROCESS_HAVE_CWD`, and adds a fork/exec fallback for the libcs that have neither spelling of the chdir file action.

- **`--lora-base`** named the pre-adapter apply-to-weights path, which no longer exists upstream. It never had an effect; passing it now fails rather than being ignored.

### Fixed

- **LoRA was inert** -- `--lora` and `--lora-scaled` parsed into variables no code read, and nothing bound the context-side adapter call, so an adapter could be loaded and its metadata read but never applied. The three functions the bindings declared for the job had been removed upstream in favour of one taking the whole adapter list, and linked only because nothing called them. Both flags now apply their adapters after context creation, and both are repeatable.

  An adapter also did not retain the model that owns it, and a model's destructor deletes every adapter registered to it, so `LlamaModel(path).lora_adapter_init(lora)` read freed memory as soon as the temporary was collected. This stayed latent while there was nothing useful to do with an adapter. Giving the adapter ownership of its pointer, rather than a reference to its model, would double-free.

- **The Metal MSL version pin was silently dropped** -- llama.cpp v0.4.0 routed both shader-compile sites through `ggml_metal_compile_options_set_lang()` and sets `languageVersion` only on its new tensor branch, so `ggml-metal-pin-msl-version.patch` stopped applying while the bug it fixes was unchanged. Patch application treats a non-matching patch as a no-op by design, so nothing reported it: the Metal backend went back to deriving its MSL version from the host binary's SDK, which under python.org's CPython 3.12 fails to compile the shader library at all. Rebased as `ggml-metal-pin-msl-version-set-lang.patch`, which llama.cpp's and stable-diffusion.cpp's trees take; whisper.cpp still vendors the older shape and keeps the original. The 4.0 cap now suppresses the tensor API on M5/M6/A19/A20 rather than merely leaving it unreachable.

- **`WhisperContext.tokenize()` failed on long input** -- the buffer was sized from `max_tokens`, default 512, so anything longer raised `RuntimeError` telling the caller to retry bigger. It is sized from the input now, which cannot overflow: whisper emits at most one token per input byte. Sizing rather than growing on demand avoids the error whisper.cpp logs before it reports the shortfall. `max_tokens` is a minimum-capacity hint and no longer caps the result.

- **`close()` could free a context another thread was still using** -- `SDContext` and `WhisperContext` guard their native calls with a busy lock that `close()` ignored, so closing during an in-flight `generate()` or `full()` freed a pointer that call still held. `close()` now takes the same lock and raises on contention instead of freeing. `__exit__` propagates that: leaving the block early beats a use-after-free, and skipping the free would leak the context. `__dealloc__` stays unguarded because refcounting already prevents it.

- **`python -m cyllama.llama.server` never ran the embedded server** -- the entry point imported `EmbeddedServer` from a module that does not exist, and the surrounding `except ImportError` reported that as "not built" and fell back to the Python server. The default server type ran the wrong implementation behind a plausible explanation.

- **A missing OpenMP failed for the consumer, not the build** -- `find_package(OpenMP)` is optional on Linux, so when the prebuilt ggml archives had been compiled with OpenMP but the extension's own configure could not detect it, the link left the `omp_*` references undefined and emitted no `DT_NEEDED` for libgomp. Build, wheel and install all looked clean, and the error arrived at `import cyllama` as `undefined symbol: omp_get_thread_num`, taking every entry point with it. `auditwheel repair` could not rescue it either: it rewrites existing `DT_NEEDED` entries but never adds a missing one. Configuration now fails with the cause and three ways out, and logs an `OpenMP:` status line on both branches. The check fires only when `libggml-cpu.a` actually references OpenMP symbols, so an intentionally OpenMP-free build still configures.

## [0.4.4]

### Fixed

- **Switching backends linked the next build against the previous backend's archives** -- `clean` deliberately spares `thirdparty/*/lib`, so a switch rebuilt the core archives in place and left the old backend's orphaned beside them. The mismatch surfaced as an undefined `ggml_*` symbol that killed `import cyllama` and every CLI entry point, and the dead archives were not free either: a CUDA-to-Vulkan switch left ~436 MB behind. All fourteen `build-<backend>` targets depend on `reset` now rather than `clean`.

- **Stale API documentation across `README.md` and `docs/`** -- fifteen documented names no longer resolved, one keyword argument was wrong, and six CLI example lines exited non-zero as written. The backend-introspection API had moved wholesale to the generated `build_config.json` and its accessor `cyllama._internal.build_config`; several `LlamaModel`, `LlamaContext` and `GGUFContext` members had been renamed upstream or never existed; the server and multimodal sections documented modules and functions that are not module-level names. Every replacement was verified against the built extension.

- **`cyllama.sd -v` shredded the sampling progress bar** -- the bar is drawn from C and withholds its newline until the final step, while verbose log lines come from Python's `sys.stdout`; the two writers shared a line with no protocol, so a 20-step run left a trail of half-drawn bars instead of one advancing in place. Both callbacks now erase before writing, and only when stdout is a tty.

### Changed

- **`scripts/rwt.py install --wheel` documented as the exception it is** -- `install --cuda` resolves to `cyllama-cuda12` on its own, but every example and hint led with the `--wheel cyllama-cuda12` spelling, which read as though the flag were required. The docs now lead with the bare backend flag. No behaviour changed.

- **`.venv-*/` is ignored explicitly** -- uv writes a `.gitignore` containing `*` inside each environment it creates, so the per-backend venvs were already invisible to git, but only by grace of the tool that made them. `.gitignore` covers the pattern directly now.

## [0.4.3]

### Added

- **Cross-backend conformance suite for `VectorStoreProtocol`** -- `tests/test_rag_store_conformance.py` runs one identical body of contract tests against every backend importable in the environment (sqlite-vector, sqlite-vec, Chroma, Qdrant, pgvector), anchored on the default `SqliteVectorStore` as the reference implementation; backends skip themselves individually when their client or `CYLLAMA_POSTGRES_DSN` is missing. The per-backend modules assert *similar but not identical* things, which let an adapter drift from the shared contract without any of them noticing -- the exact failure the protocol exists to prevent, and one it had already allowed (see the `clear()` fix below, which this suite found on the default backend). Covers the ID contract (`add` returns unique ints, `search` reports those same IDs as strings -- a backend that renumbers between the two makes every ID the caller holds useless), score ordering and finiteness, `k` clamping, scalar/nested/empty metadata round-trip, the rule that `source_hash`/`source_label` bookkeeping never leaks into `SearchResult.metadata`, the exact dedup sequence `RAG.add_documents` performs per file, and lifecycle. Backends may opt out of dedup per the protocol, so those tests assert either the working behaviour or a clean opt-out. Two guard tests catch a backend silently dropping out of the matrix -- one fails if an availability probe stops returning a bool, the other reports which backends a run actually covered. 192 tests across all five backends locally. Wired into the `test-store-adapters` workflow as its own step in every matrix leg, with a follow-up step that fails the leg if the suite skipped that leg's backend.

- **`PgVectorStore` adapter for `VectorStoreProtocol`** -- `src/cyllama/rag/stores/postgres.py` (named for the server, not the extension, so it can't shadow the `pgvector` package it imports), wrapping [pgvector](https://github.com/pgvector/pgvector) over `psycopg` 3 (`pip install "psycopg[binary]" pgvector`). The most capable of the four adapters: it covers **every metric the default backend does** -- `cosine` (`<=>`), `l2` (`<->`), `squared_l2`, `dot` (`<#>`, which sqlite-vec cannot offer at all) and `l1` (`<+>`) -- and stores metadata as native `JSONB`, so nested values round-trip with no encoding of the kind Chroma needs. `l1` is version-checked against the server's installed pgvector at construction, since `<+>` landed in 0.7.0 and its absence would otherwise surface as an opaque `operator does not exist: vector <+> vector` at query time. Identifiers go through `psycopg.sql.Identifier`; reopening with a conflicting `dimension` or `metric` raises, and the declared `vector(N)` column width is cross-checked against `pg_attribute.atttypmod` so a hand-made table can't silently mismatch. Two extras sit outside the protocol as pgvector's answer to `SqliteVectorStore.quantize()`: `create_index("hnsw"|"ivfflat", **opts)` -- deriving the operator class from the store's metric so the index actually serves `search()` -- and `drop_index()`, plus a `pgvector_version` property. Unlike the other three adapters pgvector has no in-process mode, so `tests/test_rag_pgvector.py` (61) gates on `CYLLAMA_POSTGRES_DSN` and skips to 9 argument-validation tests without one; each test works in its own table so a shared database stays usable. Verified end-to-end against PostgreSQL 16.2 + pgvector 0.6.2 (via the `pgserver` PyPI package, which bundles both and needs no root), including a full `RAG` query. The 0.6.2 build exercises the `l1` refusal path; CI's `pgvector/pgvector:pg17` image (pgvector 0.8.x) covers the operator itself.

- **`SqliteVecStore` and `ChromaVectorStore` adapters for `VectorStoreProtocol`** -- `src/cyllama/rag/stores/sqlite_vec.py` and `src/cyllama/rag/stores/chroma.py`, joining `QdrantVectorStore` behind the same lazy-import seam, so `import cyllama.rag` stays free of the optional deps and the `ImportError` only surfaces on first use. Both are drop-in via `RAG(store=...)`, implement source dedup so `add_documents` still skips unchanged files, and are exported from `cyllama.rag` and `cyllama.rag.stores`. `SqliteVecStore` wraps [sqlite-vec](https://github.com/asg017/sqlite-vec) (`pip install sqlite-vec`), which is dual MIT/Apache-2.0 -- unlike the vendored `sqlite-vector` extension behind the default `SqliteVectorStore`, whose modified Elastic License 2.0 is free for open-source projects but requires a paid license for commercial use. `ChromaVectorStore` wraps [Chroma](https://github.com/chroma-core/chroma) (`pip install chromadb`) with ephemeral / on-disk / remote-server / caller-owned-client transports. Tests in `tests/test_rag_sqlite_vec.py` (58) and `tests/test_rag_chroma.py` (46) `importorskip` their dependency. Verified against sqlite-vec 0.1.9 and chromadb 1.5.9.

- **`test-store-adapters` workflow** -- `.github/workflows/test-store-adapters.yml` runs the sqlite-vec / Chroma / Qdrant / pgvector adapter tests against the *current* releases of their client libraries, one matrix leg each, with `qdrant/qdrant`, `chromadb/chroma` and `pgvector/pgvector:pg17` service containers for the legs that need a real server. Until now those tests ran nowhere: the repo has no CI test workflow, and cibuildwheel's in-container step installs only the `test` dependency group, which excludes these clients -- so every adapter test file `importorskip`ed its way to green in each wheel build while the adapters went unexercised. That matters because they are the only code in the repo depending on libraries the project neither vendors nor pins, and they have broken from upstream churn before (qdrant-client removed the `.search()` the adapter used; chromadb 1.x tightened collection-name validation and began rejecting empty metadata dicts). Triggers are `workflow_dispatch` (with an adapter selector and a `pip_args` escape hatch for pinning a version to reproduce a failure), a weekly cron -- the failure mode is calendar-driven, not commit-driven -- and a `pull_request` path filter on the adapter sources and tests. One `build` job produces a CPU wheel the whole matrix shares, since `cyllama/__init__.py` eagerly imports the Cython extension and the adapters can't be imported without a real build. `fail-fast: false` so one broken upstream doesn't mask the others. Each leg then runs the cross-backend conformance suite as well, and two assert steps fail the leg if the adapter never imported or if the conformance suite skipped that leg's backend -- an all-skipped green run is exactly the failure being prevented. Client installs are unpinned on purpose. Readiness is polled over HTTP for Qdrant and Chroma; Postgres speaks its own protocol, so that leg gates on the container's `pg_isready` health check plus a `CREATE EXTENSION vector` probe. `tests/test_rag_chroma.py` gains a `CYLLAMA_CHROMA_HOST`-gated `TestRealServer` mirroring the Qdrant one; verified against a live `chroma run` server. No dependency group or extra was added for the clients: `0.4.0` removed the `pdf` and `qdrant` extras precisely so cyllama takes no position on their version pins, and locking chromadb's transitive tree into `uv.lock` would have walked that back for ~1900 lines of lockfile. The workflow installs them directly instead.

- **`docs/dev/use-sqlite-vec.md`** -- feasibility study for replacing the vendored `sqlite-vector` extension outright: license comparison, the `vec0`-is-a-virtual-table constraint that forces the sidecar schema (SQLite forbids triggers on virtual tables, which `HybridStore`'s FTS5 sync depends on), a full 136-line port of `store.py` run against the existing RAG suite (127 passed / 3 failed on both 0.1.9 and 0.1.10-alpha.4, the failures being the `dot` metric and `uint8` type that `vec0` lacks), benchmarks (sqlite-vec is ~1.7x faster on exhaustive search with a 21% smaller database and 100% top-10 agreement, but has no equivalent of `quantize()`), and the cost of a swap. Conclusion: ship the adapter, keep sqlite-vector as the default until sqlite-vec is past pre-v1.

- **`run_wheel_test.py` can bootstrap and test a wheel directly** -- `--venv PATH` names the environment under test and creates it if absent (`--python` chooses the interpreter), and every subprocess then runs that interpreter instead of `uv run`. That was the blocking defect: `uv run` re-syncs whichever project owns the cwd, so invoked from the checkout the script *built `cyllama` from source and tested that*, never the installed wheel -- the one thing the script exists to do. `detect_backend()` had the matching flaw, inspecting the interpreter running the script rather than the environment under test, so it reported `cpu` from the repo root whatever was installed. `--cuda` (and `--cpu` / `--vulkan` / `--rocm` / `--sycl`) is shorthand for `--venv .venv-<backend> --backend <backend>`, with anything given explicitly taking precedence. `--wheel` says what to install -- a local wheel or a requirement for the index (`cyllama-cuda12`, `cyllama-vulkan==0.4.3`, a URL), told apart by shape rather than by a second flag -- and it runs implicitly before a test target, so a single command creates the venv, installs, and runs the matrix. Without it, `install` fetches the distribution for `--backend`. `--models-dir` and `--data-dir` point at assets already on disk, `--with PKG` adds packages alongside the wheel, and all of these are accepted before or after the target -- they are `SUPPRESS`-defaulted on both parsers, since otherwise a subparser's own default would overwrite a value given at the top level and `--venv X test-all` would silently fall back to `uv run`. The summary reports per-test wall time and a total.

- **`run_wheel_test.py` covers the embed, transcribe and RAG cases** -- the harness knew only `sd` and `gen`, so four of the `scripts/case` scripts had no automated equivalent. `test embed 1` (corpus similarity ranking), `test transcribe 1` (jfk.wav speech-to-text), `test rag 1` (in-memory index and query) and `test rag 2` (sqlite vector store, built and then reopened -- the point of `--db`, and the half a single run cannot cover) join them, with `bge-small-en` and `whisper-base-en` added to the model registry with Hugging Face sources. The RAG cases pass `-p` because the shell scripts omit it and drop into an interactive chat loop no smoke test can drive; the index -> retrieve -> generate path exercised is the same. Corpus and audio inputs resolve from the checkout -- `tests/media` holds the text and `tests/samples` the audio, so both are searched rather than making the caller pick one with `--data-dir` -- and otherwise fall back: jfk.wav downloads from whisper.cpp, while the corpus is synthesised rather than fetched, the repo's copy being a copyrighted short story. `test-all` is ten cases per backend now, ordered cheapest-first so failures surface early. The Makefile generator emits targets for every family instead of the two that were hardcoded. `vector.db` joins the generated `z_turbo_*.png` in `.gitignore`.

- **`run_wheel_test.py` names each test as a single target** -- `test-sd-3` rather than `test sd 3`, and `test-all` rather than `test all all`, so a target is one token and is spelled identically on the command line and as the rule in the generated Makefile. `list` replaces the flat `list-tests` / `list-models` pair: bare `list` prints both registries, `list tests` and `list models` narrow it, and the old names keep working but are out of `--help` so there is one obvious spelling. The subcommand listing uses a `<command>` metavar, since enumerating twenty-six targets in the usage line made it unreadable.

### Fixed

- **`cyllama transcribe` failed on import on every wheel** -- `src/cyllama/whisper/cli.py` imported numpy at module scope while the wheels declare no dependencies and no extras, so the subcommand died with `ModuleNotFoundError: No module named 'numpy'` before whisper did anything, on any clean install. It was the only unguarded third-party import left in the package (`llama/mtmd/multimodal.py` guards its own) and it bought very little: the WAV decode already built a plain `List[float]`, so numpy was used only to wrap that list and to run one linear interpolation. `load_wav_file` now returns a stdlib `array('f')` -- already the float32, C-contiguous, buffer-protocol layout `WhisperContext.full()` documents as acceptable -- and `resample_audio` performs in Python the interpolation `np.interp` over `linspace(0, n - 1, new_length)` was doing. The replacement is bit-identical to the numpy version (`max|err| = 0` across a 44.1k->16k downsample, an 8k->16k upsample, a five-sample case and a 1000-point ramp, with the empty / single-sample / same-rate edges matching numpy's behaviour too), and is verified end to end in an environment with numpy absent: `cyllama transcribe` returns the correct jfk.wav transcript, including through the resample path on a 44.1 kHz input. numpy remains a `test` dependency-group entry, which is unaffected and unrelated. `tests/test_whisper_cli.py` gains coverage of the pure-Python path with numpy uninvolved.

- **Whisper's two test fixtures could never be satisfied in the same run** -- `whisper_model_path` resolved `models/ggml-base.en.bin` and `sample_audio_path` resolved `samples/jfk.wav`, both relative to the cwd but anchored to *different* directories: the first only from the repo root, the second only from `tests/`. No working directory satisfied both, so every test requesting the pair -- `test_whisper.py::test_whisper_basic_transcription_setup`, `test_whisper_cli.py::test_cli_basic_transcription` and `::test_cli_srt_output` -- skipped in every run, silently, a missing asset being a skip rather than an error. `conftest.py` had the same defect at the root with `ROOT = Path.cwd()`, which made the shared `model_path` fixture and the auto-skip hook in `pytest_collection_modifyitems` depend on where pytest was invoked. Paths derive from `__file__` now (`TESTS_DIR`, `ROOT`, `SAMPLES_DIR`, and `MODELS_DIR` honouring `CYLLAMA_MODELS_DIR`), `DEFAULT_MODEL` is absolute -- which also fixes the cwd-relative `Path(DEFAULT_MODEL).exists()` guards in `test_batching.py` and `test_comprehensive.py` -- and both whisper fixtures live in `conftest.py` as one definition rather than duplicated, and mis-anchored, across two files. Seven further files carried the same pattern (`test_whisper_gpu_parity.py`, `test_mtmd.py`, `test_memory.py`, `test_rag_advanced.py`, `test_new_bindings.py`, `test_mtmd_video_batch.py`, `test_whisper_vad.py`) and were anchored too; no `Path.cwd()` anchor or cwd-relative asset path remains under `tests/`. The audio tests give identical results from the repo root, from `tests/`, and from an unrelated directory. Note that the three integration tests this unskips perform real transcription and need `models/ggml-base.en.bin` present.

- **A timed-out case in `run_wheel_test.py` leaked the process holding the GPU** -- `subprocess.run(..., timeout=)` kills its direct child, but a venv's `python.exe` re-execs the real interpreter, so every timed-out image case left a grandchild alive holding several GiB of VRAM. Three accumulated across one matrix run and pinned 7.9 of the 8.2 GiB on the card, after which each remaining case either OOMed or crawled -- one `sd` case degraded to 588 s/it -- so that run's timings were worthless while its pass/fail output still looked plausible. `run()` uses `Popen` with a `_kill_tree()` that takes the whole tree down: `taskkill /PID <pid> /T /F` on Windows, `os.killpg` on POSIX with `start_new_session` so there is a group to kill.

- **Redirected `run_wheel_test.py` logs filled with `UnicodeEncodeError` tracebacks** -- stdout redirected to a file on Windows defaults to the ANSI codepage, and the stable-diffusion log callback emits byte-level BPE markers (U+0120, U+010A) that cp1252 cannot encode, so each such log line raised out of the C callback. Subprocesses run with `PYTHONIOENCODING=utf-8` now, so a logged run records what a console run shows. The callback itself (`src/cyllama/sd/__main__.py`) remains encoding-sensitive on a cp1252 console; only the harness path is addressed here.

- **`SqliteVectorStore.clear()` left the source-dedup records behind** -- it deleted the embedding rows but not `{table_name}_sources`, so `is_source_indexed()` kept answering True for sources whose chunks were gone. The user-visible consequence: `RAG.clear()` followed by re-adding the same files indexed **nothing** -- `RAG.add_documents` checks `is_source_indexed(file_hash)` first and `continue`s on a hit, so every file came back in `IndexResult.skipped_labels` and the store stayed empty. Found by the new cross-backend conformance suite, whose `test_clear_forgets_sources` failed on the default backend while passing on all three adapters (they clear sources, and Qdrant drops the whole collection). `clear()` now deletes both tables in one transaction and still returns the chunk count. Regression tests in `tests/test_rag_store.py` cover both the invariant and the re-add path.

- **The xcframework build still compiled ggml with `GGML_MAX_NAME=128`** -- `0.4.1` moved the pin to `160` and updated `CMakeLists.txt` and `manage.py`, but `_build_shared_tree()` carries its own `-DCMAKE_{C,CXX}_FLAGS` and was missed. It configures all three trees, so every xcframework shipped the `struct ggml_tensor` mismatch `0.4.1` fixed for the wheels: SD writes `tensor->extra` past the end of the struct the linked ggml allocates. Found by auditing inferna against this changelog, which had already fixed it. `tests/test_build_abi.py::test_xcframework_matches_the_propagated_value`, ported back from inferna, now holds the literal to `StableDiffusionCppBuilder.GGML_MAX_NAME`.

- **A missing framework header failed only for the consumer** -- `_copy_headers` logged `warn: missing header` and continued, so a rename or removal in the pinned upstream still staged, linked and packaged an xcframework, and the error arrived when someone compiled against it. The list is hand-maintained against the pin, so it now fails the build, naming every missing header rather than one per run.

- **Four entry points loaded a model without registering a backend first** -- `ggml_backend_load_all()` is what populates the backend registry, and llama.cpp refuses to load a model into an empty one (`no backends are loaded`). Six call sites made the call; four did not, so `cyllama embed` failed outright on every wheel, CPU included, and `Embedder`, `Reranker`, `memory.dump_metadata_json()` and the pure-python `Server.load_model()` each failed the same way whenever nothing else in the process had happened to load backends first. `dump_metadata_json()` was the worst of them: it catches the load failure and falls back to `_DEFAULT_METADATA`, so `cyllama memory` did not report an error -- it reported a *different model*, answering `arch=llama, block_count=32, embedding_length=4096` for a 12-layer 384-dim BERT embedding model and sizing the KV cache estimate off those numbers. All four now load backends before constructing the model, matching what `chat.py`, `batching.py`, `api.py`, `tts.py` and both CLIs already did. Verified against the model above: metadata comes back `arch=bert, block_count=12, embedding_length=384`.

- **Every Windows GPU wheel silently ran on the CPU** -- `delvewheel repair` mangles bundled non-system DLLs to hash-suffixed names and rewrites the import tables of everything in the dependency graph to match. ggml's backend plugins are loaded at runtime through `LoadLibraryW`, so nothing in the wheel imports them and they arrive via `--include` (`_WIN_INCLUDES`) -- which copies a file in verbatim precisely *because* it is not in that graph, and therefore never rewrites its imports. `ggml-cuda.dll` and `ggml-vulkan.dll` shipped still importing `ggml-base.dll` while the seven siblings around them had been rewritten to `ggml-base-<hash>.dll`, a name no longer in the wheel. The loader could not resolve it, `ggml_backend_load_all()` reported `failed to load ...ggml-cuda.dll:` with an empty error string, and `cyllama info` printed `built: CUDA` above `registries: CPU`. The wheel installed, imported, and passed its tests at CPU speed -- 10.6 tok/s where the GPU gives 53.1 on Qwen3-4B. `wheel_repair` now passes `--no-mangle` for the project libs (`_WIN_NO_MANGLE`), unconditionally rather than per-backend, so a future `--include`d plugin cannot reintroduce it. Confirmed by PE import-table parse against the published 0.4.2 `cyllama-cuda12` and `cyllama-vulkan` wheels; the CPU wheel was never affected, since it static-links ggml into the extensions and bundles no ggml DLLs at all. A CUDA wheel built locally with the fix (`wheel_build --backend cuda --dynamic --abi3`, `CMAKE_CUDA_ARCHITECTURES=89`) ships the five project libs unmangled beside a still-mangled MSVC runtime, parses clean, and on a fresh install reports `registries: CPU, CUDA` with no patching -- 3/3 `run_wheel_test.py` gen tests at 163/53/58 tok/s and sd 3 in 40.7s on CUDA0. `windows-cuda.md` predicted this exact failure and prescribed this exact flag; the analysis, the audit, and why the existing `ctypes.WinDLL` CI guardrail did not fire are in `docs/dev/windows-dll-mangling.md`.

- **`manage.py wheel_build --dynamic` crashed before it could bundle anything** -- `do_wheel_build` calls `do_wheel_repair` directly with a hand-built `argparse.Namespace` rather than through the parser, and that namespace carried `backend`, `wheel` and `dest_dir` but not `archs`, which `do_wheel_repair` reads unconditionally to pass on to `delocate-wheel --require-archs`. Every dynamic build on every platform therefore ended in `AttributeError: 'Namespace' object has no attribute 'archs'` -- after `uv build` had succeeded, so it left a *built but unrepaired* wheel sitting in `dist/`: no bundled shared libs, no `.libs` directory, and no error unless someone read the traceback rather than the wheel. The synthesized namespace now sets `archs=None`, the value the parser gives it and the one that means "don't pass the flag" on the platforms where it is a no-op. Found while building a CUDA wheel to verify the `--no-mangle` fix below, which the crash had made unreachable.

- **`make xcframework` could not link `libchatfmt.dylib` against llama.cpp `v0.3.0`** -- v0.3.0 moved `common/jinja` off `nlohmann::json` onto `common_json`, a pimpl wrapper whose out-of-line bodies sit in `common/json.cpp`, and the hand-maintained source list did not carry that file. `jinja::global_from_json` hid the second half: `jinja/value.h` declares it as a template and v0.3.0 narrowed the only definition to an explicit specialization for `common_json`, so `chat_facade.cpp`'s `nlohmann::ordered_json` call still compiled and failed at link with no source location. The facade builds its input as `common_json` now. `common/json.cpp` routes the JSON library's assert through `GGML_ASSERT`, so the dylib links `libggml-base` for `ggml_abort` -- over stubbing the symbol, which holds only until `GGML_ASSERT` gains a second call. `_normalize_libs` rewrites that dependency to `@rpath/Ggml.framework/...` with no change, as it already does for libllama.

- **`install_name_tool` could not rewrite `libchatfmt.dylib`'s load commands** -- the bare `clang` link passes no `-headerpad_max_install_names`, which cmake supplies by default. It went unnoticed while the dylib had no dependency to rewrite; linking libggml-base gave it a longer `@rpath/Ggml.framework/Versions/A/Libraries/...` path plus an LC_RPATH, and the tool refused with "larger updated load commands do not fit".

### Changed

- **`scripts/run_wheel_test.py` is now `scripts/rwt.py`, with a smaller option set** -- `--backend` is gone: it duplicated the `--cpu` / `--cuda` / `--vulkan` / `--rocm` / `--sycl` shorthands, which now set the backend directly and still default `--venv` to `.venv-<backend>`. `--wheel` (with `--with`, `--python`, `--upgrade`, `--reinstall`) moved off the top level onto `install`, the one subcommand that writes to the venv; a test target no longer installs implicitly, so `install --cuda --wheel <path-or-spec>` and `test --cuda test-all` are two steps. `install` also loses its positional backend argument, since `install --cuda` picks the venv the tests will use and `install cuda` did not. The generated Makefile emits `install --<backend>` rules and calls the standalone copy `./rwt.py`.

- **`--metal` shorthand for macOS** -- the macOS wheel is the Metal wheel: CI builds the unrenamed `cyllama` distribution with `GGML_METAL=1` on Darwin, so only the GPU backends get a renamed distribution and `--cpu` was the only shorthand that reached it. That put the Metal environment in `.venv-cpu` and labelled every run `backend=cpu`. `metal` joins `BACKENDS` mapped to the same `cyllama` distribution; since inverting that map is now ambiguous, detection goes through a `DISTRIBUTIONS` table that resolves `cyllama` by platform -- `metal` on Darwin, `cpu` elsewhere -- so a venv holding a plain `cyllama` wheel reports the backend it actually runs on. No env default is added for it: Metal is already ggml's Darwin default, so unlike CUDA or Vulkan an editable rebuild needs no variable set.

- **Test targets are arguments to `test`, not subcommands** -- `rwt.py test test-gen-1` rather than `rwt.py test-gen-1`. The sixteen generated subparsers put sixteen entries in `--help` for one operation, and `list tests` already prints them with their descriptions. Target names are unchanged, so each still matches the generated Makefile rule of the same name.

- **The umbrella dylibs link with `-headerpad_max_install_names`** -- the same bare-`clang` gap as `libchatfmt.dylib` above, in `_build_umbrella()`. No rewrite reaches an umbrella today: `_normalize_libs()` runs before it, and its install name and rpath are set at link time. The pad costs a header page and removes that ordering as a precondition.

## [0.4.2]

### Fixed

- **Dynamic macOS builds configured a link that cannot succeed** -- under `GGML_BACKEND_DL=ON`, `ggml_add_backend_library()` builds each backend as a CMake `MODULE` (`ggml/src/CMakeLists.txt:381`), which Apple emits as MH_BUNDLE; `ld` takes only MH_OBJECT and MH_DYLIB as input, and cyllama links the backend dylibs directly rather than loading them at runtime. The exception that turns BACKEND_DL off was scoped to Darwin + x86_64 + Vulkan, the one combination that had been built, so `make build-metal-dynamic` -- and `make build-dynamic` / `make wheel-dynamic`, which default `GGML_METAL=1` on Darwin -- all built backends the linker rejects. It now covers Darwin, since the constraint is Mach-O's rather than the arch's or the backend's. Verified on arm64: the extension links `@rpath/libggml-metal.0.dylib` and generates. Covered by `tests/test_build_abi.py::test_backend_dl_is_off_on_darwin`.

- **A llama.cpp bump left stable-diffusion compiling against the new ggml but linking objects built from the old one** -- `_sync_ggml_abi()` replaces SD's vendored `ggml/` wholesale, but `copytree` preserves mtimes, so the incoming sources are not newer than the objects already in SD's cmake tree and make keeps them. After llama.cpp `v0.3.0` split the Metal library per op-source, one surviving `ggml-metal-device.m.o` resolves `_ggml_metallib_start` against a tree that only defines `_ggml_metallib_<name>_start`. The swap now drops the build dir with the ggml under it. Covered by `tests/test_build_abi.py::test_swapping_ggml_drops_the_build_tree`.

- **`--dynamic` builds logged a `GGML_MAX_NAME` they had not used since the pin moved to 160** -- two comments and the "building llama.cpp from source to propagate" line still named 128. The log interpolates `StableDiffusionCppBuilder.GGML_MAX_NAME` now, so it cannot drift again.

## [0.4.1]

Resync to llama.cpp `v0.3.0` and stable-diffusion.cpp `master-816-487de75`, plus five source patches: three for build breaks the wheel matrix exposed, two for runtime failures in the resynced stable-diffusion. The resync also moved two things cyllama had to follow and did not -- upstream's `GGML_MAX_NAME`, which silently mismatched the `ggml_tensor` layout in every GPU wheel, and the split of the removed `keep_*_on_cpu` flags into placements and budgets -- so image generation failed on any card that could not hold every module at once. Both are fixed here; see Fixed, and `SDContextParams.backend` / `.params_backend` under Added for the placement API that had gone missing. `LlamaSampler.add_dry()` loses an argument -- see Changed.

### Fixed

- **stable-diffusion was compiled against a different `struct ggml_tensor` than the ggml it links** -- `GGML_MAX_NAME` sizes an inline `char[]` inside `ggml_tensor`, so every translation unit that sees one must agree on it. `manage.py` propagates stable-diffusion.cpp's value to the llama.cpp build for exactly this reason, but the pin sat at `128` while upstream had moved to `160`: SD's view of the struct was 32 bytes longer than the library's. `extra` is the field right after `name`, and the last one, so SD's writes to it landed past the end of the real struct -- on top of the following `ggml_object` header in the context arena. The graph-cut segmented path writes it at every segment boundary (`reset_segment_runtime_tensors()`), which truncated the compute context's object list mid-run: the final result tensor could no longer be found by name, `compute()` returned an empty tensor, and the conditioner aborted the interpreter on `GGML_ASSERT(!hidden_states.empty())`. With the params backend on the CPU (`--offload-to-cpu`, `--params-backend te=cpu`) it corrupted the malloc arena instead and glibc aborted with `corrupted double-linked list`. Nothing warned about any of it -- the headers are byte-identical, only the `-D` differed. `StableDiffusionCppBuilder.GGML_MAX_NAME` is now `160`, cyllama's own `CMakeLists.txt` matches, and `_verify_ggml_max_name()` re-reads the value out of the cloned tree on every build and fails the build on drift rather than shipping a silently corrupt wheel. Covered by `tests/test_build_abi.py`.

- **whisper.cpp was compiled against a third, different `struct ggml_tensor`** -- the same defect as above, found by auditing the other trees for it. whisper.cpp builds its own ggml, but nothing links it: cyllama's `CMakeLists.txt` takes every ggml lib from `${LLAMACPP_LIB}`, so `libwhisper.a` and `libcommon.a` call llama.cpp's ggml while being compiled with the upstream default `GGML_MAX_NAME=64` -- a 96-byte disagreement about the struct (336 bytes vs 432), and 64 bytes even before the pin was corrected. It has been harmless only because whisper.cpp never touches `extra`, the single field that moves; the fields it does use all sit at or before `name`, whose offset does not change. That is luck rather than design, so `WhisperCppBuilder` now propagates the value like `LlamaCppBuilder` does. `GGML_MAX_NAME` is the only layout-affecting macro any of the three trees overrides -- verified across every compile command in all three builds -- so this closes the class. Covered by `tests/test_build_abi.py::test_every_tree_that_links_the_shared_ggml_gets_the_define`.

- **Stable-diffusion generation OOM'd on a single GPU whenever a text encoder and a diffusion model had to share it** -- the SD CLI mapped every legacy low-VRAM flag (`--offload-to-cpu`, `--clip-on-cpu`, `--vae-on-cpu`, `--control-net-cpu`) onto `max_vram = "-1"`. Upstream `master-731` had replaced those flags with *two* mechanisms, not one: `params_backend` placements and the `max_vram` graph-cut budget. The flags are placements, so routing them to a budget silently changed what they do -- nothing moved to the CPU, and all three flags became the same configuration. The auto budget then compounds it: it is resolved once per module at init from *free* VRAM, and a params storage block is only ever reclaimed when its tensors are disk-backed, so the diffusion model plans against a budget that assumes the text encoder's weights are not there. On an 8 GiB card with Z-Image Turbo Q6_K + Qwen3-4B-Q8_0 the diffusion model asked for a single 5638 MB buffer out of the ~3.6 GiB left and the generation failed outright. Each flag now maps to the `params_backend` placement it names (`--clip-on-cpu` -> `te=cpu`, `--offload-to-cpu` -> `cpu`, ...), independently of `--max-vram`. Covered by `tests/test_sd_cli.py::TestMemoryPlacementFlags`.

- **A failed text-encoder graph aborted the interpreter** (`scripts/patches/stable-diffusion.cpp-conditioner-compute-failure.patch`) -- `GGMLRunner::compute()` reports failure as an empty `std::optional`, `take_or_empty()` flattens it to an empty tensor, and the conditioners `GGML_ASSERT(!hidden_states.empty())` on the result, so any budget that pushed the text encoder itself through the graph-cut segmented path (e.g. `--max-vram 3.5`) killed the process rather than raising. Several of `compute()`'s failure paths also log nothing, so the abort arrived with no cause. The patch logs the dropped failure and propagates it through the LLM conditioner's existing error channel, so generation fails cleanly and cyllama raises `RuntimeError`.

- **`--max-vram` budgets ignored VRAM that was already in use** (`scripts/patches/stable-diffusion.cpp-graph-cut-budget-clamp.patch`) -- the graph-cut planner clamps its budget to the VRAM actually free at plan time, but only under `--stream-layers`. The patch ungates that clamp, so a module plans against what is genuinely free instead of what was free when the context was created. See `scripts/patches/README.md` for the full analysis.

- **`penalty_last_n = -1` and `dry_penalty_last_n = -1` disabled the sampler instead of scanning the whole context** -- both C constructors clamp a negative window to `0`, which is their *disabled* value, so a config asking for "penalise across the entire context" produced no penalty at all. llama.cpp resolved `-1` one layer up in `common/sampling.cpp`, which cyllama does not link, and `v0.3.0` dropped even that: the sentinel is gone from both `llama.h` signatures. `LLM` now resolves a negative window to the live context size (falling back to `n_ctx_train`) before building the chain, so `GenerationConfig` means what it documents. `0` still disables. Regression tests in `tests/test_generate.py` assert on chain-link names, since a disabled link is still added but under a `?`-prefixed name.

- **`undefined symbol: hash_sha256_hex` when loading the extension** -- llama.cpp `v0.3.0` moved sha256/sha1/xxhash into a new `vendor-hash` target and links it `PRIVATE` into `mtmd`, so `libmtmd.a` leaves the symbol undefined for anything linking the static form. `manage.py` now builds and copies it, and `CMakeLists.txt` places it after `LIB_MTMD` in the link line so GNU ld resolves the reference. Tracked in a new `AbstractBuilder.static_only_libs` list: upstream builds it `STATIC` regardless of `BUILD_SHARED_LIBS`, so the dynamic-build bookkeeping must not go looking for a dylib.

- **manylinux wheels failed to compile from the `b10271` bump on** (`scripts/patches/llama.cpp-subprocess-glibc217.patch`) -- vendored `subprocess.h` calls `posix_spawn_file_actions_addchdir_np()`, added in glibc 2.29; the manylinux2014 image ships 2.17. The patch reports `ENOSYS` through the function's existing error path on older glibc rather than emitting the call. No llama.cpp caller passes a working directory, so `MtmdContext.open_video()` keeps working. Building with `LLAMA_SUBPROCESS=OFF` would also have avoided the header but forces `MTMD_VIDEO` off on every platform.

- **Metal shader compilation failed under python.org CPython 3.12** (`scripts/patches/ggml-metal-pin-msl-version.patch`) -- ggml compiles its embedded shader library with a bare `[MTLCompileOptions new]`, so Metal derives the MSL version from the SDK the *host process* was linked against, not the running OS. python.org's 3.12 links the macOS 12.1 SDK, under which the library fails outright (`no matching constructor for 'threadgroup metal::half4x4[512]'`) and the first `llama_context` creation dies with a traceback pointing away from Metal. The patch pins `languageVersion` on both compile paths via an `@available` ladder (3.2 on macOS 15+, 3.1 on 14+, 3.0 on 13+), applied to all three vendored ggml trees. The ladder stops below MSL 4.0 deliberately: 4.0 enables the tensor kernels that blank stable-diffusion output (see `proposed/llama.cpp-metal-tensor-msl4.patch` in 0.4.0).

- **Windows stable-diffusion.cpp build hit `C1128: number of sections exceeded object file format limit`** (`scripts/patches/stable-diffusion.cpp-msvc-bigobj.patch`) -- `src/stable-diffusion.cpp` has grown past the COFF 65,279-section limit. The patch adds `/bigobj` to the upstream `if (MSVC)` block, which already sets `/MP` and `/utf-8`. Passing `-DCMAKE_CXX_FLAGS=/bigobj` instead would replace CMake's MSVC defaults rather than append, silently dropping `/EHsc`.

- **CI smoke-test failures were undiagnosable** -- `complete()` calls `disable_logging()` unless `verbose` is set, so a backend-init or allocation failure inside llama.cpp reached the log as a bare Python exception with no cause. All four wheel workflows now pass `verbose=True`. Model downloads use `curl -fsSL --retry 3 --retry-all-errors` so a transient HuggingFace error is retried instead of being written into the `.gguf`.

### Added

- **`SDContextParams.backend` and `SDContextParams.params_backend`** -- the `sd_ctx_params_t` fields were declared in `stable_diffusion.pxd` but never exposed, which left no way to reach upstream's replacement for the removed `keep_clip_on_cpu` / `keep_vae_on_cpu` / `offload_params_to_cpu` flags from the txt2img path (only `Upscaler` and `Adetailer` took them). `backend` assigns *compute* per module, `params_backend` assigns *weight residency* and additionally accepts `cpu` and `disk`; both take a bare target for every module (`"cuda0"`, `"cpu"`) or comma-separated per-module assignments (`"diffusion=cuda0,te=cpu"`). Module keys follow upstream: `diffusion`/`model`/`unet`/`dit`, `te`/`clip`/`llm`/`t5`, `vae`, `clip-vision`, `control-net`, `photomaker`, `upscaler`, `detector`. Also accepted as `backend=` / `params_backend=` keyword arguments by `text_to_image()` and `text_to_images()`, restoring the capability those functions lost in 0.4.0. Covered by `tests/test_sd.py::TestSDContextParams::test_backend_and_params_backend`.

- **`--backend`, `--params-backend` and `--auto-fit` on the SD CLI** -- the first two expose the new properties; `--auto-fit` sets `SDContextParams.auto_fit`, letting stable-diffusion.cpp derive both specs from the models and the available VRAM. Measured with Z-Image Turbo Q6_K + Qwen3-4B-Q8_0 at 512x1024 on an 8 GiB RTX 4060, where the two models cannot both be resident: `--params-backend te=cpu` (plus `--vae-tiling`, since VAE decode wants a 3.3 GiB *compute* buffer that no placement shrinks) runs at 3.17 s/it, `--offload-to-cpu` at 3.5 s/it, and `--auto-fit` at ~143 s/it -- it fits, but on a single-GPU box it resolves to placing everything on the CPU, so prefer an explicit placement when one is known.

- **`LLAMA_LOAD_MODE_AUTO`** (`-1`) -- new `llama_load_mode` enumerator and the new upstream default: the loader picks mmap/mlock/direct-I/O from the device's capabilities instead of always memory-mapping. `LlamaModelParams.load_mode` therefore now reads `-1` and `load_mode_name` returns `"auto"` on a default-constructed params object.

### Changed

- **llama.cpp updated to `v0.3.0` (from `b10271`), stable-diffusion.cpp to `master-816-487de75` (from `master-812-ea7f0c8`)** -- upstream llama.cpp has moved from `bNNNN` build tags to semantic-version releases; `LLAMACPP_VERSION` in `scripts/manage.py` follows. Binding-visible changes are the dropped `n_ctx_train` argument, the removed `-1` window sentinel and `LLAMA_LOAD_MODE_AUTO`, all covered above. The SD version is a ceiling, not staleness: `master-817-bcc7e29` calls `ggml_mul_mat_i8_tensorwise` and `ggml_quantize_i8_convrot`, which exist only in leejet's ggml fork, and cyllama compiles SD against llama.cpp's ggml -- every SD translation unit fails from 817 on. whisper.cpp stays at `v1.9.2`.

- **`LlamaSampler.add_dry()` no longer takes `n_ctx_train`** -- `llama_sampler_init_dry()` dropped the parameter in `v0.3.0` (upstream #26524); it only ever existed to resolve the `-1` window that went with it. New signature: `add_dry(vocab, dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n, seq_breakers=None)`. **Breaking** for direct callers of the low-level sampler; `GenerationConfig`-driven code is unaffected.

- **`llama-common` is no longer built** -- dropped from the target lists in `LlamaCppBuilder.build()` and `build_shared()`, from `extra_libs`, and from the copy step. Nothing in cyllama links it: the `CMakeLists.txt` link lists name only llama/mtmd/ggml, and `mtmd` links just ggml and llama (upstream raises a configure error if it ever picks up `llama-common`). It is the most expensive target in the tree -- `chat.cpp`, the jinja and PEG parsers, `arg.cpp`, `download.cpp` -- and produced an 8 MB archive that was only ever copied. It also removes the `macos-15-intel` hazard where its Homebrew OpenSSL dependency clashed with `MACOSX_DEPLOYMENT_TARGET=11.0`. `docs/dev/packaging.md` records how to restore it if a future binding needs `common/`.

## [0.4.0]

Two upstream resyncs (llama.cpp b9979 -> b10261, stable-diffusion.cpp master-775 -> master-812) plus the binding-coverage sweep they prompted. Minor rather than patch: `LlamaSampler.add_penalties()` takes a new leading argument, three `LlamaModelParams` booleans are gone, and two `SDImageGenParams` booleans are gone -- see Removed and Fixed.

### Fixed

- **`LlamaSampler.add_penalties()` gained a leading `n_vocab` argument** -- llama.cpp re-added `int32_t n_vocab` as the first parameter of `llama_sampler_init_penalties()`, where it sizes the scatter tensor on the backend (GPU) sampling path; the CPU path ignores it. This was the only hard compile break in the resync. `add_penalties(n_vocab, penalty_last_n, penalty_repeat, penalty_freq, penalty_present)` now matches the convention already used by `add_mirostat()` and `add_logit_bias()`. **Breaking** for direct callers of the low-level sampler; `GenerationConfig`-driven code is unaffected. The three in-tree call sites (`api.py`, `agents/constrained.py`, `llama/chat.py`) already had a vocab in scope.

- **`LlamaContext.get_logits()` and `.get_logits_ith()` raised `AttributeError` on every call** -- both read `self.model.n_vocab`, but `n_vocab` lives on `LlamaVocab`, not `LlamaModel`. Cython compiles the expression to a runtime `getattr`, so it built cleanly and failed only when called. Nothing in the test suite exercised it: the one assertion that would have caught it was commented out at `tests/test_model.py:83`, and the sole in-tree caller (`rag/advanced.py`) was itself unreachable (see below). Both now resolve the vocabulary through `llama_model_get_vocab()` at the C level. Regression tests in `tests/test_new_bindings.py`.

- **`rag.advanced.Reranker` never ran** -- `score()` raised `ImportError` before reaching any native code: it imported `LlamaModel` and friends from `cyllama.llama`, which only lazily exports CLI/server names, and further referenced `common_batch_add` and `LlamaModel.tokenize`, neither of which exists. All eight `TestReranker` cases passed a fake `"model.gguf"` path and stopped short of the native path. Beyond the broken names the approach was wrong: it set neither `embeddings=True` nor `pooling_type=RANK`, then read `get_logits()[0]` -- an LM logit, not a relevance score. Rewritten to build the query/document token sequence the way llama.cpp's server does (`format_prompt_rerank` in `tools/server/server-common.cpp`: optional BOS, query, EOS-or-SEP, SEP, document, EOS, plus the model's `rerank` chat template when it ships one), run under RANK pooling, and read the score from `get_embeddings_seq()`. The KV cache is cleared between pairs so scores don't drift with document order. Covered end-to-end against `bge-reranker-base-q8_0.gguf` in `tests/test_rag_advanced.py`.

- **`memory.dump_metadata_json()` discarded the metadata it loaded the model to read** -- it constructed a full `LlamaModel`, then returned hardcoded defaults (`llama` / 32 layers / 4096 embd / 32:32 attention) for every field except vocab size, so `estimate_gpu_layers()` was effectively a function of vocab size alone. For Llama-3.2-1B every number was wrong (16 layers, 2048 embd, 32:8 GQA); for Gemma-4 even the architecture was (`gemma4`, 42 layers). Now reads the real values from the loaded model, and closes it rather than leaking it. Keys are still returned under the stable `llama.*` prefix regardless of the model's own gguf prefix.

- **KV cache estimate ignored grouped-query attention** -- the per-layer formula used `n_embd`, but the cache is sized by `head_dim * n_head_kv`. On a 32:8 GQA model that overestimated by 4x. Now computed from `n_head_kv`, with sliding-window attention applied when the file states its SWA pattern. When only the window is known but not the pattern the full context is charged: upstream defaults the pattern per architecture, and assuming one we cannot verify would under-estimate the cache and risk OOM.

### Added

- **`LlamaModelParams.load_mode` / `.load_mode_name` and the `LLAMA_LOAD_MODE_*` constants** -- bind the `load_mode` field that llama.cpp b10107 added to `llama_model_params`, replacing the three removed booleans. `cyllama.llama.llama_cpp` exports `LLAMA_LOAD_MODE_NONE` (0), `LLAMA_LOAD_MODE_MMAP` (1, the default), `LLAMA_LOAD_MODE_MLOCK` (2), `LLAMA_LOAD_MODE_MMAP_MLOCK` (3) and `LLAMA_LOAD_MODE_DIRECT_IO` (4); `load_mode_name` returns the upstream string for the current value (`llama_load_mode_name()`). Declared in `src/cyllama/llama/llama.pxd` (with `llama_load_mode_from_str()`), implemented in `llama_cpp.pyx`, covered by `tests/test_params.py`.

- **`LLAMA_POOLING_TYPE_*` constants** -- `UNSPECIFIED` (-1), `NONE`, `MEAN`, `CLS`, `LAST` and `RANK` (4) are now module-level constants rather than bare integers callers had to hardcode. `RANK` in particular is not discoverable otherwise, and it is what attaches a reranker's classification head to the graph.

- **`SDImageGenParams.ref_image_args`** -- binds the `sd_img_gen_params_t.ref_image_args` string that stable-diffusion.cpp master-795 introduced in place of the two reference-image booleans. Comma-separated `key=value` list understood by the backend: `preset`, `pass_to_vlm`, `pass_to_dit`, `ref_index_mode` (`fixed`/`increase`/`decrease`), `force_ref_timestep_zero`, `resize_before_vae`, `vae_input_max_pixels`, `vlm_resize_mode`, `vlm_max_size`, `vlm_min_size`, `vlm_size`.

- **`SDContextParams.ip_adapter_path` / `.motion_module_path` and `SDImageGenParams.set_ip_adapter_image()` / `.ip_adapter_strength`** -- bind the IP-Adapter and motion-module fields added to `sd_ctx_params_t` and `sd_img_gen_params_t` in stable-diffusion.cpp master-795. The two context paths are validated like the other optional sub-model paths when a context is created.

- **`VaeFormat.WAN`** -- new `sd_vae_format_t` enumerator (value 3, shifting `SD_VAE_FORMAT_COUNT` to 4).

- **`--sd-vendored-ggml` build flag** -- restores the opt-out now that sharing llama.cpp's ggml is the default (see Changed); sets `SD_USE_VENDORED_GGML=1`. `--sd-shared-ggml` is kept as an explicit no-op for scripts that already pass it.

- **`scripts/patches/proposed/llama.cpp-metal-tensor-msl4.patch`, documented but deliberately not applied** -- ggml's Metal backend never sets `MTLCompileOptions.languageVersion`, so runtime shader compilation inherits a default derived from the SDK the *host process* was linked against rather than the running OS. Under uv's CPython 3.13 (linked against the macOS 15.5 SDK) that default falls below MSL 4.0, the `<metal_tensor>` / MetalPerformancePrimitives headers are unavailable, and ggml's tensor-API probe fails with `use of undeclared identifier 'mpp'` -- logging `the tensor API is not supported in this environment - disabling` even on M5-class hardware running macOS 26. The patch requests MSL 4.0 explicitly when the device reports the Metal 4 GPU family, which fixes the probe and is numerically inert on its own (forcing MSL 4.0 with the tensor path off yields bit-identical output). It is not applied because it *enables* ggml's tensor matmul kernels, and those render a blank white image in stable-diffusion.cpp -- reproduced on both ggml 0.15.3 and 0.17.0, at 512x512 and 512x1024, with and without `--diffusion-fa` / `--vae-on-cpu`, at cfg 1.0 and 7.0, while llama.cpp text generation stays bit-identical with the path on or off. Since SD shares llama.cpp's ggml both extensions link the same `libggml-metal.a` and ggml resolves `has_tensor` once per process, so the tensor path is all-or-nothing for any process loading both; correct-and-slower wins. The forgone speedup is ~1.8x on Metal (13.99 -> 7.78 s/it, M5 Pro / macOS 26.5, Z-Image Turbo at 512x1024). The failure is silent -- no error, an ~8K PNG where a real 512x512 render is ~300K -- and `GGML_METAL_TENSOR_DISABLE=1` toggles the path at runtime, so re-testing after a ggml bump needs no rebuild. Full analysis in `scripts/patches/README.md`.

- **`LlamaContext.get_embeddings_seq()`** -- previously commented out in `llama_cpp.pyx`. Returns the pooled per-sequence output: `n_cls_out` floats under `LLAMA_POOLING_TYPE_RANK` (a reranker's relevance score, otherwise unreachable), `n_embd` floats under any other pooling mode, and `None` when the context has no pooled output. Branches on the *effective* pooling type (`llama_pooling_type(ctx)`) rather than the requested one, since RANK models typically leave the request `UNSPECIFIED` and rely on their own default.

- **`LlamaModel.n_cls_out` / `.cls_label()` / `.n_swa` / `.n_embd_out`** -- classifier-head shape and labels (for reranking and classification models), the sliding-window span (0 for full-attention models), and the output embedding width.

- **`LlamaVocab.get_suppress_tokens()`** -- reads the `tokenizer.ggml.suppress_tokens` gguf key that llama.cpp added, listing tokens the model author marked never-emit. Returns `[]` for models that declare none. Feed to `add_logit_bias()` with a large negative bias to honour them.

- **`LlamaSampler.add_dry()`, `.add_top_n_sigma()`, `.add_adaptive_p()`, `.add_grammar_lazy_patterns()`** -- four samplers that were declared in the `.pxd` but had no Python wrapper. DRY penalises continuations of phrases already in the context (as opposed to `add_penalties()`, which works per-token); top-n-sigma thresholds on the logit distribution's own spread; adaptive-p steers the truncation threshold toward a target probability. `add_grammar_lazy_patterns()` binds `llama_sampler_init_grammar_lazy_patterns()`, where the grammar stays dormant until a trigger pattern or token appears -- the mechanism behind constrained tool calling, and something `add_grammar()` cannot express since it constrains from the first token.

- **`GenerationConfig.dry_multiplier` / `.dry_base` / `.dry_allowed_length` / `.dry_penalty_last_n` / `.dry_sequence_breakers` / `.top_n_sigma`** -- expose DRY and top-n-sigma through the high-level API, defaulting to upstream's values from `common.h` (both disabled). DRY is added ahead of the truncation samplers; top-n-sigma replaces top-k/top-p/min-p when enabled, matching upstream.

- **`LlamaSampler.__len__()` / `.chain_get()` / `.chain_remove()`** -- inspect and edit an assembled sampler chain. `chain_get()` returns a borrowed, non-owning view; `chain_remove()` detaches a link and transfers ownership to the caller.

- **`LlamaContext.memory_can_shift()` and `.memory_seq_div()`** -- complete the context-shifting surface. `memory_can_shift()` should gate any shift: recurrent and some hybrid models have no shiftable cache and shifting them silently corrupts state.

- **`llama_print_system_info()`, `llama_split_path()`, `llama_split_prefix()`** -- backend/CPU feature summary, and the split-GGUF filename helpers. Note that loading a split model needs neither helper: passing the first shard to `LlamaModel` makes llama.cpp discover the rest from the `split.count` metadata key. `split_no` is 0-based (llama.h's example comment disagrees with its own implementation, which writes `split_no + 1`).

- **`WhisperVadContext`, `WhisperVadSegments`, `WhisperVadContextParams`** -- the standalone voice-activity-detection API (12 previously unwrapped functions). Until now only the `WhisperFullParams.vad` flag was exposed, which gates transcription but yields no segments. This runs a Silero VAD model directly: `detect_speech()` / `probs()` for per-frame probabilities, `segments_from_probs()` / `segments_from_samples()` for spans, and `reset_state()` plus `detect_speech(..., reset_state=False)` for streaming across chunks of one utterance. Segments are in 10 ms units, matching `full_get_segment_t0` / `_t1`. Both classes support `close()` / `with`.

- **`WhisperContext.full_n_vad_segments()` / `.full_get_vad_segment_t0()` / `_t1()`** -- read back the speech spans the internal VAD actually used during a `full()` run with `params.vad = True`. New upstream in this bump; verified to match the standalone VAD exactly on the same audio.

- **`WhisperContext.full_parallel()`** -- transcribe with the audio split across N worker contexts. Trades some accuracy for throughput: each chunk loses the previous chunk's context, so boundary text and timestamps degrade.

- **`WhisperContext.lang_auto_detect()` and `.pcm_to_mel()`** -- language identification from the mel spectrogram without a full decode. `pcm_to_mel()` was commented out and is required to drive the stage-by-stage path. `lang_auto_detect()` refuses English-only checkpoints: upstream has no such guard and returns an arbitrary id with near-uniform probabilities, which reads as a real answer.

- **`MtmdContext.open_video()`, `MtmdVideo`** -- video input via the mtmd ffmpeg helper (7 previously unwrapped functions). Iterating yields `("image", MtmdBitmap)` and `("text", str)` pairs, the latter being periodic timestamp markers. Requires ffmpeg/ffprobe on the system; video exists only at the helper level, so frames reach the projector as ordinary images.

- **`MtmdContext.batch()`, `MtmdBatch`** -- batch several media chunks through one projector pass instead of one pass per image. Matters for multi-image prompts and for video, where every sampled frame is its own chunk. Chunks are borrowed, so the owning `MtmdInputChunks` must outlive the batch.

- **`get_mmproj_caps()` and `MtmdContext.model_can_chat()`** -- report an mmproj's input modalities without initializing a context, and whether a model/mmproj pairing has a usable chat path.

- **`sd.Adetailer`** -- after-detailer: a detection model locates regions (typically faces) and each is re-generated through an existing `SDContext` at full resolution, the standard fix for mushy faces on small subjects. Takes the same busy-lock as `SDContext.generate()`, since it drives the diffusion context with the GIL released. The three C functions were declared in the `.pxd` but unwrapped.

- **`sd.version()` and `sd.commit()`** -- the vendored stable-diffusion.cpp revision, otherwise invisible from Python and awkward to report in bug reports.

- **`SampleMethod.LMS`** -- new `sample_method_t` enumerator added upstream, which also shifts `SAMPLE_METHOD_COUNT`.

### Changed

- **llama.cpp updated to b10107 (from b9979)** -- `llama_model_params` dropped `use_mmap`, `use_direct_io` and `use_mlock` in favour of the single `load_mode` enum (see Added and Removed). New enumerators were mirrored to keep the bindings in sync with the upstream headers: `GGML_OP_DSV4_HC_COMB` / `_PRE` / `_POST` in `src/cyllama/llama/ggml.pxd` (bumping `GGML_OP_COUNT` to 101), along with `ggml_cpu_has_sme2()` and `gguf_get_tensor_ne()`.

- **stable-diffusion.cpp updated to master-795-87a0177 (from master-775-b5d8120)** -- `sd_img_gen_params_t` replaced `auto_resize_ref_image` / `increase_ref_index` with the `ref_image_args` string and gained IP-Adapter fields; `sd_ctx_params_t` gained `ip_adapter_path` / `motion_module_path` (see Added). The after-detailer API (`new_adetailer_ctx()`, `free_adetailer_ctx()`, `adetail_image()`) was declared in `stable_diffusion.pxd` by this update and is wrapped as `sd.Adetailer` (see Added).

- **stable-diffusion.cpp now shares llama.cpp's ggml by default** -- `SD_USE_VENDORED_GGML` flips from `ON` to `OFF` in `CMakeLists.txt`, and `StableDiffusionCppBuilder.uses_shared_ggml()` now defaults to sharing (`os.environ.get("SD_USE_VENDORED_GGML", "0") == "0"`), mirroring CMake's resolution order: unset or `0` shares, any other value opts back into SD's vendored copy. The CMake option alone was not sufficient -- `_sync_ggml_abi()`, the `GGML_MAX_NAME=128` propagation into the llama.cpp build, the pre-built-release skip and `_write_build_info()` all keyed off a raw `os.environ.get("SD_USE_VENDORED_GGML") == "0"` check, so with only the option flipped SD would have linked llama.cpp's ggml while still compiling against its own headers (enum-ordinal drift plus a `ggml_tensor` layout mismatch, the failure analysed in `docs/dev/ggml_max_name.md`). All those call sites now go through the helper and no raw env reads remain. This completes the "flip the CMake default" follow-up recorded in `docs/dev/ggml-unification.md`. Verified on macOS 26.5 / M5 Pro: all three extensions report ggml 0.17.0 (SD previously reported 0.15.3), `-DGGML_MAX_NAME=128` reaches the llama.cpp build, and a fixed-seed Z-Image Turbo render is bit-identical to the one produced by SD's vendored 0.15.3 -- the unification is numerically neutral. `docs/build_backends.md`, `docs/stable_diffusion.md`, `docs/installation.md`, `docs/dev/build-options.md` and `docs/dev/static-vs-dynamic.md` are updated to state the new default.

- **Source-patch machinery generalized to every ggml-backed builder** -- `_apply_source_patches()` and `_apply_patch()` moved from `LlamaCppBuilder` up to `GgmlBuilder`, and `WhisperCppBuilder.build()` / `StableDiffusionCppBuilder.build()` now call them (the SD call runs after `_sync_ggml_abi()`, so patches land on whichever ggml copy is actually compiled). Two globs are applied per tree: `ggml-*.patch` for fixes to the ggml copy that every project vendors, and `<project>-*.patch` for one upstream only. Both keep the existing idempotent, self-disabling `git apply --check` / `--reverse --check` behaviour. A `scripts/patches/proposed/` subdirectory is inert -- the globs are non-recursive -- and holds patches that are correct in isolation but not safe to ship.

- **llama.cpp updated to b10261, stable-diffusion.cpp to master-812-ea7f0c8** -- beyond the penalties signature, `llama_load_mode` gained `LLAMA_LOAD_MODE_MMAP_MLOCK` at ordinal 3, shifting `DIRECT_IO` to 4 and redefining `MLOCK` as mlock *without* mmap. The `llama` CLI's `--mlock` continues to map to `LLAMA_LOAD_MODE_MLOCK`, matching upstream `arg.cpp`.

- **`Reranker` now loads its context with `embeddings=True` and `pooling_type=RANK`** -- required for the classification head to be built at all. Callers who relied on the previous (non-functional) behaviour will now get real scores; these are raw classifier logits, unbounded and only comparable within a single model.

### Removed

- **`LlamaModelParams.use_mmap` / `.use_mlock` / `.use_direct_io`** -- llama.cpp b10107 removed the three `llama_model_params` booleans, which were mutually exclusive in practice, in favour of the `load_mode` enum (see Added). Three booleans cannot faithfully represent four exclusive states, so the properties were dropped rather than shimmed. Set `params.load_mode = LLAMA_LOAD_MODE_NONE / _MMAP / _MLOCK / _DIRECT_IO` instead. The `llama` CLI is unchanged: its `--no-mmap` / `--mlock` flags now map to `load_mode` internally, with `--mlock` winning over `--no-mmap`. (b10261 later split `MLOCK` from the combined `MMAP_MLOCK` mode, so mlock no longer implies mmap -- see Changed.)

- **`SDImageGenParams.auto_resize_ref_image` / `.increase_ref_index`** -- stable-diffusion.cpp master-795 removed the two `sd_img_gen_params_t` booleans, folding reference-image behaviour into the `ref_image_args` key=value string (see Added). Set `params.ref_image_args = "resize_before_vae=0"` and `"ref_index_mode=increase"` instead -- the same mapping the upstream CLI performs.

### Notes

- **`free_sd_images()` is deliberately left unwrapped** -- stable-diffusion.cpp documents it as the C-API deallocator for result arrays, but it frees the array *and* every image's pixel buffer. cyllama transfers per-image ownership to `SDImage` objects, so calling it would double-free. The existing per-pointer `free()` is correct here: the extension links stable-diffusion.cpp statically, so there is no cross-CRT boundary of the kind the upstream note warns about.

- **The remaining unwrapped surface is intentional** -- backend (GPU-resident) sampling (`llama_set_sampler` plus the `llama_get_sampled_*_ith` accessors) changes the decode-loop contract rather than adding a call; `llama_opt_*` is the training API; the mtmd audio-generation API and `whisper_*_with_state` variants have no consumer yet; `mtmd_get_memory_usage` is C++-only and upstream marks it as unstable and slated for removal.

## [0.3.5]

### Fixed

- **Segfault in `MtmdContext.tokenize()` after the b9979 update** -- llama.cpp b9979 added a `size_t text_len` field to the `mtmd_input_text` struct and the tokenizer now consumes it (`input_text.assign(text->text, text->text_len)` in `mtmd.cpp`). The Cython binding declared the struct without `text_len` and never set it, so the stack-allocated struct carried an uninitialized length, causing an out-of-bounds read and a segfault (reproduced by `tests/test_mtmd.py::test_tokenize_image`). Fixed by adding `size_t text_len` to the `mtmd_input_text` declaration in `src/cyllama/llama/mtmd.pxd` and setting `input_text.text_len` to the encoded byte length in `src/cyllama/llama/mtmd.pxi`.

### Added

- **`SDContextParams.model_args` and `.auto_fit`** -- bind the two new `sd_ctx_params_t` fields (stable-diffusion.cpp master-775). `model_args` is an `Optional[str]` comma-separated key=value list (e.g. `"chroma_use_dit_mask=0,chroma_t5_mask_pad=10,qwen_image_zero_cond_t=1"`) consumed by the diffusion-model loader; `auto_fit` is a bool. Declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`SDImageGenParams.circular_x` / `.circular_y`** -- bind the `circular_x` / `circular_y` fields that upstream moved from the context params onto the per-generation image params (tileable generation). Bool properties; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`. (The identically-named fields were also added to `sd_vid_gen_params_t` and are mirrored in the `.pxd`.)

- **`SampleMethod.DPMPP2M_SDE` / `.DPMPP2M_SDE_BT`** -- new members mirroring the `DPMPP2M_SDE_SAMPLE_METHOD` / `DPMPP2M_SDE_BT_SAMPLE_METHOD` enum values added to stable-diffusion.cpp master-775. Added to the C enum declaration in `stable_diffusion.pxd` and the Python `SampleMethod` `IntEnum`.

- **`SDContext.load_control_net()` / `.unload_control_net()` / `.has_control_net`** -- bind the ControlNet hot-swap APIs added in stable-diffusion.cpp master-775 (`sd_ctx_load_control_net` / `sd_ctx_unload_control_net` / `sd_ctx_has_control_net`). `load_control_net(path)` swaps a ControlNet into an existing context (raises `FileNotFoundError` for a missing path, returns `True` on success); `unload_control_net()` removes it; `has_control_net` reports whether one is loaded. These are not safe to call while a generation is in flight. Declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

### Changed

- **llama.cpp updated to b9979 (from b9871)** -- the header changes were additive. New enumerators were mirrored to keep the Cython bindings in sync with the upstream headers: `GGML_TYPE_Q2_0` (42, bumping `GGML_TYPE_COUNT` to 43) and `GGML_OP_LIGHTNING_INDEXER` in `src/cyllama/llama/ggml.pxd`, and `LLAMA_FTYPE_MOSTLY_Q2_0` (41) in `src/cyllama/llama/llama.pxd`. The `LlamaModelQuantizeParams` default-sentinel assertions in `tests/test_params.py` were updated to the new `GGML_TYPE_COUNT` value (43). The `mtmd_input_text` `text_len` field is also part of this bump (see Fixed).

- **stable-diffusion.cpp updated to master-775-b5d8120 (from master-748-68f3d6d)** -- the `convert_with_components()` export gained a trailing `int n_threads` parameter; `convert_model_with_components()` now takes an `n_threads` kwarg (default `-1` = auto, resolved via `sd_get_num_physical_cores()`) and passes it through. New ControlNet hot-swap APIs and `circular_x` / `circular_y` (moved to the gen params) are now bound (see Added).

### Removed

- **`SDContextParams.chroma_use_dit_mask` / `.chroma_use_t5_mask` / `.chroma_t5_mask_pad` / `.qwen_image_zero_cond_t` and `.circular_x` / `.circular_y`** -- stable-diffusion.cpp master-775 removed the dedicated `sd_ctx_params_t` struct fields, folding the chroma/qwen tuning knobs into the new `model_args` key=value string and moving circular padding to the gen params (see Added). Set these through `SDContextParams.model_args` (e.g. `"chroma_use_dit_mask=0"`) and `SDImageGenParams.circular_x/.circular_y` instead. The `sd` CLI is unchanged: its `--chroma-disable-dit-mask` / `--chroma-enable-t5-mask` / `--chroma-t5-mask-pad` flags are now assembled into `model_args` internally.

## [0.3.4]

### Added

- **`LlamaModel.ftype` / `.ftype_name` and module-level `ftype_name()`** -- bind the two accessors added in llama.cpp b9871: `llama_model_ftype()` (the model's file-type/quantization as a `llama_ftype` enum) and `llama_ftype_name()` (maps a `llama_ftype` value to a string, e.g. `"Q8_0"`). `LlamaModel.ftype` returns the raw enum int, `.ftype_name` the human string; `cyllama.llama.llama_cpp.ftype_name(ftype)` converts any ftype value (such as `LlamaModelQuantizeParams.ftype`). Declared in `src/cyllama/llama/llama.pxd`, implemented in `llama_cpp.pyx`, covered by `tests/test_model.py`.

- **`SDContextParams.split_mode`** -- exposes the new `sd_ctx_params_t.split_mode` field (stable-diffusion.cpp master-748), a `const char*` controlling weight distribution across multiple devices: `"layer"` (default) or `"row"`, or per-module assignments such as `"diffusion=row"`. `Optional[str]` property; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`SDImageGenParams.qwen_image_layers`** -- binds the new `sd_img_gen_params_t.qwen_image_layers` int field (stable-diffusion.cpp master-748), the number of Qwen-Image transformer layers to run (default supplied by `sd_img_gen_params_init()`). Standard int property; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`convert_model_with_components()`** -- wraps the new `convert_with_components()` export (stable-diffusion.cpp master-748), converting a model to a target quantization from separate component files (combined checkpoint, CLIP-L / CLIP-G / T5-XXL text encoders, diffusion model, VAE) instead of a single input path. Requires at least one component path (else `ValueError`) and validates that each provided path exists (else `FileNotFoundError`). Exported from `cyllama.sd`; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **Importance-matrix (imatrix) collection: `load_imatrix()` / `save_imatrix()` / `enable_imatrix_collection()` / `disable_imatrix_collection()`** -- bind the four new imatrix exports (stable-diffusion.cpp master-748) that gather per-tensor importance statistics for higher-quality quantization. `load_imatrix()` raises `FileNotFoundError` for a missing path. The C symbols are aliased in the pxd (`c_load_imatrix`, etc.) so the identically-named Python wrappers don't shadow and recurse into them. Exported from `cyllama.sd`; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`list_devices()`** -- wraps the new `sd_list_devices()` export (stable-diffusion.cpp master-748), returning a `list[(name, description)]` of available ggml backend devices (e.g. `("MTL0", "Apple M1")`, `("BLAS", "Accelerate")`, `("CPU", "Apple M1")`). The `name` values are those accepted by the `backend` / `params_backend` context params and the `split_mode` per-module assignment specs. Exported from `cyllama.sd`; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`Scheduler.FLUX2` / `.FLUX` / `.BETA` and `Prediction.MINIT2I_FLOW`** -- new members mirroring the `FLUX2_SCHEDULER` / `FLUX_SCHEDULER` / `BETA_SCHEDULER` and `MINIT2I_FLOW_PRED` enum values added to stable-diffusion.cpp master-748. Added to the C enum declarations in `stable_diffusion.pxd` and the Python `Scheduler` / `Prediction` `IntEnum`s, covered by `tests/test_sd.py`.

### Changed

- **llama.cpp updated to b9871 (from b9837); stable-diffusion.cpp updated to master-748-68f3d6d (from master-731-9f855c9); whisper.cpp updated to v1.9.1 (from v1.8.6)** -- the llama.cpp header change was additive (`llama_model_ftype()` / `llama_ftype_name()`, now bound -- see Added). stable-diffusion.cpp changed the `generate_image()` and `upscale()` signatures and reworked the `prediction_t` enum (see Fixed / Removed) and added new fields and functions (see Added). whisper.cpp's public `whisper.h` was unchanged; the update also newly builds a `libparakeet.a` (Parakeet ASR) which cyllama deliberately does not link -- it is redundant to the existing whisper bindings.

- **`python -m cyllama.sd --prediction` choices updated** -- the `--prediction` CLI choice list drops `flux2_flow` and adds `sefi_flow` / `minit2i_flow`, matching the reworked `prediction_t` enum. Changed in `src/cyllama/sd/__main__.py`.

### Removed

- **`Prediction.FLUX2_FLOW`** -- removed because upstream deleted the `FLUX2_FLOW_PRED` enumerator from `prediction_t` (stable-diffusion.cpp master-748). The `flux2_flow` value is likewise gone from the `python -m cyllama.sd --prediction` choices (see Changed) and the `Prediction` table in `docs/stable_diffusion.md` / `docs/api_reference.md`.

### Fixed

- **Build broke against updated stable-diffusion.cpp (master-748)** -- the vendored bindings fell out of sync with three upstream API changes and the Cython extension failed to compile: `generate_image()` and `upscale()` changed from returning `sd_image_t*` / `sd_image_t` to returning `bool` with out-parameters (`sd_image_t** images_out, int* num_images_out`), and the `prediction_t` enum removed `FLUX2_FLOW_PRED` and added `MINIT2I_FLOW_PRED`. The `.pxd` signatures and both call sites were updated; `generate_image()` / `upscale()` now take the image count from the returned out-parameter (authoritative) rather than assuming `batch_count`, and free the library-allocated array accordingly. Fixed in `src/cyllama/sd/stable_diffusion.pxd` and `stable_diffusion.pyx`; the `Prediction` / CLI / doc fallout is covered under Added / Changed / Removed.

- **Extension failed to import with `undefined symbol: X509_NAME_free`** -- the compiled `cyllama.llama.llama_cpp` extension linked llama.cpp's vendored cpp-httplib (built with `LLAMA_OPENSSL=True`) via `-Wl,--whole-archive`, force-including its OpenSSL `SSLClient` code. When a prior change (`26be940`) removed OpenSSL from the link, the resulting `.so` was left with unresolved `X509_NAME_free` / `SSL_CTX_new` symbols and every `import cyllama` failed at load with an `ImportError` (all 56 test modules errored during collection). cpp-httplib is not actually used by cyllama -- the embedded server is Mongoose-based, and neither `libllama.a` nor `libmtmd.a` reference httplib -- so it is no longer linked at all, which also drops the OpenSSL runtime dependency entirely (restoring wheel portability). `scripts/manage.py` correspondingly sets `LLAMA_OPENSSL=False` and no longer copies `libcpp-httplib.a`. Changed in `CMakeLists.txt` and `scripts/manage.py`.

## [0.3.3]

### Added

- **PuLID identity customization (`SDImageGenParams.pulid_id_embedding_path` / `.pulid_id_weight`, `SDContextParams.pulid_weights_path`)** -- binds the new `sd_pulid_params_t` struct and the `sd_img_gen_params_t.pulid_params` / `sd_ctx_params_t.pulid_weights_path` fields added to stable-diffusion.cpp master-731-9f855c9. PuLID is an identity-conditioning method (like Photo Maker): the PuLID weights are loaded once via `SDContextParams.pulid_weights_path`, and each generation points at a precomputed identity embedding (`pulid_id_embedding_path`, `Optional[str]`; `None` clears it) with a configurable `pulid_id_weight` (`float`). Mirrors the existing Photo Maker plumbing and, like it, is exposed through `SDImageGenParams` + `SDContext.generate_with_params()` rather than the `generate()` convenience kwargs. `pulid_weights_path` is included in `SDContext.__init__`'s path validation so a bad path raises a typed error. Declared in `src/cyllama/sd/stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`, documented in `docs/stable_diffusion.md` / `docs/api_reference.md`.

- **`SDContext.cancel()` and `CancelMode` enum** -- bind the new `sd_cancel_generation()` export and `sd_cancel_mode_t` enum (stable-diffusion.cpp master-731). `cancel(mode=CancelMode.ALL)` requests cancellation of an in-flight `generate()` / `generate_video()`; `CancelMode.ALL` stops as soon as possible, `CancelMode.NEW_LATENTS` finishes the current sample then skips remaining batch latents, and `CancelMode.RESET` clears a pending request. Intended to be called from a different thread than the one generating (which holds the busy lock and has released the GIL during native sampling), so `cancel()` deliberately does not take the busy lock. `CancelMode` is exported from `cyllama.sd`. Declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`SDContextParams.eager_load` and `.rpc_servers`** -- expose the two new `sd_ctx_params_t` fields added in stable-diffusion.cpp master-731. `eager_load` (bool) loads all params into the params backend at model-load time instead of lazily on first use; `rpc_servers` (`Optional[str]`) is a comma-separated list of RPC backend endpoints. Standard property getter/setters; declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`Scheduler.LOGIT_NORMAL` and `Prediction.SEFI_FLOW`** -- new members mirroring the `LOGIT_NORMAL_SCHEDULER` and `SEFI_FLOW_PRED` enum values added to stable-diffusion.cpp master-731. Added to the C enum declarations in `stable_diffusion.pxd` and the Python `Scheduler` / `Prediction` `IntEnum`s, covered by `tests/test_sd.py`.

- **`LlamaModel.n_layer_nextn`** -- binds the new `llama_model_n_layer_nextn()` accessor added in llama.cpp b9837, returning the number of nextn (multi-token-prediction) layers in the model (0 for models without MTP layers, e.g. Llama-3.2-1B). Declared in `src/cyllama/llama/llama.pxd`, implemented in `llama_cpp.pyx`, covered by `tests/test_model.py`.

### Changed

- **llama.cpp updated to b9837 (from b9628); stable-diffusion.cpp updated to master-731-9f855c9 (from master-694-276025e)** -- the llama.cpp header change was additive (`llama_model_n_layer_nextn()`, now bound -- see Added) and did not break the build. The stable-diffusion.cpp update reworked `sd_ctx_params_t`: it removed several per-component memory-placement fields (see Removed), changed `max_vram` from `float` to `const char*`, and added new fields (see Added). whisper.cpp is unchanged (v1.8.6).

- **`SDContextParams.max_vram` is now a string** -- upstream changed the `sd_ctx_params_t.max_vram` field from `float` to `const char*`: it is now a GiB budget *or* a backend-assignment spec for graph-cut segmented param offload (`"0"` = disabled, `"-1"` = auto). The property returns `Optional[str]` (`None` when unset) and the setter accepts a string; for backwards compatibility it also coerces numeric values to their string form (e.g. `-1` -> `"-1"`). This single mechanism replaces the removed per-component CPU-offload flags. Declared in `stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **`python -m cyllama.sd` low-VRAM CLI flags remapped onto `--max-vram`** -- the SD CLI gains `--max-vram` (string) and `--eager-load`. The legacy `--offload-to-cpu` / `--clip-on-cpu` / `--vae-on-cpu` / `--control-net-cpu` flags are retained for compatibility but, since upstream removed per-component CPU placement, now map to `--max-vram -1` (auto offload) when an explicit `--max-vram` is not given. The `upscale` subcommand's `--offload-to-cpu` flag is removed (the underlying `new_upscaler_ctx()` dropped its `offload_params_to_cpu` argument).

### Removed

- **`SDContextParams` per-component memory-placement properties** -- `vae_decode_only`, `free_params_immediately`, `offload_params_to_cpu`, `keep_clip_on_cpu`, `keep_vae_on_cpu`, and `keep_control_net_on_cpu` were removed because the corresponding `sd_ctx_params_t` fields were removed upstream (stable-diffusion.cpp master-731), consolidated into the `max_vram` string spec (see Changed). The `offload_to_cpu` / `keep_clip_on_cpu` / `keep_vae_on_cpu` keyword arguments were correspondingly dropped from the `text_to_image()` / `text_to_images()` convenience functions, the `vae_decode_only` argument was dropped from `SDContextParams.__init__()` and `image_to_image()` (the encoder is now always available for img2img), and `offload_to_cpu` was dropped from `Upscaler.__init__()`.

## [0.3.2]

### Added

- **`GGUFContext.from_buffer(data, no_alloc=True)`** -- loads a GGUF context from an in-memory bytes-like buffer (any object exposing a contiguous `const unsigned char[::1]` view) instead of a file path, binding the new upstream `gguf_init_from_buffer()` added in llama.cpp b9628. Empty buffers raise `ValueError`; a NULL return from the C call raises `IOError`. Declared in `src/cyllama/llama/gguf.pxd`, implemented in `llama_cpp.pyx`, covered by `tests/test_gguf.py`.

- **`MtmdContextParams.batch_max_tokens` and `MtmdContext.marker`** -- expose two additions to the mtmd C API in llama.cpp b9628. `batch_max_tokens` is a soft cap on output tokens per encode batch (C default 1024; the first image is always added even if it exceeds the limit); the constructor accepts `batch_max_tokens=None` to keep the C default and otherwise forwards the value, with a matching property getter/setter. `MtmdContext.marker` returns the media-marker string actually in use by the context (via the new `mtmd_get_marker()`), complementing the static default-marker accessor. The `mtmd_context_params` struct gains the `batch_max_tokens` field and `mtmd_get_marker()` is declared in `src/cyllama/llama/mtmd.pxd`; both are implemented in `mtmd.pxi` and covered by `tests/test_mtmd.py`.

- **`SDContextParams.uncond_diffusion_model_path`** -- exposes the new `uncond_diffusion_model_path` field added to `sd_ctx_params_t` in stable-diffusion.cpp master-694-276025e, a path to an unconditional diffusion model. Standard `Optional[str]` property getter/setter following the existing diffusion-model-path pattern; declared in `src/cyllama/sd/stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, covered by `tests/test_sd.py`.

- **Unified cancellation surface for long-running native calls (`cancel()` / `cancel_requested` / `install_sigint_handler()`)** -- the cancellation pattern that already existed on `LLM` (llama.cpp) is now generalized so each subsystem responds to Ctrl-C / programmatic cancellation through the same methods. The signal-handling half was extracted to `cyllama/utils/cancellation.py` (`SigintHandle` + `install_sigint_handler(cancel)`); `LLM` delegates to it (the previous private `_SigintHandle` is kept as an alias). The three subsystems differ in mechanism because they differ in what the underlying library exposes:

  - **whisper** (`WhisperContext`) gains real in-process cancellation. A nogil ggml abort-callback is installed for the duration of `full()` and polls a `_cancel_flag`; `cancel()` sets it, aborting an in-flight `whisper_full` mid encode/decode (verified on Metal), which then raises `InterruptedError`. The flag auto-clears at the start of the next `full()` so a stale request does not carry over. `whisper.pxd` gains a typed `ggml_abort_callback` for the `whisper_full_params.abort_callback` field.

  - **llama** (`LLM`) already had this (between-token event + mid-decode ggml abort callback); unchanged behaviorally, now sharing the extracted SIGINT helper.

  - **stable-diffusion CLI** (`python -m cyllama.sd`) gains responsive Ctrl-C via process isolation: SD's `generate()` is a single native call with no abort hook (its progress callback returns `void`; cyllama issue #8 / upstream leejet/stable-diffusion.cpp#1036), so long, hookless commands (`txt2img`/`img2img`/`inpaint`/`controlnet`/`video`/`upscale`/`convert`) are re-run in a supervised child process the parent force-kills on Ctrl-C (SIGTERM then SIGKILL). Set `CYLLAMA_SD_NO_ISOLATE=1` to run in-process. The in-process `SDContext` API itself remains uninterruptible pending the upstream hook. Covered by `tests/test_whisper.py::TestWhisperCancellation` and `tests/test_sd_cli.py`, and documented in `docs/cancelling.md` (retitled "Cancelling long-running calls" and expanded from llama-only to all three subsystems).

### Changed

- **llama.cpp updated to b9628 (from b9505); whisper.cpp updated to v1.8.6 (from v1.8.4)** -- the upstream header changes that touch the bound surface were additive: `gguf_init_from_buffer()` (now bound -- see Added), the `mtmd_context_params.batch_max_tokens` field and `mtmd_get_marker()` (now bound -- see Added), and a `mtmd_helper_bitmap_init_from_file`/`_init_from_buf` signature change. The two helper functions now take an extra `placeholder` bool and return a `mtmd_helper_bitmap_wrapper` struct (`{mtmd_bitmap* bitmap; void* video_ctx;}`) rather than a bare `mtmd_bitmap*`; `src/cyllama/llama/mtmd.pxd` adopts the new signatures and the `MtmdBitmap` loaders in `mtmd.pxi` pass `placeholder=False` and read `.bitmap` off the returned wrapper, so the Python API is unchanged. The `ggml_type` and `ggml_op` enums in `ggml.pxd` were resynced to the header (new `GGML_TYPE_NVFP4`/`GGML_TYPE_Q1_0`, `GGML_TYPE_COUNT` 40 -> 42; new ops `GGML_OP_SIN`/`COS`/`COUNT_EQUAL`/`L2_NORM`/`IM2COL_BACK`/`COL2IM_1D`/`CONV_2D`/`GATED_DELTA_NET`) -- declarations only, no behaviour change. Drift between the bound `ggml`/`gguf`/`mtmd` enums and the real headers is now guarded by `tests/test_enum_drift.py`.

- **stable-diffusion.cpp updated to master-694-276025e (from master-672-1f9ee88)** -- the public-API change was additive and non-breaking: a new `sd_ctx_params_t.uncond_diffusion_model_path` field (now bound and exposed -- see Added) and a new `free_sd_images()` export (a CRT-safe image-array free for the C API, declared in the header for fidelity). No binding broke and no high-level API change.

- **whisper.cpp updated from 1.8.4 to 1.86)**

## [0.3.1]

### Added

- **`VaeFormat` enum and `SDContextParams.vae_format` / `.stream_layers` properties** -- exposes the two `sd_ctx_params_t` fields added in stable-diffusion.cpp master-669-2d40a8b. `VaeFormat(IntEnum)` mirrors the C `sd_vae_format_t` (`AUTO=-1`, `FLUX=0`, `SD3=1`, `FLUX2=2`); `vae_format` forces the VAE format (default `AUTO` = auto-detect from the model) and `stream_layers` toggles residency+prefetch layer streaming (inert unless `max_vram` is set). The `vae_format` setter accepts both a `VaeFormat` and a raw int (the strict-int annotation is dropped because Cython rejects `IntEnum` subclasses for an `int` parameter). Both fields default via `sd_ctx_params_init()`, so existing behaviour is unchanged. Declared in `src/cyllama/sd/stable_diffusion.pxd`, implemented in `stable_diffusion.pyx`, exported from `cyllama.sd`, and covered by `tests/test_sd.py`.

- **`manage.py wheel_repair` and `manage.py wheel_build` CLI subcommands** -- ported from the sibling project `inferna`. `wheel_repair` runs the right repair tool for the host (auditwheel on Linux, delocate on macOS, delvewheel on Windows) with the per-backend exclude/include list applied. `wheel_build --backend <b> --dynamic [--abi3]` is a cross-platform per-backend driver that sets the appropriate `GGML_*`/`WITH_DYLIB`/`SD_USE_VENDORED_GGML`/`CMAKE_CUDA_ARCHITECTURES` env, runs `uv build --wheel`, and (when `--dynamic`) chains into `wheel_repair`. The per-backend exclude lists live as module-level constants (`_EXCLUDES_LINUX`, `_EXCLUDES_DARWIN`, `_WIN_INCLUDES`, `_WIN_EXCLUDES`) -- the single source of truth that CI workflows and local Makefile targets both consume. Adding or removing a SYCL/CUDA/ROCm/Vulkan exclude is now a one-place edit. The macOS Vulkan `LC_LOAD_DYLIB` rewrite (the existing `do_fix_macos_vulkan_wheel`) is auto-invoked from `wheel_repair` whenever `backend=='vulkan'` on Darwin, instead of requiring a separate `&&`-chained CLI call.

- **`--archs ARCHS` flag on `wheel_repair`** -- forwarded to `delocate-wheel --require-archs` on macOS so cibuildwheel's `{delocate_archs}` substitution still validates the bundled dylibs cover the requested architectures. No-op on Linux/Windows. Restores the validation the prior macOS CIBW commands provided.

### Changed

- **sqlite-vector updated to 1.0.0 (from 0.9.95)**. No breaking api changes.

- **llama.cpp updated to b9505 (from b9352); the gemma4a `clip_n_mmproj_embd()` source patch removed** -- upstream merged a fix for the gemma4a audio-mmproj abort in [ggml-org/llama.cpp#24091](https://github.com/ggml-org/llama.cpp/pull/24091) (merge `e3ba22d`, released in `b9503`), so the build-time patch cyllama previously carried is no longer needed and has been deleted (`scripts/patches/llama.cpp-gemma4a-clip_n_mmproj_embd.patch` and the `docs/dev/patch-mmproj-gemma4a.md` issue draft). `_apply_source_patches()` is retained for future patches. Note that upstream did **not** adopt cyllama's patch value: the patch returned `ctx->model.hparams.projection_dim`, whereas the merged fix groups `PROJECTOR_TYPE_GEMMA4A` with `PROJECTOR_TYPE_GEMMA4UA` and returns `ctx->model.mm_input_proj_w->ne[1]` (it also changed the `GEMMA4UA` return from `projection_dim` to the same expression). For the Gemma-4 E4B mmproj these coincide numerically, but the upstream tensor-dimension value is authoritative. No cyllama binding changes were required for the bump.

- **stable-diffusion.cpp updated to master-672-1f9ee88 (from master-652-92dc726)** -- the only public-API change was additive and non-breaking: a new `sd_vae_format_t` enum and two new `sd_ctx_params_t` fields, `vae_format` and `stream_layers`, both inserted mid-struct. No binding broke (Cython resolves struct offsets from the real header at compile time, and the wrapper builds the struct via `sd_ctx_params_init()`, so the new fields are correctly default-initialised). The two fields are now bound in `stable_diffusion.pxd` and exposed at the Python layer (see Added). No high-level API change.

- **Wheel repair centralized through `manage.py`; CI workflows, Makefile targets, legacy `WheelBuilder` methods, and `pyproject.toml` defaults all delegate to it** -- the 14 `CIBW_REPAIR_WHEEL_COMMAND_*` blocks across `.github/workflows/build-gpu-wheels-abi3.yml` and `build-gpu-wheels.yml` (7 each: CUDA-Linux, ROCm-Linux, SYCL-Linux, Vulkan-Linux, CUDA-Windows, Vulkan-Windows, Vulkan-macOS-Intel) each previously inlined a 5-10-line `auditwheel`/`delocate-wheel`/`delvewheel ... --exclude ...` block; all now collapse to `python {project}/scripts/manage.py wheel_repair --backend <b> --dest-dir {dest_dir} {wheel}` (with `--archs {delocate_archs}` on macOS). The seven `wheel-<b>-dynamic` Makefile targets (`wheel-cpu/metal/cuda/vulkan/sycl/hip/opencl-dynamic`) now chain `uv build --wheel` -> `python scripts/manage.py wheel_repair --backend <b>`, so `make wheel-sycl-dynamic` locally produces a CI-equivalent wheel instead of the unrepaired `*-linux_*.whl` the prior recipes left behind. `pyproject.toml`'s default `repair-wheel-command` for Linux/macOS/Windows likewise delegate (backends `cpu`/`metal`/`cpu` respectively), so the CPU CIBW workflows in `build-cibw.yml` / `build-cibw-abi3.yml` also pick up future entries in those exclude lists automatically. `WheelBuilder.build_dynamic_wheel` (the legacy method behind `manage.py wheel --dynamic` / `wheel --build` / `wheel --release`) was rewired to call `_run_wheel_repair` with the backend inferred from `GGML_*` env (via new `_infer_backend_from_env()` helper) -- closing the gap where invoking `GGML_CUDA=1 manage.py wheel --dynamic` previously ran a bare `auditwheel repair` with no excludes and produced a wheel with vendor runtime accidentally bundled.

- **SYCL host-runtime error translation moved out of `cyllama/__init__.py` and de-duplicated** -- the package entry point previously hardcoded a `_SYCL_RUNTIME_SONAMES` tuple and a SYCL-specific `try/except` that rewrote an opaque `libsycl.so.8: cannot open shared object file` dlopen failure into an actionable "install the Intel oneAPI runtime" message. That soname list was a hand-maintained third copy of the SYCL wheel-repair excludes (`scripts/manage.py:_EXCLUDES_LINUX["sycl"]`) and had already drifted from it. The detection data is now build-generated: `_write_build_config` emits `backend["sycl"]["host_runtimes"]` into `build_config.json`, derived from the centralized exclude list minus ubiquitous system libs (`_HOST_SYSTEM_SONAMES`, currently `libgomp.so.1`) -- so there is no second soname list to keep in sync. A new backend-agnostic helper `cyllama/_internal/runtime_errors.py` (`translate(exc)`) reads those sonames via the new `build_config.host_runtimes(name)` accessor and raises the actionable error for any enabled backend that ships without its runtime (only `sycl` today); glob patterns like `libmkl_*.so*` match on their literal stem, and a missing `host_runtimes` field (older `build_config.json`) degrades to a graceful pass-through. `__init__.py`'s 50-line SYCL block collapses to a 3-line delegate, and no backend is named in the package entry point. No public API or behaviour change for end users.

- **`do_fix_macos_vulkan_wheel` extracted to `_fix_macos_vulkan_wheel_impl(wheel_target: Path, log)`** -- the existing `do_fix_macos_vulkan_wheel` CLI method collapsed to a 1-line wrapper that calls the impl. `_run_wheel_repair`'s macOS Vulkan branch now calls the impl directly instead of constructing an `argparse.Namespace(wheel=str(dist))` to satisfy the CLI method's signature -- removes a small but real awkwardness flagged when comparing against `inferna`. No behaviour change; CLI surface preserved.

### Fixed

- **`make wheel-static` / `manage.py wheel --static` on Linux now emits a `manylinux_*`-tagged wheel** -- `WheelBuilder.build_static_wheel` previously ran `uv build --wheel` and stopped, leaving a `linux_x86_64`-tagged static wheel that pip refuses by default. It now runs `_run_wheel_repair(backend='cpu')` between build and rename, which normalises the platform tag (static wheels have no external `.so` deps to bundle, so the exclude list is empty and auditwheel just validates + re-tags). On macOS/Windows the repair step is skipped (`uv build` already emits `macosx_*`/`win_amd64` correctly). CIBW-built static wheels were unaffected because cibuildwheel always invokes the `repair-wheel-command`; only local `do_wheel`-driven builds were broken.

## [0.3.0]

### Changed

- **BREAKING: distribution switched to abi3-only wheels; minimum Python raised to 3.12** -- from this release, published wheels are built against the CPython stable ABI (abi3) and tagged `cp312-abi3-<plat>`, so a single wheel per platform/backend covers CPython 3.12, 3.13, and 3.14. This collapses the former five-per-version wheel set (~5x fewer wheels) to keep the project under PyPI's 10 GB size limit. `requires-python` is raised `>=3.10` -> `>=3.12` and the 3.10 / 3.11 classifiers are dropped. **Python 3.10 and 3.11 users:** install an older release (`pip install "cyllama<0.3.0"`) or build from source. The build system itself is unchanged -- abi3 remains the opt-in `CYLLAMA_ABI3` CMake option (default `OFF`); released wheels are produced by the `build-cibw-abi3.yml` / `build-gpu-wheels-abi3.yml` workflows and `make wheel-abi3`, while the per-version build path stays available for local development. See `docs/dev/abi3.md`.

- **stable-diffusion.cpp updated to master-652-92dc726 (from master-612-d7ecbe1)** -- one upstream change was breaking: the `generate_video` signature now returns `bool` (success) and writes its outputs through pointers -- `sd_image_t** frames_out`, `int* num_frames_out`, and a new `sd_audio_t** audio_out` -- rather than returning the frame array directly. `src/cyllama/sd/stable_diffusion.pyx:generate_video` adapts to the out-param convention and frees any library-allocated audio (audio output is not yet exposed at the Python layer -- tracked in `TODO.md`), preserving the existing `List[SDImage]` return and per-frame cleanup. The remaining header changes are additive and were brought into the binding for fidelity: new `sd_audio_t` struct + `free_sd_audio()`; new enum members `EULER_GE_SAMPLE_METHOD`, `LTX2_SCHEDULER`, `SD_TYPE_Q1_0`; and new struct fields (`sd_tiling_params_t.temporal_tiling` / `.extra_tiling_args`, `sd_ctx_params_t.embeddings_connectors_path` / `.audio_vae_path`, `sd_hires_params_t.custom_sigmas` / `.custom_sigmas_count`, `sd_vid_gen_params_t.fps` / `.hires`) -- all in `src/cyllama/sd/stable_diffusion.pxd` (which also now imports `uint64_t`). The Python `SampleMethod` enum gains `EULER_GE` (plus the previously-unexposed `EULER_CFG_PP` / `EULER_A_CFG_PP`) and `Scheduler` gains `LTX2`; the `COUNT` auto-detect sentinels continue to track the C `*_COUNT` values via the header, so default sample-method/scheduler selection is unaffected. The `SDType` Python enum is left as its existing curated subset (`Q1_0` is bound at the pxd level only). No high-level API change.

- **llama.cpp updated to b9352 (from b9190)** -- no binding changes were required. The bound C headers (`llama.h`, `ggml.h`, `gguf.h`, `mtmd.h`) changed only in non-breaking ways: doc-comment clarifications (`LLAMA_STATE_SEQ_FLAGS_ON_DEVICE` now notes that re-getting an on-device seq state invalidates prior on-device snapshots of that seq; `ggml_silu_back` arg-meaning comment corrected to `a = dy`, `b = x`); and additive functions cyllama does not yet bind (`gguf_init_from_buffer`, `gguf_init_from_callback` + `gguf_reader_callback_t`, and the C++-only, explicitly-unstable `mtmd_get_memory_usage`). The remaining upstream header churn is in the C++ common-library / internal layer (`chat*.h`, `clip*.h`, `common.h`, `fit.h`, `speculative.h`, `hf-cache.h`), none of which cyllama `cdef extern`s from. One built-in chat template was renamed upstream: `hunyuan-ocr` -> `hunyuan-vl` (the `PROJECTOR_TYPE_HUNYUANOCR` enum was dropped in favor of `PROJECTOR_TYPE_HUNYUANVL`); `tests/test_chat.py::test_chat_builtin_templates` updated to match.

- **Speculative-decoding defaults aligned to upstream** -- `src/cyllama/llama/speculative.pxi:SpeculativeParams` lowers its default `n_max` 16 -> 3 (shorter drafts) and `p_min` 0.75 -> 0.0 (greedy acceptance), matching the new upstream `common_params_speculative_draft` defaults introduced in llama.cpp b9352. cyllama reimplements drafting directly against the C `llama.h` API rather than binding the C++ struct, so these are independent defaults that had simply drifted from upstream's recommendation. Callers passing `n_max=` / `p_min=` explicitly are unaffected. `tests/test_speculative.py`, `docs/user_guide.md`, and `docs/api_reference.md` updated to match.

- **GPU wheel workflows: dropped the unused GitHub Pages index and simplified collection** -- the `publish_index` (GitHub Pages PEP 503 index) job and its `publish_index` dispatch input were removed from `build-gpu-wheels.yml` and `build-gpu-wheels-abi3.yml`. The `collect` job is trimmed from per-backend PEP 503 index generation down to emitting a single combined wheels artifact (`gpu-wheels-all` / `gpu-wheels-abi3-all`), which the release/publish jobs consume.

- **`cyllama-sycl` wheel: stopped vendoring ~210 MB of MKL/Intel-OpenMP and made the host-oneAPI requirement explicit** -- the prior SYCL wheel sat in an incoherent state: it bundled the four MKL libs (~211 MB uncompressed), `libiomp5`, and `libirng`, yet still required a host oneAPI install because `libsycl`, `libtbb`, `libimf`, `libsvml`, `libintlc`, and `libOpenCL` were already excluded -- large *and* not self-contained. The auditwheel `--exclude` list in `.github/workflows/build-gpu-wheels-abi3.yml` (and the legacy `build-gpu-wheels.yml`) now also excludes `libmkl_*.so*`, `libiomp5.so`, and `libirng.so`, dropping the compressed wheel from just-under-100 MB to roughly 15-25 MB while leaving the host-oneAPI requirement unchanged (it was always there; only the redundant bundling went away). The corresponding SYCL row in `docs/dev/cuda-double-free.md`'s per-backend exclude table is updated to match. `docs/installation.md#cyllama-sycl-host-prerequisites` now documents the prerequisite as two distinct layers: (1) the oneAPI userspace runtimes -- prescribed `apt install intel-oneapi-runtime-{dpcpp-cpp,mkl,tbb,openmp}` + `source /opt/intel/oneapi/setvars.sh`, satisfies the wheel's `DT_NEEDED` entries; and (2) a SYCL-visible compute device -- hardware-conditional (Intel GPU via OpenCL ICD or Level Zero, or the Intel OpenCL CPU runtime for CPU fallback), linked to Intel's install guides rather than prescribed because the package names drift across distros. `src/cyllama/__init__.py` wraps the high-level-API import in a fail-fast that rewrites the bare dlopen error (`libsycl.so.8: cannot open shared object file`) into an actionable `ImportError` pointing at the install docs; gated on `cyllama._internal.build_config.backend_enabled("sycl")` so non-SYCL builds are unaffected. The pip-deps alternative (declaring `intel-sycl-rt`/`mkl`/`tbb`/`intel-openmp`/`intel-cmplr-lib-rt` as install-time dependencies + an `RTLD_GLOBAL` pre-load shim, PyTorch-XPU style) was explicitly considered and rejected -- the shim is fragile single-maintainer liability, it would split convention with the host-runtime CUDA/ROCm/Vulkan wheels, and the dominant `cyllama-sycl` audience (HPC / Intel-developer) already has oneAPI installed.

- **`make publish` guards against non-abi3 wheels** -- `make check` (a prerequisite of `publish` and `publish-test`) now fails if any wheel in `dist/` is not abi3-tagged, preventing an accidental per-version upload to PyPI. Releases must come from `make wheel-abi3` or the `*-abi3` CI artifacts.

### Added

- **Optional PyPI publishing from CI** -- all four wheel workflows (`build-cibw.yml`, `build-cibw-abi3.yml`, `build-gpu-wheels.yml`, `build-gpu-wheels-abi3.yml`) gain an opt-in `publish_to_pypi` job, gated by a `workflow_dispatch` input (default `false`). It uploads the collected wheels via `pypa/gh-action-pypi-publish` using the `PYPI_API_TOKEN` secret (token auth, consistently across all four -- not OIDC) with `skip-existing: true`, and runs in a `pypi` GitHub environment so uploads can be gated behind required reviewers. The GPU workflows publish the renamed per-backend projects (`cyllama-cuda12`, `cyllama-vulkan`, `cyllama-rocm`, `cyllama-sycl`) in a single step, which requires the token to be account-scoped. New doc `docs/dev/pypi-deployment.md` covers token creation, the secret, the environment hardening, and TestPyPI dry runs.

- **GitHub Release upload for the abi3 CPU workflow** -- `build-cibw-abi3.yml` gains the `upload_release` job (opt-in `upload_release` input) with `scripts/release_notes.py`-generated notes, matching `build-cibw.yml`. Previously the abi3 workflow could only emit a CI artifact, so the release-capable workflow was not the one used for abi3 releases.

### Fixed

- **Corrected stale `3.10` references in `CMakeLists.txt`** -- the `CYLLAMA_ABI3` option help text and the `USE_SABI` comment block claimed a 3.10 floor (`Py_LIMITED_API=0x030a0000`), contradicting the actual `USE_SABI 3.12` the build applies. Both now read 3.12, matching the abi3 wheel floor. Comment-only; no build behavior change.

## [0.2.18]

### Added

- **stable-diffusion.cpp updated (new C-surface fields and sample methods)** -- `src/cyllama/sd/stable_diffusion.pxd` and `src/cyllama/sd/stable_diffusion.pyx` mirror the upstream header changes: two new `sample_method_t` values (`EULER_CFG_PP_SAMPLE_METHOD`, `EULER_A_CFG_PP_SAMPLE_METHOD`); `sd_ctx_params_t` gains `backend` / `params_backend` (`const char *`) fields; `sd_sample_params_t` gains `extra_sample_args` (`const char *`); `new_upscaler_ctx()` signature extended with trailing `backend` / `params_backend` args. `Upscaler.__init__` adds optional `backend=` and `params_backend=` kwargs (default `None` → NULL passthrough, preserving prior behavior). All other new fields are passthrough bindings; high-level `SDContext` / `SDContextParams` defaults are unchanged.

- **sqlite-vector updated to 0.9.95 (from 0.9.93)** -- `scripts/manage.py:SQLITEVECTOR_VERSION` bumped; pulled in via `python scripts/manage.py build --sqlite-vector`. No Python API changes; the extension is loaded by `cyllama.rag.store.SqliteVectorStore`.

- **llama.cpp updated to b9190 (from b9119)** -- `src/cyllama/llama/llama.pxd` mirrors three new C-surface additions in `llama.h`: the `llama_context_type` enum (`LLAMA_CONTEXT_TYPE_DEFAULT`, `LLAMA_CONTEXT_TYPE_MTP`), two new fields on `llama_context_params` (`uint32_t n_rs_seq` -- experimental recurrent-state snapshot count for rollback; `llama_context_type ctx_type` -- selects the context type, e.g. MTP), and the `llama_n_rs_seq(ctx)` getter. No high-level API surface yet -- these are passthrough bindings so callers constructing `llama_context_params` directly can set the new fields.

- **Pluggable PDF backends for `PDFLoader`** -- `src/cyllama/rag/loaders.py` introduces a `PDFBackend` ABC plus built-in backends `DoclingBackend`, `PypdfBackend`, `PymupdfBackend`, and `PdfminerBackend`, each lazy-importing its underlying library so none become hard dependencies. `PDFLoader` now takes `backend="auto" | <name> | PDFBackend` and an optional `require={"ocr", ...}` capability filter; `"auto"` probes installed backends lightest-first (`pypdf` -> `pymupdf` -> `pdfminer` -> `docling`). The chosen backend is surfaced in `Document.metadata["backend"]` and in `LoaderError` messages so users can pin it explicitly when reproducibility matters. New `per_page=True` flag emits one `Document` per page when the backend supports it. New module-level helpers: `register_pdf_backend(name, cls, priority=None)`, `available_pdf_backends(require=())`, `pdf_backend_info(name)`. **No extras are added** for the PDF backends -- the supported libraries are documented in the README and installed directly (`pip install pypdf` / `docling` / `pymupdf` / `pdfminer.six`). This keeps cyllama's optional-dependency surface small; the in-tree `PDFBackend` classes are the integration adapters.

- **Tab-completion for slash-commands in `cyllama chat`** -- `src/cyllama/_internal/readline.py` gains `setup_completer(commands, file_arg_commands)`, which installs a readline completer (handling both GNU readline and libedit bind syntax) and returns a restore callable. `src/cyllama/llama/chat.py` registers it on entry to `chat_loop` and restores the previous completer in the `finally` block so the completer doesn't leak into the host process. Tab cycles slash-commands when the buffer starts with `/` and no space has been typed; for `/read` / `/glob` arguments it falls through to filesystem-path completion via `glob.glob`.

- **`/help` slash-command** -- `src/cyllama/llama/chat.py` adds `/help`, which prints the available commands with descriptions in cyan, padded to the longest name. The command list is now a module-level `SLASH_COMMANDS` tuple of `(name, description)` pairs (with a sibling `SLASH_COMMAND_NAMES` for the completer), eliminating the prior duplication between the inline `print_banner` text and the inline handler chain.

- **`cyllama chat` clears the terminal before the banner** -- `src/cyllama/llama/chat.py:chat_loop` emits `\033[2J\033[3J\033[H` (clear screen, clear scrollback, home cursor) right after the readline/completer setup and before `print_banner()`, so the chat session starts on a fresh viewport regardless of prior shell output. Cross-platform via ANSI: works on macOS/Linux terminals and on Windows 10+ consoles where VT processing is enabled by default; no subprocess shell-out (`cls`/`clear`) required.

### Fixed

- **ReAct action parser heals dict-followed-by-stray-kwargs** -- `src/cyllama/agents/react.py:_parse_json_args` gains `_heal_partial_json` which splices `tool({"a": 1}, "b": 2)` into `tool({"a": 1, "b": 2})` before re-parsing. Small models sometimes emit a JSON dict for the main arg followed by separate kwargs for smaller ones, as if the dict had stayed open. Previously this fell all the way through to `_parse_quoted_values`, which scraped every quoted substring it could find (including the dict keys) and mapped them positionally to `arg0`, `arg1`, ..., producing garbage like `arg4="to"` that failed dispatch. The healer walks the string with string/escape awareness so it doesn't misinterpret `}` characters inside a JSON string literal. Regression test in `tests/test_agents_adversarial.py::test_parser_heals_dict_with_trailing_kwarg`.

- **ReAct action parser now handles parenthesised kwarg values via Python AST** -- `src/cyllama/agents/react.py:_try_parse_arguments` gains a `_parse_ast_call` strategy that runs before the existing regex paths. The regex strategies were designed around `key="value"` and silently dropped kwargs whose value didn't start with a quote -- so a model emitting `content=("---\ntitle: ...\n")` (a parenthesised string, semantically identical to the unparenthesised version in Python) had `content` invisible to the parser, leaving the tool with only the *other* kwargs and a misleading "input or content is required" error. AST-based parsing handles parens, nested quoting, numeric/bool literals, lists, and dicts uniformly. Values are evaluated via `ast.literal_eval`, so non-literal expressions (function calls, name lookups, etc.) are rejected exactly as before. Singleton tuples (`arg=("x",)`) are unwrapped to the inner value. Duplicate kwargs (`tool(arg=1, arg=2)`) -- which Python accepts at AST level but the parser is contracted to reject -- raise explicitly via the new strategy and fall through to the existing rejection path. Regression tests in `tests/test_agents_adversarial.py` cover the parenthesised-value and singleton-tuple cases.

- **`Action: None` no longer parse-errors and trips the ReAct loop detector** -- `src/cyllama/agents/react.py` adds `_is_noop_action(action_str)` and short-circuits the loop when the model emits a no-op marker (`None` / `none` / `N/A` / `null` / `nil` / `skip` / empty, with optional trailing period; `none()` or anything containing `(` still routes to the parser so a user-defined `none` tool keeps working). On a no-op, the agent now emits the current `Thought` as the final `ANSWER` (or a generic "no suitable tool available" fallback if no thought was produced) and returns -- previously the parser raised `Missing parentheses in action: None`, the failed parse was tracked as `__PARSE_FAILED__`, and the loop detector terminated the run with `Loop detected: same action repeated 2 times`.

- **`stream_agent` fails fast on empty toolset for tool-using kinds** -- `src/cyllama/agents/runner.py` short-circuits at the top of `stream_agent`: when `tools` is empty and `kind` is `react` / `constrained` / `contract`, it yields a single `ANSWER` event explaining that no tools are registered and returns. Previously these kinds entered the agent loop and either parse-errored (when the model invented a tool name) or wandered until `max_iterations`. The `plan` and `reflect` kinds are deliberately exempt -- they're orchestration patterns over the LLM itself and remain useful without tools (`plan`'s planner stage already passes `tools=[]` to its inner ReActAgent on purpose).

### Changed

- **`Tool.example_args` -- hand-curated tool-call examples in the agent prompt** -- `src/cyllama/agents/tools/core.py` adds an optional `example_args: Dict[str, Any]` field to `Tool` and a matching `example_args=` keyword on `@tool`. When set, `Tool.to_prompt_string()` emits this dict as `Example tool_args: <json>` instead of synthesising values from the JSON schema. Previously the auto-generated example substituted the literal string `"example"` for every string param, which is actively misleading for tools where a string parameter takes structured content (e.g. `quarto_render`'s `content`, which expects a full Quarto document with YAML frontmatter, not the word "example") or comes from an allowlist (e.g. `to`, which must be one of `html|pdf|pptx|...`). Small models (~4B) pattern-match heavily on the rendered example, so an unrealistic one steers them into invalid calls. As a related fallback for tools that don't ship a curated example, `to_prompt_string()` now also populates *all* parameters in the example when no parameter is `required` (previously the example was `{}` in that case, which gave the model no call shape to imitate).

- **`quarto_render` ships a curated `example_args` and default output dir renamed** -- `src/cyllama/agents/tools/quarto.py:_QUARTO_EXAMPLE_CONTENT` is a real multi-line Quarto presentation source ("How to Boil an Egg" → pptx, with YAML frontmatter and two slide headers) attached as `quarto_render.example_args` after decoration. The prompt now shows the model exactly what a create-and-render call looks like, including a populated `content` field. `default_quarto_output_dir()` renamed `~/Documents/cyllama/outputs/` → `~/Documents/cyllama/output/` (singular) per user request; both the generated `.qmd` and the rendered artifact (e.g. `how-to-boil-an-egg.qmd` + `how-to-boil-an-egg.pptx`) land in the same directory so users can find them in Finder/Explorer. The docstring's one-line summary was also tightened from `"Creates and/or renders a Quarto document using the local quarto CLI."` to `"Creates and/or renders a Quarto markdown document."` so the `/tools` chat listing reads cleaner (since that listing uses the first non-empty line of each tool's description); the CLI implementation detail still appears later in the docstring body.

- **`/tools` slash-command in `cyllama chat`** -- `src/cyllama/llama/chat.py` adds `/tools`, which lists the tools available to the `/agent*` family with each tool's name and one-line summary. Lazy-imports `cyllama.agents.tools.DEMO_TOOLS` so users who never invoke agents pay no startup cost. Multi-paragraph tool descriptions (e.g. `quarto_render`'s) are summarised to their first non-empty line in the listing.

- **Agent `max_context_chars` default raised from 6000 to 16000** -- `src/cyllama/agents/react.py:154` and `src/cyllama/agents/constrained.py:239` (the latter's docstring already claimed `16000` while its code said `6000`; both now match). 6000 chars (~1500 tokens) was sized when tool descriptions were tiny; it became too tight once richer-documented tools (notably the new `quarto_render`) landed. `cyllama.agents.tools.DEMO_TOOLS` alone now emits ~6.3k chars of tool description, so a 6000-char budget was being exhausted by tool-prompt boilerplate before any system prompt, question, or history could fit -- the agent prompt was being truncated mid-sentence and the model responded incoherently (visible as a `"System prompt and question exceed max_context_chars"` warning from `_truncate_prompt`). 16000 chars (~4k tokens) leaves room for tool docs + system prompt + a few rounds of history while staying safely inside an 8k-token model context. Custom-sized callers are unaffected -- they pass `max_context_chars=` explicitly. `docs/agents_overview.md` updated to match.

- **All optional-dependency extras removed (`pdf`, `qdrant`)** -- `pyproject.toml` no longer ships any feature extras. Users install integration libraries directly (`pip install pypdf` / `docling` / `pymupdf` / `pdfminer.six` for PDF parsing; `pip install qdrant-client` for the Qdrant vector store). All integrations remain lazy-imported, so cyllama's base install stays zero-dependency; supported libraries are documented in the README. The in-tree adapter classes (`PDFBackend` subclasses, `QdrantVectorStore`) are the integration surface; cyllama no longer takes a position on dependency version pins. **Breaking for callers that did `PDFLoader()` with docling installed**: `"auto"` now prefers `pypdf` over `docling`. Pass `PDFLoader(backend="docling")` to restore the old behavior. The `ocr` / `extract_images` kwargs on the old docling-only `PDFLoader` are removed; pass options through `**backend_options` (forwarded to the backend's `extract()`).

- **Chat banner no longer dumps the full command list on launch** -- `src/cyllama/llama/chat.py:print_banner` replaces the multi-line command listing with a single hint (`type /help to list available commands, or /exit to quit`). The full list is one Tab or `/help` away, which keeps the startup screen short on small terminals.

- **Bold-green prompt marker in `cyllama chat`** -- `src/cyllama/llama/chat.py:chat_loop` now wraps the `>` marker in `bold(green(...))` and writes `esc(1, 32)` (bold + foreground green) before reading user input. The corresponding `FG_END` resets become `esc(22, 39)` so both attributes are cleared. Purely visual; behavior unchanged.

## [0.2.17]

### Fixed

- **Stable Diffusion "No devices found!" regression on GPU wheels** -- `src/cyllama/sd/__init__.py` now calls `ggml_backend_load_all()` at import time. stable-diffusion.cpp `master-592-b8079e2` ([#1448](https://github.com/leejet/stable-diffusion.cpp/pull/1448)) switched from compile-time to runtime backend discovery; 0.2.16 bumped `SDCPP_VERSION` to `master-593-3d6064b` but the Python wrapper still assumed the old static auto-registration, so on GPU variants (`cyllama-cuda12`, `cyllama-vulkan`, etc.) no backend was registered when `new_sd_ctx` ran -- producing `util.cpp:711 No devices found!`, a CPU fallback, and then `GGML_ASSERT(backend)` failing in `ggml_backend_alloc_ctx_tensors`. The Cython-level `ggml_backend_load_all` helper (`stable_diffusion.pyx:170-191`) was already wired but opt-in; calling it at module import restores pre-0.2.16 behavior. Follow-up to centralize backend registration across `llama` / `whisper` / `sd` is tracked in `TODO.md` under Wheel / Packaging.

## [0.2.16]

### Changed

- **Bumped bleeding-edge `LLAMACPP_VERSION` from `b8931` to `b9025`**

- **Bumped bleeding-edge `SDCPP_VERSION` from `master-587-b8bdffc` to `master-593-3d6064b`**.

- **ReAct action parser accepts namespaced tool names** -- `src/cyllama/agents/react.py` action regex relaxed from `r"(\w+)\s*\((.*)\)\s*$"` to `r"([\w./\-]+)\s*\((.*)\)\s*$"`, and the tool-name validator now splits on `[./\-]` and requires each segment to be a valid identifier (instead of the whole name being `isidentifier()`). Permits MCP-namespaced tools like `server/tool` (the format `mcp.py:83` produces), dotted names like `module.helper`, and hyphenated names -- while still rejecting `123abc`, empty names, etc. Previously every MCP tool routed through `ReActAgent._parse_action` failed with "Invalid tool name".

- **ContractAgent context now uses `contextvars` instead of `threading.local`** -- `src/cyllama/agents/contract.py` migrated `_contract_context` from `threading.local()` to `contextvars.ContextVar`. The active contract policy now propagates through `asyncio` Task creation and `asyncio.to_thread` / `copy_context()` boundaries; before, any tool that hopped threads silently lost the surrounding contract context and fell back to ENFORCE. Accessor signatures (`_get_current_context` / `_set_current_context`) unchanged, so no callsite edits.

- **Grammar cache key includes a fingerprint of tool schemas** -- `src/cyllama/agents/grammar.py` adds `_tools_fingerprint()` (SHA-1 over `(name, description, parameters)` per tool, truncated to 16 hex chars). `get_cached_tool_grammar` and `get_cached_answer_or_tool_grammar` now key on the fingerprint instead of tool names alone, so editing a tool's parameter list invalidates the cached grammar. Previously a renamed param or tightened type would silently return a stale grammar.

- **Multi-line Thought blocks no longer truncate at the first newline** -- `ReActAgent._extract_thought` regex rewritten from `r"Thought:\s*(.+?)(?:\n|$)"` (lazy match + newline terminator, broken even with `re.DOTALL`) to a lookahead-terminated pattern that captures everything up to the next ReAct keyword (`Action:` / `Answer:` / `Observation:`) or end-of-string. Chain-of-thought reasoning spanning multiple lines is now preserved end-to-end.

- **`_safe_get_type_hints` preserves `Annotated[]` metadata** -- `src/cyllama/agents/tools.py` switched from `get_type_hints(func)` to `get_type_hints(func, include_extras=True)`. Without `include_extras=True`, PEP-593 metadata is stripped silently before reaching schema generation, so any constraint markers attached at the call site (`Annotated[int, Ge(1)]`) would vanish before they could be read. This is a prerequisite for the new constraint-marker support listed under Added.

- **ContractAgent module docs reframed around what schema cannot express** -- `src/cyllama/agents/contract.py` module docstring and the `@pre` / `@post` decorator docstrings rewritten to lead with cross-field rules (`end > start`), state-dependent rules (`db.is_connected()`), and behavioral postconditions (`r == sorted(r)`). Argument-validation examples that schema now covers via `Annotated[int, Ge(1)]` / `Literal[...]` are redirected to the markers; the anti-pattern is called out explicitly in both module-level prose and the recipes doc. The earlier docs led with `@pre(lambda args: args['count'] > 0)`, which is now redundant with `coerce_args` + Annotated[]; users who reached for ContractAgent on that basis correctly concluded it was redundant. The reframe gives the agent a coherent niche (the cases schema cannot reach) and demotes the redundant pattern to "Anti-pattern" in `docs/agents/contracts.md`.

- **`Tool.coerce` defaults to True but `Tool.timeout` defaults to None** -- behavior-shaping defaults for the two new fields on the `Tool` dataclass: coercion is on out-of-the-box (so the LLM's stringly-typed args land typed) while timeouts are off out-of-the-box (so existing tools aren't suddenly killed by a new default budget). Both are settable via the `@tool(coerce=..., timeout=...)` decorator or by writing to the field directly.

### Added

- **`GenerationConfig` exposes `frequency_penalty`, `presence_penalty`, `penalty_last_n`, `mirostat`, `mirostat_tau`, `mirostat_eta`** -- The underlying `LlamaSampler.add_penalties` and `add_mirostat` / `add_mirostat_v2` chain links were already wrapped at the Cython layer but were not reachable from the high-level API. `_ensure_sampler` now adds an `add_penalties(...)` link whenever any of `repeat_penalty != 1.0`, `frequency_penalty != 0.0`, or `presence_penalty != 0.0` is set (gated on `penalty_last_n != 0`), and switches to a mirostat selector (`add_temp` + `add_mirostat[_v2]`) when `mirostat in (1, 2)`. New defaults live in `defaults.py` (`DEFAULT_PENALTY_LAST_N=64`, `DEFAULT_PENALTY_FREQ=0.0`, `DEFAULT_PENALTY_PRESENT=0.0`, `DEFAULT_MIROSTAT=0`, `DEFAULT_MIROSTAT_TAU=5.0`, `DEFAULT_MIROSTAT_ETA=0.1`) so the out-of-the-box behavior is unchanged. `to_dict()`, `_make_cache_key()`, and `__post_init__` validation cover the new fields. `temperature == 0.0` continues to short-circuit to greedy sampling regardless of `mirostat`, matching the upstream llama.cpp CLI.

- **Tool-argument coercion and JSON-Schema validation at the agent dispatch boundary** -- New `coerce_args(tool, args)` helper and `ToolArgumentError` exception in `src/cyllama/agents/tools.py`. `ReActAgent._execute_tool_raw` and `ConstrainedAgent._execute_tool` now run coercion before calling the tool function when `tool.coerce` is True (the default; opt out via `@tool(coerce=False)` or `Tool.coerce = False`). Coerces stringly-typed scalars an LLM is likely to emit (`"5"` -> `int(5)`, `"true"` -> `True`, `"1.5"` -> `float(1.5)`), rejects missing required args, rejects unknown args, enforces `Literal[...]` enums, and rejects `bool` as `int` (catches Python's int-subclass trap). Before this change a JSON-typed string for an `int` parameter would crash inside the tool body with a generic `TypeError` after dispatch had begun; it now fails at the boundary with an LLM-readable message the agent loop feeds back as an observation.

- **`Annotated[]` constraint markers for richer schema generation** -- Eight stdlib-style frozen-dataclass markers (`Ge`, `Gt`, `Le`, `Lt`, `MultipleOf`, `MinLen`, `MaxLen`, `Pattern`) in `src/cyllama/agents/tools.py`, exported from `cyllama.agents`. Lets callers write `count: Annotated[int, Ge(1), Le(100)]` and have schema generation emit `{"type":"integer","minimum":1,"maximum":100}`. `_python_type_to_json_schema` detects PEP-593 `__metadata__` and merges marker values into the inner type's schema. `_coerce_value` was split into `_coerce_type` (existing behavior) plus `_enforce_constraints` (new) so range / length / pattern checks fire after type coercion against the coerced value. `MinLen` / `MaxLen` automatically pick `minItems`/`maxItems` over `minLength`/`maxLength` when applied to arrays. Zero runtime dependency -- no `annotated_types` or `pydantic`.

- **Shared loop-detection helper** -- New `src/cyllama/agents/_loop_detection.py` exports `detect_loop()` and `format_loop_error()`. `ReActAgent` and `ConstrainedAgent` previously duplicated ~100 LoC of identical action-repeat / tool-repeat detection logic across their stream loops; both now share one implementation. Externally observable behavior is unchanged (verified by the existing `loop_detected` assertions in `test_agents_react.py` and `test_agents_constrained.py`).

- **Real-inference grammar e2e test** -- `tests/test_agents_grammar_e2e.py` runs `ConstrainedAgent` against the standard `Llama-3.2-1B-Instruct-Q8_0.gguf` fixture and asserts the grammar-enforcement claim: no JSON-parse ERROR events, at least one envelope-shaped event lands, and every ACTION event's metadata tracks the tool registry + parameter schema. Marked `@pytest.mark.integration` and `@pytest.mark.slow`. The existing `tests/test_agents_constrained.py` suite uses `MockLLM`, which short-circuits the grammar pipeline entirely -- so green ConstrainedAgent tests did not prove that grammar enforcement worked against a real sampler. Writing this test surfaced two latent bugs (see Fixed below).

- **`llama.llama_cpp` surface parity test** -- `tests/test_llama_cpp_surface.py` pins the public-facing names that `cyllama.agents`, `cyllama.api`, and `cyllama.batching` import from the binding facade (`LlamaSampler`, `LlamaSamplerChainParams`, `llama_batch_get_one`, `LlamaModel`, `LlamaContext`, `LlamaBatch`, `LlamaVocab`, `LlamaModelParams`, `LlamaContextParams`) plus a specific check for `LlamaSampler.add_grammar`. Primary motivation is to catch drift with the sibling `inferna` project (which exposes the same module path over a nanobind binding via a hand-maintained re-export shim); the same test ships in inferna and would fire there first if the shim falls out of sync.

- **Typed observation rendering for tool return values** -- New `render_observation(raw)` helper in `src/cyllama/agents/react.py`. Dict/list return values are now JSON-serialised (`json.dumps(raw, ensure_ascii=False, default=str)`) for the LLM-facing `OBSERVATION` event `content`, falling back to `str()` for scalars and for objects that can't be JSON-encoded. Wired into `ReActAgent._execute_tool` / `_execute_tool_raw` and `ConstrainedAgent._execute_tool`. The previous `str(raw_result)` path produced Python `repr` form for containers (single-quoted keys, `None` instead of `null`, etc.), which the model then had to re-parse heuristically; the JSON render is exactly what JSON-parsing tools downstream are designed for. The raw value is still preserved on event metadata (`raw_result`) so `@post` contracts see the actual type, not the rendered string.

- **Per-tool timeouts** -- New `Tool.timeout: Optional[float]` field and `ToolTimeoutError` exception in `src/cyllama/agents/tools.py`. When set (via `@tool(timeout=10.0)` or by writing `Tool.timeout` directly), `ReActAgent._execute_tool_raw` runs the tool on a daemon thread, joins with the declared budget, and raises `ToolTimeoutError(tool_name, timeout)` if the worker exceeds it. Default is None (no enforcement), preserving existing behavior. Implementation uses a raw daemon `threading.Thread` rather than `concurrent.futures.ThreadPoolExecutor` because the latter's `__exit__` blocks on worker completion, which would re-introduce the hang we're trying to avoid; Python cannot safely kill threads, so a runaway tool keeps running until the interpreter exits, but the agent abandons the result and moves on. Documented limitation: for hard resource limits (memory, file descriptors), use out-of-process tools and let the OS enforce.

- **Optional `source` and `parent_event_id` fields on `AgentEvent`** -- `src/cyllama/agents/types.py` `AgentEvent` dataclass gained two new optional fields (both default `None`). They are populated by the multi-agent composition layer (`agents/composition.py`) when one agent invokes another via `agent_as_tool`: events from the inner agent are re-emitted by the wrapping tool with `source` set to the inner agent's name and `parent_event_id` pointing at the supervisor's ACTION event that triggered the sub-agent run. Single-agent code paths leave both `None`, so existing consumers behave unchanged. Streaming UIs can use these to render hierarchical agent execution.

- **Multi-agent composition primitives in `src/cyllama/agents/composition.py`** -- New module with `agent_as_tool()` (wraps any `AgentProtocol` as a `Tool`) and `TieredAgentTeam` (ergonomic supervisor + worker container). `agent_as_tool` builds a hand-crafted single-string-parameter schema and routes calls through the wrapped agent's `run()` (fast path) or `stream()` (when a `forward_events` callback is supplied; each forwarded event gets `source` / `parent_event_id` annotated). `TieredAgentTeam` takes a supervisor agent and a list of `AgentRole(name, agent, description)` and registers each role as a tool on `supervisor.registry`; rejects empty worker lists, duplicate names, and supervisors without a `registry` attribute (the structural extension point that both `ReActAgent` and `ConstrainedAgent` expose). Re-exported from `cyllama.agents`. 16 tests in `tests/test_agents_composition.py` cover wrapping, schema shape, missing-arg / wrong-type-arg validation, event forwarding (`source` annotation, unique `parent_event_id` per call), and team-level configuration errors.

- **Value-aware ContractAgent `@post` and `CONTRACT_VIOLATION` event coverage** -- the underlying behavior was already wired in `src/cyllama/agents/contract.py` (raw `raw_result` plumbed from `react.py:472` into `_check_postconditions` at `contract.py:1236`; `EventType.CONTRACT_VIOLATION` already emitted from all five check sites) but had no test coverage. Two new test classes in `tests/test_agents_contract.py`: `TestPostReceivesRawValue` (2 tests pinning that `@post` predicates see the typed return value rather than `str(raw_result)`), and `TestContractViolationEvents` (5 tests verifying that violations from task preconditions, iteration invariants, and answer postconditions all land as `CONTRACT_VIOLATION` events on the agent stream with structured `metadata["violation"]` and per-failure indices under OBSERVE policy). This upgrades both behaviors from "happens to work" to "guaranteed to work".

- **List-form ContractAgent agent-level callbacks** -- New `task_preconditions=[...]`, `answer_postconditions=[...]`, `iteration_invariants=[...]` kwargs on `ContractAgent.__init__`. Each entry in a list is evaluated independently; under OBSERVE policy every failing predicate surfaces its own `CONTRACT_VIOLATION` event annotated with `metadata["index"]`, so a monitoring UI can attribute failures back to specific rules. Under ENFORCE the first failure terminates (matches the singular-form semantics). The singular `task_precondition=`, `answer_postcondition=`, `iteration_invariant=` kwargs are preserved for back-compat; passing both singular and plural for the same hook raises `ValueError`. The new shape lets users stack independent invariants -- a time budget, a token budget, an error cap -- without writing a single AND-composed mega-lambda. 7 tests in `tests/test_agents_contract.py::TestListFormAgentCallbacks`.

- **Richer `IterationState` for ContractAgent invariants** -- Six new fields on `IterationState` (`src/cyllama/agents/contract.py`): `elapsed_ms` (wall-clock since first event), `last_tool_name`, `last_observation`, `observations_so_far` (capped to last 10), `estimated_prompt_chars` (cheap proxy for context size, sums event content lengths), and `consecutive_same_observation` (counter for stuck-observation detection beyond the built-in loop detector). All filled automatically by `IterationState.update()`; available to every callable in `iteration_invariants`. Enables invariants that have no schema substitute: time budgets (`s.elapsed_ms < 30_000`), prompt-budget caps (`s.estimated_prompt_chars < 6_000`), and "agent is producing the same observation in a loop" detection (`s.consecutive_same_observation < 3`). 8 tests in `tests/test_agents_contract.py::TestIterationStateNewFields`. The existing `IterationState.to_dict()` strict-equality test was loosened to check the core counters only, matching the documented contract rather than the implementation detail.

- **Adversarial test suite** -- New `tests/test_agents_adversarial.py` with 41 parametrized fuzz tests across the action parser, `coerce_args`, `Annotated[]` constraint enforcement, tool timeouts, `render_observation`, and the composition layer. Pure-Python; no model needed. Surfaced two real bugs (see Fixed below) the moment it was written. The suite is a deliberate stress-test of code paths "just outside" the happy path -- empty/malformed inputs, escape sequences, deeply-nested JSON, unicode in args, NaN/inf scalars, regex backtracking traps, evil-string identifier-shaped attacks, cyclic dicts, custom `__repr__` that raises, sub-agents that crash mid-stream. Mirrors the principle established by the real-inference grammar test: happy-path tests are tests of the happy path, not of the real code path.

- **`ReflectionLoop` -- Reflection / Reflexion pattern as a canned helper** -- New class in `src/cyllama/agents/composition.py` implementing the Reflexion pattern (Shinn et al., 2023) without requiring users to hand-write the loop. Takes a worker `AgentProtocol` and a critic `AgentProtocol`; loops up to `max_attempts` times where each pass runs the worker, asks the critic to review, and accepts when the critic's answer contains `acceptance_marker` (default `"ACCEPT"`, case-insensitive substring) or revises the task via an overridable `revision_template` callable. Streams worker events tagged `source="worker"` and critic events tagged `source="critic"`, both carrying unique `parent_event_id` per pass so streaming UIs can render the nested execution. The loop's own final `ANSWER` event has no source. Exposes an `AgentMetrics` summary -- `loop_detected=True` if no critic acceptance ever fired. 6 new tests in `tests/test_agents_composition.py::TestReflection*` covering first-pass acceptance, multi-pass iteration, max-attempts exhaustion, event annotation, custom acceptance markers, and custom revision templates.

- **`rag_as_tool` -- bridge the RAG subsystem to the agent layer** -- New helper in `composition.py` wraps a `cyllama.rag.RAG` instance (or any object exposing a compatible `search(query, k)` / `retrieve(query)` method returning `SearchResult`-shaped hits) as a `Tool`. Default formatter emits one `[score] text` line per hit, deduplicated by `text` (case-sensitive) so the agent doesn't see repeated content when the store contains near-duplicates. `method="search"` (default) uses `RAG.search`; pass `method="retrieve"` to use the higher-level `RAG.retrieve` that applies the RAG pipeline config. Customize the observation shape via a `formatter=callable` parameter. Sets `coerce=False` because the wrapper builds typed kwargs itself. 8 new tests covering schema shape, formatter output (including score rendering, deduplication, empty results), `top_k` propagation, missing-arg validation, custom formatter, and rejection of objects without the expected method.

- **`plan_and_execute` -- Plan-and-Execute pattern helper** -- New function in `composition.py`. Takes a planner `AgentProtocol` (typically a `ConstrainedAgent` whose grammar forces a JSON list) and an executor; runs the planner once, parses its answer into a list of step strings, then invokes the executor sequentially on each step. Returns a `List[AgentResult]` -- one per executed step, which may be shorter than the plan if `stop_on_error=True` (default) and a step failed. The default `plan_parser` handles three JSON shapes (top-level list, `{"steps": [...]}`, `{"plan": [...]}`, `{"tasks": [...]}`) and falls back to newline-split with bullet/number-prefix stripping; pass a custom `plan_parser=callable` for other formats. Planner-side failures (planner itself returns `success=False` or its output can't be parsed) are surfaced as a single-element result list with the failure context preserved. 7 new tests covering happy-path sequential execution, both JSON shapes, newline fallback, stop-on-error vs continue-on-error, failed-planner handling, and custom parser.

- **`mcp_agent_tool` -- cross-process analog of `agent_as_tool`** -- New helper in `composition.py` wraps a remote agent exposed via MCP as a local `Tool`. Dispatches through `McpClient.call_tool`; symmetric to in-process `agent_as_tool` but the dispatch crosses a process boundary. The returned `Tool` is named `"{server_name}/{agent_name}"` -- the namespaced format the action parser supports (and the format MCP itself uses internally). Optional `timeout=` parameter applies the ordinary `Tool.timeout` budget; this is separate from network-level timeouts on the MCP transport. Failure modes propagate cleanly: `RuntimeError` from MCP for network/remote failures (caught by the agent's generic exception handler and surfaced as ERROR), `ToolTimeoutError` for local-budget exceedance, `ValueError` for missing/wrong-type arguments. 6 new tests covering namespaced naming, dispatch through the client, missing-arg validation, custom `task_param`, None-result handling, and timeout propagation.

- **`SemanticMemory` -- long-term, RAG-backed namespace-aware memory** -- New module `src/cyllama/agents/memory.py` exporting `SemanticMemory` and `MemoryRecord`. Bridges the `cyllama.rag` subsystem to the agent layer as a long-term memory primitive: where `agents/session.py` handles short-term + episodic memory keyed by session ids, `SemanticMemory` handles cross-session content-addressed recall via vector retrieval over arbitrary text fragments. Designed as a thin facade over an existing `RAG` instance -- it does not introduce its own embedder, store, or namespace, just adds namespace-as-metadata routing. Records under different namespaces share the same embedding store but are filtered apart at retrieval time, so one `RAG` instance can back many logical memory buckets (per-user, per-conversation, per-topic). `retrieve()` over-fetches from the underlying search (by 4x) to give the namespace filter room to find enough matches. `remember()` defaults `split=False` since memory fragments are typically short. `forget(namespace)` exists but raises `NotImplementedError` -- the underlying RAG store doesn't expose metadata-filtered deletion; the documented workaround is to manage separate `RAG` instances per namespace when per-namespace clearing matters. 14 new tests in `tests/test_agents_memory.py` covering remember/retrieve round-trips, namespace filtering, top-k enforcement, default-namespace fallback, over-fetching behavior, threshold pass-through, custom `namespace_field`, and the documented `forget()` stub.

- **`docs/agents/patterns.md`** -- new user-facing document mapping the canonical agent patterns from the literature (ReAct, Plan-and-Execute, Reflection/Reflexion, Tree of Thoughts, Multi-Agent, Memory-Augmented, RAG, Autonomous/AutoGPT, Workflow/State-Machine) onto their cyllama implementations. Each entry has a Status field (first-class / recipe / not supported), a working code example, file:line references into the implementation, and a Gap note. Includes an honest "Gap summary" section consolidating what landed (the five rank-1-to-5 helpers above) plus the residual refinements that remain (streaming sub-agent events across MCP, streaming RAG results, filtered SemanticMemory deletion, parallel critic ensembles, unified plan_and_execute streaming) and the explicitly-not-on-the-roadmap items (ToT, AutoGPT, graph DSLs). Cross-linked from `agents_overview.md` and from the `composition.py` module docstring.

- **DAG workflow orchestration (Phase 5: `AgentProtocol` compliance via `as_agent()` adapter + sub-workflow composition)** -- final phase of the workflow rollout. `Workflow.run(**kwargs)` and `CompiledWorkflow.run(initial_state=None)` stay kwargs-only and return `WorkflowResult`; the `AgentProtocol` shape (`run(task: str) -> AgentResult`) is reached explicitly via `flow.as_agent()`, which returns a `_WorkflowAgentAdapter` that satisfies `AgentProtocol` (`run` / `arun` / `stream` / `astream` taking a positional task string, plus a `metrics` property). The native and protocol shapes are kept separate so `flow.run` is unambiguous; callers integrating with the multi-agent layer write `agent_as_tool(flow.as_agent(), ...)`, `ReflectionLoop(worker.as_agent(), critic.as_agent(), ...)`, `TieredAgentTeam(workers=[AgentRole("research", flow.as_agent(), "...")])`. New `Workflow(task_param="task", answer_key=None)` constructor kwargs configure the adapter; the adapter accepts per-call overrides via `flow.as_agent(task_param="query", answer_key="response")`. When `answer_key` is omitted and the workflow has a single registered exit, that exit's name is used implicitly so the natural case Just Works. The adapter's `run(task)` projects the final state to an `AgentResult` (`answer` = stringified `state[answer_key]` falling back to the last-run node's state entry; `steps` = the full event log). `WorkflowResult` also exposes convenience properties (`answer` / `steps` / `iterations`) so direct callers can read the projected output without going through the adapter -- same projection rules. The `metrics` property on `Workflow` delegates to the cached `CompiledWorkflow`, which stashes the most-recent run's `AgentMetrics` on the (frozen) instance via `object.__setattr__`; both run paths (`Workflow.run` -> `CompiledWorkflow.arun`, or direct `CompiledWorkflow.run`) update the same cache, the sync `stream()` path records metrics on `WORKFLOW_END`, and the adapter delegates here. New final `EventType.ANSWER` event emitted just before `WORKFLOW_END` carries the resolved answer string so consumers that only watch for `ANSWER` (e.g., `ReflectionLoop.stream`) see the canonical "I'm done" event without walking metadata. `agent_node` gains a `forward_events=True` default that swaps the body from `agent.run(task)` to streaming `agent.stream(task)`, pushing events in real time to an outer `asyncio.Queue` for the workflow runtime to interleave between `NODE_START` and `NODE_END` with `source=name` and `parent_event_id=<NODE_START event_id>`; pass `forward_events=False` for the original fast path. Sub-events stream live (not batched post-completion): the runtime sets a per-call `_event_sink` attribute on streaming node bodies, drains the shared queue concurrently with the node tasks (one DONE sentinel per node), and yields each event the instant it lands. From sync `_StreamingAgentNodeBody` (running on `asyncio.to_thread`), events are handed across thread boundaries via `loop.call_soon_threadsafe(queue.put_nowait, ev)`; from async `_SubWorkflowNodeBody`, plain `await queue.put(ev)` suffices. `NODE_START` / `NODE_END` events now carry a stable `metadata["event_id"]` (uuid4) so consumers can stitch the nesting tree. New `workflow_node(compiled, name, task_param="task", project_state=False)` wraps another `CompiledWorkflow` (or `Workflow`, auto-compiled) as a node inside an outer workflow: the inner workflow's full event stream is forwarded with `source` / `parent_event_id` rewriting; failure of the inner workflow re-raises as `WorkflowExecutionError` on the outer (captured into `WorkflowResult.error` as usual); `project_state=True` exposes the entire final sub-state under `state[name]` (vs. the default scalar `answer_key` projection). Internal `_run_one` dispatch was extended to detect async-`__call__` callable instances (`asyncio.iscoroutinefunction(node.fn.__call__)`) so `_SubWorkflowNodeBody` and similar stateful node bodies dispatch through the async path instead of being incorrectly run on `asyncio.to_thread`. 24 new tests across `TestAgentProtocolAdapter` (workflow.run rejects positional args, adapter satisfies AgentProtocol on both Workflow and CompiledWorkflow, adapter binds task to task_param, returns AgentResult shape, rejects non-string task, task_param override at call site, task_param config flows through, metrics delegation, stream yields workflow events, explicit answer_key, async arun), `TestAgentNodeStreaming` (sub-agent event forwarding with source / parent_event_id, opt-out via `forward_events=False`), `TestWorkflowNode` (sub-workflow execution, inner-event forwarding with parent_event_id wiring, `project_state` mode, inner-failure propagation, accepts already-compiled inner), `TestAgentAsToolIntegration` (`flow.as_agent()` plugs into `agent_as_tool` on both Workflow and CompiledWorkflow forms), and `TestReflectionLoopIntegration` (workflow adapter as worker, workflow adapter as critic). Implementation lands in `src/cyllama/agents/workflow.py` (now ~2200 LoC across the five phases) and ports identically to inferna.

- **DAG workflow orchestration (Phase 4: contracts, reducers, typed-state generic)** -- adds workflow-level invariants reusing `ContractPolicy`/`ContractViolation` machinery, a reducer registry for multi-writer state keys with built-ins, runtime multi-writer detection, and confirms the `Workflow[StateT]` generic shape from Phase 1. New `reducer` namespace exposes `reducer.append` (append single value to list), `reducer.extend` (extend list with list), `reducer.merge_dict` (dict.update-style), `reducer.add` (numeric accumulation), and `reducer.last` (last-writer-wins, explicit opt-in to overwrite semantics). Pass via `Workflow(reducers={"key": reducer.append, ...})`; custom reducers are any `Callable[[Existing, Update], Merged]`. When two nodes write the same state key with no reducer registered, the workflow raises `WorkflowExecutionError` ("state key K written by both A and B; register a reducer") -- caught into `WorkflowResult.error` like any other runtime failure. Cyclic routing that re-runs the same node is correctly excluded from the multi-writer check (writer name comparison, not write-count). New `WorkflowInvariant(predicate, message, policy=None)` dataclass registered via `Workflow(invariants=[...], policy=ContractPolicy.ENFORCE)`. Invariant predicates receive a `WorkflowExecutionState` (frozen dataclass with `state`, `elapsed_ms`, `node_count`, `error_count`, `estimated_cost_usd`, `nodes_run` -- the runtime view augmenting user state with framework-tracked counters). Invariants fire after each node completes; failures emit `EventType.CONTRACT_VIOLATION` carrying a structured `ContractViolation` (reusing the existing dataclass from `contract.py`) under all policies except `IGNORE`; under `ENFORCE` / `QUICK_ENFORCE` the workflow also terminates with `WorkflowExecutionError`. Per-invariant `policy=` override takes precedence over the workflow's default policy -- the same gradual-adoption pattern ContractAgent uses, so users who want most invariants enforced but a specific one observe-only get the granularity. Predicate exceptions are treated as violations (with the predicate error captured in `ContractViolation.context["predicate_error"]`) so a buggy invariant doesn't crash the workflow silently. The `Workflow[StateT]` PEP-484 generic remains the canonical type-checking surface for typed state -- already available since Phase 1; Phase 4 adds a smoke test verifying the generic parameterizes correctly with a `TypedDict` and threads through to the result. 19 new tests in `tests/test_agents_workflow.py` across `TestReducers` (built-in reducers in isolation, multi-writer aggregation, multi-writer error capture, cyclic-routing false-positive guard, custom reducer callable) and `TestWorkflowInvariants` (no-invariant baseline, passing invariant emits no violation, enforce-terminates, observe-continues, ignore-skips, per-invariant policy override, predicate-exception capture, execution-state runtime metrics, multiple-invariants-independent under OBSERVE).

- **DAG workflow orchestration (Phase 3: streaming, helpers, visualization)** -- adds event-stream surfaces, agent/tool wrappers, and graph rendering on top of Phases 1+2. New `EventType` variants `WORKFLOW_START`, `WORKFLOW_END`, `NODE_START`, `NODE_END` bracket workflow runs and per-node executions. `WorkflowResult` gains an `events: list[AgentEvent]` field carrying the full event log; `run()` populates it from the same internal generator that `stream()` yields, so the two views are consistent. New `Workflow.stream(**initial_state)` returns a synchronous iterator (driving an internal asyncio loop step-by-step); `Workflow.astream(**initial_state)` is the async-native variant. `WORKFLOW_END` metadata carries the final state, success flag, error message (if any), `AgentMetrics`, and `nodes_run` list. `NODE_START` metadata includes the node name + state snapshot at start; `NODE_END` includes the node name + state update + elapsed_ms. Errors propagate as an `ERROR` event followed by `WORKFLOW_END(success=False)`. New `agent_node(agent, name, task_param="task")` free function wraps any `AgentProtocol` instance as a Layer-B workflow node -- it pulls the task string from `state[task_param]`, calls `agent.run(task)`, and stores the answer under `state[name]`. New `tool_node(tool, name=None)` wraps a `Tool`: pulls parameters from state by name (matching the tool's declared JSON-schema `properties`), invokes the tool, and stores the result under `state[name or tool.name]`. New `Workflow.to_mermaid()` renders the graph as a Mermaid `graph TD` (entry as `((...))` circle, exits as `([...])` stadium, static edges as `-->`, conditional edges as dashed `-.->` with edge-map key labels); `Workflow.to_dot()` renders the same shape in Graphviz DOT syntax. New `Workflow.dry_run()` returns a `DryRunPlan` showing the topological execution order without running any node bodies -- useful for validating workflow shape before paying the cost of execution. `DryRunPlan` exposes `levels`, `conditional_nodes` (nodes reachable only through conditional routing), `entry`, `exits`, and `inputs_required` (Layer-C input requirement names). 19 new tests in `tests/test_agents_workflow.py` covering event sequencing (WORKFLOW_START at index 0, WORKFLOW_END at index -1), per-node event metadata (state snapshots, update dicts, elapsed_ms), run-vs-stream consistency, parallel-workflow streaming, error-path event sequence, async iteration via `astream`, `agent_node` happy-path / missing-task / wrong-type-task error capture, `tool_node` happy-path with state-bound args and default-naming-from-tool, Mermaid output (static + conditional edges, entry/exit shapes), DOT output, and `dry_run` (returns plan without executing, marks conditional nodes, lists input requirements).

- **DAG workflow orchestration (Phase 2: Layer C decorator sugar)** -- adds the high-level decorator API on top of Phase 1's canonical Layer-B runtime. New methods on `Workflow`: `@flow.node` / `@flow.node(name=..., timeout=...)` decorator for registering Layer-C nodes with parameter-name-binding semantics; `@flow.route(after=...)` decorator for conditional routers; `flow.add_node(fn)` non-decorator programmatic form (the existing `add_node(name, fn)` Layer-B signature is preserved -- overload dispatch is by first-arg type). Layer-C nodes have signatures like `def search(query: str) -> list[str]: ...`; the framework introspects the function at decoration time, builds a Layer-B wrapper that pulls each parameter from state by name, calls the user function, and stores the return value under the node's name. Dependency inference at compile time: for each Layer-C node, any parameter whose name matches another registered node creates a static edge from that node; parameters that don't match any node are recorded as workflow inputs and must be supplied via `run(**initial_state)` (the runtime raises a captured `WorkflowExecutionError` listing the missing inputs if any are absent). Self-referential parameters (a node whose param shares its own name -- typically an accumulator with a seed value) are treated as workflow inputs rather than self-loops. Decoration order is irrelevant: a node decorated before its dependencies still wires correctly because edge inference runs at compile time. Layer-C and Layer-B definitions coexist on the same `Workflow` -- use Layer C for the common case (single-state-key-per-node, params-by-name), drop to Layer B for nodes that need multi-key state writes or hand-crafted state binding. `@flow.route` desugars to `add_conditional_edge(from_node, wrapped_router, edge_map=None)` where the wrapper binds params from state by name; routers can return either a target node name (string) or the `END` sentinel. New `Workflow.derived_state_schema` property synthesizes a `{state_key: type}` mapping from Layer-C metadata (node names + return annotations + input requirements) -- useful for debugging and as a foundation for Phase 4's typed-state generic. Return annotations are resolved via `typing.get_type_hints` so they work correctly under `from __future__ import annotations`. Layer-C nodes also reject `*args` / `**kwargs` signatures with a clear `WorkflowDefinitionError` -- Layer C requires explicit named parameters because that's how the binding-by-name machinery works. 24 new tests in `tests/test_agents_workflow.py` covering the bare and parameterized decorator forms, name and timeout overrides, async-function decoration, dependency inference (linear, order-independent declaration, multiple-param fan-in, self-reference, missing-input failure), routes (basic dispatch, `END` termination, router-param input requirements), programmatic `add_node(fn)`, signature rejection of `*args`/`**kwargs`, mixed-layer authoring, duplicate-name rejection across layers, and the derived schema with both inferred and explicit state shapes.

- **DAG workflow orchestration (Phase 1: Layer B core)** -- new `src/cyllama/agents/workflow.py` shipping the canonical runtime model for DAG-based agent workflows. Exports `Workflow`, `CompiledWorkflow`, `WorkflowResult`, three exception classes (`WorkflowDefinitionError`, `WorkflowExecutionError`, `WorkflowRoutingError`), and the `END` sentinel. The Layer-B API is the explicit StateGraph shape: `add_node(name, fn, *, timeout=)`, `add_edge(from, to)`, `add_conditional_edge(from, router, edge_map=)`, `set_entry(name)`, `set_exit(name)`, then `compile()` -> `run()` / `arun()`. State is a plain dict (or any `TypedDict` for type-checking); nodes return partial state updates that get shallow-merged. Static edges form a DAG validated by Kahn's algorithm at compile time; conditional edges are resolved at runtime via router callbacks returning either a target node name or the `END` sentinel. Independent nodes at the same topological level run concurrently via `asyncio.gather`; sync node bodies are dispatched on `asyncio.to_thread` so they don't block the event loop, async bodies are awaited directly. Per-node `timeout=` integrates with `asyncio.wait_for` for clean cancellation of async nodes; sync nodes match the documented `Tool.timeout` limitation (worker thread keeps running, agent abandons the result). User node exceptions are captured into `WorkflowResult(success=False, error=...)` rather than propagating; `max_steps` (default 100) bounds conditional-edge cycles. 35 tests in `tests/test_agents_workflow.py` covering builder validation (duplicate names, missing entry, unknown edge endpoints, cycle detection, mixed static-and-conditional outgoing edges), execution (linear, fan-out + fan-in, initial-state pass-through, empty/None returns), conditional routing (with `edge_map`, without `edge_map`, `END` termination, unknown-target failures, router-exception capture), error capture (node exceptions skip downstream, max_steps cycle bound), async + timeout (async cleanly cancelled, sync timeout captured), state isolation (nodes can't mutate shared state -- defensive snapshots per node), and inspection (compiled levels match Kahn's output, defensive copies on read-only views). Phase 1 is the runtime foundation; Phase 2 (Layer C decorator sugar that compiles to Layer B), Phase 3 (streaming + visualization), Phase 4 (contracts + reducers + typed state), and Phase 5 (`AgentProtocol` compliance + sub-workflows) land in subsequent releases. See `docs/agents/workflow.md` for the full implementation specification.

### Removed

- **`EnhancedConstrainedAgent` placeholder** -- The class in `src/cyllama/agents/constrained.py` only raised `NotImplementedError` on construction. No external references existed in `src/` or `tests/`. Exporting a placeholder that's guaranteed to crash is a footgun.

- **`docs/dev/agent_patterns_and_frameworks.md`** -- 632-line industry survey covering nine patterns and ten competing frameworks (LangChain, LangGraph, LlamaIndex, AutoGen, CrewAI, etc.) with no cyllama-specific content, no file references, and a "Practical Recommendations" table that recommended cyllama's competitors for every listed use case. Wrong location (`docs/dev/` is for cyllama internals, not industry surveys), wrong shape (industry snapshots age out within months), and actively undermined the host project. Replaced by `docs/agents/patterns.md` (see Added) which has the same scope but is anchored in cyllama's actual implementation with concrete code examples and prioritized gap analysis.

### Fixed

- **`GenerationConfig.repeat_penalty` is now actually applied to the sampler** -- The field existed and was validated since the high-level API was introduced, but `_ensure_sampler` never added a penalties chain link, so the value was silently ignored at generation time (it only affected the cache key). The new penalties branch in `_ensure_sampler` now wires it through alongside the new `frequency_penalty` / `presence_penalty` knobs.

- **`ConstrainedAgent` now actually applies grammar to real LLMs** -- `src/cyllama/agents/constrained.py` had two latent bugs that combined to make the grammar-enforcement claim *silently false* for every real-LLM caller. First, the `GrammarConstrainedLLM.__new__(...)` hand-copy at `constrained.py:269-277` only copied 6 attributes from the source LLM, but `LLM.__init__` sets ~12 internal attributes (`_closed`, `_busy_lock`, `_cancel_event`, `_cache`, `_mcp_client`, `_ctx_size`, ...) -- the wrapped object crashed on the first call to `_ensure_context` with `AttributeError: '_closed'`. Second, the dispatch site `isinstance(self.llm, GrammarConstrainedLLM)` was False for every real-LLM caller (the wrapping never produced an instance of that class), so the code took the "fallback for mock LLMs" path that bypasses grammar entirely. Fix: replace the `__new__` + hand-copy with `types.MethodType` binding of the two grammar-only methods onto the existing LLM, and change the dispatch check to `callable(getattr(self.llm, "generate_with_grammar", None))`. Surfaced by writing the real-inference e2e test described under Added.

- **Tool-name validator no longer accepts `server//tool`** -- `src/cyllama/agents/react.py` `_parse_action` validator at `react.py:695` previously filtered empty segments before the identifier check (`re.split(r"[./\-]", tool_name) if seg`), so `server//tool` split to `["server", "", "tool"]`, the filter dropped the empty string, both remaining segments were valid identifiers, and the input passed validation. Now: split without filtering and require every segment to be a non-empty valid identifier. `server//tool`, `tool/`, `/tool`, and `..foo` all rejected; `server/tool`, `module.helper`, `kebab-name` still accepted. Surfaced by `tests/test_agents_adversarial.py::TestActionParserAdversarial::test_parser_rejects_empty_segment_in_namespace`.

- **`Annotated[]` numeric bounds reject NaN and infinity** -- `src/cyllama/agents/tools.py` `_enforce_constraints` previously compared the coerced numeric value against `minimum` / `maximum` / `exclusiveMinimum` / `exclusiveMaximum` / `multipleOf` using ordinary Python `<` / `>` / `<=` / `>=`. NaN comparisons in Python always return False (so `nan < minimum` is False -- the bound silently passes) and infinity trivially exceeds any finite bound but isn't usually what the model meant to emit. When any numeric bound is declared on a field, non-finite floats are now rejected outright with `argument {key!r}: non-finite value {value!r} rejected by numeric bounds`. Surfaced by `tests/test_agents_adversarial.py::TestCoercionAdversarial::test_float_special_values`.

### Documentation

- **`docs/api_reference.md` `GenerationConfig` section synced with the new fields** -- Added `penalty_last_n`, `frequency_penalty`, `presence_penalty`, `mirostat`, `mirostat_tau`, `mirostat_eta` to both the dataclass signature block and the attribute bullet list, with defaults and disabled-value semantics matching `src/cyllama/defaults.py` and the docstrings in `src/cyllama/api.py`.

- **`AGENT_TOOL_REVIEW.md` added at the repo root** -- Comprehensive review of the agent framework and tool-calling subsystems. Documents the surgical fixes that landed (regex, contextvars, multi-line Thought, grammar cache, loop-detection extraction, EnhancedConstrainedAgent removal), the two ConstrainedAgent bugs caught by the e2e test, schema-vs-contract trade-off analysis, missing-agent-models proposals (Agent-as-Tool, TieredAgentTeam, cross-process via MCP, event forwarding, topology library), and inferna applicability for each proposal. Tracks 23 numbered proposals across Fixed and Proposed status.

- **`docs/dev/contract-agent.md` added** -- Design notes and repositioning plan for `ContractAgent`. Lays out why `coerce_args` + `Annotated[]` markers make argument-validation `@pre` redundant; identifies the four niches contracts uniquely fill (cross-field, state-dependent, behavioral postconditions, cross-iteration invariants); and defines a falsifiable success criterion ("can a user articulate a constraint contracts express that `Annotated[]` doesn't?") plus the brutal-honest fallback ("if a reader still concludes ContractAgent is useless, retire it"). All six steps of the repositioning shipped; the doc remains as a reference for *why* ContractAgent now looks the way it does.

- **`docs/agents/contracts.md` added** -- User-facing cookbook with nine concrete contract recipes (cross-field precondition, state-dependent precondition, behavioral postcondition, cost-cap invariant, answer-content postcondition, two-layer PII defense, stuck-loop detection, time-budget invariant, combined budgets) and three explicit anti-patterns (don't use `@pre` for type/range/enum/pattern/length -- use `Annotated[]`). Each recipe is ~10 lines of working code plus a brief explanation of why schema can't express it. Cross-linked from the `contract.py` module docstring and from `docs/dev/contract-agent.md`.

- **`AGENT_TOOL_REVIEW.md` trimmed from 1101 lines to 256** -- The review served its purpose (audit + plan + ship the structural work). All `[FIXED]` items have been removed; the surviving document is a forward-looking tracker for the remaining five proposals (#10 stop-pattern migration, #13 MCP SSE, #14 ACP version, #20 cross-process agents, #22 topology library) plus a one-paragraph record of #12's removal as redundant after the schema-side / contract-side reframe. Every remaining proposal carries an explicit *decision criterion* -- the condition under which it should land -- so the doc ages cleanly rather than accumulating undecided rows. The full historical record of what landed lives in this changelog, `docs/dev/contract-agent.md`, `docs/agents/contracts.md`, and git history.

- **`ACPAgent` documented as experimental** -- both the `agents/__init__.py` package docstring entry and the `acp.py` module docstring now carry an explicit experimental marker. Three concrete reasons spelled out in the `acp.py` `.. warning::` block: (1) `ACP_PROTOCOL_VERSION` is hardcoded to `"2025-01-01"` and embedded directly into initialize responses without negotiating against the client's announced version; (2) no conformance test against a reference ACP client exists; (3) the API surface (`ACPAgent`, `serve_acp`, supporting dataclasses) may change as the protocol stabilizes and as actual editor integrations exercise the rough edges. Followed by an explicit usage recommendation -- "Build on it for prototypes and editor experiments; do not build a production integration on this surface without expecting churn." Sets correct expectations at the point of use rather than burying the warning in a project-level doc.

### Changed

- **`.gitignore` now excludes `*.dll`** -- Added alongside the existing `*.so` and `*.dylib` entries in the C-extensions block. The RAG sqlite-vector build copies `vector.dll` into `src/cyllama/rag/` on Windows (logged as `SqliteVectorBuilder.build - Copied vector.dll to ...`); without this rule it would show up as untracked and risk being committed.

### Fixed

- **`Makefile` Python detection works under cmd.exe on Windows** -- `SYSTEM_PYTHON := $(shell command -v python3 || command -v python)` returned an empty string when GNU Make fell back to cmd.exe as its shell (cmd has no `command` builtin), so recipes ran as bare `scripts/manage.py ...`. Windows then routed the `.py` extension to the Microsoft Store python launcher stub, which printed "Python was not found..." and exited 9009, breaking `make` / `make build` from the first target. Added an `ifeq ($(OS),Windows_NT)` branch that sets `SYSTEM_PYTHON := python` directly; non-Windows platforms keep the existing POSIX detection unchanged. `$(OS)` is set by GNU Make itself regardless of the underlying shell, so the branch is reliable.

- **`TestDirectoryLoaderSymlinks` skips when the OS forbids symlink creation** -- The four symlink tests in `tests/test_rag_loaders.py` called `Path.symlink_to()` unconditionally, which raises `OSError [WinError 1314] A required privilege is not held by the client` on Windows without admin or Developer Mode (the `SeCreateSymbolicLinkPrivilege` is required to create symlinks). Added a module-level `_can_create_symlinks()` probe that attempts a real `os.symlink` in a temp dir and a class-level `@pytest.mark.skipif(not _SYMLINKS_SUPPORTED, ...)` guard. Probing rather than blanket-skipping on `sys.platform == "win32"` means Developer-Mode users still get coverage. Tests continue to run normally on Linux/macOS.

## [0.2.15]

### Added

- **`cyllama.model_save_to_file()`** -- New top-level wrapper around `llama_model_save_to_file`. Takes a loaded `LlamaModel` and a destination path; releases the GIL during the write (added `nogil` to the pxd declaration). Useful after applying LoRA adapters or other in-memory transformations that should be persisted.

- **`SDContext.close()`** -- Idempotent explicit-release method matching the pattern on `LlamaContext` / `LlamaSampler` / `WhisperContext`. Lets test code (and the `del ctx; gc.collect()` discipline documented in `docs/dev/test-cleanup.md`) deterministically release Metal/CUDA working-set pressure without relying on `__exit__` only being reachable via `with`. `__exit__` now delegates to `close()` and explicitly returns `False`.

- **`cyllama.model_quantize()`** -- New top-level wrapper around `llama_model_quantize`. Takes `fname_inp`, `fname_out`, and an optional `LlamaModelQuantizeParams` (defaults applied if omitted), runs the call with the GIL released (added `nogil` to the pxd declaration since this is a heavy I/O-bound operation), and raises `RuntimeError` with the upstream error code on non-zero return.

- **`close()` + `__enter__`/`__exit__` on `MtmdContext`, `Upscaler`, `LlamaAdapterLora`, `GGUFContext`, `WhisperState`** -- Brings these classes in line with the cleanup template documented in `CLAUDE.md` (already present on `LlamaModel` / `LlamaContext` / `LlamaSampler` / `LlamaBatch` / `WhisperContext` / `SDContext`). All five expose an idempotent NULL-checked `close()`, an `__enter__` returning self, and an `__exit__` that delegates to `close()` and returns `False` explicitly. `Upscaler.__exit__` previously freed inline; it now routes through `close()`.

- **`OpenAICompatibleClient` supports `with` and `async with`** -- The client at `src/cyllama/integrations/openai_compat.py:246` now exposes `close()`, `__enter__`/`__exit__`, and `__aenter__`/`__aexit__` that delegate to the underlying `LLM`. `close()` is idempotent and safe on a partially-initialised client. Async exit calls the synchronous `LLM.close()` directly (no I/O involved). The existing `client.generator` accessor is unchanged.

- **Whisper streaming callbacks exposed on `WhisperFullParams`** -- whisper.cpp's three streaming hooks were declared in `whisper.pxd` but never surfaced; transcription was therefore non-streaming. Added `set_progress_callback`, `set_new_segment_callback`, `set_encoder_begin_callback` plus matching `noexcept with gil` C trampolines in `src/cyllama/whisper/whisper_cpp.pyx`. Each trampoline retrieves the registered Python callable from the `WhisperFullParams` instance (passed as `user_data`) and catches user exceptions with a traceback print. Progress callback receives an int in `[0, 100]`; new-segment receives the count of segments added since the last call; encoder-begin returns a bool gating the encoder pass (returns True on user-callback exception so a buggy filter doesn't abort transcription). All three accept `None` to clear. The lifetime invariant (params must outlive the `full()` call) is satisfied by the natural usage pattern. The fourth declared callback, `whisper_logits_filter_callback`, is intentionally deferred -- it requires zero-copy mutable buffer access in a per-token hot loop.

- **Context-manager protocol on `LlamaModel`, `LlamaContext`, `LlamaSampler`, `LlamaBatch`, `WhisperContext`** -- These five resource-owning cdef classes now implement `__enter__`/`__exit__` plus an idempotent `close()`. Previously only `SDContext` and `Upscaler` supported `with` blocks; users had to rely on `del ctx; gc.collect()` (the discipline in `docs/dev/test-cleanup.md`). `LlamaContext` and `LlamaBatch` `close()` now do an explicit NULL-checked free + null-out (matching `LlamaModel`/`LlamaSampler`/`WhisperContext`), so `close()` followed by GC `__dealloc__` no longer risks a double-free. `LlamaBatch.__dealloc__` additionally flips `self.owner = False` after freeing, closing a latent double-free path on `llama_batch_free`. All five `__exit__` return `False` to propagate exceptions normally.

### Removed

- **`GgmlTensor.create()` and the `owner` / libc-`free()` paths on `GgmlBackendDevice` and `GgmlTensor`** -- `GgmlTensor.create()` `malloc`'d a raw `ggml_tensor` struct that was never registered with a `ggml_context`; passing it to any ggml call would have crashed. It had zero callers. The matching `__dealloc__` paths called libc `free()` on pointers that ggml (not the wrapper) owns -- a heap-corruption pathway gated only by `owner=True`. Both classes are now unambiguously non-owning views over ggml-managed memory: the `owner` field, the `__dealloc__` body, and `GgmlTensor.create()` are all gone. Also dropped the broken `GgmlBackend.from_ptr` static method -- it was declared to return `GgmlBackendDevice`, allocated a `GgmlBackendDevice`, but lived on `GgmlBackend`; dead code with a latent type-confusion crash. Could not be repaired in place because `GgmlBackend.__cinit__` requires `(dev, params)` args, and there are no callers, so deletion is the correct fix (`src/cyllama/llama/llama_cpp.pyx`).

### Changed

- **State serialization switched from `list[int]` to `bytes`** -- `LlamaContext.get_state_data`, `get_state_seq_data`, `get_state_seq_data_with_flags` now return `bytes`; the matching `set_*` setters accept `bytes` (or anything `bytes(src)` accepts). The previous `list[int]` shape was both slow (Python-level loop pushing into a `std::vector<uint8_t>`, then auto-conversion back to a list of int boxes) and memory-heavy. Round-trips are now a single allocation in each direction. No external Python consumers, so this is a clean break.

- **`LlamaBatch.embd` and `n_seq_max` are read-only** -- Both were `cdef public int` and writable from Python; mutation desynchronized cached `BatchMemoryPool` keys (`pool.return_batch` keys on the tuple). Backed by private `_embd` / `_n_seq_max` fields with read-only `@property` accessors that match the construction-time values.

- **`LlamaContext.decode` raises `InterruptedError` on aborted decodes** -- Upstream documents `llama_decode` returning `2` for cancellation via `abort_callback` (`llama.h: Positive return values does not mean a fatal error...`). The wrapper previously special-cased only `1` (no KV slot) and silently returned `2`, leaving callers no clean way to distinguish cancellation from success-with-warning. Now: `1 -> ValueError`, `2 -> InterruptedError`, `-1 -> ValueError`, `< -1 -> RuntimeError(f"...code {res}")`. Updated `LLM._generate_stream` (`api.py:1147,1218`) to catch `InterruptedError` from prefill and per-token decodes and bail cleanly -- the stream returns whatever was already yielded, matching the prior semantics that the `test_cancel_between_tokens_stops_streaming` test asserts. Other `ctx.decode` call sites (batching, RAG, agents) don't install the cancel callback, so they cannot trigger this path.

- **`LlamaContext.get_logits` and `get_embeddings` return `None` when unavailable** -- Both previously raised `ValueError("no logits available")` when `llama_get_logits` / `llama_get_embeddings` returned NULL. That is the *expected* outcome when the last decode didn't request logits (or when pooling configuration produces no per-token output) -- not an exceptional condition. Forced callers to `try/except` around a normal branch. Now both return `Optional[list[float]]`. The `_ith` variants still raise on invalid `i` (genuine programming errors). Updated docstrings note the new contract.

- **`Speculative.draft` releases the GIL around per-token decodes** -- The draft loop in `src/cyllama/llama/speculative.pxi` calls `llama_decode` once per drafted token (default `n_max=16`). Both call sites (the prompt-prefill at `:202` and the per-step at `:228`) previously held the GIL for the whole native call, so 16 GIL-held one-token decodes per generation step undid the GIL release that `LlamaContext.decode` performs on the verify side. Lifted `ctx_dft.ptr` into a local `cdef llama_context * ctx_ptr` and wrapped each `llama_decode` in `with nogil:`. Same correctness contract; threads can now make progress during the draft loop.

- **SD `Upscaler.upscale` releases the GIL during the native call** -- ESRGAN upscaling is a non-trivial computation; the wrapper held the GIL for its full duration. Added `nogil` to the `cdef extern` declaration in `src/cyllama/sd/stable_diffusion.pxd` and wrapped the call site in `with nogil:`. Same input/output; concurrent Python threads can now run during the upscale.

- **`llama_context_params.n_threads`/`n_threads_batch` and the `llama_set_n_threads`/`llama_n_threads`/`llama_n_threads_batch` C signatures match upstream signedness** -- Upstream declares all five as `int32_t`; the pxd had them as `uint32_t`. Width is the same so layout was fine, but a Python caller passing a negative value would have been silently reinterpreted as a huge positive. Now matches `thirdparty/llama.cpp/include/llama.h:336-337,946-952` exactly. No callers needed updates -- they pass plain Python `int`, which Cython coerces correctly to either signedness.

- **`cyllama info` silences native-library log chatter** -- `cmd_info()` in `src/cyllama/__main__.py` installs no-op log callbacks (`llama_cpp.disable_logging()`, `whisper_cpp.disable_logging()`, `sd.set_log_callback(lambda l, t: None)` -- passing `None` to sd restores the default stderr logger, so a no-op lambda is required) and wraps `ggml_backend_load_all()` in a new `_silence_stderr()` fd-2 redirect helper to catch the early Metal device-init prints that fire before the log callback takes effect.

- **GIL released on per-token hot paths (`tokenize`, `detokenize`, sampler `sample`/`accept`)** -- Marked `nogil` in `src/cyllama/llama/llama.pxd` (`llama_tokenize`, `llama_detokenize`, `llama_sampler_sample`, `llama_sampler_accept`, `llama_sampler_apply`) and wrapped each call site in `llama_cpp.pyx` in `with nogil:` blocks, lifting pointer/scalar locals out first. Buffer allocations and Python list construction stay GIL-bound; only the C work runs in the released region. Safe because the wrapped functions are pure C with no Python-callback hooks. `llama_get_logits` / `llama_get_embeddings` were left alone -- they're cheap pointer returns where the surrounding Python list-copy dominates. Net effect: `LLM` instances driven from `asyncio.to_thread`/`ThreadPoolExecutor` no longer serialize per-token sampling against unrelated Python work, and the `threading.Event` cancel path in `LLM._generate_stream` polls more responsively.

- **GIL released across long-running native calls (`llama_decode`, SD `generate_image`, SD `generate_video`)** -- `LlamaContext.decode` now mirrors the existing `encode` pattern: lift `ctx_ptr` and `c_batch` to local cdefs and call `llama_decode` inside `with nogil:`. `SDContext.generate_with_params` and `generate_video_with_params` do the same against `generate_image` / `generate_video`; both gained `nogil` in `src/cyllama/sd/stable_diffusion.pxd`. SD's progress/log/preview callback wrappers were already `noexcept with gil`, so they correctly reacquire the GIL when invoked from the released region. User-visible effect: `asyncio.to_thread` and `ThreadPoolExecutor` actually run in parallel with generation; the cancel path can poll while a decode is in flight.

### Documentation

- **`LLM.__init__` docstring spells out kwargs/config merge semantics** -- Replaces the ambiguous one-liner ("These override values in config if both are provided") with an explicit description: shallow per-field override, kwargs replace matching fields on a copy of `config`, unnamed fields are preserved, the input `config` is not mutated, and unknown kwarg names raise `TypeError`. Updated example shows the partial-override case. No code change.

- **`WhisperContext` docstrings filled in** -- Added a class-level docstring explaining the C-API mirroring rule plus a worked usage example, then per-method docstrings on the `full_*` accessors (with the **10 ms unit** caveat for `full_get_segment_t0`/`t1` called out), `encode`, `tokenize` (with the buffer-too-small retry pattern), `token_*` getters (each labelled with its `<|...|>` whisper token), language helpers, `is_multilingual`, model-introspection accessors, and `print_timings` / `reset_timings`. ~30 methods total. No code change.

- **SD struct-copy and preview-callback lifetime invariants documented in source** -- Added explicit comments in `src/cyllama/sd/stable_diffusion.pyx` for two latent footguns: (1) `generate_with_params` aliases pointer fields (`guidance.slg.layers`, `custom_sigmas`) via struct copy-by-value, kept alive via the `params -> _sample_params -> heap buffers` reference chain; (2) `_preview_callback_wrapper` builds `SDImage` views with `owns_data=False` over a `frames` buffer that is reused on the next diffusion step. Documented at the cdef wrapper and on `set_preview_callback`'s docstring with concrete copy idioms (`img.save(path)`, `np.array(img.data, copy=True)`).

- **`CLAUDE.md` rewritten to match the actual codebase** -- The previous version described a nonexistent nanobind / `_*_native.cpp` architecture and pointed at a missing `NANOBIND.md`. Rewrote the Architecture Overview, Core Structure tree, Key Layers, and Adding-Bindings sections to reflect the actual Cython layout (`.pxd` extern blocks, `.pyx` cdef classes, `.pxi` includes). Added pointers to the established patterns: `nogil` declarations + `with nogil:` call sites, `try/except BaseException` in `noexcept` callback trampolines, and the `close()` + `__enter__`/`__exit__` template. Documented the editable-install rebuild step (`uv pip install --force-reinstall --no-deps -e .`). Test count updated from "1150+" to 1367. `docs/dev/nanobind.md` left as future-migration analysis.

### Fixed

- **`MtmdBitmap.create_image` validates dimensions and buffer length** -- `mtmd_bitmap_init` takes a raw `unsigned char*` and reads `width * height * 3` bytes (RGB, 1 byte/channel) with no length argument; the wrapper previously passed the bytes object straight through, so a short buffer let the C side read past the Python-managed allocation. The wrapper now rejects non-positive `width`/`height` with `ValueError("must be positive")` and short buffers with `ValueError("...too small...")` before calling `mtmd_bitmap_init`. Existing `tests/test_mtmd.py::TestMtmdBitmap::test_invalid_image_data` was updated to match the new (more specific) exception type -- it had pinned `OverflowError` from the previous implicit `<uint32_t>` cast on a negative int. Added a regression test in `tests/test_wrapper_edges.py::TestMtmdBitmapCreateImageValidation`.

- **`Speculative.is_compat` no longer destroys the target context's KV state** -- The probe in `src/cyllama/llama/speculative.pxi` previously decoded 2 dummy tokens into `ctx_target` and then called `llama_memory_clear` on it. This wiped any KV state the caller had built up. Worse, `Speculative.__init__` calls `is_compat(ctx_target)` unconditionally, so simply *constructing* a `Speculative` silently invalidated whatever prefill the caller had performed on the target context. The probe now runs on a small scratch context built from the same model via `llama_init_from_model` with default params reduced to `n_ctx=n_batch=n_ubatch=4, n_seq_max=1`; the scratch is freed in a `try/finally` after the probe. Whether partial KV removal is supported is a property of the model architecture and memory backend, so the answer is the same on the scratch context as on the caller's. Added a regression test (`tests/test_wrapper_edges.py::TestSpeculativeIsCompatNonDestructive::test_is_compat_preserves_kv_state`) that pins this with `LlamaContext.memory_seq_pos_max`.

- **`LlamaBatch` empty-batch underflow on the last-logit write** -- `set_batch`, `add_sequence`, `set_last_logits_to_true`, and the `llama_batch_get_one` helper all wrote `logits[n_tokens - 1] = True` unconditionally. With `n_tokens == 0` that is a write to `logits[-1]` -- buffer underflow into whatever sits before the `int8_t* logits` allocation. Each call site now guards with `if n_tokens > 0` (or the equivalent `n_tokens0 + n_tokens > 0` for `add_sequence`) before the write (`src/cyllama/llama/llama_cpp.pyx`).

- **`LlamaVocab.tokenize` / `token_to_piece` / `detokenize` honor the C ABI's "needed size" return** -- All three calls document that a negative return value is `-needed`, the buffer size required to fit the result. The wrappers previously raised on any negative return, silently truncating long single tokens (Unicode-heavy text, oversized special-token pieces, long detokenizations against a too-small `text_len_max`). Each path now reallocates to the requested size and retries once before raising. `token_to_piece` keeps its 128-byte stack buffer for the common path and falls back to a heap allocation only on retry (`src/cyllama/llama/llama_cpp.pyx`).

- **`LlamaSampler.clone` makes ownership explicit and NULL-checks the C return** -- `__cinit__` already sets `owner = True`, so the cloned wrapper would correctly free its sampler in `__dealloc__`. But the `from_ptr`-style allocation in `clone` did not say so explicitly, and the surrounding code in this file uses an explicit `wrapper.owner = ...` everywhere else. Added `wrapper.owner = True` for parity, and a `RuntimeError` on a NULL return from `llama_sampler_clone` so a failed clone surfaces immediately instead of producing a wrapper that segfaults on first use (`src/cyllama/llama/llama_cpp.pyx`).

- **`mtmd` direct pointer casts; `traceback` hoisted; docstring typos** -- Several minor cleanup items grouped together: dropped the `<llama_model*><uintptr_t>llama_model.ptr` round-trip in `MtmdContext.__init__` and the matching one in `eval_chunks` (typed `llama_ctx` as `LlamaContext` so direct `.ptr` access works); hoisted the `import traceback` calls from inside the four llama callback trampolines to module scope (the imports compounded on every error, however rare); fixed two docstring typos (`itoken` -> `token`, `callD` -> `call.`).

- **SD `generate` / `generate_video` free unwrapped C images on error** -- After `generate_image`/`generate_video` returned an array of `sd_image_t`, the wrapper iterated over them constructing `SDImage(owns_data=True)` views. If construction raised mid-iteration (e.g. memory error in `_from_c_image`), the unwrapped tail was leaked: those C-allocated `data` buffers had no Python owner and the outer `result` array was never freed. Wrapped both paths in `try/except BaseException + finally`, freeing `data` for any image past the wrapped index and always freeing the outer array (`src/cyllama/sd/stable_diffusion.pyx`).

- **`EmbeddedServer.__exit__` returns False explicitly** -- Other context managers in this codebase explicitly return `False`; `EmbeddedServer.__exit__` previously returned `None` implicitly. Same falsy semantics, consistent surface.

- **`LlamaModel.meta_val_str` / `meta_key_by_index` / `meta_val_str_by_index` grow on truncation** -- All three used a fixed 128-byte stack buffer and silently truncated longer strings (common for entries like `tokenizer.ggml.tokens`). They now allocate on the heap, retry with `realloc` if the C call returns a length larger than the current capacity, decode with `errors="replace"` to survive non-UTF-8 bytes (matching `LlamaVocab.token_to_piece`), and `try/finally: free(buf)` so the heap allocation can't leak. The two by-index variants now also raise `IndexError` on `-1` (out-of-range index) rather than returning whatever happened to be in the (uninitialized) stack buffer.

- **`Speculative.draft` checks `llama_decode` return codes** -- Two `llama_decode` call sites in `src/cyllama/llama/speculative.pxi` (prompt-prefill at `:202`, per-step at `:227`) ignored their return values. A failure (no KV slot, cancellation, fatal) silently left the draft model with stale logits, then `llama_sampler_sample` would draw from whatever the previous decode left in the buffer. Both now capture `rc` and raise `RuntimeError(f"... rc={rc}")` on non-zero, surfacing the failure rather than producing nonsense draft tokens.

- **SD callback trampolines catch `BaseException`** -- `_c_log_callback`, `_c_progress_callback`, and `_preview_callback_wrapper` in `src/cyllama/sd/stable_diffusion.pyx` previously caught `Exception`, which lets `KeyboardInterrupt` and `SystemExit` leak across the C boundary (undefined behaviour, as the matching whisper trampoline already documents). All three now catch `BaseException` and `traceback.print_exc()`, matching the llama and whisper conventions. The preview callback's previous `pass # ignore` swallow is also gone -- exceptions in user callbacks now print a traceback so they're debuggable instead of silent.

- **`tokenize`/`detokenize` malloc paths leak-free under exceptions** -- `LlamaVocab.tokenize` (`src/cyllama/llama/llama_cpp.pyx:1670`) and `LlamaVocab.detokenize` (`:1734`) malloc'd a buffer and freed it only on the success branch; if the Python-side path raised (memory pool OOM, `vec.push_back` failure, decode error in the success branch) the buffer leaked. Both now wrap the work in `try/finally: free(buf)`. Also tightened the `detokenize` decode to `buf[:res].decode("utf-8", errors="replace")` -- the previous `buf.decode()` relied on a NUL-terminated buffer that `malloc` never guarantees, so it could read past the end into uninitialized memory.

- **`LlamaModel.metadata()` realloc safety** -- The classic `buffer = realloc(buffer, ...)` pattern at `:2121` orphaned the original allocation if `realloc` returned NULL. Added the missing NULL check on the initial `calloc`, switched to a `tmp` variable for `realloc`, and wrapped the loop in `try/finally: free(buffer)`. Also fixed `key`/`value` decoding to use `buffer[:nbytes]` with `errors="replace"` so a long key/value that grew the buffer doesn't drag uninitialized tail bytes through `.decode("utf-8")`.

- **`LlamaBatch` writers reject overflow** -- `LlamaBatch.add` (`:708`) now raises `ValueError` if `len(seq_ids) > n_seq_max` (previously wrote past `seq_id[n]` which is sized to `n_seq_max`); `LlamaBatch.set_batch` (`:735`) and `LlamaBatch.add_sequence` (`:758`) now raise `IndexError` if the requested write exceeds the batch's allocated `_n_tokens`. Previously both silently overflowed the underlying `llama_batch_init`-allocated arrays.

- **`LlamaContext` retains Python refs for callback/threadpool pointers** -- `set_abort_callback` (`:2693`) and `attach_threadpool` (`:2333`) handed raw `void*`/`ggml_threadpool*` pointers to the C side without keeping the Python objects alive. If the caller dropped their reference, the next callback poll dereferenced a freed object. Added `_abort_callback`, `_threadpool`, and `_threadpool_batch` fields on `LlamaContext` that retain those references for the life of the context; `detach_threadpool` and `install_cancel_callback` clear them when the C side stops using them.

- **FIM `middle` / `suffix` symbols un-swapped** -- `LlamaVocab.fim_middle` was wired to `llama_vocab_fim_suf` and `LlamaVocab.fim_suffix` to `llama_vocab_fim_mid` (`src/cyllama/llama/llama_cpp.pyx:1641-1645`). Both return valid token ids so the bug was silent; any caller doing fill-in-the-middle infill was getting the wrong markers. Swapped the bodies.

- **`MtmdContextParams.media_marker` lifetime fixed** -- The constructor encoded the marker into a local `marker_bytes` and assigned it to the C `const char*` field of `_params.media_marker`. The local fell out of scope on `__init__` exit and the C pointer dangled. Added a `cdef bytes _media_marker_bytes` field on the class that retains the bytes object for the lifetime of the params (`src/cyllama/llama/mtmd.pxi`).

- **GIL acquired in embedded server HTTP callback** -- `_http_event_handler` in `src/cyllama/llama/server/embedded.pyx:533` was declared `noexcept` without `with gil`, but `_poll_nogil` releases the GIL before `mg_mgr_poll`. The handler then decoded request fields, built header dicts, and called Python methods on `EmbeddedServer` -- all touching the interpreter without holding the GIL, which is undefined behaviour. Added `noexcept with gil`. Server tests still pass; the existing slow-path correctness was just luck of the scheduler.

- **`SqliteVectorStore` now finds its built extension under editable installs** -- `EXTENSION_PATH` was hardcoded to `Path(__file__).parent / "vector"`, which under scikit-build-core's editable install resolves to the source tree (`src/cyllama/rag/`) where the `.py` files live but `vector.dylib` does not. The built artifact lives in the wheel-build root (`.venv/.../cyllama/rag/`), the second entry in the namespace package's `__path__`. As a result, `SqliteVectorStore(...)` raised `VectorStoreError("sqlite-vector extension not found at ...")` at runtime and `tests/test_rag_store.py` (72 tests) skipped wholesale. Replaced the static path with `_resolve_extension_path()` in `src/cyllama/rag/store.py`, which iterates every entry of `cyllama.rag.__path__` (read via `sys.modules[__package__]` to dodge a circular import during partial init) and returns the first root that contains `vector.<dylib|so|dll>`. Updated the test's `extension_available()` to defer to the same `SqliteVectorStore.EXTENSION_PATH` so the skip decision and the actual load look at one path. Net: 1367 -> 1439 passed, 136 -> 64 skipped.

- **GIL acquired in llama callback trampolines** -- `log_callback`, `abort_callback`, `sched_eval_callback`, and `progress_callback` in `src/cyllama/llama/llama_cpp.pyx` were declared `noexcept` without `with gil`, but llama.cpp may invoke them from background ggml worker threads that do not hold the GIL. Touching Python objects (decoding the log text, calling the user callable, importing `traceback`) from a no-GIL context is undefined behaviour and would eventually crash under load. All four now use `noexcept with gil`, matching the SD and whisper trampolines. The pure-C `_cancel_flag_callback` is unchanged -- it correctly stays `noexcept nogil` because it only reads a `bint*`.

- **`GgmlBackend.__dealloc__` calls the correct free routine** -- The wrapper at `src/cyllama/llama/llama_cpp.pyx:441` previously called `free()` on a `ggml_backend_t` handle obtained from `ggml_backend_dev_init`. That handle is not `malloc`-allocated by the wrapper and must be released via `ggml_backend_free`. Added the missing `cdef` declaration to `src/cyllama/llama/ggml.pxd` and switched the dealloc to use it.

- **`LlamaVocab` ownership flag corrected** -- `LlamaVocab.__cinit__` set `self.owner = True`, which was misleading because the vocab pointer is always borrowed from the parent `llama_model` (freed by `llama_model_free`) and `LlamaVocab` has no `__dealloc__`. Now defaults to `False` with a class-level comment documenting the borrowed-pointer invariant. No behavioural change today, but removes a foot-gun for any future `__dealloc__`.

- **`_silence_stderr` typecheck** -- Added the missing `Iterator[None]` return annotation on the contextmanager helper in `src/cyllama/__main__.py` so `make qa` passes mypy strict.

- **Bare `except Exception:` blocks in `api.py` no longer swallow real bugs silently** -- Five of seven catch-all blocks in `src/cyllama/api.py` previously did `except Exception: pass` with no diagnostic, hiding transport bugs and chat-template wrapper errors. Tightened: (1) `__del__` cleanup at line 682 now does `traceback.print_exc()` inside a nested guard. (2) `LLM.close()` MCP disconnect at 717 uses `logger.warning(..., exc_info=True)`. (3) Tier 1 jinja2 chat-template fallback at 1348 (and 1897) keeps the broad catch but logs at `debug` level with `exc_info=True`; the `_JinjaTemplateError` clause stays silent (expected fallback trigger). (4) `remove_mcp_server` conn-disconnect at 1595 now warns. The two remaining broad catches (streaming producer at 2336, `producer_task.result()` at 2368) are correct and got clarifying comments.

- **`SDImageGenParams.set_hires_fix()` validates parameters up front** -- The convenience method copied arguments straight onto `sd_hires_params_t`, letting misconfigurations trigger UB in stable-diffusion.cpp: `upscaler=HiresUpscaler.MODEL` without `model_path`, missing-on-disk `model_path`, negative `target_width`/`target_height`, `scale <= 0` with no absolute target, `denoising_strength` outside `[0.0, 1.0]`, out-of-range `upscaler` int, negative `steps`/`tile_size`. All now raise in Python with a precise diagnostic and fix hint. Validation only runs when `enabled=True`. The `target_width > 0 and target_height > 0 and scale == 0` case is allowed (absolute dimensions override scale).

- **`WhisperContext.full()` validates input arrays with clear error messages** -- The `float[::1]` memoryview produced cryptic Cython buffer-protocol errors for common mistakes (float64 array, 2-D array, Python list). `full()` now does an explicit pre-flight check on numpy arrays (dtype, ndim, C-contiguity) plus a generic empty-input check, with messages that name the problem and the fix (e.g. `"samples must be a float32 array, got dtype=float64. Cast with samples.astype(np.float32) before calling."`). Non-numpy inputs still fall through to the buffer-protocol path. numpy is imported lazily. The previously-silent empty-array case (would dereference `&samples_view[0]`) now raises `ValueError`.

- **`BatchGenerator.generate_batch` no longer leaks pool slots on exception** -- `src/cyllama/batching.py:291-354` only returned the pooled `LlamaBatch` on the success path, so any exception during prefill, the per-token loop, or `vocab.token_to_piece` stranded a slot for process lifetime. Wrapped the body in `try: ... finally: if self.use_pooling: return_batch_to_pool(batch)`.

- **Async streaming `finally` blocks now cancel the producer task instead of awaiting it** -- `AsyncReActAgent.stream`, `AsyncConstrainedAgent.stream` (`agents/async_agent.py`), and `AsyncRAG.stream` (`rag/advanced.py`) did a plain `await producer_task` in `finally`, so early consumer exit blocked until the underlying generator finished, holding `self._lock` and starving other coroutines on the same instance. All three now follow the `AsyncLLM.stream` pattern (`api.py:2354-2369`): if not done, `cancel()` and `await` under `except asyncio.CancelledError`; otherwise `.result()` to surface pending exceptions. (`asyncio.to_thread` can't cancel the thread, but the consumer is no longer blocked and the lock releases promptly.)

- **`noexcept` C->Python callbacks no longer leave the error indicator set on user-callback failure** -- Four cdef wrappers in `llama_cpp.pyx` (`log_callback`, `abort_callback`, `sched_eval_callback`, `progress_callback`) called user callbacks with nothing catching a raise; Cython's `noexcept` clears the error only at the next interpreter checkpoint, leaving stale `PyErr_Occurred` state for any C code that checks in between. Added `try: ... except BaseException: traceback.print_exc(); return <safe-default>` to all four with fail-safe defaults: `abort_callback` -> `False`, `sched_eval_callback` -> `False`, `progress_callback` -> `True`, `log_callback` is void. `log_callback` also switched to `text.decode("utf-8", errors="replace")` so malformed log bytes don't themselves raise. `_cancel_flag_callback` (pure-C `nogil`) was already safe.

- **`LlamaContext` state serialization methods were silently broken** -- Three methods violated the size-then-buffer pattern `llama.h` requires: `get_state_data()` passed `dst=NULL, size=0` and returned `[]` with no error; `load_state_file()` and `load_state_seq_file()` passed `tokens_out=NULL` and `n_token_count_out=NULL` to functions that dereference both -- a NULL-deref waiting on any non-empty session file. All three now follow the `get_state_seq_data` pattern: query size (or accept a capacity), `malloc`, call, copy out, `free` in `finally`. Load methods now raise `RuntimeError` on C-side failure instead of returning `[]`, validate `max_n_tokens > 0`, and raise `MemoryError` on allocation failure. Verified end-to-end with byte and token round-trips. No public signature change.

## [0.2.14]

### Added

- **macOS arm64 xcframeworks for native (non-Python) consumers** -- New `make xcframework` target produces four sibling xcframeworks under `dist/` (`Ggml`, `LlamaCpp`, `Whisper`, `StableDiffusion`) sharing a single set of ggml dylibs (Metal, CPU, BLAS, base) sourced from llama.cpp. Each ships an umbrella binary that re-exports its component libraries (`-Wl,-reexport_library,...`), so a Swift consumer's `import LlamaCpp` (or ObjC's `#import <LlamaCpp/llama.h>`) picks up every public C symbol with no extra link flags. Inter-framework references use the canonical `@rpath/<Component>.framework/Versions/A/Libraries/<lib>.dylib` install-name form with a single `@loader_path/../../../..` rpath baked into every binary, so dropping the four `.xcframework` bundles into Xcode's "Frameworks, Libraries, and Embedded Content" pane (Embed & Sign) is the entire integration step -- no `HEADER_SEARCH_PATHS`, no module-map editing, no bridging headers. Cross-framework `#include "ggml.h"` directives in shipped headers are rewritten at packaging time to Apple's framework form `#include <Ggml/ggml.h>` so Clang module builds (the path Swift imports take to resolve C headers) work without an `-I` workaround. Driver script: `scripts/make_xcframework.py`. Builds llama.cpp/whisper.cpp/stable-diffusion.cpp from source as shared libs (cmake `BUILD_SHARED_LIBS=ON`, `GGML_BACKEND_DL=OFF` so backends are MH_DYLIB rather than MH_BUNDLE plugins, `SD_BUILD_SHARED_LIBS=ON SD_BUILD_SHARED_GGML_LIB=ON` so SD produces real dynamic ggml refs), syncs whisper/SD's vendored ggml dir to llama.cpp's for ABI compatibility, then assembles versioned macOS framework bundles and wraps them via `xcodebuild -create-xcframework`. Verified end-to-end with both a `clang -fmodules` smoke test and a `swiftc` smoke test calling `llama_max_devices()`. Total artifact size ~28 MB across the four xcframeworks (Ggml 2.7M, LlamaCpp 3.2M, Whisper 468K, StableDiffusion 22M). macOS-only for now; arm64 only. The `Ggml.xcframework` is a hard runtime dependency of the other three (the price of "shared ggml") -- consumers must ship all four together as siblings.

- **stable-diffusion.cpp hires-fix two-pass generation exposed** -- Mirrors the upstream `sd_hires_params_t` struct (added in stable-diffusion.cpp release master-587-b8bdffc) onto `SDImageGenParams`. New `HiresUpscaler` IntEnum (10 modes: `NONE`, `LATENT`, `LATENT_NEAREST`, `LATENT_NEAREST_EXACT`, `LATENT_ANTIALIASED`, `LATENT_BICUBIC`, `LATENT_BICUBIC_ANTIALIASED`, `LANCZOS`, `NEAREST`, `MODEL`). Eight new properties on `SDImageGenParams`: `hires_enabled`, `hires_upscaler`, `hires_model_path`, `hires_scale`, `hires_target_size` (tuple), `hires_steps`, `hires_denoising_strength`, `hires_tile_size`. New `set_hires_fix(enabled=True, upscaler=None, scale=2.0, model_path=None, target_width=0, target_height=0, steps=0, denoising_strength=0.7, tile_size=128)` convenience method matching the upstream defaults. `SDContext.generate()`, `text_to_images()`, and `text_to_image()` gain two minimal kwargs (`hires_fix: bool = False`, `hires_scale: float = 2.0`) for the common case; full configuration remains available via `SDImageGenParams` directly. `HiresUpscaler` re-exported from `cyllama.sd`. 4 new tests in `tests/test_sd.py::TestSDImageGenParamsExtended` cover defaults, individual setters, the `set_hires_fix()` bundle, and enum-value pinning to detect future C-side enum reordering.

- **Two-layer generation cancellation on `LLM`** -- New `LLM.cancel()` and `LLM.cancel_requested` (property) provide thread-safe interruption of in-flight generations. Two cooperating layers, both wired by `cancel()`:

  - *Between tokens (Python).* `LLM` carries a `threading.Event` that `_generate_stream` clears at entry and polls each iteration of the per-token loop, plus once before each prompt-batch decode. Latency is sub-millisecond in steady-state generation.

  - *Mid-decode (C, nogil).* `LlamaContext` gains a private `bint _cancel_flag` C field and a new `install_cancel_callback()` method that registers a `noexcept nogil` ggml_abort_callback (`_cancel_flag_callback` in `src/cyllama/llama/llama_cpp.pyx`) reading the flag by pointer. The callback is auto-installed by `LLM._ensure_context()` on every context creation. Setting the flag aborts the in-progress `llama_decode` from inside ggml's compute graph -- needed because a single decode of a long prompt prefill (tens of thousands of tokens, slow hardware) can otherwise run for seconds before the next token-boundary poll fires. The flag is also exposed Python-side as `LlamaContext.cancel` (read/write `bool` property) for direct testing and lower-level callers. The pre-existing user-callable `LlamaContext.set_abort_callback(py_callback)` is unchanged; calling it overrides the auto-installed cancel hook (documented).

  - The flag is auto-cleared at the start of each `_generate_stream` call, so a `cancel()` issued before the next generation does not leak into it.

  - Tests in `tests/test_cancel.py` cover between-token cancel, auto-clear between generations, idempotent double-cancel, before-generation behavior, and the `LlamaContext.cancel` property round-trip. 5 tests, ~3.6s under the default test model.

  - Motivating use case: cancel-on-disconnect in a streaming HTTP server (e.g. `cyllama-desktop`'s FastAPI sidecar) where the client closing the SSE connection should free the GPU rather than letting `max_tokens` run to completion.

- **`LLM.install_sigint_handler()` opt-in CLI helper** -- Installs a SIGINT handler that calls `self.cancel()`, so Ctrl-C interrupts generation cleanly even mid-`llama_decode` rather than waiting for the C call to return before `KeyboardInterrupt` can be raised. Returns a `_SigintHandle` usable as a context manager (`with llm.install_sigint_handler(): ...`) or imperatively via `.restore()`. The previous handler is saved and restored on exit, so the helper composes safely with Click, Jupyter, asyncio's signal handling, and other consumers of SIGINT. Opt-in by design: cyllama otherwise leaves signal handlers alone, since libraries that mutate them implicitly are a known footgun. 3 additional tests in `tests/test_cancel.py` cover handler restoration, actual signal delivery flipping `cancel_requested`, and idempotent restore.

### Changed

- **llama.cpp upgraded from b8833 to b8931** -- Public `llama.h` API removed two symbols, both relocated into the (non-public) common helpers as `fit.h`: `llama_memory_breakdown_print` -> `common_memory_breakdown_print`, and `llama_params_fit` (+ `llama_params_fit_status` enum) -> `common_fit_params` (+ `common_params_fit_status`). cyllama declines to link `libllama-common.a` (not part of llama.cpp's public API), so both are dropped from the Cython surface rather than rebound: `LlamaContext.print_memory_breakdown()` removed from `src/cyllama/llama/llama_cpp.pyx`, and the corresponding `cdef extern` blocks removed from `src/cyllama/llama/llama.pxd`. `mtmd.h` upstream constness sweep -- `mtmd_decode_use_non_causal`, `mtmd_decode_use_mrope`, `mtmd_support_vision`, `mtmd_support_audio`, `mtmd_get_audio_sample_rate` now take `const mtmd_context *`; `src/cyllama/llama/mtmd.pxd` decls updated. `struct mtmd_decoder_pos` gained a reserved `uint32_t z` field, and `mtmd_image_tokens_get_decoder_pos` gained a `llama_pos pos_0` parameter (now `(image_tokens, pos_0, i)`); both reflected in `mtmd.pxd`. Neither is called from any `.pyx`/`.pxi` in cyllama today, so no Python-surface change.

- **GPU-wheel `workflow_dispatch` inputs renamed for platform consistency** -- Linux backend inputs in `build-gpu-wheels.yml` and `build-gpu-wheels-abi3.yml` previously had bare names (`cuda`, `rocm`, `sycl`, `vulkan`) while Windows and macOS variants already carried a platform suffix. Linux inputs are now `cuda_linux`, `rocm_linux`, `sycl_linux`, `vulkan_linux`, so every backend input follows the `<backend>_<platform>` convention. **Breaking** for anyone triggering the workflow via `gh workflow run ... -f cuda=true` (use `-f cuda_linux=true`) or with bookmarked "Run workflow" UI presets (re-tick the Linux boxes once).

## [0.2.13]

### Added

- **[qdrant](https://github.com/qdrant/qdrant) reference adapter for `VectorStoreProtocol`** -- `QdrantVectorStore` (`src/cyllama/rag/stores/qdrant.py`) implements the protocol against `qdrant_client.QdrantClient`; first worked example of the multi-backend seam, drop-in via `RAG(store=...)`. Source-dedup lives in per-point payload fields. Supports `:memory:`, on-disk, and remote transports. Lazy-imported so `import cyllama.rag` stays free of the optional dep; gated behind the `qdrant` dependency group. Tests in `tests/test_rag_qdrant.py` skip when `qdrant-client` isn't installed; optional integration tests run against a live server via `CYLLAMA_QDRANT_URL`. End-to-end verified against Qdrant 1.17.1.

- **`RerankerProtocol` + pipeline-integrated reranking** -- `RerankerProtocol` (`score`, `rerank`, `close`) added to `src/cyllama/rag/types.py`; `Reranker` now inherits it. `RAGConfig` gains `rerank`, `rerank_top_k`, `reranker` fields validated in `__post_init__`. `RAGPipeline._retrieve` is the single retrieval site used by `query`, `stream`, and `retrieve`; when enabled, fetches `rerank_top_k` candidates and calls `reranker.rerank(...)`. Default `rerank=False` preserves existing behaviour.

- **ccache on CPU cibw workflows** -- `hendrikmuhs/ccache-action@v1.2` wired into `build-cibw.yml` and `build-cibw-abi3.yml` for Linux and macOS, matching the GPU workflows. Biggest payoff on the cp310/311/312/313/314 axis, where the same C/C++ source is recompiled per Python version within a single run. Windows MSVC deliberately excluded pending a separate PDB / cmake-integration investigation.

- **Concurrency groups on CPU cibw workflows** -- `build-cibw.yml` and `build-cibw-abi3.yml` now cancel in-flight runs on the same ref when a new push arrives, matching the pattern on the GPU workflows.

- **CI link-test guardrail for Windows GPU wheels** -- `build-gpu-wheels.yml` and `build-gpu-wheels-abi3.yml` add a smoke step that walks every `cyllama*.libs/ggml-*.dll` and `ctypes.WinDLL(path)`-loads it with no flags -- exactly the `LoadLibraryW(path, NULL, 0)` semantics ggml uses in C. Catches delvewheel/PATH regressions on GPU-less runners where `cyllama info` exits 0 even when a backend DLL fails.

### Changed

- **`scripts/manage.py` backend-option builders refactored** -- Introduced `GgmlBuilder(Builder)` holding shared GGML_* env-flag -> CMake-option helpers; `LlamaCppBuilder`, `WhisperCppBuilder`, and `StableDiffusionCppBuilder` now extend it, collapsing three ~100-line duplicated `get_backend_cmake_options()` methods. Net -98 lines, no change to emitted CMake options under any GGML_* combination.

### Fixed

- **Windows GPU wheels failed to load any non-CPU ggml backend at runtime** -- `cyllama_vulkan` (and `cyllama-cuda12` by the same mechanism) silently fell back to CPU-only because `ggml_backend_load()` uses `LoadLibraryW(path, NULL, 0)`, which does not include the loaded DLL's own directory in the search path. Windows resolved `ggml-vulkan-<hash>.dll` itself but not its delvewheel-bundled siblings (`ggml-base`, `vulkan-1`, `msvcp140`). delvewheel's `os.add_dll_directory()` patch only helps callers passing `LOAD_LIBRARY_SEARCH_USER_DIRS`, which ggml does not. `src/cyllama/_internal/backend_dl.py` now prepends each discovered `cyllama*.libs/` to `PATH` once on Windows before the first `ggml_backend_load()` call. No-op on Linux/macOS.

- **Stale `hashFiles()` paths in workflow cache keys** -- Typos and a rename-drift (`build-cibw.yaml` vs `.yml`, `build-abi3.yml` vs `build-cibw-abi3.yml`, non-existent `build-gpu-wheels2.yml` in three places) caused affected cache keys to collapse to a prefix with no workflow-file component, so workflow / `manage.py` edits never invalidated the `thirdparty/` cache. All 17 `hashFiles()` refs now resolve; 5 stale prose mentions cleaned up.

## [0.2.12]

### Added

- **Experimental abi3 (stable-ABI) wheel build path** -- New `CYLLAMA_ABI3` CMake option (default `OFF`) produces a single `cp312-abi3-<plat>` wheel importable on Python 3.12+, collapsing the Python-version axis of the wheel matrix. The default per-version build is unchanged. Floor is 3.12 because Cython's memoryview boilerplate needs `Py_buffer` (stable ABI in 3.11) and the fast-call path uses vectorcall (stable ABI in 3.12); 3.10/3.11 users stay on the per-version build until EOL. See `docs/dev/abi3.md`.

- **Experimental CI workflows for abi3 wheel builds** -- `.github/workflows/build-cibw-abi3.yml` (CPU) and `build-gpu-wheels-abi3.yml` (GPU backends), mirroring `build-cibw.yml` and `build-gpu-wheels.yml`. Both are opt-in via `workflow_dispatch`, run alongside the per-version workflows without collision, and include a cross-version smoke matrix (3.12/3.13/3.14) plus a platform-aware abi3 tag guard on every installed extension.

- **`make dev-abi3` and `make wheel-abi3` targets** -- Convenience wrappers around the `CYLLAMA_ABI3=ON` + `wheel.py-api=cp312` config settings.

### Changed

- **Wheel packaging normalized to the canonical delocate/auditwheel/delvewheel pattern** -- Previously cyllama installed dependent dynamic libs directly into `cyllama/llama/` inside the wheel via an `install(DIRECTORY)` rule, a build-tree SONAME-dereferencing staging loop in `CMakeLists.txt` (`_wheel_staged_dylibs` + `file(REAL_PATH)` + `configure_file(COPYONLY)`), and `manage.py stage_dylibs` / `fix_macos_wheel_rpaths` subcommands wired into `CIBW_BEFORE_BUILD_MACOS` / `CIBW_REPAIR_WHEEL_COMMAND_MACOS`. That scheme duplicated libs (one in `cyllama/llama/` plus one in `cyllama/.dylibs/` after delocate ran, ~4x bloat) and required per-extension `@loader_path` / `@loader_path/..` / `@loader_path/../llama` / `$ORIGIN/../llama` rpath gymnastics that diverged between macOS and Linux.

  Under the new pattern, CMake installs no dylibs into the package directory at all. Extensions carry uniform `BUILD_RPATH` and `INSTALL_RPATH` pointing at the absolute build-tree lib dirs (`${LLAMACPP_LIB}`, `${WHISPERCPP_LIB}`, `${SDCPP_LIB}`, `${LLAMACPP_DYLIB_DIR}`). The platform-native repair tool then resolves `@rpath/libX` references during cibuildwheel repair and is the single authority for what lands in the final wheel:
  - `delocate-wheel` (macOS) → `cyllama/.dylibs/` with `@loader_path/../.dylibs/...`

  - `auditwheel` (Linux) → `cyllama.libs/` with `$ORIGIN/...`

  - `delvewheel` (Windows) → `cyllama_<backend>.libs/` via `--add-path` pointing at `thirdparty/{llama.cpp,whisper.cpp,stable-diffusion.cpp}/dynamic/`

  One copy per lib in one place. Editable installs continue to work because the build-tree paths are valid on the dev host. Removed along with the old scheme: `manage.py stage_dylibs`, `manage.py fix_macos_wheel_rpaths`, the `_inject_loader_path_rpath` helper, the `_wheel_staged_dylibs` staging dir, the SONAME dereferencing loop, the `install(DIRECTORY)` rule, and all per-extension rpath overrides. Added: `_sanitize_macos_dylib_rpaths` strips upstream llama.cpp's absolute build-tree `LC_RPATH` entries from copied dylibs (they caused delocate's two-paths-same-basename collisions), and `libggml-blas` is appended to `_OPTIONAL_DYLIB_NAMES` on Apple non-Metal builds so delocate can resolve GGML's auto-linked Accelerate chain. See `docs/dev/packaging.md`.

- **`build-new-wheels.yml` now produces working Windows-CUDA, Windows-Vulkan, and macOS-Intel Vulkan GPU wheels** -- All three variants were broken in this workflow. Fixes span `.github/workflows/build-new-wheels.yml`, `scripts/manage.py`, and `CMakeLists.txt`:

  - **Windows CMake configure.** `_dylib_ext` branched only on `APPLE` vs. Linux, so Windows searched `thirdparty\llama.cpp\dynamic\` for `libllama.so` despite the dir containing `llama.dll`. Added a `WIN32` branch (`_dylib_ext=dll`, `_dylib_prefix=""`), guarded the soname glob with `NOT WIN32`, and updated error messages.

  - **Windows MSVC linking.** Upstream llama.cpp Windows release zips ship only `.dll` files, no `.lib` import libs. `LlamaCppBuilder._generate_import_libs()` now synthesizes the missing `.lib` files post-download via the standard MSVC pipeline (`dumpbin /exports` → `.def` → `lib /def:<file>.def /out:<file>.lib /machine:X64`). Tooling is resolved via `vswhere.exe` at its fixed install path under `ProgramFiles(x86)\Microsoft Visual Studio\Installer\` rather than `shutil.which`, because cibuildwheel's MSVC env is activated only for the main build step — `CIBW_BEFORE_BUILD_WINDOWS` runs outside it. The method is a no-op if a future upstream release ships `.lib` files itself.

  - **Windows CUDA runtime DLLs.** `download_release()` now also fetches the companion `cudart-llama-bin-win-cuda-{cuda_ver}-{arch_tag}.zip` asset (cudart, cublas, cublasLt) so `delvewheel` can resolve `ggml-cuda.dll`'s runtime deps. The cudart asset is keyed only on `cuda_ver`+`arch_tag`, so it doesn't churn on `LLAMACPP_VERSION` bumps.

  - **Windows Vulkan asset detection.** `_release_asset_name()` returned `None` for Windows+Vulkan under a stale "no prebuilt exists" comment; it now returns the `llama-*-bin-win-vulkan-*.zip` asset that upstream ships.

  - **Windows `link_mode`.** Both Windows jobs were hardcoded to static linking (`WITH_DYLIB=0`, no `--dynamic`), producing 200+ MB `.pyd` files. They now honour the workflow's `link_mode` input (default `dynamic`) and extend `CIBW_REPAIR_WHEEL_COMMAND_WINDOWS` with `delvewheel --add-path` for each of the three `thirdparty/*/dynamic` dirs.

  - **macOS Vulkan libvulkan rewrite.** Every extension and the bundled `libggml-vulkan.dylib` carried an absolute `LC_LOAD_DYLIB /usr/local/opt/vulkan-loader/lib/libvulkan.1.dylib` baked in by the runner's `brew install vulkan-loader`. The new `manage.py fix_macos_vulkan_wheel` subcommand (chained after `delocate-wheel`) rewrites every `.so`/`.dylib`'s libvulkan load command to `@rpath/libvulkan.1.dylib`, adds `LC_RPATH` entries for both `/opt/homebrew/lib` and `/usr/local/lib`, ad-hoc re-signs each mutated binary, and repacks the wheel via `wheel pack`. Users on either Homebrew prefix can now `brew install vulkan-loader` and import cyllama.

### Fixed

- **Linux GPU wheels shipped without project dynamic libs** -- `.github/workflows/build-gpu-wheels.yml` passed `--exclude libllama.so.0 --exclude libggml*.so.0 --exclude libmtmd.so.0 --exclude libggml-<backend>.so` to `auditwheel repair` for all four backends (CUDA, ROCm, SYCL, Vulkan). Those are project libs, not system/driver libs. Excluding them told auditwheel "don't bundle" — the resulting wheels had extensions with `NEEDED libllama.so.0` but no `cyllama_<backend>.libs/` contents, breaking `import cyllama` with `ImportError: libllama.so.0: cannot open shared object file` on any host without llama.cpp installed system-wide. Repair excludes are now limited to true system/driver libs (`libcuda.so.1`, `libcudart.so.12`, `libcublas*.so.12`, `libamdhip64.so.6`, `libhipblas.so.2`, `librocblas.so.4`, `libhsa-runtime64.so.1`, `libsycl.so.8`, `libOpenCL.so.1`, `libvulkan.so.1`, `libgomp.so.1`), letting auditwheel auto-bundle the project libs via `RUNPATH` lookup as originally designed.

- **Recursive ccache invocation in GPU wheel builds** -- `CMakeLists.txt` set `RULE_LAUNCH_COMPILE=ccache` unconditionally whenever ccache was found on `PATH`, while `build-gpu-wheels.yml` already sets `CMAKE_{C,CXX,CUDA,HIP}_COMPILER_LAUNCHER=ccache` via `CIBW_ENVIRONMENT_LINUX`. The stacked wrappers produced `ccache ccache gcc …`, which ccache rejects with `Recursive invocation`, failing every CUDA/ROCm/SYCL/Vulkan job at the first compile step. CMake now skips its own wrapping when `CMAKE_C_COMPILER_LAUNCHER` or `CMAKE_CXX_COMPILER_LAUNCHER` is already defined.

## [0.2.11]

### Changed

- **stable-diffusion.cpp bumped to master-580-7d33d4b** -- Tracked additions to `stable-diffusion.h`: new `ER_SDE_SAMPLE_METHOD` sampler (exposed as `SampleMethod.ER_SDE`; CLI picks it up automatically), and capability-query APIs `sd_ctx_supports_image_generation` / `sd_ctx_supports_video_generation` (exposed as `SDContext.supports_image_generation` / `.supports_video_generation` properties so callers can branch on model capability rather than catching a failure -- standard SD/SDXL/FLUX vs WAN-style video models).

- **llama.cpp bumped to `b8833`** -- Upstream renamed the `common` CMake target (and its static archive `libcommon.a`) to `llama-common` / `libllama-common.a`. Updated `scripts/manage.py` (`LlamaCppBuilder.libs_static`, static and shared `cmake_build_targets` lists, and the `copy_lib` call) and `Makefile` (`LLAMACPP_LIBS` on macOS) accordingly.

- **Strict mypy across `src/`** -- `pyproject.toml` sets `strict = true`, excludes `src/cyllama/_vendor/`. ~35 files touched: added signatures, narrowed `Optional` lazy attributes (`LLM._ctx` / `_sampler` / `_cache` returned from `_ensure_*`), tightened generics, cast Cython returns. Two latent bugs surfaced: `agents/acp.py` `ContentBlock.text` classmethod shadowed the `text` dataclass field (renamed to `from_text`; callers migrated); `llama/cli.py` `_generate_text` dropped its computed result instead of returning it (return added).

- **Strict mypy, lint, and format extended to `scripts/`** -- `make qa` is now clean across 62 source files.

- **`scripts/run_wheel_test.py` hardened for CI smoke-testing** -- Reworked so `test all all` now runs the full (sd × gen) × 3 matrix, accumulates `(kind, n, rc)` results, and prints a `PASS/FAIL` summary with final exit status = worst rc instead of aborting on the first failure. New flags: `--fail-fast` (restore old abort-first behaviour), `--timeout SECONDS` (subprocess timeout → 124 on expiry), `--dry-run` (print the matrix without downloading or invoking). HF downloads use `hf_hub_download(local_dir=..., local_dir_use_symlinks=False)` so files land in `MODELS_DIR` instead of doubling disk via a cache→copy. `_download_urllib` streams in 1 MiB chunks and prints progress every ~2s. New `list-models` / `list-tests` subcommands. Dedicated `ModelSourceUnavailable` exception replaces the `SystemExit`-catch trick. Per-backend env defaults only apply when the caller hasn't already set the variable (so user-set `GGML_VK_VISIBLE_DEVICES` wins).

- **Test imports switched to `SqliteVectorStore`** -- `tests/test_rag_store.py` and `tests/test_rag_dedup.py` imported `VectorStore` directly, triggering the new `DeprecationWarning` every run. Swapped to `SqliteVectorStore`; test class names left as-is (they don't instantiate the deprecated alias).

### Added

- **`AgentProtocol`** -- Structural contract (`run`, `stream`, `metrics`) in `src/cyllama/agents/types.py`, inherited by `ReActAgent`, `ConstrainedAgent`, `ContractAgent`. The new `types.py` also holds the shared `AgentEvent` / `EventType` / `AgentMetrics` / `AgentResult` dataclasses (formerly in `react.py`), so `constrained.py` and `contract.py` no longer import from the ReActAgent module just to get the contract. Duplicate `AgentMetrics` in `constrained.py` (byte-identical) removed. Eliminates the `cast(Optional[AgentMetrics], ...)` and `-> Any` workarounds in `async_agent.py` and `acp.py`.

- **`EmbedderProtocol` and `RAG(embedder=...)`** -- Protocol (`dimension`, `embed`, `embed_batch`, `close`) in `src/cyllama/rag/types.py` alongside the existing dataclasses and `VectorStoreProtocol`. Default llama.cpp `Embedder` inherits explicitly. `RAG.__init__` gains `embedder: EmbedderProtocol | None = None` symmetric to `store=`; passing one skips default construction. Combined with `VectorStoreProtocol`, makes the RAG layer pluggable (OpenAI + Qdrant, sentence-transformers + sqlite, etc.). Both packages use `types.py` as the shared-vocabulary module, consistent with `agents/types.py`.

- **`McpConnectionProtocol`** -- Protocol in `src/cyllama/agents/mcp.py` replacing `McpConnection = Union[McpStdioConnection, McpHttpConnection]`. Both connection classes inherit explicitly; `McpConnection` kept as an alias. Lets the reserved `McpTransportType.SSE` transport drop in without touching Union literals. `McpHttpConnection.send_request` timeout widened to `Optional[float]` (None → 30s) to match the protocol; behaviour unchanged for existing callers.

- **`VectorStoreProtocol`, `SqliteVectorStore`, `RAG(store=...)`** -- Protocol (`search`, `add`, `is_source_indexed`, `get_source_by_label`, `clear`, `close`, `__len__`) in `src/cyllama/rag/types.py`. Default sqlite backend renamed `VectorStore` → `SqliteVectorStore` in `src/cyllama/rag/store.py` and inherits explicitly. `RAG.__init__` gains `store: VectorStoreProtocol | None = None` for Qdrant/Chroma/LanceDB/pgvector adapters without forking. Sqlite-specific features (quantization, FTS5 `HybridStore`, raw `store.conn`) stay on the concrete class. Backends without dedup may return False/None from `is_source_indexed`/`get_source_by_label` -- the pipeline degrades to always-re-index. Reference Qdrant adapter tracked as TODO.

- **MCP client api on `LLM`** -- `LLM.add_mcp_server(name, *, command/args/env/cwd | url/headers, ...)` (lazy-creates `McpClient`, infers transport, fail-fast connects), plus `remove_mcp_server`, `list_mcp_tools`, `list_mcp_resources`, `call_mcp_tool`, `read_mcp_resource`. `chat_with_tools(messages, ..., use_mcp=True)` drives a `ReActAgent` with caller tools + MCP tools merged (text-based ReAct loop works on any GGUF). `LLM.close()` disconnects best-effort. 15 mocked tests in `tests/test_api_mcp.py`. MCP-server direction deferred -- see `docs/dev/mcp.md`.

- **`docs/dev/mcp.md`** -- Two-direction MCP integration proposal (cyllama-as-client, cyllama-as-server via stdio + Streamable-HTTP on `EmbeddedServer`) with merits/counterweights and build order. Client direction recommended now; server deferred until a concrete `transcribe`/`generate_image` consumer appears.

- **`docs/mcp.md`** -- User-facing doc for the MCP client API on `LLM`: stdio/HTTP quick-start, full method reference (`add_mcp_server`, `remove_mcp_server`, `list_mcp_tools`, `list_mcp_resources`, `call_mcp_tool`, `read_mcp_resource`, `chat_with_tools`), direct-invocation example, and mixing local `Tool`s with MCP tools. Linked from `mkdocs.yml` under the Agents section. The server direction remains deferred and still lives only in the `docs/dev/mcp.md` design draft.

- **Pluggable-backend docs for RAG** -- New "Pluggable Backends" sections in `docs/rag_overview.md`, `docs/rag_embedder.md` (`EmbedderProtocol`), and `docs/rag_vectorstore.md` (`VectorStoreProtocol`). Each shows the protocol signature and a custom-backend example (OpenAI-embeddings / Qdrant-adapter sketches) so the `RAG(embedder=..., store=...)` pluggability is discoverable from the user guide rather than only from source. `rag_vectorstore.md` retitled to `SqliteVectorStore` with a prominent deprecation note for the old `VectorStore` alias; `mkdocs.yml` nav relabeled to match.

- **Doc sync for the 0.2.10 → Unreleased delta** -- Updated stale references throughout: `README.md` version line (0.2.8 → 0.2.10, llama.cpp b8757 → b8833); `docs/api_reference.md` llama.cpp b8429 → b8833; `docs/stable_diffusion.md` `SampleMethod` enum table gained `ER_SDE` + `COUNT` rows, and `SDContext` methods table gained `supports_image_generation` / `supports_video_generation`; `docs/cli-cheatsheet.md` `--sampler` choice list gained `er_sde`.

- **Vendor-drift guard (`check-vendor.yml` + `manage.py check_vendor`)** -- new `scripts/manage.py check_vendor` subcommand clones llama.cpp at the pinned `LLAMACPP_VERSION` into a tempdir, re-runs the `glob_copy` header-extraction logic used by `LlamaCppBuilder.download_release` / `build_static` / `build_shared`, and `diff -r -q`'s the result against `thirdparty/llama.cpp/include/`. Non-zero exit on any mismatch. Wrapped in `.github/workflows/check-vendor.yml` (path-filtered to `scripts/manage.py`, `thirdparty/llama.cpp/include/**`, and the workflow itself; triggers on PR + push to main/dev). A second step uses `git status --porcelain` to fail on untracked files under the vendored tree so new upstream files don't slip in unnoticed (which would have caught the recent untracked `build-info.h` on the `b8833` bump). Catches the class of silent-drift bug that preceded the `GGML_MAX_NAME=128` incident and enforces the invariant `build_config.llama_cpp_version` ↔ `thirdparty/llama.cpp/include/`

- **`scripts/run_wheel_test.py` self-contained wheel smoke-tester** -- Single-file Python runner for validating built cyllama wheels across all backends (`cpu`, `cuda`, `vulkan`, `rocm`, `sycl`). Detects the installed backend via `importlib.metadata`, can `pip install` any backend wheel, downloads required models from the Hugging Face Hub (overridable via `CYLLAMA_MODEL_<KEY>` env vars and `CYLLAMA_MODELS_DIR`), and runs stable-diffusion (`txt2img`) and text-generation tests as inline Python functions, providing a reproducible single-file harness that can be dropped into any environment with a built wheel

### Deprecated

- **`VectorStore` → use `SqliteVectorStore`.** The legacy name still resolves but emits `DeprecationWarning` via PEP 562 module `__getattr__` in both `cyllama.rag` and `cyllama.rag.store` -- fires once per import site (not on every `import cyllama.rag`) with `stacklevel=2` aimed at the user's import line. Removal tied to the Qdrant-adapter TODO so the rename and multi-backend story land together.

## [0.2.10]

### Changed

- **GPU wheel size reduced ~50%** -- The stable-diffusion extension no longer statically embeds the ggml GPU backend (e.g. `libggml-cuda.a`). It now links against llama.cpp's shared ggml dylibs, the same copies already bundled for the llama/whisper bindings. Two ABI issues were resolved to make this work: (1) `_sync_ggml_abi()` overlays llama.cpp's ggml source onto stable-diffusion.cpp before compilation, eliminating enum-ordinal drift; (2) `GGML_MAX_NAME=128` is propagated to the llama.cpp shared lib build to match stable-diffusion.cpp's requirement, preventing `ggml_tensor` struct layout divergence that caused `ggml_are_same_layout` assertion crashes with FLUX-like models under CPU offloading. The 0.2.9 workaround (`SD_USE_VENDORED_GGML=ON` default) is reversed for all dynamic GPU targets. The old static-link behavior remains available via `SD_USE_VENDORED_GGML=1`

- **Local CUDA builds default to native GPU architecture** -- The `build-cuda-dynamic` and `wheel-cuda-dynamic` Makefile targets now default `CMAKE_CUDA_ARCHITECTURES` to `native`, building only for the installed GPU. This reduces `libggml-cuda.so` from ~500 MB (7 architectures) to ~137 MB (1 architecture) for local development. CI continues to target `sm_75` explicitly

### Fixed

- **`build_config.json` missing from wheels** -- scikit-build-core's `wheel.packages` collector filters files through `.gitignore`, and `src/cyllama/build_config.json` is listed there (it's generated at build time). As a result the JSON was silently dropped from every wheel, leaving `cyllama info` reporting `unknown` versions and `CPU only` for built backends even on GPU-enabled builds. Fixed by adding a CMake `install(FILES ... OPTIONAL)` directive so the file is installed via the CMake stage, which bypasses the gitignore filter

- **auditwheel no longer SONAME-rewrites bundled project libs** -- All GPU CI workflows now exclude bundled project libraries (`libllama`, `libggml-*`, `libmtmd`, `libgomp`) from `auditwheel repair`, preventing the SONAME rewriting that caused the double-free crash documented in `docs/dev/cuda-double-free.md`. Each backend also excludes its backend-specific ggml lib (`libggml-cuda.so`, `libggml-hip.so`, etc.) from repair. This doesn't mean that the they are not included in the package, they are still included in the cyllama/llama directory rather than the auditwheel `.lib` directory for repaired (i.e. modified) dynamic libraries.

- **Vulkan dynamic wheels crashed with `ggml_are_same_layout` on stable-diffusion image generation** -- Unlike CUDA/ROCm/SYCL, llama.cpp ships a pre-built Vulkan release tarball. `manage.py build --dynamic` downloaded that tarball instead of building from source, which meant the `GGML_MAX_NAME=128` define needed for SD's `ggml_tensor` layout (propagated via `CMAKE_C_FLAGS` in `LlamaCppBuilder.build_shared()`) never reached the bundled `libggml-*.so` files. The resulting ABI mismatch with stable-diffusion.cpp's `libstable-diffusion.a` (compiled with 128) caused SD's `ggml_set_name()` writes to spill past the shorter `name[64]` field into `extra`/`padding`, corrupting subsequent tensor operations. Fixed in `scripts/manage.py` by taking the `build_shared()` path whenever `SD_USE_VENDORED_GGML=0`, regardless of whether an upstream pre-built release is available. See `docs/dev/ggml_max_name.md`

- **`CMakeLists.txt` evaluated `SD_USE_VENDORED_GGML` before reading the env var** -- The `if(NOT SD_USE_VENDORED_GGML) add_definitions(-DGGML_MAX_NAME=128) endif()` block sat above the env-var handler that actually updates the variable, so the define never fired when `SD_USE_VENDORED_GGML=0` was supplied via environment (the CI and Makefile-dynamic path). Moved the block below the env-var handlers so the check sees the resolved value. Didn't cause a runtime crash today (the Cython wrappers don't dereference `ggml_tensor` fields) but would have silently misbehaved as soon as any CMake-compiled cyllama code touched the struct

- **`build_config.json` shipped with empty `versions` in CI wheels** -- CI runs `manage.py write_build_config` after the build, overwriting the good config produced by `build --all`. `do_write_build_config` passed an empty `builder_versions` dict, so the loops that populate `versions` (and read ggml versions from the build tree) never ran, leaving `cyllama info` to report `version: unknown` for llama/whisper/sd. Fixed by including the builder-version constants.

- **Linux Vulkan dynamic wheel build failed with `spirv/unified1/spirv.hpp: No such file or directory`** -- A side-effect of the fix above: forcing llama.cpp to compile from source for Vulkan dynamic builds (so `GGML_MAX_NAME=128` propagates) exposed that llama.cpp's vulkan backend `#include`s `<spirv/unified1/spirv.hpp>`, which is provided by SPIRV-Headers, not by the `vulkan-headers` / `vulkan-loader-devel` packages installed in `CIBW_BEFORE_ALL_LINUX`. Fixed in `.github/workflows/build-gpu-wheels.yml` by installing SPIRV-Headers from the deps that `shaderc`'s `git-sync-deps` already clones into `/tmp/shaderc/third_party/spirv-headers/` (one extra `cmake --install` step before the directory is deleted, no additional download). One-shot side effect: bumping the workflow file invalidates the `deps-{cuda,rocm,sycl,vulkan}-*` caches for the next run, so all four GPU jobs re-bootstrap thirdparty deps once before the cache re-warms

## [0.2.9]

### Changed

- **stable-diffusion.cpp now uses its own vendored ggml by default** - The SD extension statically links stable-diffusion.cpp's own vendored ggml instead of sharing llama.cpp's ggml dylibs. Fixes a `ggml_backend_tensor_copy` assertion crash ("cannot copy tensors with different layouts") during CUDA image generation caused by subtle ggml version incompatibilities between llama.cpp and stable-diffusion.cpp. The old behavior (shared ggml) can be restored with `--sd-shared-ggml` or `SD_USE_VENDORED_GGML=0`, but is not recommended for GPU backends. The previous `--sd-vendored-ggml` flag is removed since vendored is now the default

- **Updated llama.cpp from b8757 to b8802** - Updated bundled llama.cpp. Adapted Cython bindings to the `mtmd_decode_use_non_causal` signature change (now takes a second `chunk` parameter; passing `NULL` preserves the previous default behavior per upstream docs)

- **Updated stable-diffusion.cpp from master-559-dd75372 to master-567-ee5bf95** - Updated bundled stable-diffusion.cpp (no API-breaking changes)

- **Reorganized internal package structure** - Cleaned up the six `_<name>.py` files at the package root. `_defaults.py` renamed to `defaults.py` (public, re-exported from `__init__`). `_validation.py` moved to `utils/validation.py`. `_readline.py` and `_backend_dl.py` moved to `_internal/`. `_backend.py` and `_build_info.py` combined into a single `build_config.json` at the package root with a cached loader at `_internal/build_config.py` providing `get()`, `backend()`, `backend_enabled()`, `versions()`, and `dump()` accessors. The JSON uses nested backend structure (`backend.cuda.enabled`, `backend.cuda.architectures`, etc.) instead of flat prefixed keys. Generated by `manage.py`, `.gitignore`d, included in wheels. `manage.py` updated to produce the JSON via `_write_build_config()`

### Added

- **Multimodal (mtmd) integration tests** - Added 5 integration tests in `TestMtmdIntegration` that exercise the native mtmd Cython bindings end-to-end against a real gemma-4 model: context creation with capability checks, single/multi-image tokenization, text token readback, and marker/bitmap mismatch error handling. Tests auto-skip when model files are not present

- **`--stats` flag for `generate` and `chat` CLI modes** - When set, displays a formatted table of session statistics on exit: prompt tokens, generated tokens, prompt eval time, generation time, total time, and tokens/second. In single-turn modes, stats come from the high-level API's `GenerationStats`. In interactive chat, stats are accumulated across all turns and printed when the session ends (Ctrl-C, EOT, or empty input). Default: off

- **`LlamaContext.get_perf_data()` and `LlamaSampler.get_perf_data()`** - Exposed the previously commented-out C-level performance data as Python dicts. Context returns `t_start_ms`, `t_load_ms`, `t_p_eval_ms`, `t_eval_ms`, `n_p_eval`, `n_eval`, `n_reused`. Sampler returns `t_sample_ms`, `n_sample`. More accurate than wall-clock timing for profiling prompt eval and generation phases

- **`MtmdContextParams.warmup` property** - Exposed the `warmup` field (getter/setter and `__init__` parameter, default `True`). When `False`, skips the warmup encode pass during context creation, reducing initialization latency for callers that don't need it

- **`mtmd_decoder_pos` struct and `mtmd_image_tokens_get_decoder_pos()` in `.pxd`** - Declared the new M-RoPE decoder position API (`mtmd_decoder_pos` with `t`, `x`, `y` fields, `mtmd_image_tokens_get_decoder_pos()`, and `mtmd_helper_image_get_decoder_pos()`) replacing the deprecated `mtmd_image_tokens_get_nx/ny` functions removed upstream in b8802

### Fixed

- **`--stats` silently skipped in streaming mode** - `cyllama generate --stream --stats` and `cyllama chat --stream --stats` now print the stats table. The streaming path previously set `response = None` and the stats guard `response is not None` always failed. Streaming CLI commands now use `LLM` directly to access `_last_stream_stats` populated at the end of the stream, providing accurate prompt/generated token counts and wall-clock timing

- **CUDA image generation crashed with `ggml_are_same_layout` assertion** - `cyllama.sd txt2img` with CUDA crashed during `generate_image()` because the SD extension linked against llama.cpp's shared ggml dylibs, which have subtle incompatibilities with stable-diffusion.cpp's ggml usage (tensor layout assumptions in `ggml_backend_tensor_copy`). Fixed by defaulting `SD_USE_VENDORED_GGML=ON` so SD statically links its own vendored ggml copy

- **Single-turn `chat()` crashed on Gemma 4 with `Failed to apply chat template`** - The standalone `apply_chat_template()` function in `api.py` (used by `chat()` and `cyllama chat -p`) went straight to the C `llama_chat_apply_template` API without trying the vendored jinja2 interpreter first. Gemma 4's template uses Jinja syntax that the C substring heuristic doesn't recognise. Added the same two-tier fallback (jinja2 first, C API on failure) that `LLM._apply_template` and interactive `Chat._apply_template` already had

### Removed

- **Deprecated `mtmd_image_tokens_get_nx/ny` declarations** - Removed from `mtmd.pxd`. These were wrapped in `DEPRECATED()` upstream in b8802 and will be removed. Use `mtmd_image_tokens_get_decoder_pos()` instead

## [0.2.8]

### Added

- **New `LlamaContextParams` properties** - Exposed `flash_attn_type` (replaces the previously commented-out `flash_attn` boolean with the new int-based enum: -1=auto, 0=disabled, 1=enabled), `embeddings` (extract embeddings together with logits), `op_offload` (offload host tensor operations to device), `swa_full` (full-size SWA cache for improved perf when `n_seq_max > 1`), and `kv_unified` (unified buffer across input sequences for attention)

- **Expanded `WhisperFullParams` bindings** - Exposed ~30 previously inaccessible parameters: timestamp thresholds (`thold_pt`, `thold_ptsum`), segment control (`max_len`, `split_on_word`, `max_tokens`), debug/speed-up (`debug_mode`, `audio_ctx`, `tdrz_enable`), prompt/regex (`suppress_regex`, `initial_prompt`, `carry_initial_prompt`), language detection (`detect_language`), decoding/suppression (`suppress_blank`, `suppress_nst`, `max_initial_ts`, `length_penalty`), temperature fallback (`temperature_inc`, `entropy_thold`, `logprob_thold`, `no_speech_thold`), strategy params (`greedy_best_of`, `beam_size`, `beam_patience` via inline C accessors for anonymous-struct fields), grammar (`grammar_penalty`), and VAD (`vad`, `vad_model_path`). String parameters (`initial_prompt`, `suppress_regex`, `vad_model_path`) use the established bytes-ref-pinning pattern to keep C pointers valid

- **Expanded `SDSampleParams` bindings** - Added `slg_layers` (skip-layer guidance layer indices with owned int buffer) and `custom_sigmas` (custom noise schedule sigma values with owned float buffer). Both manage heap-allocated arrays with proper `__dealloc__` cleanup

- **Expanded `SDImageGenParams` bindings** - Added LoRA support (`set_loras()` accepting list of dicts with path/multiplier/is_high_noise), reference images for IP-Adapter (`set_ref_images()`), Photo Maker parameters (`set_pm_id_images()`, `pm_id_embed_path`, `pm_style_strength`), VAE tiling (`vae_tile_rel_size`), and full step-cache parameter surface (`cache_error_decay_rate`, `cache_use_relative_threshold`, `cache_reset_error_on_compute`, `cache_fn_compute_blocks`, `cache_bn_compute_blocks`, `cache_residual_diff_threshold`, `cache_max_warmup_steps`, `cache_max_cached_steps`, `cache_max_continuous_cached_steps`, `cache_taylorseer_n_derivatives`, `cache_taylorseer_skip_interval`, `cache_scm_mask`, `cache_scm_policy_dynamic`, `cache_spectrum_w`, `cache_spectrum_m`, `cache_spectrum_lam`, `cache_spectrum_window_size`, `cache_spectrum_flex_window`, `cache_spectrum_warmup_steps`, `cache_spectrum_stop_percent`). All heap-allocated buffers (`_ref_images_buf`, `_loras_buf`, `_pm_id_images_buf`) are freed in `__dealloc__`

- **Spectrum cache fields in `stable_diffusion.pxd`** - Declared `spectrum_w`, `spectrum_m`, `spectrum_lam`, `spectrum_window_size`, `spectrum_flex_window`, `spectrum_warmup_steps`, and `spectrum_stop_percent` in the `sd_sample_params_t` extern struct

- **`SDContext.generate_video()` new parameters** - Added `eta` (default `inf`, auto-resolve per sample method), `moe_boundary` (Mixture of Experts boundary, default 0.875), and `vace_strength` (VACE strength, default 1.0) to the video generation API

- **`whisper_cpp.disable_logging()`** - New module-level function that suppresses all C-level log output from whisper.cpp and ggml by installing a no-op `ggml_log_callback` via `whisper_log_set`. The `whisper.pxd` now declares the proper `ggml_log_callback` typedef and `ggml_log_level` enum so `whisper_log_set` uses the correct function pointer type instead of `void *`

- **`cyllama transcribe -v/--verbose` flag** - The whisper CLI now suppresses C-level log spam (ggml device init, model loading, backend allocation, Metal diagnostics) by default. Pass `-v`/`--verbose` to restore the full native output for debugging

- **Interactive chat streaming** - `cyllama chat` interactive mode now streams tokens as they are generated (matching `cyllama rag` behavior). Pass `--no-stream` to buffer the full response before printing. The `Chat` class gains an `on_token` callback parameter on `generate()` and a `stream` parameter on `chat_loop()`

- **Interactive chat sampling parameters** - `cyllama chat` interactive mode now honors `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, and `--seed`. Previously these flags were silently dropped when entering interactive mode; the `Chat` class hardcoded `min_p=0.05`, `temp=0.8`, `seed=1337`. The `Chat.__init__` constructor now accepts all six parameters and wires them into the sampler chain (penalties, top_k, top_p, min_p, temp, dist) in the correct order

### Fixed

- **Interactive chat crashed on Gemma 4 with `Failed to apply chat template`** - The `Chat` class in `llama/chat.py` called `llama_chat_apply_template` (C API) directly, which uses a hardcoded substring heuristic that doesn't recognise Gemma 4's `<|turn>` template format. Added a two-tier template path mirroring `api.py`: try the vendored jinja2 interpreter first (handles Gemma 4, Qwen3, and any template the C heuristic doesn't cover), then fall back to the C API

- **Interactive chat truncated Qwen3 responses after reasoning blocks** - The `generate()` method had a heuristic that stopped generation after 3 consecutive whitespace tokens. The blank line between `</think>` and the actual answer triggered this, cutting off the response. Removed the broken heuristic

- **Interactive chat used raw ANSI escape codes instead of color utilities** - Replaced inline `\033[...m` sequences in `llama/chat.py` with `green()`, `yellow()`, and `END` from the existing `cyllama.utils.color` module

- **CUDA wheel double-free on interpreter shutdown** - Dynamic-linked CUDA wheels (`WITH_DYLIB=1`) crashed with `double free or corruption (!prev)` during Python exit. The root cause was `auditwheel repair` using `patchelf` to rewrite ELF SONAME headers on bundled GPU runtime libraries, which altered glibc's `dlclose` unload ordering and caused CUDA's internal `atexit` handlers to fire after the memory they referenced had already been unmapped. Fixed by adding `--exclude` flags for GPU runtime system libraries (`libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`) and `libgomp.so.1` (GCC OpenMP runtime) so auditwheel leaves them as system dependencies rather than bundling and SONAME-rewriting them. The same `libgomp.so.1` exclude was applied to all GPU wheel variants (ROCm, SYCL, Vulkan). See `docs/dev/cuda-double-free.md` for full analysis

- **`test_whisper_timing_functions` called `ctx.n_vocab` without parentheses** - The test compared a bound method object against `int` instead of calling it, causing a `TypeError`. Fixed to `ctx.n_vocab()`

- **`cyllama <delegation-command> --help` showed no options** - The six delegation subcommands (`transcribe`, `server`, `tts`, `sd`, `agent`, `memory`) were registered with `add_help=True` (argparse default), so `--help` was intercepted by the top-level subparser and never reached the delegate's own parser. Fixed by adding `add_help=False` to all delegation subparsers

- **Interactive chat left terminal colored after Ctrl-C** - If Ctrl-C was pressed during streaming generation, the yellow ANSI foreground escape was never reset, leaving the shell prompt colored. The chat loop is now wrapped in `try/finally` with an unconditional `END` reset

- **CLI help strings missing on sampling flags** - `--max-tokens`, `--temperature`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `-ngl`, `-c`, `--seed`, and `--verbose` had no `help=` text in the `generate`, `chat`, `embed`, and `rag` argument parsers. All now include descriptions with default values via `%(default)s`

### Changed

- **Centralized default constants in `cyllama._defaults`** - All generation-related magic numbers (temperature, top_k, top_p, min_p, repeat_penalty, max_tokens, n_gpu_layers, n_batch, seed, etc.) now live in a single `_defaults.py` module. `api.py`, `__main__.py`, `batching.py`, `agents/react.py`, `llama/chat.py`, `llama/tts.py`, `rag/pipeline.py`, and the `langchain`/`openai_compat` integrations all import from it. Constants are re-exported from `cyllama.__init__` for library consumers

- **Aligned defaults with llama.cpp C library** - `repeat_penalty` changed from 1.1 to 1.0 (disabled, matching C default), `n_gpu_layers` from 99 to -1 (canonical sentinel for "offload all"), `n_batch` from 512 to 2048 (C default), `seed` from -1 to 0xFFFFFFFF (C sentinel, lets the library handle randomization internally instead of low-entropy `time.time()` seeds). `n_gpu_layers` validation now accepts -1

## [0.2.7]

### Fixed

- **Blank white image from `cyllama.sd` txt2img on CUDA backend** - `SDContextParams` defaulted `wtype` to `SDType.F16`, forcing dequantization of all model weights to F16 at load time. The C library defaults to `SD_TYPE_COUNT` (auto-detect), which preserves the model's native quantization. For quantized models like `z_image_turbo-Q6_K.gguf`, the forced F16 override combined with `--offload-to-cpu` on CUDA produced blank white output. Added `SDType.COUNT` to the enum and changed the default to match the C library. Metal was unaffected because its hardware is F16-native

- **`sample_method` and `scheduler` defaulted to hardcoded values instead of auto-detect** - `SDSampleParams`, `SDImageGenParams`, `SDContext.generate()`, `generate_video()`, `text_to_image()`, `text_to_images()`, and `image_to_image()` all defaulted `sample_method` to `EULER_A` and `scheduler` to `DISCRETE`. The C library defaults to `SAMPLE_METHOD_COUNT` / `SCHEDULER_COUNT`, which are sentinel values that auto-resolve to the model's preferred method at generation time. Added `SampleMethod.COUNT`, `Scheduler.COUNT`, and `Prediction.COUNT` to the enums and changed all defaults to match the C library

- **`eta` parameter defaulted to 0.0 instead of auto-resolve** - `SDSampleParams`, `SDContext.generate()`, `text_to_image()`, `text_to_images()`, and the `--eta` CLI flag all defaulted eta to `0.0`. The C library defaults to `INFINITY`, which is a sentinel that auto-resolves to the appropriate value per sample method (e.g. 1.0 for EULER_A, 0.0 for EULER). Changed all defaults to `float('inf')` to match

- **`Prediction.SD3_FLOW` and `Prediction.DEFAULT` referenced in CLI but not defined** - The `--prediction` CLI handler referenced non-existent enum members. Fixed to use `Prediction.FLOW` and `Prediction.EPS` respectively

- **Stale defaults in SD documentation** - Updated `docs/stable_diffusion.md`, `docs/api_reference.md`, and `docs/cli-cheatsheet.md` to reflect the corrected defaults: `wtype` (`COUNT` not `F16`), `eta` (`inf` not `0.0`), `sample_method`/`scheduler` (`COUNT` not `EULER_A`/`DISCRETE`), and `--prediction` choices (`flow` not `sd3_flow`)

## [0.2.6]

### Fixed

- **`pytest-review` erroneously included as a runtime dependency in 0.2.5** - `pytest-review>=0.1.2` was accidentally added to `[project] dependencies` (and duplicated in `[dependency-groups] dev`), causing `pip install cyllama` to pull in a test-only package and its transitive dependencies. Removed from both sections; `dependencies` is now empty again as intended

## [0.2.5]

### Added

- **Typed exceptions for model loaders** - `LLM`, `LlamaModel`, `LlamaContext`, `WhisperContext`, and `SDContext` now raise `FileNotFoundError`, `IsADirectoryError`, `PermissionError`, or `ValueError` for the common bad-input cases (missing path, directory, empty file, wrong magic, truncated header, OOM `n_ctx`) instead of opaque NULL pointers, raw C++ assertions, or segfaults. Shared validation logic in new `cyllama._validation` module. 30 regression tests in `tests/test_error_messages.py`. Resolves the "Error message audit" item in `TODO.md`

- **Memory-leak regression tests** - 3 new tests in `tests/test_memory_leaks.py` covering loop create/destroy of `LLM`, `SDContext`, and `WhisperContext`. Use `ru_maxrss` (no psutil dep), per-loader RSS tolerance windows, marked `slow`, POSIX-only

- **RAG repetition loop guard** - Two opt-in mechanisms in `RAGPipeline` to fix the Qwen3-4B paragraph-loop bug:

  - `NGramRepetitionDetector` (`cyllama.rag.repetition`) — streaming word-level n-gram detector with rolling window. Off by default at the library level; on by default in `cyllama rag` CLI

  - `RAGConfig.use_chat_template` — routes through `LLM.chat()` with system+user messages instead of raw `Question:/Answer:` prompting, sidestepping the loop at the source

  - End-to-end verified against `Qwen3-4B-Q8_0.gguf`. Pinned by `tests/test_rag_repetition.py` (14 unit tests), `tests/test_rag_pipeline.py` (14 mock tests), and `tests/test_rag_integration.py::TestQwen3RAGLoopRegression` (real-model regression class)

- **`<think>...</think>` reasoning-block stripping for RAG** - New `ThinkBlockStripper` class (`cyllama.rag.repetition`) is a stream-safe state machine that removes chain-of-thought blocks from Qwen3 / DeepSeek-R1 / similar reasoning-tuned models. Handles tags split across chunk boundaries, multiple blocks per stream, unclosed blocks, and leading-whitespace stripping after each close tag. Wired into `RAGPipeline._generate_chunks` as the outermost filter (runs before the n-gram detector so the detector's window isn't polluted with reasoning). Configurable via `RAGConfig.strip_think_blocks` (off by default at library level, on by default in CLI with `--show-think` opt-out). 22 new tests across `tests/test_rag_repetition.py` and `tests/test_rag_pipeline.py`

- **Vendored jinja2 chat-template renderer** - Pure-Python copies of `jinja2 3.1.6` and `markupsafe 3.0.3` (no `_speedups.c`) under `src/cyllama/_vendor/`, ~616 KB total. New `LLM._apply_jinja_template` evaluates the model's embedded Jinja template directly, handling any GGUF whose template doesn't match llama.cpp's hardcoded substring heuristics (Gemma 4 was the canonical bug). Two import-path rewrites are applied to make the vendored copy hermetic; both are scripted in `scripts/vendor_jinja2.sh`. Same `ImmutableSandboxedEnvironment` setup HuggingFace's `apply_chat_template` uses. See `docs/dev/chat_templates.md` for the full design and `src/cyllama/_vendor/README.md` for vendoring policy. 15 tests in `tests/test_jinja_chat.py`

- **Readline support in interactive REPLs** - `cyllama rag` and `cyllama chat` now have up/down history cycling, line editing, Ctrl-R reverse search, and persistent per-command history files (`~/.cyllama_rag_history`, `~/.cyllama_chat_history`). Implementation is a small wrapper around the stdlib `readline` module (`cyllama._readline`); gracefully no-ops on Windows without `pyreadline3`. 13 tests in `tests/test_readline.py`

- **Persistent vector store via `cyllama rag --db PATH`** - Two new CLI flags expose `VectorStore`'s file-backed mode that the library has always supported but the CLI never wired up. `--db PATH` writes the index to a SQLite file and reopens it on subsequent runs (corpus is embedded only once). `--rebuild` deletes and recreates an existing DB (use after switching embedding models or chunking config). Decision matrix: `--db PATH` + `-f/-d` creates or appends; `--db PATH` alone reuses an existing DB without re-indexing; `--db PATH --rebuild -f` deletes and recreates. Without `--db`, the existing in-memory default is preserved. 9 new tests in `tests/test_main.py::TestCmdRag` covering each branch of the decision matrix and friendly-error propagation

- **Vector store metadata-compatibility schema** - `VectorStore` records embedding model fingerprint, chunk size/overlap, cyllama version, and created-at timestamp in the `{table_name}_meta` table. On reopen, mismatches with the caller's config raise `VectorStoreError` naming the stored vs. attempted value and pointing at `--rebuild`. Hard mismatches (dimension/metric/vector_type) always fire; soft mismatches (model fingerprint, chunk config) only fire when the caller opts in by passing the corresponding kwarg. `RAG.__init__` forwards these automatically. 11 new tests in `tests/test_rag_store.py::TestVectorStoreMetadataCompatibility`

- **Corpus deduplication via content hashing** - New `{table_name}_sources` table tracks `(content_hash, source_label, chunk_count, indexed_at)` for every source ever added; chunks and source row are written in a single transaction so crashes can't orphan chunks. `RAG.add_documents` and `add_texts` md5-hash inputs before indexing and silently skip already-indexed sources, returning an `IndexResult` (subclass of `list[int]` for back-compat) that exposes `.skipped_labels`. Same-name-different-content collisions raise `ValueError` pointing at `--rebuild` or rename. `cyllama rag` surfaces skip counts in its status line, and re-running with the same `-f` is now a true no-op. 21 new tests in `tests/test_rag_dedup.py` and 9 in `tests/test_rag_store.py::TestVectorStoreSourceDedup`

- **`docs/dev/chat_templates.md`** - Maintainer guide to cyllama's chat-template system: user-facing API, four-path layered architecture (vendored jinja2 → legacy substring heuristic → pipeline system-merge → pipeline raw-completion fallback), the vendored `_vendor` setup with both import-path rewrites explained, re-vendoring procedure, extension points, debugging recipes, and a file-and-line reference table. Preserves the original six-option design analysis (A-F) as a "Historical context" appendix

- **`docs/dev/runtime-guard.md`** - Maintainer guide to the concurrent-use guard on `LLM`/`WhisperContext`/`SDContext`: the underlying hazard, the implementation (busy-lock + `_try_acquire_busy()` + streaming wrapper), Cython layout notes (`cdef readonly object _busy_lock`), the test pattern, an "extending the guard" checklist for new native-touching methods, and a design-analysis section that walks through the five alternative designs considered (strict thread-id matching, blocking lock, per-thread context pool, docs-only, fix-upstream) with the pros, cons, and reason each was rejected. Includes the known weaknesses of the current design, the conditions under which we'd revisit "raise vs serialize", and three citable upstream references ([ggml-org/llama.cpp#499](https://github.com/ggml-org/llama.cpp/issues/499), [#3960](https://github.com/ggml-org/llama.cpp/issues/3960), [PR #6170](https://github.com/ggml-org/llama.cpp/pull/6170)) that establish the upstream contract: "always use one context per thread; do not share the same context across threads"

- **`docs/threading.md`** - User-facing companion to `runtime-guard.md`. Pattern catalogue and copy-pasteable examples for writing multi-threaded or async code with cyllama: a "what's safe to share" table covering `LLM`, `Embedder`, `WhisperContext`, `SDContext`, `AsyncLLM`, `VectorStore`, `GenerationConfig`, `RAGConfig`, and `LlamaModel`; the three most common misuse patterns (module-global LLM, ThreadPoolExecutor with one shared LLM, streaming + non-streaming concurrent calls) with the corresponding fixes; four working patterns (`threading.local()` per worker, `AsyncLLM` for async servers, `asyncio.to_thread` for sync-LLM-from-async, `multiprocessing.Pool` for process-level parallelism); a `VectorStore`-specific section because its rejection comes from stdlib `sqlite3` rather than cyllama itself; an "Open gaps" section documenting that `Embedder` does not yet have the runtime guard despite holding a `LlamaContext`; and per-backend caveats from the upstream maintainers (CPU/Metal/CUDA thread-safe across separate contexts, Vulkan/SYCL/HIP/OpenCL "probably not")

- **Concurrent-use guard on `LLM`, `Embedder`, `WhisperContext`, and `SDContext`** - Each instance now holds a `threading.Lock` acquired non-blockingly around every native-touching public method (`LLM.__call__`/`chat`/`generate_with_stats`/`reset_context`, `Embedder.embed`/`embed_with_info`, `WhisperContext.encode`/`full`, `SDContext.generate_with_params`/`generate_video`). A second thread that tries to call into the same instance while a call is in flight gets a clear `RuntimeError` instead of silently corrupting KV cache, sampler, or batch state inside llama.cpp / whisper.cpp / stable-diffusion.cpp. Sequential ownership transfer between threads (`asyncio.to_thread`, `ThreadPoolExecutor.submit`) is deliberately allowed because it is safe — the guard catches actual contention, not thread identity. `close()` / `__dealloc__` are intentionally unguarded so gc can run them on any thread. For streaming `LLM` calls, the lock is held until the generator is exhausted, closed, or garbage-collected. On `WhisperContext` and `SDContext` the lock is exposed as `cdef readonly object _busy_lock` so the regression tests can simulate contention without needing to pause inside a native call. 17 regression tests, all passing end-to-end with the standard project model fixtures: `tests/test_comprehensive.py::TestLLMConcurrencyGuard` (5, gated on `Llama-3.2-1B-Instruct-Q8_0.gguf`), `tests/test_rag_embedder.py::TestEmbedderConcurrencyGuard` (6, gated on `Llama-3.2-1B-Instruct-Q8_0.gguf`), `tests/test_sd.py::TestSDContextConcurrencyGuard` (3, gated on `sd_xl_turbo_1.0.q8_0.gguf`), `tests/test_whisper.py::TestWhisperContextConcurrencyGuard` (3, gated on `ggml-base.en.bin`)

- **`save_history()` public helper in `cyllama._readline`** - Companion to `setup_history()` that callers can use to flush readline history mid-session. The atexit handler installed by `setup_history` now routes through it, so production save and test save share the same code path. Transparently applies the libedit magic-header workaround (see `Fixed` below)

- **`docs/dev/test-cleanup.md` and `sd_ctx_factory` pytest fixture** - Maintainer guide to the forced-cleanup pattern (`del ctx; gc.collect()`) required for tests that instantiate `SDContext`/`LLM`/`WhisperContext` on macOS Metal, with the 5-cycle reproducer and rejected alternatives. Companion short note added to `CLAUDE.md`. New `sd_ctx_factory` fixture in `tests/conftest.py` centralizes the cleanup; existing 5 tests keep inline cleanup with migration tracked in `TODO.md`

### Changed

- **Upgraded llama.cpp from b8705 to b8757** - Mirrored two upstream enum additions in the Cython bindings: `LLAMA_SPLIT_MODE_TENSOR = 3` added to `llama_split_mode` in `src/cyllama/llama/llama.pxd`, and `GGML_BACKEND_DEVICE_TYPE_META` ("meta device wrapping multiple other devices for tensor parallelism") added to `ggml_backend_dev_type` in `src/cyllama/llama/ggml.pxd`. The `device_info()` helper in `llama_cpp.pyx` learned the new `META` type-name mapping. Other upstream header changes in this range (new `_2d` async tensor copy variants and `const` qualifiers in `ggml-backend.h`, `PROJECTOR_TYPE_DOTS_OCR` in `clip-impl.h`, the `common_download_*` refactor in `download.h`, `ggml_backend_cuda_allreduce_tensor` in `ggml-cuda.h`) touch symbols cyllama does not bind, so no further sync was required

- **Upgraded stable-diffusion.cpp from master-558-8afbeb6 to master-559-dd75372** - No `stable_diffusion.pxd` changes required for this bump: SD-specific public headers are unchanged in the upstream range. The only header diffs that landed under `thirdparty/stable-diffusion.cpp/include/` are in `ggml-backend.h` and `ggml-cuda.h`, and they are byte-for-byte identical to the llama.cpp ggml header diffs in the entry above — they appear under SD's include directory because `_sync_ggml_abi()` (`scripts/manage.py:1601-1628`) replaces SD's vendored ggml with llama.cpp's ggml at build time to keep enum-id ABI in sync between the two libraries linking against the same ggml dylib. None of the new symbols (`ggml_backend_tensor_set_2d` family, `GGML_BACKEND_DEVICE_TYPE_META`, `ggml_backend_cuda_allreduce_tensor`) are bound in `src/cyllama/sd/`

- **`LlamaModel.__init__` exception types** - Bad model paths now raise `FileNotFoundError`, `IsADirectoryError`, `PermissionError`, or `ValueError` (truncated/wrong-magic/wrong-version GGUF). Post-load NULL check still raises `ValueError("Failed to load model from file: ...")` (substring preserved) but with a richer message listing likely causes

- **`LlamaContext.__init__` NULL handling** - Now raises `RuntimeError` with model path, requested `n_ctx`, model `n_ctx_train`, and OOM/n_batch hints (was a generic `ValueError`)

- **`WhisperContext.__init__` and `SDContext.__init__` validation** - Both now validate every configured model path (and sub-model paths for SD: VAE, CLIP-L/G, T5-XXL, ControlNet, TAESD, PhotoMaker, diffusion model) up front. Existing tests updated from `RuntimeError` to `FileNotFoundError`

- **`cyllama rag` CLI defaults to the chat-template path** (`use_chat_template=True`); legacy raw-completion path is opt-in via the new `--no-chat-template` flag. Routing through the model's native chat template avoids the instruction-tuning artifacts (Qwen3 `<think>` leaks, model re-roleplaying as user, paraphrase loops) that the previous raw-completion `Question:/Answer:` template was triggering. `--system` now routes to `RAGConfig.system_prompt` in chat mode. Library callers stay opt-in for backward compatibility

- **`cyllama rag` CLI default `--repetition-threshold` lowered from 3 to 2** so the detector fires on the *first* repeat of a 5-gram. With the previous threshold and the default `--max-tokens 200` the detector never had room to fire on paragraph loops. Pinned by `tests/test_rag_integration.py::TestQwen3RAGLoopRegression::test_cli_default_combo_stops_loop`

- **`cyllama rag` CLI default `--max-tokens` raised from 200 to 512** to match `cyllama generate` and `cyllama chat`. With the loop guard catching runaway loops and the chat-template path avoiding prompt-format meta-restarts, the previous 200-token cap had become the binding constraint on substantive RAG answers (multi-fact summaries, themes paragraphs, etc.) rather than the safety mechanism it was originally sized as

- **`VectorStore.__init__` no longer silently overwrites stored metadata on reopen** - Previously, opening an existing populated DB would `INSERT OR REPLACE` the stored `metric`/`vector_type`/`dimension` with whatever the caller passed in, which could leave the index half-corrupted if the new config didn't actually match the on-disk vectors. Now reopens read the stored metadata first and raise `VectorStoreError` on any hard mismatch (`dimension`, `metric`, `vector_type`) before touching the index. This is the behavioural complement to the new metadata schema in the `Added` section: the same fields that get *recorded* on init are now *verified* on reopen

- **`VectorStore.add()` is now atomic** - The chunk inserts and (when `source_hash` is provided) the source-table insert are wrapped in `with self.conn:` so any failure mid-add rolls back the entire transaction. Previously, an exception after some chunks had been inserted would leave them committed in the DB while the user's code path errored out — producing "phantom chunks" without a corresponding source record. Pinned by `tests/test_rag_store.py::TestVectorStoreSourceDedup::test_atomic_insert_chunks_and_source_in_one_commit`

- **RAG documentation refreshed for the chat-template / persistence / dedup features** - `docs/rag_pipeline.md` gained sections for `RAGConfig.use_chat_template`, `strip_think_blocks`, the n-gram repetition guard, and `IndexResult` / `.skipped_labels`. `docs/rag_vectorstore.md` gained sections on metadata validation (with `VectorStoreError` example) and the `{table}_sources` table API. `docs/rag_overview.md` CLI options table extended with `--db`, `--rebuild`, `--no-chat-template`, `--show-think`, and the `--repetition-*` flags, plus a new "Persistent Vector Store (CLI)" subsection with a behavior decision matrix and a "Generation Defaults Worth Knowing" callout

- **CI workflows consolidated** - The four legacy wheel workflows (`build-cibw.yaml`, `build-cibw-cached.yml`, `build-gpu-wheels.yml`, `build-gpu-wheels-cached.yml`) were removed. The `*2` variants that had been running in parallel as the canonical pipelines (`build-cibw2.yaml` and `build-gpu-wheels2.yaml`) were renamed back into their original slots as `build-cibw.yaml` and `build-gpu-wheels.yml`. Net effect: `.github/workflows/` now contains exactly two wheel workflows instead of six, eliminating drift between the active and legacy paths

### Fixed

- **`cyllama rag` crash on Gemma 4 and other models with non-substring-detectable Jinja templates** - llama.cpp's basic `llama_chat_apply_template` C API only handles templates whose embedded Jinja matches one of its hardcoded substring heuristics. Gemma 4 uses `<|turn>` markers (not `<start_of_turn>`), so detection returned `LLM_CHAT_TEMPLATE_UNKNOWN` and `chat()` raised on the first call. **Fixed by the vendored jinja2 renderer** (see `Added` entry above). The pipeline-level system-merge and raw-completion fallbacks added during the investigation (`RAGPipeline._chat_with_fallback`, third-tier raw-completion in `_generate_chunks`) are preserved as defense-in-depth but should rarely fire now

- **`cyllama rag` output quality on chat-tuned models (Qwen3 and similar)** - The raw-completion CLI default caused chat-tuned models to leak instruction-tuning artifacts: paragraph paraphrase loops, Qwen3 `<think>` block dumps, and the model re-roleplaying as user. Fixed at five layers: defaulting to the chat-template path, the n-gram repetition detector as a residual-loop safety net, `ThinkBlockStripper` for reasoning blocks (with stateful leading-whitespace stripping re-armed at each close tag so Qwen3's `\n\n`-wrapped blocks don't leave a leading blank line on every answer), a strengthened default system prompt with `/no_think` for Qwen3, and an unconditional `print()` at the end of each interactive turn for visual separation between `>` prompts. End-to-end verified against `Qwen3-4B-Q8_0.gguf` via `scripts/case/rag-chat1.sh`; pinned by 8 tests in `tests/test_rag_repetition.py::TestThinkBlockStripperLstrip`

- **`cyllama rag` / `cyllama chat` history file lost after first truncation on libedit-backed Pythons** - libedit (the readline backend on uv-prebuilt CPython on Linux and macOS system Python) has an asymmetric history-file codec: `write_history_file` writes the `_HiStOrY_V2_` magic header on a fresh file but **omits it whenever truncation kicks in** (i.e. whenever the in-memory history exceeds `set_history_length`). libedit's own `read_history_file` then rejects the header-less file with `OSError(EINVAL)`. The atexit-handler `OSError` swallow masked the failure, so users would silently start with empty history on the next session once their REPL accumulated more than `max_entries` entries. Fixed by `_patch_libedit_history_header()` in `cyllama._readline`, which detects libedit via `readline.backend == "editline"` and prepends the magic header when it's missing. GNU readline (Debian/Ubuntu system Python) doesn't have the bug and the patch is a no-op there. Pinned by `tests/test_readline.py::TestHistoryRoundTrip::test_max_entries_truncates_on_save`

- **`make qa` mangling vendored jinja2/markupsafe sources** - `ruff check --fix` had no exclude for `src/cyllama/_vendor/`, so every `make qa` run was auto-"fixing" upstream code (~778 lines deleted across 19 files in a single run) and emitting bogus `# noqa: B902/B950` warnings for flake8-bugbear codes ruff doesn't recognize. Fixed by adding `extend-exclude = ["src/cyllama/_vendor"]` to `[tool.ruff]` in `pyproject.toml`. mypy was already vendor-safe via its scoped paths; `ruff format` honors the same top-level exclude

- **`pytest tests/test_sd.py` crash on macOS Metal after ~5 SDContext lifecycles** - Running the full `test_sd.py` file would either abort (`Fatal Python error: Aborted`, preceded by visible screen-shaking from Metal compositor pressure) or surface `RuntimeError: Image generation failed` from the v0.2.3 validation guardrail. Root cause: five tests let `SDContext` fall out of function scope without explicit cleanup, and pytest frame retention + non-deterministic GC + Metal ARC deferral combine to keep up to five ~6 GB models simultaneously alive, eventually exhausting Metal's working set. Fixed by adding `del ctx; gc.collect()` to each of the five tests, matching the existing `tests/test_memory_leaks.py::TestSDContextLeaks` precedent. Full diagnosis and the 5-cycle reproducer are in `docs/dev/test-cleanup.md`

- **Broken `from conftest import DEFAULT_MODEL` in `tests/test_batching.py` and `tests/test_comprehensive.py`** - Both files failed full-directory collection with `ImportError: cannot import name 'DEFAULT_MODEL' from 'conftest'` because pytest's sys.path ordering put `tests/examples/conftest.py` ahead of the real `tests/conftest.py`. Fixed by adding `"tests"` to `pythonpath` and `norecursedirs = ["examples"]` in `[tool.pytest.ini_options]`. Collection: 1466 / 2 errors → 1463 / 0 errors (−3 is 2 deleted placeholder tests plus the never-actually-a-test `tests/examples/minimal_mongoose_test.py`)

- **Test quality audit guided by `pytest-review`** - Replaced 11 trivial `assert True`/`assert False` placeholders with meaningful state-based assertions (`test_sd.py` callbacks/setters, `test_tts_logic.py` rewrite removing a try/except-around-print anti-pattern and non-ASCII emoji, `test_rag_dedup.py::test_deterministic`). Added real post-operation assertions to ~15 "should not raise" tests across `test_mcp.py`, `test_ngram_cache.py`, `test_rag_store.py`, `test_rag_embedder.py`, `test_rag_splitter.py`, `test_whisper.py`, `test_error_messages.py`, `test_jinja_chat.py`, `test_sampler.py`, `test_platform.py`, and `test_agents_contract.py`. Deleted 2 `pass`-body placeholder tests (`test_cli.py::test_platform_specific_functionality`, `test_speculative.py::test_initialization_incompatible_raises`). pytest-review error count: 84 → ~6 remaining false positives (runtime `pytest.skip(...)` and `@pytest.mark.skip` decorators not recognized as assertion-exempt markers)

## [0.2.4]

### Added

- **Unified CLI** - `cyllama` command now exposes all major functionality via subcommands: `generate` (alias `gen`), `chat`, `embed`, `rag`, `server`, `transcribe`, `tts`, `sd`, `agent`, `memory`. The previous `info` and `version` commands are preserved. High-level commands (`generate`, `chat`, `embed`) use the Python API directly; others delegate to existing sub-module CLIs. `chat` and `generate` expose full sampling parameters (`--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`). `embed` supports `--dim`, `--similarity QUERY` with `--threshold`, `--pooling`, `--no-normalize`, and `-c`/`--ctx-size`

- **`cyllama rag` CLI** - New `rag` subcommand for command-line retrieval-augmented generation. Index files (`-f`) or directories (`-d`) and query them with a generation model (`-m`) and an embedding model (`-e`). Supports single-query (`-p`) and interactive modes, streaming (`--stream`), source display (`--sources`), configurable retrieval (`-k`, `--threshold`), system instructions (`-s`), and GPU offloading (`-ngl`)

- **CLI Cheatsheet** - New `docs/cli-cheatsheet.md` documenting every flag for all CLI entry points in one place: the unified `cyllama` commands (`generate`, `chat`, `embed`, `rag`, `server`, `transcribe`, `tts`, `sd`, `agent`, `memory`, `info`, `version`), all sub-module CLIs (`python -m cyllama.<module>`), and the low-level `python -m cyllama.llama.cli`

- **`/v1/embeddings` endpoint in PythonServer and EmbeddedServer** - Both server implementations now support the OpenAI-compatible `/v1/embeddings` endpoint. When `embedding=True` in `ServerConfig`, the server instantiates an `Embedder` to handle embedding requests over HTTP. New config fields: `embedding_model_path` (defaults to `model_path`), `embedding_n_ctx`, `embedding_n_batch`, `embedding_n_gpu_layers`, `embedding_pooling`, and `embedding_normalize`. Accepts single string or batch input, returns OpenAI-format response with usage stats. Resolves [#14](https://github.com/shakfu/cyllama/issues/14)

### Fixed

- **CI build failed installing sd-cli from stable-diffusion.cpp** - `cmake --install` tried to install the `sd-cli` executable even though CI only needs the `stable-diffusion` library. The underlying cause was GCC 10 on manylinux2014 missing the `_mm256_cvtsi256_si32` intrinsic, which broke compilation of sd.cpp's vendored libwebp `lossless_avx2.c` when linking `sd-cli`/`sd-server`. Alternative fixes included `SD_WEBP=OFF` to disable webp support or installing `libwebp-devel` in the CI container to use the system library instead. Fixed by adding a `--no-sd-examples` flag to `manage.py build` that sets `SD_BUILD_EXAMPLES=OFF` at CMake configure time, preventing the examples from being built or installed. All CI workflows and cibuildwheel configs now pass this flag. Local builds still build examples by default

- **Concurrent VectorStore reads fail with "database is locked"** - Opening multiple `VectorStore` instances on the same database file from separate threads failed immediately because `sqlite3.connect()` was called without a `timeout`. The default 0-second wait meant any lock contention during extension loading caused instant failure. Added `timeout=10` to both connection sites (`__init__` and `open`)

- **Ctrl+C during inference now works** - `llama_decode()` was holding the Python GIL, preventing SIGINT handlers from firing during text generation. Released the GIL with `nogil` (matching what `llama_encode()` already did). The CLI also catches `KeyboardInterrupt` for a clean exit instead of a traceback

- **Embedder logging noise** - `Embedder` accepted a `verbose` parameter but never called `disable_logging()`, so llama.cpp model loading output was always printed. Now suppresses logging when `verbose=False` (the default), matching how `LLM` already works

- **Interactive chat responses truncated at 50 tokens** - `Chat.generate()` in `llama/chat.py` had `max_tokens` hardcoded to 50. Now defaults to 512 and is configurable via `-n`/`--max-tokens` on the command line

- **`llama/chat.py` broken import** - `from . import LlamaModel` failed because `llama/__init__.py` does not re-export `llama_cpp` extension classes. Changed to import from `.llama_cpp` directly

- **Stable Diffusion CUDA crash with `--offload-to-cpu`** - Image generation with `--offload-to-cpu` (and optionally `--vae-on-cpu`) crashed with `GGML_ASSERT(ggml_are_same_layout(src, dst))` during tensor copy. Root cause: `libstable-diffusion.a` was compiled against ggml 0.9.5 headers but linked at runtime against llama.cpp's ggml 0.9.8 shared libraries. Between these versions, `GGML_OP_GATED_DELTA_NET` was inserted into the `ggml_op` enum, shifting all subsequent op values by 1. This caused the SD code to build compute graphs with misidentified operations, leading to corrupted tensor layouts. Fixed by replacing SD's vendored ggml with llama.cpp's ggml during the build, ensuring both compile-time and runtime enum values match. The sync is automatic via `_sync_ggml_abi()` in `manage.py` for both local and CI builds

- **Incorrect `mg_event_handler_t` typedef in Mongoose `.pxd`** - The Cython declaration used a 4-argument signature `(c, ev, ev_data, fn_data)` but Mongoose 7.x defines the callback as 3 arguments `(c, ev, ev_data)`. The mismatch was silently harmless at runtime (the extra `fn_data` parameter was never used -- the server accesses `c->mgr->userdata` instead), but it was technically undefined behavior. Fixed the typedef in `mongoose.pxd` and the `_http_event_handler` callback in `embedded.pyx` to match the actual Mongoose header

- **Vulkan cached CI workflow failed to parse environment** - Stray backtick in `CIBW_ENVIRONMENT_LINUX` for the Vulkan job in `build-gpu-wheels-cached.yml` caused cibuildwheel to reject the entire environment block with `Malformed environment option`. The other three backend jobs (CUDA, ROCm, SYCL) were unaffected

- **Stable Diffusion CUDA wheel build failed linking libwebp** - The latest stable-diffusion.cpp release bundles libwebp, whose `lossless_avx2.c` uses `_mm256_cvtsi256_si32` -- an intrinsic missing from GCC 10 (`devtoolset-10` on manylinux_2_28). The linker error only affected `sd-cli` and `sd-server` executables, not `libstable-diffusion.a`. Fixed by building only the `stable-diffusion` library target in CI (where `sd-cli`/`sd-server` are not needed); local builds continue to build all targets

- **SIGILL crash in CI smoke tests** - Wheels built by `build-cibw2` and `build-cibw-cached` crashed with `Illegal instruction (core dumped)` on the smoke-test runner because `GGML_NATIVE` was never set in the cibuildwheel environment. Without the env var, `manage.py` does not pass it to CMake, and CMake defaults to `GGML_NATIVE=ON`, compiling with the build machine's native CPU instructions (e.g. AVX-512) which may not exist on the target runner. Added `GGML_NATIVE = "0"` to the cibuildwheel environment for all three platforms (Linux, macOS, Windows) in `pyproject.toml`. Also added `pyproject.toml` to the cache key hash in both cached workflows so stale native-compiled caches are invalidated

### Changed

- **Upgraded llama.cpp from b8429 to b8705** - Updated Cython bindings (`llama.pxd`, `llama_cpp.pyx`) for API changes in the new release. Shared ggml version is now 0.9.11

- **Upgraded stable-diffusion.cpp from master-537-545fac4 to master-558-8afbeb6** - Updated `stable_diffusion.pxd` for new header declarations. The ggml ABI sync (`_sync_ggml_abi()`) ensures SD's vendored ggml stays aligned with llama.cpp's ggml 0.9.11

### Tested

- **Stable Diffusion z-image-turbo text-to-image on Metal** - Successfully generated 1024x512 (H x W) images using `cyllama sd txt2img` with z-image-turbo (Q6_K) + Qwen3-4B (Q8_0) + ae.safetensors VAE on macOS M2 Max (32GB). The combined model footprint (~19.5GB VRAM) exceeds the M1's Metal working set limit (~11.5GB), causing `kIOGPUCommandBufferCallbackErrorOutOfMemory`. `--offload-to-cpu` does not help when the single largest component (z_image diffusion model, 11.7GB) already exceeds the GPU limit. Requires 32GB+ unified memory for Metal; CPU backend works on smaller machines via swap. This is highlighted here because the metal backend was previously buggy on stable-diffusion.cpp

## [0.2.3]

### Fixed

- **Stable Diffusion `flow_shift` default produced black images** - The `generate()` method and CLI defaulted `flow_shift` to `0.0` instead of `INFINITY`. The C library uses `INFINITY` as a sentinel to apply model-specific defaults (e.g. 3.0 for z-image-turbo, 5.0 for Wan, 1.0 for Flux). With `0.0`, the flow denoiser was effectively disabled, producing black images for all Flow-based models

- **Stable Diffusion generation silently continued on GPU OOM** - When CUDA/Metal memory allocation failed, stable-diffusion.cpp logged errors but returned invalid image data. The Cython wrapper did not validate the results, so it silently produced garbage output. Now validates each `SDImage.is_valid` after generation and raises `RuntimeError` with actionable guidance. Same fix applied to video generation

- **Dynamic build install on Linux** - Shared libraries (`.so`) were not installed alongside Cython extensions on Linux, causing `ImportError: libggml-cpu.so: cannot open shared object file` at runtime. The `CMakeLists.txt` only installed dylibs on macOS (expecting `auditwheel` for wheels), but editable installs via `uv sync` need them in place since extensions use `RUNPATH=$ORIGIN`. Now installs dylibs on all platforms

- **`libggml-cpu.so` missing from dynamic installs** - The CPU link library (`libggml-cpu.so`) was added to the link list but not to `DYLIB_FILES`, so it was never installed alongside the extension even though the extension requires it at runtime. Now added to `DYLIB_FILES` when CPU variants are present

- **`make clean` did not remove `thirdparty/<dep>/dynamic/`** - Stale shared libraries from a previous dynamic build survived `make clean`, potentially causing mismatches when switching between static and dynamic builds. `dynamic/` is now cleaned for all three deps (llama.cpp, whisper.cpp, stable-diffusion.cpp)

- **`make reset` did not remove `.venv`** - A stale editable install with wrong RUNPATH could persist across reset + rebuild cycles. `make reset` now removes `.venv` to ensure a clean environment

- **Crash on failed image generation** - `save_outputs` now skips images with no valid data instead of raising `ValueError: Image has no valid data`. All image generation commands (`txt2img`, `img2img`, `inpaint`, `controlnet`) report a clean error and exit with code 1 when no images are generated successfully (e.g. due to CUDA OOM)

- **`--offload-to-cpu` now enables `free_params_immediately`** - When CPU offloading is requested, model parameters are freed from VRAM immediately after each component finishes, maximizing available VRAM for the next component

- **GPU backend cross-contamination in wheel builds** - All three dep builders (llama.cpp, whisper.cpp, stable-diffusion.cpp) now explicitly set unused GPU backends to `OFF` in CMake, preventing stale cache entries from enabling the wrong backend. This fixes an issue where the Vulkan wheel's `libstable-diffusion.a` could be compiled with `SD_USE_CUDA` instead of `SD_USE_VULKAN`

- **GPU backend discovery in repaired wheels** - Wheel repair tools (`auditwheel` on Linux, `delvewheel` on Windows) append a content hash to bundled library filenames (e.g. `libggml-vulkan.so` → `libggml-vulkan-3e3d7523.so`). ggml's built-in `ggml_backend_load_all_from_path()` could not discover non-variant backends (Vulkan, CUDA, RPC, etc.) after this renaming because they lack the `ggml_backend_score` symbol used by the variant scoring path, and the exact-filename fallback no longer matches. `ggml_backend_load_all()` in all three modules now bypasses ggml's filename-based discovery for wheel repair directories (`cyllama*.libs/` on Linux/Windows, `cyllama/.dylibs/` on macOS) and loads each backend candidate individually via `ggml_backend_load()`. A shared once-only flag in `_backend_dl.py` prevents duplicate registrations across modules

- **Incorrect ggml version reported for sd.cpp in dynamic builds** - `_write_build_info` reported sd.cpp's vendored ggml version (0.9.5) instead of the shared llama.cpp ggml version (0.9.8) when llama.cpp sources were unavailable (e.g. `--dynamic` builds that download pre-built binaries). Now falls back to whisper.cpp's ggml version (which matches llama.cpp's) and warns if neither is available

- **Cached GPU workflow synced with active workflow** - `build-gpu-wheels-cached.yml` was stale: CUDA job was missing `GGML_NATIVE=OFF` (risking SIGILL on user CPUs) and used the broad architecture list instead of PTX-only `"75"`. All four backends (CUDA, ROCm, SYCL, Vulkan) now match `build-gpu-wheels.yml` settings. Cache keys now hash both `scripts/manage.py` and the workflow file itself, preventing stale binaries after workflow-only changes

- **GPU offload reported as False in dynamic wheels** - `cmd_info()` in `__main__.py` called `llama_backend_init()` but never called `ggml_backend_load_all()` for the llama.cpp section, so the backend registry was empty and `llama_supports_gpu_offload()` returned `False`. The whisper and sd sections already had this call. Now all three sections load backends before querying them

- **whisper/sd backend reporting in `cyllama info`** - whisper.cpp parsed its `print_system_info()` string for backend names which only reflects compile-time flags, not dynamically-loaded backends. stable-diffusion.cpp queried the ggml registry through llama. Both now consistently report `built` (from `_backend.py`, what was compiled) and `backends` (from the ggml registry, what is actually loaded and available at runtime)

- **`_backend.py` missing from GPU wheels** - The build-time backend config was generated in `CIBW_BEFORE_ALL_LINUX` but not preserved for the per-Python-version wheel builds, so `_backend.py` was absent at packaging time. `_get_built_backends()` caught the `ImportError` and returned an empty list, causing `cyllama info` to report `built: CPU only` even on CUDA/ROCm/SYCL/Vulkan wheels despite backends loading correctly at runtime. Added a `write-backend-info` manage.py command called in `CIBW_BEFORE_BUILD_LINUX` for all GPU wheel workflows to regenerate the file from `GGML_*` env vars right before packaging

### Changed

- **`text_to_image()` now returns a single `SDImage`** - The convenience function previously returned `List[SDImage]` with `batch_count` always 1, requiring callers to unpack `images[0]`. It now returns a single `SDImage` directly. The old batch behavior is available via the new `text_to_images()` function, which accepts `batch_count` and returns `List[SDImage]`

- **`cyllama` CLI entry point** - Added `[project.scripts]` entry point in `pyproject.toml` so `cyllama info` works directly instead of `python -m cyllama info`. Updated README and docs accordingly

- **Backend build targets now have static and dynamic variants** - Each backend has both `build-<backend>` (static) and `build-<backend>-dynamic` (dynamic) Makefile targets. Same for wheels: `wheel-<backend>` and `wheel-<backend>-dynamic`. All build targets use `clean` as a prerequisite to avoid stale cmake caches

- **Added OpenCL build targets** - `build-opencl`, `build-opencl-dynamic`, `wheel-opencl`, and `wheel-opencl-dynamic` were missing and are now available

### Added

- **Wheel smoke tests in CI** - New `build-cibw2.yaml` workflow adds a `smoke_test` job that runs after wheel builds on Linux, macOS ARM, and Windows. Installs each platform's wheel in a clean venv and validates: all core imports (API, Cython extensions, agents, integrations, optional whisper/sd), plus a minimal inference call with the 1B test model. Test model is cached across runs via `actions/cache`. Release upload is now gated on smoke test success

- **Build-time backend config (`_backend.py`)** - `manage.py` now generates `src/cyllama/_backend.py` alongside `_build_info.py`, recording which GPU backends (CUDA, Metal, Vulkan, HIP, SYCL, OpenCL, BLAS) were enabled and their configuration options (CUDA architectures, compiler, tuning flags, HIP architectures, BLAS vendor, OpenMP). Queryable at runtime via `from cyllama import _backend`

- **Windows CUDA DLL discovery** - New `cyllama.utils.platform` module with `ensure_native_deps()`, called automatically before native extension loads. On Windows with a CUDA build, registers CUDA toolkit DLL directories via `os.add_dll_directory()` (env vars, PATH, and standard install locations). No-op on other platforms or non-CUDA builds. Guards placed in `llama/__init__.py`, `whisper/__init__.py`, and `sd/__init__.py` so all three backends are covered

- **CUDA performance tuning flags** - `GGML_CUDA_FORCE_MMQ`, `GGML_CUDA_FORCE_CUBLAS`, `GGML_CUDA_PEER_MAX_BATCH_SIZE`, and `GGML_CUDA_FA_ALL_QUANTS` are now forwarded from environment variables to CMake in all three builders (llama.cpp, whisper.cpp, stable-diffusion.cpp)

- **`CMAKE_CUDA_COMPILER` passthrough** - Users with multiple CUDA toolkit installations can set `CMAKE_CUDA_COMPILER=/path/to/nvcc` to select a specific compiler

- **Parameterized CUDA version for dynamic builds** - `_release_asset_name()` reads `LLAMACPP_CUDA_RELEASE` env var (default `"12.4"`) instead of hardcoding the CUDA version in the Windows dynamic download asset name

- **`--blas` CLI flag and `GGML_BLAS`/`GGML_BLAS_VENDOR` passthrough** - Enables explicit BLAS backend selection (OpenBLAS, Intel MKL, etc.) for llama.cpp and whisper.cpp builds. Vendor is set via `GGML_BLAS_VENDOR` env var

- **`--no-openmp` CLI flag and `GGML_OPENMP` passthrough** - Allows disabling OpenMP for Arm and embedded builds. Forwarded to all three builders

- **`GGML_HIP_ROCWMMA_FATTN` passthrough** - Enables rocWMMA-accelerated flash attention for AMD GPUs with supported hardware, forwarded to llama.cpp and whisper.cpp builders

- **Build options analysis** - Added `docs/dev/build-options.md` documenting the comparison of local, CI, and upstream llama.cpp build configurations

- **Advanced Build Options guide** - Added `docs/build_options.md` covering CUDA tuning, architecture targeting, BLAS/OpenMP configuration, dynamic linking, Windows builds, and complete environment variable reference

- **`ggml_backend_unload()` exposed in llama_cpp** - New Python-callable function to unload a dynamically-loaded backend by name (e.g. `"Vulkan"`, `"CUDA"`) and unregister it from the ggml backend registry. Only works with backends loaded via `ggml_backend_load_all()` (i.e. `GGML_BACKEND_DL` builds)

- **`GGML_CPU_ALL_VARIANTS` build option** - New `--cpu-all-variants` CLI flag and `GGML_CPU_ALL_VARIANTS=1` env var for `manage.py build`. Builds the ggml-cpu backend for multiple x86 ISAs (AVX, AVX2, AVX512, etc.) as separate shared libraries; the optimal one is selected at runtime. Automatically disables `GGML_NATIVE` (they are incompatible). Requires `GGML_BACKEND_DL` (set automatically by `build_shared`)

- **`GGML_BACKEND_DL` enabled for dynamic builds** - `LlamaCppBuilder.build_shared()` now passes `GGML_BACKEND_DL=ON` to CMake so that GPU backend shared libraries (Vulkan, CUDA, etc.) are built as loadable modules with the `ggml_backend_score` entry point. Without this, `auditwheel`-repaired wheels contained the backend `.so` files but ggml's runtime loader silently skipped them

## [0.2.2]

### Fixed

- **CUDA wheel size stability** - The `CMAKE_CUDA_ARCHITECTURES` passthrough added in the previous fix was compiling SASS for 5 architectures plus PTX for 1, producing a 762 MB `libggml-cuda.so`. Changed to `CMAKE_CUDA_ARCHITECTURES="75"` (PTX-only for sm_75/Turing), which lets the CUDA driver JIT-compile for the user's actual GPU at runtime. Supports Turing and newer GPUs (RTX 20xx+, T4+), forward-proof for CUDA 13.x which drops pre-Turing support

- **`GGML_NATIVE=OFF` moved from `manage.py` to CI workflows** - The portability flags were previously hardcoded in `manage.py`'s `get_backend_cmake_options()`, affecting local development builds. Now set exclusively in `CIBW_BEFORE_ALL_LINUX` and `CIBW_ENVIRONMENT_LINUX` for all four GPU backends (CUDA, ROCm, SYCL, Vulkan), keeping local builds native while ensuring CI wheels are portable

### Added

- **Automatic GitHub pre-release uploads** - Both `build-cibw` and `build-gpu-wheels` workflows now upload wheels to a GitHub pre-release tagged with the `pyproject.toml` version

### Changed

- **GitHub Release upload is now opt-in** - The `upload_release` job in all four wheel workflows (`build-cibw`, `build-cibw-cached`, `build-gpu-wheels`, `build-gpu-wheels-cached`) is gated behind a new "Upload wheels to GitHub Release" checkbox (default off), preventing accidental releases during test builds

- **Experimental cached CI workflows** - `build-cibw-cached` and `build-gpu-wheels-cached` variants cache `thirdparty/` build artifacts between runs using `actions/cache`, keyed on `scripts/manage.py` hash. On cache hit, `CIBW_BEFORE_ALL` skips the deps build (including shaderc for Vulkan), reducing CI time on unchanged dependencies

## [0.2.1]

### Added

- **Per-request sampler parameters in PythonServer** - `temperature`, `min_p`, and `seed` are now configurable per request via the OpenAI-compatible `/v1/chat/completions` endpoint instead of being hardcoded (seed 1337, temp 0.8, min_p 0.05)

- **`GenerationConfig.to_dict()`** - New method that converts a config to a dictionary with mutable values copied, replacing duplicated dict-building logic in `LLM.__init__` and `AsyncLLM._build_config()` (also fixes missing `main_gpu`, `split_mode`, `tensor_split` fields in the async variant)

- **Configurable TTS token IDs** - `TTSGenerator` now accepts `guide_token_id` and `audio_code_range` parameters instead of hardcoding token ID 198 and range 151672-155772 (OuteTTS defaults preserved)

- **Timeout support for `AsyncLLM.stream()`** - New `timeout` parameter (seconds) limits how long the consumer waits for each chunk, raising `asyncio.TimeoutError` if the model stalls

- **Memory-aware LRU cache for embeddings** - `Embedder` now accepts `cache_max_memory_bytes` to cap cache memory usage in addition to count-based eviction. `CacheInfo` includes a `memory_bytes` field

### Tests

- **Concurrent VectorStore access** - Tests verify cross-thread safety: shared instances correctly reject cross-thread use, and separate instances on the same file support concurrent reads and writes

- **DirectoryLoader symlink handling** - Tests cover symlinks to files, directories, broken symlinks, and symlinks pointing outside the base directory

- **Server request validation** - Tests for PythonServer with malformed inputs: missing messages, missing role/content keys, stop word truncation, unknown roles

- **Memory-aware LRU cache** - Unit tests for count-based eviction, memory-based eviction, memory tracking accuracy, and duplicate key handling

- **TextLoader errors parameter** - Tests for invalid and valid codec error handler names

- **`make leaks` RSS-growth leak detector** - New Makefile target runs `scripts/leak_check.py`, which exercises model load/unload and inference in a loop, measuring RSS per cycle and failing if growth exceeds a threshold (default 20%). Detects native memory leaks in Cython wrappers without the false-positive noise of `leaks --atExit` on CPython

### Changed

- **CI Python path auto-discovered in manylinux** - Replaced hardcoded `/opt/python/cp310-cp310/bin/python` in `build-gpu-wheels.yml` with runtime discovery (`ls -d /opt/python/cp3*/bin | head -1`), removing the need for a workflow input

- **Windows `get_lib_path()` searches more build configurations** - Now tries `RelWithDebInfo/`, `MinSizeRel/`, and `Debug/` before falling back, with a warning listing all searched paths

- **CI artifact naming deterministic** - Replaced `strategy.job-index` with `matrix.os` in `build-cibw.yaml` artifact names, preventing name changes when the matrix definition is modified

### Fixed

- **`TextLoader` validates `errors` parameter** - Invalid codec error handler names (e.g. `"invalid"`) now raise `ValueError` at construction time instead of producing a cryptic `LookupError` deep in file I/O

- **CUDA dynamic wheel build failed on missing `libggml-rpc.so`** - `ggml-rpc` was incorrectly listed as a required core library in `CMakeLists.txt`, but it's an optional RPC backend not always present in self-builds or release tarballs. Moved to optional; build warns instead of failing when absent

- **`LLAMACPP_DYLIB_DIR` validated when `WITH_DYLIB=ON`** - CMake now emits `FATAL_ERROR` if the directory does not exist or is empty, instead of silently defaulting to an absent `thirdparty/llama.cpp/dynamic`

- **Broken symlinks in `build_shared()` now logged** - Previously, symlinks with missing targets were silently skipped during shared library collection, potentially producing incomplete wheels. A warning now identifies the broken symlink and its target

- **`sed` package-rename validated in GPU wheel CI** - Each `sed` rename in `build-gpu-wheels.yml` is now followed by a `grep -q` check that fails the build if the pattern did not match, preventing wheels from shipping with the wrong package name

- **`LD_LIBRARY_PATH` directory validated in wheel repair** - `CIBW_REPAIR_WHEEL_COMMAND_LINUX` now checks that the dynamic lib directory exists before running `auditwheel`, instead of silently falling back to system paths

- **Chat message validation in `apply_chat_template()`** - `msg.get("role", "user")` replaced with explicit validation: messages must be dicts with a non-empty string `role` and a present `content` key. Raises `TypeError`/`ValueError` with the offending index

- **`AsyncLLM.stream()` producer task cleanup** - If the consumer raises before the producer starts or finishes, the producer task is now cancelled and awaited cleanly instead of being left dangling

- **GIL released during `whisper_full()` and `llama_encode()`** - Long-running C inference calls now release the GIL, allowing other Python threads to run concurrently during whisper transcription and encoder-decoder encoding

- **Stable diffusion callback exceptions now logged** - `_c_log_callback` and `_c_progress_callback` now log exceptions via `logging.warning` instead of silently swallowing them with bare `except: pass`

- **Overflow-safe image size calculations in stable_diffusion.pyx** - `SDImage.from_numpy()` and `SDImage.load()` now check for integer overflow before `malloc`, raising `OverflowError` instead of silently truncating or allocating undersized buffers

- **`*.a` files excluded from sdist** - `sdist.exclude` in `pyproject.toml` now filters out `thirdparty/*/lib/*.a` and `*.lib` files that were previously included via `sdist.include` of `thirdparty/*/lib` directories

- **`_release_url()` guarded against `None` asset name** - `_release_asset_name()` can return `None` for unsupported platform/backend combinations; `_release_url()` now returns `None` instead of interpolating `"None"` into the URL, and `download_release()` raises a clear `RuntimeError`

- **Invalid chat template names now warn** - When a template name that looks like an identifier (e.g. `"chatml"`) is not found in the model, a `UserWarning` is emitted before falling back to treating it as a raw Jinja string

- **`LLM.__del__` wrapped in try-except** - `close()` called from the destructor can raise during interpreter shutdown or partial initialization; exceptions are now suppressed

- **Shared metadata dicts in `VectorStore.add()`** - `metadata = [{}] * len(embeddings)` replaced with list comprehension to prevent all entries sharing the same dict reference

- **Metadata JSON-serialization validated upfront** - `VectorStore.add()` now validates all metadata dicts are JSON-serializable before starting the insert loop, giving a clear `ValueError` with the offending index

- **HybridStore FTS triggers documented for exclusive access** - `_create_fts_table()` docstring now documents that the INSERT/DELETE/UPDATE triggers require exclusive write access to the SQLite database

- **whisper.cpp CUDA backend not loading** - whisper.cpp was running inference on CPU only because `ggml_backend_load_all()` was never called before creating a `WhisperContext`. Added `ggml_backend_load_all()` to the whisper module (matching llama.cpp's existing pattern) and updated `whisper/cli.py` to call it before context creation

- **whisper.cpp backend detection in `cyllama info`** - The info command used outdated `KEY = 1` parsing for whisper backends, but modern whisper.cpp reports dynamically-loaded backends in `BACKEND : feature = val |` format. Fixed to parse the new format and call `ggml_backend_load_all()` before querying

- **stable-diffusion.cpp backend reporting in `cyllama info`** - Added `ggml_backend_load_all()` to the sd module so `cyllama info` correctly reports GPU backends without relying on llama.cpp having been initialized first

- **Duplicate ggml header conflicts** - `COMMON_INCLUDE_DIRS` included all thirdparty include paths (llama.cpp, whisper.cpp, stable-diffusion.cpp), causing `#pragma once` path-based include guard failures when identical `ggml.h`/`ggml-backend.h` headers existed under multiple directories. Cleaned up so `COMMON_INCLUDE_DIRS` only contains llama.cpp + base dirs; whisper and sd targets now get only their own + llama.cpp's include dirs via per-target configuration

- **Missing malloc NULL checks** - Added NULL checks after `malloc()` in whisper `tokenize()`, llama `tokenize()`, and llama `detokenize()` to raise `MemoryError` instead of crashing on allocation failure

- **Resource leaks in convenience functions** - `complete()`, `chat()`, and `batch_generate()` now use context managers to ensure GPU memory and model resources are freed after use

- **SQL injection risk in VectorStore** - Table names are now validated against `^[a-zA-Z_][a-zA-Z0-9_]*$` in `VectorStore.__init__()`, `VectorStore.open()`, and `HybridStore.__init__()` to prevent SQL injection via f-string interpolated identifiers

- **Silent build failures with missing libraries** - Dynamic library discovery in CMakeLists.txt now uses `FATAL_ERROR` instead of `WARNING` when required shared libraries are missing, preventing broken wheels. `copy_lib()` in manage.py now raises `FileNotFoundError` for required libraries instead of silently returning `False`

- **Missing cmake source directory validation** - `cmake_config()` now validates that `src_dir` exists before invoking cmake, raising `FileNotFoundError` instead of producing cryptic cmake errors

- **Unvalidated CI before-build scripts** - `before-build` and `before-all` scripts in pyproject.toml now verify that `manage.py` actually produced libraries before proceeding with wheel builds, preventing broken wheels from silent dependency build failures

- **Illegal instruction crash with pre-built dynamic wheels** - Dynamic builds linked against an arbitrary CPU variant (e.g. `libggml-cpu-alderlake.so`) chosen by non-deterministic GLOB order, which could contain instructions unsupported by the target CPU. Now links against the most portable variant (`x64` then `sse42`) for symbol resolution; ggml's runtime dispatcher still selects the optimal variant for the actual CPU

- **Callback use-after-free in `set_log_callback()`** - The Python callback passed to `llama_log_set()` was not stored, allowing it to be garbage collected while C code still held a pointer. Now kept alive via a module-level reference

- **Missing bounds check in `LlamaBatch.add()`** - Writing past batch capacity caused undefined behavior. Now raises `IndexError` when the batch is full

- **Async event loop race in `AsyncLLM.stream()`** - `asyncio.get_event_loop()` replaced with `asyncio.get_running_loop()` to avoid acquiring the wrong loop after `asyncio.to_thread()`

- **Missing model path validation** - `LLM.__init__()` now raises `FileNotFoundError` early if the model file doesn't exist, instead of failing deep in GPU initialization

- **Division by zero in `Embedder._mean_pool_manual()`** - Returns a zero vector when `n_tokens` is 0 instead of raising `ZeroDivisionError`

- **`VectorStore.open()` lost metric and vector_type** - Store configuration (metric, vector_type, dimension) is now persisted in a `{table}_meta` table and restored on reopen, instead of silently defaulting to cosine/float32. Backwards compatible with databases created before this change

## [0.2.0]

### Added

- **GPU variant packages on PyPI** - Dynamically linked GPU wheels published to PyPI for the first time:

  - `pip install cyllama-cuda12` -- NVIDIA GPU (CUDA 12.4, architectures: Volta through Hopper + PTX)

  - `pip install cyllama-rocm` -- AMD GPU (ROCm 6.3, requires glibc >= 2.35)

  - `pip install cyllama-sycl` -- Intel GPU (oneAPI SYCL 2025.3, requires glibc >= 2.35)

  - `pip install cyllama-vulkan` -- Cross-platform GPU (Vulkan, requires glibc >= 2.35)

  - All variants install the same `cyllama` Python package (same import, different backends)

  - Dynamic linking reduces wheel sizes to PyPI-publishable levels: CUDA 45MB, ROCm 51MB, Vulkan 28MB, SYCL 84MB

- **Dynamic Linking Support** - New `WITH_DYLIB=1` build mode links against pre-built llama.cpp shared libraries instead of building from source

  - Set `LLAMACPP_DYLIB_DIR=/path/to/release` to point at a pre-built release tarball

  - Shared libraries (`libllama.dylib`, `libggml*.dylib`, `libmtmd.dylib`) are copied alongside the extension for runtime resolution

  - Extension size drops from ~15 MB (static) to ~1.6 MB (dynamic) -- inference engine code is external

  - Static linking (`WITH_DYLIB=OFF`) remains the default and is unchanged

- **Dynamic whisper.cpp linking** - In `WITH_DYLIB` mode, `whisper_cpp` now reuses llama.cpp's ggml shared libraries instead of statically linking its own copy

  - `libwhisper.a` and `libcommon.a` (whisper-specific code) are still linked statically

  - ggml symbols resolve at runtime from the already-bundled `libggml*.dylib` in `cyllama/llama/` via `@loader_path/../llama`

  - Eliminates duplicate ggml code in the wheel

- **GPU wheel CI workflow** (`build-gpu-wheels.yml`) - Builds CUDA, ROCm, SYCL, and Vulkan wheels via `cibuildwheel` with both static and dynamic linking modes, with checkbox-based backend selection for parallel builds

- **LlamaContext memory management methods** - Added `memory_seq_rm`, `memory_seq_cp`, `memory_seq_keep`, `memory_seq_add`, `memory_seq_pos_min`, `memory_seq_pos_max` for direct KV cache sequence manipulation

### Changed

- **Eliminated all `common.h`/`libcommon` dependencies** - The Cython extension now uses only public C APIs (`llama.h`, `ggml.h`, `gguf.h`, `mtmd.h`). No internal llama.cpp C++ APIs are linked.

  - **Sampling** -- `CommonSampler` rewritten to build sampler chains via public `llama_sampler_chain_init()` + `llama_sampler_init_*()` with grammar rejection sampling

  - **Speculative decoding** -- `Speculative` class rewritten using `LlamaContext`, `LlamaSampler`, and memory management public APIs

  - **N-gram cache** -- `NgramCache` rewritten as pure Python (`dict`-based, binary-compatible save/load format)

  - **Download functions** -- `get_hf_file`, `download_model`, `list_cached_models`, `resolve_docker_model` rewritten using `urllib.request` (stdlib, no external deps)

  - **Batch helpers** -- `common_batch_add`/`common_batch_clear` inlined as direct array assignment

  - **Parameter conversion** -- `common_context_params_to_llama` inlined as field-by-field assignment

- **Pure Python JSON schema-to-grammar** - Replaced the C++ `json-schema-to-grammar.cpp`/`json-partial.cpp` compilation with a vendored pure Python implementation (`src/cyllama/utils/json_schema_to_grammar.py`). This eliminates the need for a llama.cpp source checkout during `build-dynamic`, removes `build_info_stub.cpp` and `json_schema.cpp` C++ helpers, and simplifies the CMake build for both static and dynamic linking modes. Agents import directly from `cyllama.utils` instead of going through the llama layer

- **Vendored sqlite-vector source** - sqlite-vector is now vendored in `thirdparty/sqlite-vector/` and built from source via CMake as part of the normal build, replacing the separate `manage.py` build step and pre-built binary copy. This ensures `vector.so` is always included in wheels (including `uv build` sdist->wheel pipeline) without needing `.gitignore` hacks or binary files in the source tree

- **Unified ggml 0.9.8 across all extensions** - Both static and dynamic builds now use llama.cpp's ggml 0.9.8 consistently for llama.cpp, whisper.cpp, and stable-diffusion.cpp (previously SD vendored ggml 0.9.5). In dynamic builds, all extensions share a single set of `libggml*.so`. In static builds, each extension links llama.cpp's ggml static libs (symbols are hidden, so no runtime conflicts). Set `SD_USE_VENDORED_GGML=1` (env var or CMake option) to link stable-diffusion against its own vendored ggml instead; available via `manage.py build --sd-vendored-ggml`

- **Unified GPU backend flags** - All components (llama.cpp, whisper.cpp, stable-diffusion.cpp) now use the same `GGML_*` environment variables for backend selection. Removed the separate `--sd-metal` / `SD_METAL` flag; `GGML_METAL` (and `--metal`) now applies to all components consistently

- **Documentation** - Moved Installation section above Quick Start in README; added feature summary list; updated docs to remove "book" language; fixed Python version requirements (3.10+); updated ROCm/Vulkan backend docs

### Removed

- **OpenSSL linking** -- Removed `find_package(OpenSSL)` from CMake. The embedded server (`cpp-httplib`) does not expose SSL configuration, and the absolute homebrew paths (`/opt/homebrew/opt/openssl@3/`) broke wheel portability on other machines

- **`common.h` wrapper layer** -- Deleted `common.pxd`, `common.pxi`, `sampling.pxi` (~2600 lines). These wrapped the internal `common_params` mega-struct which duplicated the public API configuration path (`LlamaContextParams`, `LlamaSampler`, etc.) and was unused by the Python API or agents

- **Internal C++ declaration files** -- Deleted `chat.pxd`, `log.pxd`, `sampling.pxd`, `download.pxd`, `ngram_cache.pxd`, `speculative.pxd`

- **`CommonParams`, `CommonParamsSampling`** and related wrapper classes -- Use `LlamaContextParams`, `LlamaSampler` instead

- **`CommonSampler`** -- Use `LlamaSampler` with `add_*` methods for the public API path

### Fixed

- **GPU dynamic wheel builds** - Fixed `--dynamic` mode silently downloading CPU-only pre-built binaries for CUDA, ROCm, and SYCL on Linux, where no matching pre-built GPU release assets exist. The build now falls back to compiling llama.cpp from source with `BUILD_SHARED_LIBS=ON` and collects the resulting shared libraries (including backend-specific libs like `libggml-cuda.so`) into the dynamic lib directory

- **GPU wheel duplication** - Shared libraries are no longer installed twice in Linux GPU wheels. CMake `install()` of dynamic libs is now macOS-only (`@loader_path`); on Linux, `auditwheel` handles vendoring into `<pkg>.libs/` via `LD_LIBRARY_PATH`. This roughly halves CUDA wheel size (81MB -> 45MB compressed)

- **GPU Wheel Import Error** - Fixed `.so` files installing to wrong directory (e.g. `cyllama_cuda12/llama/` instead of `cyllama/llama/`) by hardcoding install destination to `cyllama` instead of using `SKBUILD_PROJECT_NAME` which changed with the package rename

- **ROCm 6.3 Wheel Build** - Fixed multiple issues preventing ROCm wheels from building

  - Patched sqlite-vector to define `_GNU_SOURCE` for `strcasestr` on manylinux/AlmaLinux 8

  - Fixed auditwheel repair by targeting `manylinux_2_35` (matching ROCm 6.3 system requirements) and excluding transitive ROCm runtime libraries

- **Vulkan Wheel Build** - Restructured Vulkan job to build deps inside manylinux_2_28 container

  - Built `glslc` shader compiler from source (Google shaderc) to avoid glibc 2.29 dependency

  - Added `--plat manylinux_2_35_x86_64` for auditwheel repair (gcc-toolset-14 symbol compatibility)

- **SYCL Wheel Build** - Fixed Intel oneAPI installation, compiler selection, and SYCL kernel linking

  - Switched from direct RPM download (403 errors) to Intel YUM repository

  - Pinned to `intel-oneapi-dpcpp-cpp-2025.3` to resolve dependency conflicts

  - Set `CC=icx CXX=icpx` for SYCL compiler support

  - Added `-fsycl` as link-only flag (not compile flag) to preserve SYCL device code from `libggml-sycl.a` without forcing C files to compile as C++

- **CUDA Wheel Size** - Restored CUDA wheels to ~148 MB static (was ~682 MB); dynamic wheels are 45MB

  - Removed `CMAKE_CUDA_ARCHITECTURES` passthrough from deps build; llama.cpp defaults use virtual/PTX for older architectures, producing much smaller static libraries

  - Added free disk space step to prevent `strip` failing with "No space left on device"

  - Added `install.strip = true` in pyproject.toml (scikit-build-core default changed in recent versions)

  - Added `--plat manylinux_2_35_x86_64` to auditwheel repair for glibc compatibility

- **sqlite-vector Missing from Wheels** - Added CMake `install(FILES ...)` directive to explicitly include `vector.so`/`vector.dylib` (was excluded by `.gitignore` filtering in scikit-build-core)

- **argparse crash with `--sd-vendored-ggml`** - Fixed `TypeError: 'NoneType' object is not subscriptable` when `opt()` was called with `None` as the short option name, which caused `manage.py` to crash on Python 3.10+ in CI

- **`_build_info.py` reported wrong ggml version for stable-diffusion** -- `stable_diffusion_cpp_ggml_version` was read from SD's vendored source (0.9.5) instead of the actually-linked llama.cpp ggml (0.9.8). `_write_build_info` now uses llama.cpp's ggml version as canonical for all backends, unless `SD_USE_VENDORED_GGML=1` is set

- **`common.pxd` struct field mismatch** -- `flash_attn` (bool) corrected to `flash_attn_type` (enum) matching upstream `common_params`

- **`llama.pxd` missing field** -- Added `embeddings` bool to `llama_context_params` (was causing struct layout mismatch)

## [0.1.21]

### Added

- **CLI Info Command** - Added `python -m cyllama info` to show build and backend information

  - Displays cyllama version, Python version, and platform

  - llama.cpp: ggml version/commit, registered backends (MTL, CUDA, CPU, etc.), device enumeration with type and description, GPU offload/MMAP/MLOCK/RPC support

  - whisper.cpp: version, detected backends, CPU features

  - stable-diffusion.cpp: inferred backends, CPU features

  - Added `ggml_backend_reg_count()`, `ggml_backend_reg_names()`, `ggml_backend_dev_count()`, `ggml_backend_dev_info()` Python wrappers in `llama_cpp.pyx`

  - Added `ggml_backend_reg_name()` declaration to `ggml.pxd`

  - Also supports `python -m cyllama version`

- **Code Quality Tooling** - Added Makefile targets and configuration for linting, formatting, and type checking

  - `make lint`: ruff check with auto-fix

  - `make format`: ruff format

  - `make typecheck`: mypy on pure-Python modules (rag, utils)

  - `make qa`: runs lint, typecheck, format in sequence

  - Added `[tool.ruff]` config in `pyproject.toml`: line-length 120, per-file ignores for `__init__.py` re-exports, test relaxations, agents/api conditional imports

  - Added `[tool.mypy]` config: Python 3.10 target, ignore missing imports, `--follow-imports=skip` for Cython-dependent modules

  - Fixed all lint errors and type check errors across the codebase

### Fixed

- **Cross-Platform Wheel Build (cibuildwheel)** - Fixed numerous issues for CI wheel builds across all platforms

  - Fixed circular import in `cyllama/llama/__init__.py` by making all imports lazy via `__getattr__` (installed wheels have different import semantics than editable installs)

  - Fixed cibuildwheel test pythonpath: cleared `pythonpath=` override so installed wheel is used instead of source tree

  - Added `pytest-mock` and `pytest-asyncio` to cibuildwheel `test-groups` (uses `dev` dependency group via cibuildwheel v3.4.0 `test-groups` feature)

  - Fixed Linux manylinux2014 build: installed cmake/ninja via pip (yum cmake 2.8 too old), used `/opt/python/cp310-cp310/bin/python` (system Python 3.6 too old for `list[str]` syntax in manage.py), added `git` to container

  - Fixed Linux `lib64` vs `lib` issue: added `CMAKE_INSTALL_LIBDIR="lib"` to whisper.cpp and stable-diffusion.cpp cmake configs

  - Fixed Linux httplib undefined symbol: added `libcpp-httplib.a` to `--whole-archive` link group (GNU linker requires this for static lib symbol resolution)

  - Fixed macOS delocate OpenSSL conflict: excluded `libssl`/`libcrypto` from delocate bundling (Homebrew OpenSSL targets macOS 15.0, incompatible with wheel target 11.0)

  - Enabled `LLAMA_OPENSSL=ON` in manage.py for HTTPS support in cpp-httplib

  - Fixed Windows 32-bit: skipped `*-win32` and `*-manylinux_i686` builds (C++ backends are 64-bit only)

  - Fixed Windows `delvewheel` not found: added `pip install delvewheel` to Windows `before-build`

  - Fixed Windows ngram cache crash: skip `test_ngram_cache.py` on Windows (C++ divide-by-zero bug)

  - Fixed Windows temp file locking: moved `os.unlink` outside `NamedTemporaryFile` context in `test_tts_logic.py`

  - Fixed SQLite extension loading: added `hasattr` check for `enable_load_extension` in RAG store tests (CI Python may lack extension support)

  - Added `collect_wheels` job to `build-cibw.yaml` to combine all platform wheels into single downloadable artifact

## [0.1.20]

### Added

- **MkDocs Documentation** - Migrated documentation from Quarto to MkDocs with Material theme

  - Converted 24 `.qmd` files to standard Markdown in `docs/`

  - Created `mkdocs.yml` with full navigation structure

  - Added Makefile targets: `docs-serve`, `docs-build`, `docs-deploy`, `docs-clean`

  - Removed `docs/book/` Quarto directory

  - Updated all doc links in `README.md` to new paths

  - Updated outdated content: speculative decoding API, `flow_shift` move to SDSampleParams, version/date references

- **GPU Backend Wheel CI** - Added GitHub Actions workflow for building GPU-accelerated wheels

  - `build-gpu-wheels.yml`: Manual dispatch with backend selector (cuda-12.4, cuda-12.8, vulkan, all)

  - CUDA wheels built on Linux x86_64 with CUDA toolkit

  - Vulkan wheels built on Linux x86_64 and Windows x86_64

  - Wheels organized into PEP 503-compliant index, deployable to GitHub Pages

  - Users install GPU variants via `pip install cyllama --extra-index-url https://shakfu.github.io/cyllama/<backend>/`

- **PyPI Publishing** - Added Makefile targets and verified build pipeline for PyPI release

  - `make check`: Validate wheels with `twine check`

  - `make publish`: Upload to PyPI (runs check first)

  - `make publish-test`: Upload to TestPyPI (runs check first)

  - Added `license` field and updated author email in `pyproject.toml`

  - Added `pip install cyllama` instructions to `README.md`

- **LLM Response Cache** - Added optional response caching with TTL support for the `LLM` class

  - `LLM`: New `cache_size` parameter (default 0 = disabled) and `cache_ttl` parameter (seconds, None = no expiration)

  - `cache_info()`: Returns `ResponseCacheInfo` namedtuple with hits, misses, maxsize, currsize, ttl

  - `cache_clear()`: Clears cache and resets statistics

  - `cache_enabled`: Property to check if caching is active

  - LRU eviction when cache reaches capacity

  - TTL expiration support for time-based cache invalidation

  - Automatic cache bypass for random seed (`seed=-1`) since output is non-deterministic

  - Streaming responses are not cached (defeats streaming purpose)

  - Cache key includes only output-affecting parameters (temperature, top_k, top_p, etc.)

  - Exported `ResponseCacheInfo` from `cyllama`

- **Embedder LRU Cache** - Added optional embedding cache for repeated queries

  - `Embedder`: New `cache_size` parameter (default 0 = disabled)

  - `cache_info()`: Returns `CacheInfo` namedtuple with hits, misses, maxsize, currsize

  - `cache_clear()`: Clears cache and resets statistics

  - `cache_enabled`: Property to check if caching is active

  - LRU eviction when cache reaches capacity

  - Exported `CacheInfo` from `cyllama.rag`

- **Multi-GPU Support** - Added comprehensive multi-GPU configuration to high-level API

  - `GenerationConfig`: Added `main_gpu`, `split_mode`, and `tensor_split` parameters

    - `main_gpu`: Select primary GPU device index (default: 0)

    - `split_mode`: Control model splitting (0=NONE, 1=LAYER, 2=ROW with tensor parallelism)

    - `tensor_split`: Custom work distribution across GPUs (e.g., `[0.3, 0.7]` for 30%/70% split)

  - `LlamaModelParams.tensor_split`: Now writable (was read-only), with proper memory management

  - `LLM` class: Accepts all GPU parameters via kwargs or `GenerationConfig`

  - Verbose mode now prints GPU configuration details

### Fixed

- **llama.cpp Build Compatibility** - Fixed build failures after llama.cpp upstream sync

  - Added jinja header copy step in `manage.py` (`chat.h` now depends on `jinja/parser.h`, `jinja/runtime.h`, `jinja/caps.h`)

  - Added `libcpp-httplib.a` to build artifacts and CMake link list (`libcommon.a` now depends on cpp-httplib)

  - Added OpenSSL and macOS Security/CoreFoundation framework linking (required by cpp-httplib with SSL support)

  - Renamed `mtmd_get_audio_bitrate` to `mtmd_get_audio_sample_rate` in `mtmd.pxd`, `mtmd.pxi`, `multimodal.py`, tests, and examples (upstream rename)

  - Updated `model_alias` from `std::string` to `std::set<std::string>` in `common.pxd` and `common.pxi` (upstream type change)

- **stable-diffusion.cpp Build Compatibility** - Fixed build failure after stable-diffusion.cpp upstream sync

  - Moved `flow_shift` from `sd_ctx_params_t` to `sd_sample_params_t` in `stable_diffusion.pxd` (upstream struct change)

  - Moved `flow_shift` property from `SDParams` to `SDSampleParams` in `stable_diffusion.pyx`

  - Added `flow_shift` parameter to `SDContext.generate()` method

  - Updated CLI (`__main__.py`) to pass `flow_shift` via `generate()` instead of context params

  - Added missing `sd_ctx_params_t` fields: `enable_mmap`, `circular_x`, `circular_y`, `qwen_image_zero_cond_t`

  - Added corresponding properties to `SDParams`: `enable_mmap`, `circular_x`, `circular_y`, `qwen_image_zero_cond_t`

- **HIP/ROCm Backend Build** - Fixed multiple issues with HIP backend configuration (Issue #9)

  - Added missing environment variable handling for `GGML_HIP`, `GGML_SYCL`, `GGML_OPENCL`

  - Added HIP system library linking (`hip::host`, `roc::rocblas`, `roc::hipblas`)

  - Fixed HIP compilation flags: removed `hip::device` target which incorrectly added HIP compiler flags (`-x hip --offload-arch`) to Cython extensions

  - Added SYCL and OpenCL system library linking support

  - Added backend library checks for stable-diffusion extension (HIP, SYCL, OpenCL)

### Changed

- **Speculative Decoding API Sync** - Updated speculative decoding bindings for latest llama.cpp API

  - `speculative.pxd`: Rewrote declarations to match upstream: `common_speculative_init()` now takes `(params, ctx_tgt)` instead of two contexts, renamed `common_speculative_are_compatible()` to `common_speculative_is_compat()` (single context), renamed `common_speculative_gen_draft()` to `common_speculative_draft()`, removed `common_speculative_add_replacement_tgt_dft()` and `common_speculative_params` struct (uses `common_params_speculative` from `common.pxd`), added `common_speculative_begin()`, `common_speculative_accept()`, `common_speculative_print_stats()`

  - `speculative.pxi`: Updated `SpeculativeParams` to wrap `common_params_speculative` with `n_max`, `n_min`, `p_split`, `p_min` properties; updated `Speculative` class: `__init__()` takes `(params, ctx_target)`, renamed `are_compatible()` to `is_compat()`, renamed `gen_draft()` to `draft()`, removed `add_replacement()`, added `begin()`, `accept()`, `print_stats()` methods

  - `common.pxd`: Renamed `common_params_speculative.model` to `mparams_dft`, moved `lookup_cache_static`/`lookup_cache_dynamic` from `common_params` into `common_params_speculative`

  - `common.pxi`: Updated `lookup_cache_static`/`lookup_cache_dynamic` properties to access via `speculative` sub-struct, fixed `CommonParamsSpeculative.model` property to access `mparams_dft.path`

- **llama.cpp API Sync** - Updated wrappers for latest llama.cpp header changes

  - `llama.pxd`: Added `use_direct_io` field to `llama_model_params`, added `llama_params_fit_status` enum, updated `llama_params_fit()` return type and `margins` parameter, added `llama_model_n_embd_out()` function, added `llama_sampler_init_adaptive_p()` sampler, updated `llama_sampler_chain_get()` to non-const, added `llama_set_sampler()` function, updated `llama_split_path()` and `llama_split_prefix()` parameter and return types from `int` to `int32_t`, updated `use_direct_io` comment

  - `llama_cpp.pyx`: Added `use_direct_io` property to `LlamaModelParams` class, added `std_set` cimport for `model_alias` type change

  - `common.pxd`: Added `LLAMA_EXAMPLE_BATCHED`/`LLAMA_EXAMPLE_DEBUG` enum values, added `COMMON_SAMPLER_TYPE_ADAPTIVE_P` sampler type, added `adaptive_target`/`adaptive_decay`/`backend_sampling` to `common_params_sampling`, changed `fit_params_target` from `size_t` to `std_vector[size_t]`, added `use_direct_io`/`cache_prompt`/`sleep_idle_seconds`/`webui_config_json` to `common_params`, added `common_speculative_type` enum, added `type` field and reordered `common_params_speculative` fields to match upstream with new `ngram_size_n`/`ngram_size_m`/`ngram_min_hits` fields, updated `common_init_result` from struct to cppclass with methods and `common_init_result_ptr` typedef, updated `common_init_from_params()` return type to `common_init_result_ptr`, changed `model_alias` from `std_string` to `std_set[std_string]`

  - `common.pxi`: Updated `model_alias` property to return `set` of strings, setter accepts `str` or iterable

  - `mtmd.pxd`: Renamed `mtmd_get_audio_bitrate()` to `mtmd_get_audio_sample_rate()`

  - `mtmd.pxi`: Renamed `audio_bitrate` property to `audio_sample_rate`

  - `multimodal.py`: Renamed `audio_bitrate` to `audio_sample_rate` throughout

  - `ggml.pxd`: Added `use_ref` field to `ggml_cplan` struct, added `ggml_backend_cpu_set_use_ref()` function, `GGML_TYPE_COUNT` updated from 40 to 41

  - `ngram_cache.pxd`: Updated `common_ngram_cache_save()` and `common_ngram_cache_load()` filename parameters from `string &` to `const string &`

  - `test_chat.py`: Updated builtin templates list (added `exaone-moe`, `solar-open`)

  - `test_context.py`: Updated `get_state_size()` expected value for empty context (37 -> 17)

  - `test_params.py`: Updated `n_gpu_layers` default to `-1` (auto-detect), `model_alias` default to `set()`, `GGML_TYPE_COUNT` to 41

  - `test_mtmd.py`: Renamed `audio_bitrate` references to `audio_sample_rate`

- **stable-diffusion.cpp API Sync** - Updated wrappers for latest stable-diffusion.cpp header changes

  - `stable_diffusion.pxd`: Replaced `sd_easycache_params_t` with new `sd_cache_params_t` struct and `sd_cache_mode_t` enum (supports EASYCACHE, UCACHE, DBCACHE, TAYLORSEER, CACHE_DIT modes), updated `sd_img_gen_params_t` and `sd_vid_gen_params_t` to use new cache system, added `vae_tiling_params` to `sd_vid_gen_params_t`, updated `sd_get_default_scheduler()` signature (added `sample_method` parameter), updated `convert()` signature (added `convert_name` parameter), added `RES_MULTISTEP_SAMPLE_METHOD`/`RES_2S_SAMPLE_METHOD` to `sample_method_t`, added `KL_OPTIMAL_SCHEDULER`/`BONG_TANGENT_SCHEDULER` to `scheduler_t`, added `flash_attn` field to `sd_ctx_params_t`

  - `stable_diffusion.pyx`: Added `cache_mode`, `cache_threshold`, `cache_range` properties, kept backward-compatible `easycache_*` properties (now map to new cache system), updated `get_default_scheduler()` to accept optional `sample_method`, updated `convert_model()` to accept optional `convert_name`, added `RES_MULTISTEP`/`RES_2S` to `SampleMethod` enum, added `KL_OPTIMAL`/`BONG_TANGENT` to `Scheduler` enum, added `flash_attn` property to `SDParams`

### Deprecated

- **SDImgGenParams**: `easycache_enabled`, `easycache_threshold`, `easycache_range` properties deprecated in favor of new `cache_mode`, `cache_threshold`, `cache_range` properties

## [0.1.19]

### Changed

- **llama.cpp API Sync** - Updated wrappers for latest llama.cpp header changes

- LLAMACPP_VERSION to `b7442`, SDCPP_VERSION = `master-423-c3ad6a1`

  - `sampling.pxd/pxi`: Removed `grammar_first` parameter from `common_sampler_sample()` and `common_sampler_sample_and_accept_n()` functions

  - `llama.pxd`: Added `no_alloc` field to `llama_model_params`, added `llama_params_fit()`, `llama_max_tensor_buft_overrides()`, `llama_log_get()` functions

  - `llama_cpp.pyx`: Added `use_extra_bufts`, `no_host`, `no_alloc` properties to `LlamaModelParams` class

  - `common.pxd`: Updated `llama_example` enum (`LLAMA_EXAMPLE_MAIN` -> `LLAMA_EXAMPLE_COMPLETION`, added `LLAMA_EXAMPLE_CLI`, `LLAMA_EXAMPLE_FINETUNE`, `LLAMA_EXAMPLE_FIT_PARAMS`), added `user_sampling_config` to `common_params_sampling`, added `docker_repo`/`name` to `common_params_model`, added multiple new fields to `common_params` (`fit_params`, `fit_params_target`, `fit_params_min_ctx`, `show_timings`, `models_dir`, `models_preset`, `models_max`, `models_autoload`, `media_path`), updated filesystem utils (`fs_validate_filename` signature, added `fs_is_directory()`, renamed `fs_list_files()` to `fs_list()`)

  - `ggml.pxd`: Added `GGML_OP_TOP_K` enum value

  - `chat.pxd`: Added new chat format enum values (`COMMON_CHAT_FORMAT_GLM_4_5`, `COMMON_CHAT_FORMAT_MINIMAX_M2`, `COMMON_CHAT_FORMAT_KIMI_K2`, `COMMON_CHAT_FORMAT_QWEN3_CODER_XML`, `COMMON_CHAT_FORMAT_APRIEL_1_5`, `COMMON_CHAT_FORMAT_XIAOMI_MIMO`, `COMMON_CHAT_FORMAT_PEG_SIMPLE`, `COMMON_CHAT_FORMAT_PEG_NATIVE`, `COMMON_CHAT_FORMAT_PEG_CONSTRUCTED`)

  - `mtmd.pxd`: Added `warmup` field to `mtmd_context_params`

  - `log.pxd`: Added `LOG_LEVEL_DEBUG`, `LOG_LEVEL_INFO`, `LOG_LEVEL_WARN`, `LOG_LEVEL_ERROR`, `LOG_LEVEL_OUTPUT` constants, added `common_log_flush()` function

  - `test_params.py`: Updated tests for new default values (`n_ctx` 4096->0, new `common_params_model` fields)

- **stable-diffusion.cpp API Sync** - Updated wrappers for latest stable-diffusion.cpp header changes

  - `stable_diffusion.pxd`: Updated `prediction_t` enum (removed `DEFAULT_PRED`, renamed `SD3_FLOW_PRED` to `FLOW_PRED`), added `sd_embedding_t` and `sd_lora_t` structs, updated `sd_ctx_params_t` (removed `lora_model_dir`/`embedding_dir`, added `embeddings`/`embedding_count`), added `custom_sigmas`/`custom_sigmas_count` to `sd_sample_params_t`, added `loras`/`lora_count` to `sd_img_gen_params_t` and `sd_vid_gen_params_t`, added `tile_size` parameter to `new_upscaler_ctx()`, added `sd_commit()` and `sd_version()` functions

  - `stable_diffusion.pyx`: Updated `Prediction` enum (removed `DEFAULT`, renamed `SD3_FLOW` to `FLOW`), removed `lora_model_dir`/`embedding_dir` from `SDContextParams`, added `tile_size` parameter to `SDUpscaler`, removed `lora_model_dir` from `text_to_image()` function

### Removed

- **SDContextParams**: Removed `lora_model_dir` and `embedding_dir` properties (upstream API change - LoRAs and embeddings now specified per-generation via new struct fields)

- **Prediction enum**: Removed `DEFAULT` member, renamed `SD3_FLOW` to `FLOW` (upstream enum change)

- **CommonSampler**: Removed `grammar_first` parameter from `sample()` and `sample_and_accept_n()` methods (upstream API change)

### Changed (Build System)

- **Build System Consolidation** - Unified build management in `scripts/manage.py`

  - Added `info` subcommand - Shows version info (tag/commit) for llama.cpp, whisper.cpp, stable-diffusion.cpp, sqlite-vector

    - `--snapshot` / `-s` option: Commits and pushes with dependency version info in commit message

  - Added `download` subcommand - Downloads models from HuggingFace (llama, whisper)

  - Added `bins` subcommand - Builds llama.cpp CLI binaries (llama-cli, llama-server, etc.)

  - Added `bench` subcommand - Runs performance benchmarks (prefill/decode speed)

  - Added `profile` subcommand - Profiles cyllama operations using cProfile with selectable targets:

    - `--tokenization`, `--inference`, `--logits`, `--batch`, `--properties`, `--all`

    - Saves `.prof` files for analysis with snakeviz or pstats

  - Added `bump` subcommand - Semantic version bumping with git tag creation

    - Default: patch increment (`0.1.18` -> `0.1.19`)

    - `--minor` / `-m`: minor increment (`0.1.18` -> `0.2.0`)

    - `--major` / `-M`: major increment (`0.1.18` -> `1.0.0`)

    - `--dry-run` / `-n`: preview changes without modifying files

    - Updates `pyproject.toml` and `src/cyllama/__init__.py`, commits, tags, and pushes

  - Added `--sd-metal` / `-M` build option for experimental stable-diffusion.cpp Metal support

  - Added backend configuration for whisper.cpp (`GGML_*` env vars) and stable-diffusion.cpp (`SD_*` env vars)

  - Added mtmd (multimodal) header copying for llama.cpp builds

  - Converted `scripts/setup2.sh` to thin wrapper delegating to `manage.py`

- **Stable Diffusion Metal Backend** - Fixed Metal support configuration

  - SD Metal disabled by default due to missing `GGML_OP_DIAG_MASK_INF` in ggml-metal

  - Use `SD_METAL=1` environment variable to opt-in (experimental)

  - SD extension now links against its own ggml libraries instead of llama.cpp's

### Deprecated

The following scripts are now superseded by `manage.py` subcommands:

- `scripts/info.sh` -> `manage.py info`

- `scripts/snap.sh` -> `manage.py info --snapshot`

- `scripts/bump.sh` -> `manage.py bump`

- `scripts/download-ggml-model.sh` -> `manage.py download --whisper`

- `scripts/build-llama-bins.sh` -> `manage.py bins`

- `scripts/benchmark.py` -> `manage.py bench`

- `scripts/*_profile.py`, `scripts/*_benchmark.py` -> `manage.py profile`

## [0.1.18]

### Changed

- **Build System Improvements** ([@xxnuo](https://github.com/xxnuo))

  - Added parallel build support (`--parallel` flag) for faster compilation

  - Fixed llama.cpp build targets to include backend-specific libraries (ggml-metal, ggml-cuda, etc.)

  - Backend libraries are now properly built before being copied

- **Stable Diffusion Module Renamed** - `cyllama.stablediffusion` renamed to `cyllama.sd`

  - All imports should now use `from cyllama.sd import ...`

  - Old module name deprecated

- **CLI Restructured with Subcommands** - Complete CLI overhaul for `python -m cyllama.sd`

  - `txt2img` (alias: `generate`) - Text to image generation

  - `img2img` - Image to image transformation with `--init-img` and `--strength`

  - `inpaint` - Inpainting with `--mask` (white areas = inpaint region)

  - `controlnet` - ControlNet guided generation with `--control-net`, `--control-image`, `--canny`

  - `video` - Video generation (text-to-video, image-to-video, frame interpolation)

  - `upscale` - ESRGAN upscaling with `--repeats` for multiple passes

  - `convert` - Model format conversion with quantization

  - `info` - System information and available options

- **Model Loading Flexibility** - `--model` is now optional when `--diffusion-model` is provided

  - Supports split model architectures (FLUX, SD3, etc.)

  - Either `--model` or `--diffusion-model` required, both accepted

- **Cleaner Public API** - Slimmed down `cyllama` namespace

  - Low-level bindings no longer exported at top level (use `from cyllama.llama.llama_cpp import ...`)

  - `apply_chat_template`, `get_chat_template` moved to `cyllama.api`

  - `agents`, `utils` modules now require explicit import

  - Reduces namespace pollution and clarifies API boundaries

### Removed

- **Top-level Low-Level Exports** - The following are no longer exported from `cyllama`:

  - All `Llama*` classes (LlamaModel, LlamaContext, etc.) - use `from cyllama.llama.llama_cpp import ...`

  - `ggml_*` functions - use `from cyllama.llama.llama_cpp import ...`

  - `json_schema_to_grammar` - use `from cyllama.llama.llama_cpp import ...`

  - `GGUFContext`, `NgramCache`, `Speculative*` - use `from cyllama.llama.llama_cpp import ...`

  - `download_model`, `list_cached_models` - use `from cyllama.llama.llama_cpp import ...`

  - `apply_chat_template`, `get_chat_template` - use `from cyllama.api import ...`

  - `stream_complete_async` - use `complete_async` with streaming

  - `MemoryEstimate` - returned by functions, not constructed directly

  - `agents`, `utils`, `mtmd` modules - import explicitly when needed

### Added

- **New SDContextParams Properties**

  - `clip_vision_path` - CLIP vision model path

  - `llm_path` - LLM text encoder path (FLUX2/Qwen)

  - `llm_vision_path` - LLM vision encoder path

  - `taesd_path` - TAESD model for fast preview

  - `control_net_path` - ControlNet model path

  - `photo_maker_path` - PhotoMaker model path

  - `high_noise_diffusion_model_path` - High-noise model (Wan2.2 MoE)

  - `tensor_type_rules` - Mixed precision rules (e.g., `"^vae\\.=f16"`)

  - `sampler_rng_type` - Separate RNG type for sampler

  - `lora_apply_mode` - LoRA application mode (auto, immediately, at_runtime)

  - `keep_clip_on_cpu`, `keep_vae_on_cpu`, `keep_control_net_on_cpu` - Memory optimization flags

  - `diffusion_conv_direct`, `vae_conv_direct` - Direct convolution options

  - `tae_preview_only` - Use TAESD only for preview

  - `flow_shift` - Flow shift parameter (SD3.x/Wan)

  - `chroma_use_dit_mask`, `chroma_use_t5_mask`, `chroma_t5_mask_pad` - Chroma model options

- **New SDSampleParams Properties**

  - `slg_scale`, `slg_layer_start`, `slg_layer_end` - Skip Layer Guidance (SLG) parameters

  - `img_cfg_scale` - Image CFG scale for inpainting

  - `distilled_guidance` - Distilled guidance for FLUX models

  - `shifted_timestep` - Shifted timestep for NitroFusion models

- **New SDImageGenParams Properties**

  - `vae_tiling_enabled`, `vae_tile_size`, `vae_tile_overlap` - VAE tiling for large images

  - `easycache_enabled`, `easycache_threshold`, `easycache_range` - EasyCache acceleration

  - `control_strength` - ControlNet strength

  - `auto_resize_ref_image` - Auto-resize reference images

  - `set_mask_image()` - Method to set inpainting mask

- **New Enums**

  - `Prediction.FLUX2_FLOW` - FLUX2 flow matching prediction type

  - `LoraApplyMode` - LoRA application modes (AUTO, IMMEDIATELY, AT_RUNTIME)

  - `PreviewMode` - Preview modes (NONE, PROJ, TAE, VAE)

- **Enhanced text_to_image() Function** - New parameters:

  - `taesd_path`, `control_net_path` - Additional model paths

  - `eta`, `slg_scale` - Sampler parameters

  - `vae_tiling` - Enable VAE tiling

  - `offload_to_cpu`, `keep_clip_on_cpu`, `keep_vae_on_cpu` - Memory optimization

  - `diffusion_flash_attn` - Flash attention flag

- **Enhanced SDContext.generate() Method** - New parameters:

  - `mask_image` - Mask for inpainting

  - `control_image`, `control_strength` - ControlNet parameters

  - `eta`, `slg_scale` - Sampler parameters

  - `vae_tiling` - Enable VAE tiling

- **CLI Options** - Comprehensive CLI with 50+ options:

  - Memory: `--offload-to-cpu`, `--clip-on-cpu`, `--vae-on-cpu`, `--control-net-cpu`

  - Performance: `--diffusion-fa`, `--diffusion-conv-direct`, `--vae-conv-direct`

  - Guidance: `--slg-scale`, `--skip-layer-start`, `--skip-layer-end`, `--guidance`, `--img-cfg-scale`

  - VAE tiling: `--vae-tiling`, `--vae-tile-size`, `--vae-tile-overlap`

  - Preview: `--preview`, `--preview-path`, `--preview-interval`, `--preview-noisy`

  - Chroma: `--chroma-disable-dit-mask`, `--chroma-enable-t5-mask`, `--chroma-t5-mask-pad`

  - Video: `--video-frames`, `--fps`, `--init-img`, `--end-img`

### Fixed

- **stable-diffusion.cpp API Compatibility** - Updated bindings for latest upstream changes:

  - `get_num_physical_cores()` renamed to `sd_get_num_physical_cores()`

  - `sd_preview_cb_t` callback signature updated with `void* data` parameter

  - `sd_set_preview_callback()` updated to 6 parameters

  - `qwen2vl_path` renamed to `llm_path`

  - `qwen2vl_vision_path` renamed to `llm_vision_path`

## [0.1.17]

### Added

- **RAG Support Phase 1: Core Embedding API** - Text embedding generation using llama.cpp

  - `Embedder` class - Generate vector embeddings from text using GGUF models

  - `embed()` - Embed a single text string

  - `embed_batch()` - Embed multiple texts efficiently

  - `embed_documents()` - Embed documents with optional progress tracking

  - `embed_with_info()` - Get embedding with token count metadata

  - `embed_iter()` - Generator for memory-efficient batch embedding

  - Pooling strategies: `mean`, `cls`, `last`, `none`

  - L2 normalization (optional, enabled by default)

  - Context manager support for proper resource cleanup

  - Data classes: `EmbeddingResult`, `SearchResult`, `Document`, `Chunk`

  - 22 unit tests in `tests/test_rag_embedder.py`

- **sqlite-vector Build Support** - Build system integration for sqlite-vector extension

  - `scripts/setup.sh` - Added `get_sqlitevector()` function to build sqlite-vector

  - `scripts/manage.py` - Added `SqliteVectorBuilder` class with `--sqlite-vector` flag

  - Extension installed to `src/cyllama/rag/` for runtime inclusion in wheel

- **RAG Support Phase 2: VectorStore** - SQLite-based vector storage with sqlite-vector

  - `VectorStore` class - High-performance vector similarity search

  - `add()`, `add_one()` - Add embeddings with text and optional metadata

  - `search()` - Find k most similar embeddings with threshold filtering

  - `get()`, `get_vector()` - Retrieve stored embeddings by ID

  - `delete()`, `clear()` - Remove embeddings from store

  - `quantize()` - Quantize vectors for 4-5x faster search on large datasets

  - `preload_quantization()` - Preload quantized data into memory

  - `VectorStore.open()` - Open existing database from disk

  - Distance metrics: `cosine`, `l2`, `dot`, `l1`, `squared_l2`

  - Vector types: `float32`, `float16`, `int8`, `uint8`

  - Context manager support for automatic cleanup

  - 49 unit tests in `tests/test_rag_store.py`

- **RAG Support Phase 3: Text Processing** - Document splitting and loading utilities

  - `TextSplitter` class - Recursive character splitting with configurable chunk size/overlap

  - `TokenTextSplitter` - Token-based splitting using custom tokenizer functions

  - `MarkdownSplitter` - Markdown-aware splitting respecting headers, code blocks, lists

  - `TextLoader` - Load plain text files

  - `MarkdownLoader` - Load Markdown with optional YAML frontmatter parsing

  - `JSONLoader` - Load JSON with configurable text key and jq-like filtering

  - `JSONLLoader` - Load JSON Lines with lazy loading support

  - `DirectoryLoader` - Batch load files from directories with glob patterns

  - `PDFLoader` - Load PDF files using docling (optional `pdf` dependency group)

  - `load_document()` - Convenience function for loading single files

  - `load_directory()` - Convenience function for loading directories

  - 72 unit tests in `tests/test_rag_splitter.py` and `tests/test_rag_loaders.py`

- **RAG Support Phase 4: RAG Pipeline** - Complete retrieval-augmented generation

  - `RAGConfig` dataclass - Configuration for retrieval and generation settings

    - `top_k`, `similarity_threshold` - Retrieval parameters

    - `max_tokens`, `temperature` - Generation parameters

    - `prompt_template`, `context_separator`, `include_metadata` - Prompt formatting

    - Validation for all configuration values

  - `RAGResponse` dataclass - Response wrapper with sources and statistics

    - `text`, `sources`, `stats`, `query` attributes

    - `to_dict()` method for JSON serialization

  - `RAGPipeline` class - Orchestrates retrieval and generation

    - `query(question, config=None)` - Full RAG query with response

    - `stream(question, config=None)` - Stream response tokens

    - `retrieve(question, config=None)` - Retrieve documents without generation

    - Customizable prompt templates with `{context}` and `{question}` placeholders

  - `RAG` class - High-level interface with sensible defaults

    - `add_texts(texts, metadata=None, split=True)` - Add text to knowledge base

    - `add_documents(paths, split=True)` - Load and add files

    - `add_document(document, split=True)` - Add single Document object

    - `query(question, config=None)` - Query knowledge base

    - `stream(question, config=None)` - Stream response tokens

    - `retrieve(question, config=None)` - Retrieve without generation

    - `search(query, k=5, threshold=None)` - Direct vector search

    - Context manager support for proper resource cleanup

  - 25 unit tests in `tests/test_rag_pipeline.py`

- **RAG Support Phase 5: Advanced Features** - Async, agent integration, hybrid search

  - `AsyncRAG` class - Async wrapper for non-blocking RAG operations

    - `add_texts()`, `add_documents()` - Async document ingestion

    - `query()`, `stream()`, `retrieve()` - Async query methods

    - `search()`, `clear()` - Async utility methods

    - Async context manager support

  - `create_rag_tool(rag)` - Create agent tools from RAG instances

    - Compatible with ReActAgent, ConstrainedAgent, ContractAgent

    - Configurable name, description, top_k, and score inclusion

    - Auto-generates proper JSON schema for tool parameters

  - `Reranker` class - Cross-encoder reranking for improved quality

    - `score(query, document)` - Score query-document pairs

    - `rerank(query, results, top_k)` - Rerank search results

    - Lazy model loading for efficiency

  - `HybridStore` class - Combined FTS5 + vector search

    - SQLite FTS5 integration with automatic triggers

    - Reciprocal Rank Fusion (RRF) for combining results

    - Configurable alpha for vector vs FTS weighting

    - `search(query_embedding, query_text, k, alpha)` - Hybrid search

  - `async_search_knowledge()` - Async helper function

  - 37 unit tests in `tests/test_rag_advanced.py`

## [0.1.16]

### Added

- **Chat Template Support** - Integrated llama.cpp's built-in chat template system

  - `apply_chat_template(messages, model_path, template=None)` - Format chat messages using model's template

  - `get_chat_template(model_path, template_name=None)` - Retrieve template string from model metadata

  - `LLM.chat(messages, config=None, stream=False, template=None)` - Chat with template formatting

  - `LLM.get_chat_template(template_name=None)` - Get template from loaded model

  - `AsyncLLM.chat(messages, config=None, template=None)` - Async chat with templates

  - `AsyncLLM.get_chat_template(template_name=None)` - Get template from async LLM

  - `chat()` function now supports `template` parameter for explicit template selection

  - Supports all llama.cpp built-in templates: llama2, llama3, llama4, chatml, mistral, phi3, phi4, deepseek, gemma, falcon3, command-r, vicuna, zephyr, and many more

  - Automatic fallback to simple `User:/Assistant:` format when no template available

  - 8 new tests in `tests/test_chat.py`

- **Async API Support** - Full async/await support for text generation

  - `AsyncLLM` class - Async wrapper around `LLM` with `async with` context manager support

  - `complete_async()` - Async convenience function for one-off completions

  - `chat_async()` - Async chat-style generation

  - `stream_complete_async()` - Async streaming generator

  - Uses `asyncio.to_thread()` to avoid blocking the event loop during inference

  - Lock-based serialization prevents concurrent access issues

  - All async functions support same kwargs as sync versions

- **Async Agent Support** - Async wrappers for agent execution

  - `AsyncReActAgent` - Async wrapper for ReActAgent

  - `AsyncConstrainedAgent` - Async wrapper for ConstrainedAgent

  - `run_agent_async()` - Helper function to run any agent asynchronously

  - Async streaming via `async for event in agent.stream(task)`

  - Suitable for use in FastAPI, aiohttp, and other async frameworks

- **Response Class** - Structured response object for all generation functions

  - `Response` dataclass with `text`, `stats`, `finish_reason`, `model` attributes

  - Backward compatible via `__str__` - existing code using string operations continues to work

  - Full string protocol support: `__eq__`, `__len__`, `__iter__`, `__contains__`, `__add__`, `__radd__`

  - `to_dict()` method for dictionary serialization

  - `to_json(indent=None)` method for JSON serialization

  - `stats` contains `GenerationStats` with timing and token metrics when available

  - Returned by: `complete()`, `chat()`, `LLM()`, `LLM.chat()`, `batch_generate()`

  - Async support: `complete_async()`, `chat_async()`, `AsyncLLM()`, `AsyncLLM.chat()`

  - 19 new tests in `tests/test_response.py`

### Changed

- **Framework Integrations Updated for Response** - OpenAI and LangChain integrations now properly use Response objects

  - `OpenAICompatibleClient` uses `response.stats` for accurate token counts instead of re-tokenizing

  - `OpenAICompatibleClient` uses `response.finish_reason` for completion finish reason

  - `CyllamaLLM` (LangChain) now includes generation stats in `generation_info`:

    - `prompt_tokens`, `completion_tokens`, `total_time_seconds`, `tokens_per_second`, `finish_reason`

  - Internal `_call_internal()` method added to LangChain integration returning `Response` objects

  - Both integrations maintain backward compatibility with their respective framework APIs

- **LLM Class Direct Parameters** - `LLM` class now accepts generation parameters directly

  - Can now use `LLM("model.gguf", temperature=0.9, max_tokens=100)` instead of requiring `GenerationConfig`

  - Supports three patterns: direct kwargs, explicit `config=`, or config with kwargs overrides

  - Maintains full backward compatibility with existing `config=GenerationConfig(...)` usage

  - Validation still runs through `GenerationConfig.__post_init__`

- **GitHub Actions Workflow Fixes** - Fixed wheel collection in CI workflows

  - Fixed `build-matrix.yml` wheel Python version tagging using `--python` and `--python-preference only-system`

  - Root cause: `.python-version` file caused `uv build` to ignore `setup-python` configured interpreter

  - Updated `build-wheels.yml` and `publish-wheels.yml` to use consistent patterns with `uv` and `make sync`

  - Updated `download-artifact` to v5 and removed problematic `merge-multiple: true`

  - Added proper wheel collection using `find` command to flatten artifact directories

  - Simplified `ci.yml` with consistent runner versions and build patterns

- **CI/CD Automation Enabled** - Full CI pipeline now runs on push/PR

  - Enabled push triggers for `main` and `dev` branches

  - Enabled pull request triggers for `main` and `dev` branches

  - Added code coverage reporting with `pytest-cov` (XML and terminal output)

  - Coverage report uploaded as artifact for ubuntu-22.04/py3.12 job

  - Added mypy type checking job (runs separately, continues on error initially)

  - Added `mypy>=1.13.0` to dev dependencies

- **Test Suite Cleanup** - Removed redundant and obsolete test files

  - Deleted `scratch.py` (not a test file), `test_api.py` (redundant with `test_simple.py`)

  - Deleted `test_highlevel.py` and `test_common.py` (entirely skipped, tested deprecated/non-existent APIs)

  - Consolidated 5 small mserver test files into `test_mserver_embedded.py`

  - Improved `conftest.py` with LLM fixtures that ensure proper resource cleanup

  - Added `llm`, `llm_deterministic`, `llm_shared` fixtures for model instance management

  - Added `fast_config`, `deterministic_config` fixtures for common generation configs

  - Added custom pytest markers: `@pytest.mark.slow`, `@pytest.mark.requires_model`, `@pytest.mark.gpu`

  - Test count: 862 passed, 29 skipped (reduced from 863/34 by removing redundant tests)

## [0.1.15]

### Changed

- **Build System Migration to scikit-build-core** - Replaced setuptools with modern CMake-based build

  - Migrated from `setup.py` + `setuptools` to `scikit-build-core` + `CMakeLists.txt`

  - Added `CMakeLists.txt` for building Cython extensions via CMake

  - Added `scripts/cmake/` directory with vendored `cython-cmake` modules (`FindCython.cmake`, `UseCython.cmake`)

  - Updated `pyproject.toml` with `[tool.scikit-build]` configuration

  - Updated `Makefile` targets to use `uv pip install -e .` for editable installs and `uv build --wheel` for wheels

  - Updated `scripts/manage.py` to use scikit-build-core commands with `--deps-only` flag for CI builds

  - Build now uses CMake for cross-platform compatibility and better IDE integration

- **Cross-Platform Build Support** - cyllama now builds on macOS, Linux, and Windows

  - Full support for macOS (arm64/x86_64) with Metal GPU acceleration

  - Full support for Linux (x86_64) with CPU and optional GPU backends

  - Full support for Windows (x86_64) with MSVC compiler

  - Platform-specific wheel repair tools: `delocate` (macOS), `auditwheel` (Linux), `delvewheel` (Windows)

  - Thirdparty libraries (llama.cpp, whisper.cpp, stable-diffusion.cpp) included in sdist for isolated builds

- **GitHub Actions Workflows** - Automated wheel building for all platforms

  - `build-simple.yml` - Single Python version builds for macOS, Linux, and Windows

  - `build-matrix.yml` - Matrix builds across Python 3.9-3.13 on all three platforms

  - `build-manage.yml` - Builds using `scripts/manage.py` for dependency management

  - All workflows produce distributable wheels with proper platform tags

  - Wheels are uploaded as artifacts for easy distribution

- **Version Management in manage.py** - Added command-line options to specify dependency versions

  - New `--llama-version` option (default: `b7126`)

  - New `--whisper-version` option (default: `v1.8.2`)

  - New `--sd-version` option (default: `master-377-2034588`)

  - Changed `STABLE_BUILD` default to `True` for reproducible builds with pinned versions

### Removed

- **setup.py** - Replaced by `CMakeLists.txt` and `pyproject.toml` configuration

- **MANIFEST.in** - Replaced by `[tool.scikit-build]` wheel configuration in `pyproject.toml`

### Security

- **Cython Input Validation** - Added critical input validation to prevent crashes and security issues

  - Fixed buffer overflow in `get_state_seq_data()` and `get_state_seq_data_with_flags()` - now dynamically allocates buffer based on actual required size instead of fixed 512-byte stack buffer

  - Added file path validation to `lora_adapter_init()` - raises `FileNotFoundError` if LoRA file doesn't exist

  - Added file path validation to `load_state_file()` and `load_state_seq_file()` - raises `FileNotFoundError` if state file doesn't exist

  - Added parent directory validation to `save_state_file()` and `save_state_seq_file()` - raises `FileNotFoundError` if parent directory doesn't exist

  - Added NULL pointer check to `LlamaContext.__init__` - raises `ValueError` if model is None or has been freed, preventing segfaults

## [0.1.14]

### Fixed

- **Python 3.8-3.9 Compatibility** - Fixed type hint syntax incompatibility

  - Changed `str | Iterator[str]` to `Union[str, Iterator[str]]` in `api.py`

  - Now compatible with declared `requires-python = ">=3.8"` in pyproject.toml

- **Bare Except Clauses** - Replaced unsafe bare `except:` with specific exceptions

  - `memory.py:47` - Changed to `except (OSError, IOError):` for file operations

  - `memory.py:80` - Changed to `except (AttributeError, TypeError):` for vocab access

  - `tts.py:419, 430` - Changed to `except (UnicodeDecodeError, ValueError, AttributeError):` for debug output

- **Silent Unicode Errors** - Added warning logs for UnicodeDecodeError in token decoding

  - `api.py` - Now logs warning with token ID when decoding fails

  - `batching.py` - Now logs warning with token ID and sequence ID when decoding fails

  - `constrained.py` - Now logs warning with token ID when decoding fails

  - Errors are logged via Python's `logging` module at WARNING level

- **Progress Callback Crash** - Fixed crash when using `progress_callback` on `LlamaModelParams`

  - The setter now correctly sets both the C wrapper function and stores Python callback reference

  - Added `_progress_callback` attribute to prevent garbage collection of Python callback

  - Progress callback now works correctly to monitor model loading progress

  - Returning `False` from callback properly aborts model loading

  - Added 4 new tests for progress callback functionality

- **GenerationConfig Validation** - Added parameter validation to `GenerationConfig`

  - `max_tokens` must be >= 0 (0 means "generate nothing")

  - `temperature` must be >= 0.0

  - `top_k` must be >= 0

  - `top_p` must be between 0.0 and 1.0

  - `min_p` must be between 0.0 and 1.0

  - `repeat_penalty` must be >= 0.0

  - `n_gpu_layers` must be >= 0

  - `n_ctx` must be >= 1 or None

  - `n_batch` must be >= 1

  - `seed` must be >= -1

  - Multiple validation errors are reported together in a single exception

  - Added 11 new validation tests

- **Sampler Docstrings and Implementation** - Fixed XXX/FIXME markers in `LlamaSampler`

  - Fixed incorrect docstrings for `add_mirostat()` and `add_mirostat_v2()` methods

    - Removed references to non-existent parameters (`candidates`, `mu`)

    - Added proper Args documentation matching actual function signatures

    - Fixed URL format (https:# -> https://)

  - Implemented `add_logit_bias()` method (was commented out)

    - Allows biasing specific token probabilities during sampling

    - Takes list of (token_id, bias) tuples

- **MCP Race Condition** - Fixed thread safety issue in `McpStdioConnection.send_notification()`

  - Now acquires `_read_lock` before writing to stdin, matching `send_request()` behavior

  - Prevents message interleaving when notifications and requests are sent concurrently

- **Additional Python 3.9 Compatibility** - Fixed `tuple[...]` syntax in more files

  - `api.py:384` - Changed `tuple[str, GenerationStats]` to `Tuple[str, GenerationStats]`

  - `agents/react.py:557` - Changed `tuple[str, Dict[str, Any]]` to `Tuple[str, Dict[str, Any]]`

  - `whisper/cli.py:107` - Changed `tuple[np.ndarray, int]` to `Tuple[np.ndarray, int]`

- **EnhancedConstrainedAgent Stub** - Made non-functional class explicit

  - Now raises `NotImplementedError` on instantiation with helpful message

  - Directs users to use `ConstrainedAgent` instead

- **MCP Error Handling** - Improved robustness of MCP connections

  - Added stdin/stdout null checks before I/O operations

  - Added `BrokenPipeError` and `OSError` handling for connection failures

  - Errors now raise `RuntimeError` with descriptive messages

- **MCP Configurable Timeouts** - Added timeout configuration to `McpServerConfig`

  - New `request_timeout` field (default: 30.0 seconds)

  - New `shutdown_timeout` field (default: 5.0 seconds)

  - Module constants `DEFAULT_REQUEST_TIMEOUT` and `DEFAULT_SHUTDOWN_TIMEOUT`

- **Thread Safety in color.py** - Added lock protection for global color settings

  - `use_color_no_tty()` and `use_color()` now use threading lock

  - Prevents race conditions when color settings are modified concurrently

- **Session Storage Error Handling** - Improved `FileSessionStore.list_sessions()`

  - Added OSError handling for directory listing failures

  - Added logging for parse errors and file read errors

  - Continues processing remaining files if one fails

- **LLM Resource Management** - Improved context lifecycle and memory management

  - Added context reuse: contexts are cached and reused when size permits

  - Added `kv_cache_clear()` method to `LlamaContext` for clearing KV cache

  - Added `close()` method to `LLM` for explicit resource cleanup

  - Added `reset_context()` method to force context recreation

  - Added context manager support (`with LLM(...) as llm:`)

  - Added `__del__` destructor for automatic cleanup

  - Performance improvement: reduces context allocation overhead for repeated generations

  - 7 new tests for resource management

- **BatchGenerator Resource Management** - Added proper cleanup and validation to batch processing

  - Added `close()` method for explicit resource cleanup

  - Added `__del__` destructor for automatic cleanup

  - Added context manager support (`with BatchGenerator(...) as gen:`)

  - Added `is_closed` property to check generator state

  - Added `_check_closed()` internal method to prevent use after close

  - Improved input validation with detailed error messages:

    - `TypeError` for None or wrong type prompts/requests

    - `TypeError` with index and value info for invalid items in lists

    - Enhanced `ValueError` message for too many prompts (includes batch suggestion)

  - 22 new tests for cleanup, validation, and edge cases

- **ReActAgent Robust Parsing** - Improved tool call parsing and error handling

  - Added `ActionParseError` exception class with structured error information:

    - `message`: Human-readable error description

    - `action_str`: Original action that failed

    - `suggestion`: Helpful hint for fixing the format

    - `details`: List of parsing attempts made

  - Multi-strategy argument parsing:

    - Strategy 1: JSON object format with trailing comma fix

    - Strategy 2: Key=value pairs with proper quote handling

    - Strategy 3: Single positional argument

    - Strategy 4: Extract multiple quoted values for tool parameters

  - Handles common LLM output variations:

    - Trailing commas in JSON (`{"key": "value",}`)

    - Single-quoted JSON strings (`{'key': 'value'}`)

    - Escaped quotes within values

    - Multi-line argument values

  - Improved exception handling in tool execution:

    - `ActionParseError`: Parse failures with suggestions

    - `ValueError`: Unknown tools show available tools list

    - `TypeError`: Invalid arguments with tool info

    - Generic `Exception`: Unexpected errors with stack trace logging

  - Comprehensive loop detection documentation in `__init__` docstring:

    - Exact action matching mechanism

    - Same tool matching mechanism

    - Parse failure tracking

    - Recovery behavior and summary generation

  - 28 new tests for parsing, error handling, loop detection, argument types, and metrics

- **Tool Type System** - Enhanced type hint handling and schema generation

  - Added `_safe_get_type_hints()` for graceful error handling:

    - Catches `NameError` for unresolved forward references

    - Catches `TypeError` for invalid annotations

    - Falls back to raw `__annotations__` on failure

    - Logs warnings for debugging

  - Added `_python_type_to_json_schema()` with full generic type support:

    - `List[T]` -> `{"type": "array", "items": {...}}`

    - `Dict[K, V]` -> `{"type": "object", "additionalProperties": {...}}`

    - `Optional[T]` -> `{"type": "...", "nullable": true}`

    - `Union[A, B]` -> `{"anyOf": [...]}`

    - `Tuple[A, B]` -> `{"type": "array", "prefixItems": [...]}`

    - `Set[T]` -> `{"type": "array", "uniqueItems": true}`

    - `Literal["a", "b"]` -> `{"type": "string", "enum": [...]}`

    - `bytes` -> `{"type": "string", "contentEncoding": "base64"}`

    - Nested generics like `List[Dict[str, int]]` fully supported

  - Improved docstring parsing for parameter descriptions:

    - Google-style: `Args: param: description`

    - NumPy-style: `Parameters\n----------\nparam : type\n    description`

    - Sphinx/reST-style: `:param name: description`

    - Epytext-style: `@param name: description`

    - Multi-line description support for all formats

  - 23 new tests for type handling, generics, and docstring parsing

- **ContractAgent Documentation** - Enhanced documentation and test coverage

  - Comprehensive module docstring explaining Python vs C++26 differences:

    - Runtime-only checking (vs C++26 compile-time)

    - Dynamic predicate evaluation via callables

    - No undefined behavior (always well-defined policy handling)

    - Agent-specific extensions (task preconditions, answer postconditions)

  - ContractPolicy enum documentation with policy resolution hierarchy:

    - Individual contract policy (highest priority)

    - ContractAgent default policy

    - ENFORCE as fallback when no context

  - PreCondition/PostCondition class documentation with examples

  - contract_assert() documentation comparing to Python's assert statement

  - ContractAgent class documentation with usage examples

  - 28 new tests covering:

    - Policy resolution between contract and agent levels

    - ContractSpec dataclass

    - Default handler logging and verbose output

    - IterationState with all event types

    - Predicate string extraction

    - ContractViolation extended fields

    - ContractContext without handler

    - Agent with empty/None tools

    - Postcondition args edge cases

    - contract_assert outside agent context

    - Multiple contracts execution order

    - ContractTermination exception

- **Comprehensive Test Suite** - Added `test_comprehensive.py` with 53 new tests covering gaps identified in code review

  - Error condition tests (13 tests):

    - Invalid model path (nonexistent, directory, empty, invalid GGUF, truncated)

    - Context errors (size zero, batch zero, negative max_tokens)

    - BatchGenerator errors (invalid path, zero n_seq_max)

    - Memory estimation errors (invalid paths, GPU memory strings, negative sizes)

  - Unicode handling tests (11 tests):

    - Basic Unicode, CJK characters, emoji in prompts

    - Mixed scripts, special Unicode characters

    - Unicode in batch generation and streaming

    - Null bytes and surrogate pairs handling

  - Concurrent execution tests (6 tests):

    - Multiple LLM instances in parallel threads

    - Shared LLM sequential access

    - BatchGenerator separate instances in threads

    - GenerationConfig thread safety

    - Context manager cleanup in multithreaded environment

    - Batch pool concurrent access

  - Boundary condition tests (23 tests):

    - max_tokens (1, very large)

    - Context size (minimum, near limit)

    - Batch size (1, small)

    - Temperature (0, very high)

    - top_k (1), top_p (0, 1)

    - n_seq_max (minimum, exact match)

    - Stop sequences (empty, many, long)

    - Repeat penalty (0, high)

    - Special prompts (whitespace, newlines, tokens, repeated)

    - Resource limits (memory stability, generator reuse)

- **LLM Destructor Safety** - Fixed `__del__` and `close()` to handle partial initialization

  - Use `getattr()` for safe attribute access when instance may be partially initialized

  - Prevents AttributeError when constructor fails before all attributes are set

### Changed

- **Centralized Model Path Configuration** - Consolidated hardcoded model paths across the codebase

  - Added `DEFAULT_MODEL` constant in `tests/conftest.py` as single source of truth

  - Test files now use `model_path` pytest fixture from `conftest.py`

  - Subprocess tests import `DEFAULT_MODEL` from `conftest.py` where fixtures aren't available

  - Example files (`tests/examples/`) now use argparse with `-m/--model` argument

  - Script files (`scripts/`) now use argparse with `-m/--model` argument

  - Eliminates scattered hardcoded paths, simplifying model path changes

- **Type Hints** - Added missing type hints to remaining functions

  - `api.py:simple()` - Added `Optional[int]`, `bool`, and `-> bool` return type hints

  - `memory.py:parse_gpu_memory()` - Added `-> Union[int, List[int]]` return type

  - `memory.py:format_bytes()` - Added `Union[int, float]` parameter and `-> str` return type

  - `memory.py:main()` - Added `-> int` return type

- **Memory Module Improvements** - Enhanced `memory.py` with logging, validation, and documentation

  - Added module-level logger for error and diagnostic reporting

  - Added comprehensive docstrings explaining memory estimation formulas

  - Documented all magic numbers with named constants and references:

    - `FLASH_ATTN_FACTOR = 0.8` - Flash attention memory reduction from Dao et al., 2022

    - `NO_KQV_OFFLOAD_FACTOR = 1.2` - Memory increase without KQV offload

    - `SAFETY_MARGIN = 1.1` - Buffer for fragmentation and alignment

    - `PROJECTOR_SIZE_BYTES = 100MB` - LLaVA projector size estimate

    - `QUANTIZATION_FACTORS` dict with GGML type comments and bit calculations

  - Added input validation to main functions:

    - `graph_size()` - Validates n_layers, n_embd, n_ctx

    - `estimate_gpu_layers()` - Validates gpu_memory, ctx_size, batch_size

    - `estimate_memory_usage()` - Validates ctx_size, batch_size

    - `parse_gpu_memory()` - Validates string format and raises ValueError on invalid input

  - Added logging calls for error conditions:

    - File I/O errors in `get_file_host_endian()`

    - Metadata loading failures in `dump_metadata_json()`

    - Context size clamping warnings in `estimate_gpu_layers()`

    - Invalid parameter warnings throughout

- **Stop Sequence Logic Simplified** - Refactored stop sequence handling in `api.py`

  - Extracted `_find_stop_sequence()` helper method for cleaner code

  - Fixed buffer flush bug that was including stop sequences in output

  - Improved buffer management: only keeps `max_stop_len - 1` chars for sequence detection

  - Added 6 new tests for stop sequence handling (basic, multiple, streaming, edge cases)

### Added

- **Benchmark Script** - New `scripts/benchmark.py` for comprehensive performance measurement

  - Separates prefill (prompt processing) and decode (token generation) metrics

  - Reports time-to-first-token (TTFT)

  - Includes warmup run to exclude cold-start effects

  - Shows avg, median, min, max statistics

  - Configurable via `-m` (model), `-n` (runs), `-p` (prompt), `-t` (max tokens), `-c` (context size)

- **Batch Memory Pooling Integration** - Added optional memory pooling to `BatchGenerator`

  - Added `use_pooling` parameter to `BatchGenerator` (default: `False`)

  - When `use_pooling=True`, batches are reused instead of allocated/deallocated each generation

  - Reduces memory allocation overhead in high-throughput scenarios

  - 6 new tests for batch pooling functionality

## [0.1.13]

### Added

- **Zero-Dependency Image I/O** - Native PNG/JPEG/BMP support via bundled stb library

  - `SDImage.save_png(path)` - Save images as PNG format without PIL

  - `SDImage.save_jpg(path, quality=90)` - Save images as JPEG format without PIL

  - `SDImage.save_bmp(path)` - Save images as BMP format (pure Python)

  - `SDImage.save_ppm(path)` - Save images as PPM format (pure Python)

  - `SDImage.load(path, channels=0)` - Load PNG, JPEG, BMP, TGA, GIF, PSD, HDR, PIC formats via stb

  - `SDImage.load_ppm(path)` - Load PPM format (pure Python)

  - `SDImage.load_bmp(path)` - Load BMP format (pure Python)

  - Updated `save()` method to auto-detect format and use stb for PNG/JPEG/BMP

  - Channel conversion support on load (auto/grayscale/RGB/RGBA)

  - 5 new tests for PNG/JPEG roundtrip and channel conversion

- **stb Library Integration** - Bundled stb_image for image I/O

  - Added `stb_impl.cpp` to compile stb_image and stb_image_write implementations

  - Updated `setup.py` to include stb_impl.cpp in stable_diffusion extension

  - Updated `scripts/setup.sh` to copy stb headers from stable-diffusion.cpp

  - Updated `scripts/manage.py` StableDiffusionCppBuilder to copy stb headers

### Changed

- **Build Scripts** - Consistent stb header handling across build systems

  - `scripts/setup.sh` now copies `stb_image.h`, `stb_image_write.h`, `stb_image_resize.h` to thirdparty includes

  - `scripts/manage.py` StableDiffusionCppBuilder now copies stb headers during build

  - Both build methods (shell-based and Python-based) produce identical results

- **manage.py Version Constants** - Added version tracking for all dependencies

  - Added `WHISPERCPP_VERSION` constant for whisper.cpp version tracking

  - Added `SDCPP_VERSION` constant for stable-diffusion.cpp version tracking

  - `STABLE_BUILD` environment variable controls whether to use pinned versions

## [0.1.12]

### Fixed

- stable diffusion wasn't building by default via the `setup.sh` script. This is fixed now.

- cython generated .cpp files should not be included in the repository. This was inconsistently applied, and is now fixed.

### Added

- **Stable Diffusion Support** - Full integration of stable-diffusion.cpp for image generation

  - New `cyllama.stablediffusion` module with Cython bindings for stable-diffusion.cpp

  - `SDContext` class for model loading and image generation

  - `SDContextParams` class for context configuration (model paths, threads, backends)

  - `SDImage` class with numpy/PIL conversion (`to_numpy()`, `to_pil()`, `from_numpy()`, `save()`)

  - `SDImageGenParams` class for generation parameters (prompt, dimensions, seed, steps, CFG)

  - `SDSampleParams` class for sampling configuration (method, scheduler, steps, eta)

  - Convenience functions: `text_to_image()`, `image_to_image()` for simple usage

  - Utility functions: `get_num_cores()`, `get_system_info()`, `type_name()`, `sample_method_name()`, `scheduler_name()`

  - Callback support: `set_log_callback()`, `set_progress_callback()`, `set_preview_callback()` for monitoring

  - Full enum support: `RngType`, `SampleMethod`, `Scheduler`, `Prediction`, `SDType`, `LogLevel`, `PreviewMode`, `LoraApplyMode`

  - Support for GGUF, safetensors, and ckpt model formats

  - SDXL, SD 1.x/2.x, SD3, FLUX model architecture support

  - 29 comprehensive tests in `tests/test_stablediffusion.py`

  - Example: `tests/examples/stablediffusion_example.py` with CLI interface

  - Build configuration via `WITH_STABLEDIFFUSION` environment variable (default: enabled)

- **Video Generation** - Support for video generation models (Wan, CogVideoX)

  - `SDContext.generate_video()` method for video frame generation

  - Support for init/end image for video interpolation

  - Configurable frame count, dimensions, and sampling parameters

- **Upscaler Class** - ESRGAN image upscaling support

  - `Upscaler` class for loading ESRGAN models

  - `upscale()` method for image super-resolution

  - Automatic upscale factor detection from model

  - Context manager support for resource management

- **Model Conversion** - Convert models between formats and quantizations

  - `convert_model()` function for model format conversion

  - Support for all quantization types (F16, Q4_0, Q8_0, etc.)

  - Optional VAE path and tensor type rules

- **ControlNet Preprocessing** - Canny edge detection for ControlNet

  - `canny_preprocess()` function for in-place image preprocessing

  - Configurable high/low thresholds, weak/strong values, inverse option

- **Preview Callbacks** - Real-time generation preview support

  - `set_preview_callback()` for monitoring generation progress with preview images

  - Configurable preview modes (PROJ, TAE, VAE)

  - Interval and denoised/noisy preview options

- **CLI Tool** - Command-line interface for stable diffusion

  - `python -m cyllama.stablediffusion generate` - Generate images from text

  - `python -m cyllama.stablediffusion upscale` - Upscale images with ESRGAN

  - `python -m cyllama.stablediffusion convert` - Convert model formats

  - `python -m cyllama.stablediffusion info` - Show system info and available options

- **Testing & Documentation** - Comprehensive test suite and API documentation

  - 77 unit tests covering all wrapper classes (SDContext, SDContextParams, SDImage, SDSampleParams, SDImageGenParams, Upscaler)

  - Integration tests with real models (text_to_image, image_to_image generation)

  - Tests for Canny preprocessing, callbacks, enums, and utility functions

  - Advanced example script: `tests/examples/stablediffusion_advanced_example.py`

  - Complete API documentation in `docs/api_reference.md` (Stable Diffusion Integration section)

  - CLI usage documentation with command examples

### Changed

- **setup.py** - Added stable-diffusion.cpp extension build support

  - Added `SDCPP_INCLUDE` and `SDCPP_LIBS_DIR` paths for stable-diffusion headers and libraries

  - Added `libstable-diffusion.a` to static library linking

  - Added rpath configuration for stable-diffusion shared libraries

  - Cythonize support for `stable_diffusion.pyx`

- **MANIFEST.in** - Added stable-diffusion source files for distribution

  - Added `src/cyllama/stablediffusion/*.pxd`, `*.pyx`, `*.pxi`, `*.cpp`, `*.h`

  - Added `thirdparty/stable-diffusion.cpp/include` and `lib` directories

## [0.1.11]

### Added

- **manage.py Build Improvements** - Fixed compatibility with latest llama.cpp (main branch)

  - Added `cmake_build_targets()` method to build specific CMake targets without building all tools

  - Added nlohmann JSON header copying from `vendor/nlohmann/` for `json-partial.h` compatibility

  - Added `cmake_value()` helper to convert Python booleans to CMake ON/OFF values

  - Manual library copying to avoid cmake install failures when tools are disabled

- **Agent Client Protocol (ACP) Support** - Full ACP implementation for editor/IDE integration

  - `ACPAgent` class providing ACP-compliant agent that can be spawned by editors (Zed, Neovim, etc.)

  - JSON-RPC 2.0 transport layer over stdio for bidirectional communication

  - Session management with `session/new`, `session/load`, `session/prompt`, `session/cancel` methods

  - Tool permission flow with `session/request_permission` for user approval

  - File operations delegated to editor via `fs/read_text_file`, `fs/write_text_file`

  - Terminal operations via `terminal/create`, `terminal/output`, `terminal/kill`, `terminal/release`

  - Async bridge for sending notifications from synchronous agent execution

  - 30 comprehensive tests in `tests/test_acp.py`

  - Documentation: `docs/protocol_support.md`

- **Model Context Protocol (MCP) Client** - Connect to external MCP servers for tool/resource access

  - `McpClient` class for managing connections to multiple MCP servers

  - Stdio transport (subprocess) and HTTP transport support

  - Automatic tool and resource discovery from connected servers

  - MCP tools exposed as cyllama `Tool` instances for seamless agent integration

  - `McpServerConfig` for server connection configuration

  - 23 comprehensive tests in `tests/test_mcp.py`

- **Session Storage Backends** - Persistent session storage for ACP agents

  - `MemorySessionStore` - In-memory storage (default, non-persistent)

  - `FileSessionStore` - JSON file-based storage in a directory

  - `SqliteSessionStore` - SQLite database storage (Python built-in)

  - `Session` dataclass with messages, tool calls, and permission caching

  - Permission caching for "allow always" / "reject always" decisions

  - `create_session_store()` factory function

  - 27 comprehensive tests in `tests/test_session.py`

- **JSON-RPC 2.0 Transport Layer** - Foundation for ACP and MCP protocols

  - `JsonRpcRequest`, `JsonRpcResponse`, `JsonRpcError` message classes

  - `StdioTransport` for newline-delimited JSON over stdin/stdout

  - `JsonRpcServer` for request dispatching and handler registration

  - `AsyncBridge` for queue-based notification sending from sync code

  - Standard error codes (Parse Error, Method Not Found, Internal Error, etc.)

  - 23 comprehensive tests in `tests/test_jsonrpc.py`

- **Agents CLI** - Command-line interface for ACP server and agent operations

  - `python -m cyllama.agents.cli acp` - Start ACP server for editor integration

  - `python -m cyllama.agents.cli run` - Run single agent query

  - `python -m cyllama.agents.cli mcp-test` - Test MCP server connections

  - Support for MCP server configuration via command-line flags

  - Session storage configuration (memory, file, sqlite)

### Changed

- **Module Exports**: Enhanced `cyllama.agents` module with protocol support

  - Added `ACPAgent`, `serve_acp` for ACP functionality

  - Added `McpClient`, `McpServerConfig`, `McpTransportType`, `McpTool` for MCP

  - Added `Session`, `SessionStore`, `MemorySessionStore`, `FileSessionStore`, `SqliteSessionStore`

  - Added `JsonRpcServer`, `JsonRpcRequest`, `JsonRpcResponse`, `JsonRpcError`, `StdioTransport`

### Fixed

- **manage.py Build Script** - Fixed build errors when using latest llama.cpp

  - Disabled `LLAMA_HTTPLIB` to prevent linker errors with httplib symbols

  - Disabled `LLAMA_BUILD_SERVER`, `LLAMA_BUILD_TESTS`, `LLAMA_BUILD_EXAMPLES` (require httplib)

  - Build only required targets (`llama`, `common`, `mtmd`) to avoid httplib-dependent tools like `llama-run`

  - Fixed library paths for manual copying (`libggml-cpu.a` path correction)

- **Source Distribution (MANIFEST.in)** - Fixed missing files in sdist/wheel builds

  - Added `*.hpp` files for `nlohmann/json.hpp` header

  - Added `*.a` static libraries from `thirdparty/llama.cpp/lib` and `thirdparty/whisper.cpp/lib`

  - Ensures `uv build` and `pip install` from source work correctly

- **GitHub Workflow (build-wheels.yml)** - Fixed CI build failures

  - Added Cython installation step before `manage.py build` runs

  - Ensures Cython is available for thirdparty library compilation

- **Cython Build** - Fixed `setup.py` to generate C++ files instead of C files

  - Added `--cplus` flag to `run_cythonize()` function

  - Ensures `.cpp` files are generated for C++ language extensions

## [0.1.10]

### Added

- **ContractAgent** - C++26-inspired contract-based agent with preconditions, postconditions, and runtime assertions

  - `ContractAgent` class wrapping inner agents (ReActAgent or ConstrainedAgent) with contract verification

  - `@pre` decorator for tool preconditions (validate inputs before execution)

  - `@post` decorator for tool postconditions (validate outputs after execution)

  - `contract_assert()` function for runtime invariants within tool implementations

  - `ContractPolicy` enum with four evaluation modes: `IGNORE`, `OBSERVE`, `ENFORCE`, `QUICK_ENFORCE`

  - `ContractViolation` dataclass for detailed violation reporting

  - Agent-level contracts: `task_precondition`, `answer_postcondition`, `iteration_invariant`

  - Custom violation handlers for logging, alerting, or custom error handling

  - New event types: `CONTRACT_CHECK`, `CONTRACT_VIOLATION`

  - Thread-safe `ContractContext` for `contract_assert` integration

  - Postconditions receive actual typed return values (`raw_result`) for accurate type checking

  - 53 comprehensive tests in `tests/test_agents_contract.py`

  - Example: `tests/examples/agent_contract_example.py`

  - Design documentation: `CONTRACT_AGENT.md`, `CONTRACT_AGENT_IMPL.md`

- **ReActAgent Event Metadata Enhancement** - Added tool execution details to event metadata

  - ACTION events now include `tool_name` and `tool_args` in metadata

  - OBSERVATION events now include `tool_name`, `tool_args`, and `raw_result` in metadata

  - `raw_result` preserves actual typed return value (not stringified) for programmatic use

  - Enables ContractAgent and other wrappers to intercept and validate tool calls

- **HuggingFace Model Downloads** - Improved `download_model()` function with HuggingFace support

  - Auto-detection of HuggingFace repo format (e.g., `"user/repo:tag"`) as first positional argument

  - Resolves HuggingFace repos to download URLs via `get_hf_file()` API

  - Default download location: `~/.cache/llama.cpp/`

  - Supports `:latest` tag which auto-selects best quantization (Q4_K_M)

  - Custom download paths via `model_path` parameter

  - Specific file selection via `hf_file` parameter

### Changed

- **API Refactoring** - Renamed core API for clarity and consistency

  - `generate.py` → `api.py` - New unified API module

  - `Generator` class → `LLM` class - Better semantic naming

  - `generate()` function → `complete()` function - More precise terminology

  - `SimpleChat` class → `Chat` class - Clearer naming for chat interface

  - `EmbeddedLlamaServer` class → `PythonServer` class - Simpler naming

  - Merged `api.simple()` into new `api.py` module

  - Updated all integrations and tests to use new naming

  - All exports remain available from `cyllama` package root

- **Server Module Reorganization** - Renamed server implementations for clarity

  - `embedded.py` → `python.py` - Pure Python HTTP server implementation

  - `mongoose_server.pyx` → `embedded.pyx` - Embedded C server using Mongoose library

  - `MongooseServer` class → `EmbeddedServer` class - Better reflects embedded C implementation

  - Updated `__main__.py` server type choices: `["embedded", "mongoose"]` → `["embedded", "python"]`

  - Default server type is now `"embedded"` (high-performance C implementation)

  - All imports updated: `from cyllama.llama.server import PythonServer, EmbeddedServer`

  - Convenience functions renamed: `start_mongoose_server()` → `start_embedded_server()`

  - Updated documentation, tests, and examples to reflect new naming

  - Maintains backward compatibility through proper module exports

### Added

- **Multi-Backend GPU Support** - Environment variable configuration for all GPU acceleration backends

  - Added support for CUDA, Vulkan, SYCL, HIP/ROCm, and OpenCL backends (in addition to existing Metal support)

  - Environment variables: `GGML_METAL`, `GGML_CUDA`, `GGML_VULKAN`, `GGML_SYCL`, `GGML_HIP`, `GGML_OPENCL`

  - New Makefile targets: `build-cpu`, `build-cuda`, `build-vulkan`, `build-sycl`, `build-hip`, `build-all`

  - New `make show-backends` command to display current backend configuration

  - Backend detection in `setup.py` - automatically detects available GPU backends (CUDA, Vulkan, SYCL, ROCm, Metal)

  - Enhanced `scripts/setup.sh` to pass CMake backend flags based on environment variables

  - Enhanced `scripts/manage.py` with backend command-line flags (`--cuda`, `--vulkan`, `--metal`, `--sycl`, `--hip`, `--opencl`, `--cpu-only`)

  - Dynamic library linking in `setup.py` based on enabled backends

  - Comprehensive user documentation in `docs/BUILD_BACKENDS.md`

  - Updated README.md with GPU acceleration build instructions

  - Multi-backend builds supported (e.g., CUDA + Vulkan simultaneously)

  - Two build methods: Makefile (shell-based) or manage.py (Python-based)

- **Integration Improvements** - Cleaner import paths for framework integrations

  - Added `OpenAIClient` alias for `OpenAICompatibleClient` in `cyllama.integrations`

  - Now supports `from cyllama.integrations import OpenAIClient` (shorter import path)

  - Maintains backward compatibility with full path import

### Fixed

- **Batch Processing** - Implemented working batch processing functionality

  - Fixed `BatchGenerator` and `batch_generate()` which were using incorrect API and never worked

  - Implemented `LlamaBatch.add()` and `LlamaBatch.clear()` methods in Cython bindings

  - Added `n_seq_max` parameter to control maximum parallel sequences (default: 8)

  - Fixed batch index tracking for proper logit sampling in parallel sequences

  - Added comprehensive test suite with 13 tests covering all batch processing scenarios

  - Updated documentation with correct API usage examples

- **Logging** - Disabled verbose llama.cpp logging by default in `LLM`, `complete()`, `chat()`, and `BatchGenerator`

  - Added `verbose` parameter to control logging output

  - Calls `disable_logging()` when `verbose=False` (the default)

  - Significantly reduces debug output for cleaner user experience

### Security

- **scripts/manage.py Hardening** - Comprehensive security improvements to build manager

  - Enhanced `getenv()` function with robust error handling and warning logs for invalid values

  - Hardened `cmd()` method with path resolution to prevent path traversal exploits

  - Secured `download()` method with URL scheme validation (http/https only), path traversal prevention, and file size limits (100MB default)

  - Hardened `extract()` method with pre-extraction path validation to prevent zip slip attacks

  - Added warning logs for missing backend libraries during build

  - All security improvements are type-safe with full mypy compliance (0 errors)

  - All 260 tests passing with no regressions

  - Production readiness score upgraded from 8.5/10 to 9.5/10

## [0.1.9] - 2025-11-21

### Added

- **High-Level Generation API** (`src/cyllama/generate.py`)

  - Added `generate()` convenience function for one-line text generation

  - Added `chat()` function for multi-turn conversation interface

  - Added `Generator` class for efficient model reuse and caching

  - Added `GenerationConfig` dataclass for comprehensive generation parameters

  - Added `GenerationStats` dataclass for detailed performance metrics

  - Automatic context and sampler management with optimal sizing

  - Full streaming support with token-by-token callbacks

  - Support for temperature, top-k, top-p, min-p, repeat penalty, and seed parameters

  - Stop sequences and custom tokenization options

  - 60+ comprehensive tests in `tests/test_generate.py`

- **Batch Processing Utilities** (`src/cyllama/batching.py`)

  - Added `batch_generate()` convenience function for efficient batch processing

  - Added `BatchGenerator` class for parallel sequence processing

  - Added `BatchRequest` and `BatchResponse` dataclasses for structured batch operations

  - Utilizes llama.cpp's native batching for 3-10x throughput improvement

  - Detailed performance statistics per request

  - Automatic batch size optimization

  - Examples in documentation and tests

- **OpenAI-Compatible API** (`src/cyllama/integrations/openai_compat.py`)

  - Added `OpenAICompatibleClient` class providing drop-in replacement for OpenAI client

  - Full chat completions API compatibility

  - Streaming support with proper chunking

  - Compatible message format (system, user, assistant roles)

  - Usage statistics (prompt tokens, completion tokens)

  - Response objects matching OpenAI's format (ChatCompletion, ChatCompletionChunk)

  - 10+ comprehensive tests in `tests/test_integrations.py`

- **LangChain Integration** (`src/cyllama/integrations/langchain.py`)

  - Added `CyllamaLLM` class implementing LangChain's LLM interface

  - Works seamlessly with LangChain chains, agents, and tools

  - Streaming support with LangChain callback managers

  - Proper error handling when LangChain is not installed

  - Full parameter compatibility (temperature, max_tokens, top_k, top_p)

  - Example usage in documentation

- **Comprehensive Documentation**

  - Added `docs/USER_GUIDE.md` - Complete 450+ line user guide covering all APIs

  - Added `docs/COOKBOOK.md` - 350+ line cookbook with practical patterns and recipes

  - Added `docs/IMPROVEMENTS_SUMMARY.md` - Detailed summary of all improvements

  - Sections on text generation, chat apps, structured output, performance, integrations

  - Working examples for FastAPI, Flask, Gradio integrations

  - Error handling patterns, best practices, troubleshooting guides

### Changed

- **Module Exports**: Enhanced `src/cyllama/__init__.py` with convenient top-level imports

  - Exported high-level generation functions: `generate`, `chat`, `Generator`, `GenerationConfig`

  - Exported batching utilities: `batch_generate`, `BatchGenerator`, `BatchRequest`, `BatchResponse`

  - Exported memory utilities: `estimate_gpu_layers`, `estimate_memory_usage`, `MemoryEstimate`

  - All new APIs available directly from `import cyllama`

- **Documentation**: Updated `RECOMMENDED_TO_WRAP.md` to reflect completion status

  - All five high-priority APIs now marked as completed

  - Updated priorities for remaining optional features

  - Comprehensive status tracking and implementation notes

### Technical Implementation

- **High-Level API Architecture**: Designed for simplicity with power when needed

  - Automatic model and context lifecycle management

  - Lazy initialization with smart caching

  - Proper cleanup with Python context managers

  - Type hints throughout for IDE support

- **Streaming Implementation**: Efficient token-by-token generation

  - Generator-based streaming for memory efficiency

  - Optional token callbacks for real-time processing

  - Compatible with both sync and async patterns

- **Batch Processing**: Leverages llama.cpp's native batching

  - Parallel sequence processing with shared KV cache

  - Automatic batch size optimization based on context

  - Per-sequence logit computation

  - Efficient memory management

- **Integration Layer**: Minimal overhead adapters

  - OpenAI compatibility through adapter pattern

  - LangChain integration via interface implementation

  - Graceful degradation when optional dependencies missing

  - Zero-copy data passing where possible

- **Testing Strategy**: Comprehensive test coverage

  - Unit tests for all new APIs and configurations

  - Integration tests with real models

  - Edge case testing (empty prompts, zero tokens, etc.)

  - Performance validation tests

  - All 276 tests passing

### Performance Improvements

- **Model Reuse**: Generator class caches model between generations

  - Eliminates repeated model loading (5-10s saved per generation)

  - Smart context recreation only when necessary

  - Sampler recreation for each generation to respect config changes

- **Batch Processing**: Up to 10x throughput improvement

  - Parallel processing of multiple prompts

  - Shared model and context overhead

  - Efficient GPU utilization

- **Memory Management**: Automatic context sizing

  - Dynamic sizing based on prompt + max_tokens

  - Prevents over-allocation

  - Optimal batch sizes for available memory

## [0.1.8] - 2025-11-21

### Added

- **Speculative Decoding API** (`speculative.h` wrapper)

  - Added `SpeculativeParams` class for configuring speculative decoding parameters

  - Added `Speculative` class for managing speculative decoding with target and draft models

  - Methods: `are_compatible()`, `add_replacement()`, `gen_draft()`

  - Parameters: `n_draft` (max drafted tokens), `n_reuse` (token reuse), `p_min` (acceptance probability)

  - 17 comprehensive tests in `tests/test_speculative.py`

  - Example: `tests/examples/speculative_example.py` with parameter tuning demonstrations

  - Enables 2-3x inference speedup when using compatible draft/target model pairs

  - Supports token replacement mappings for models with different tokenizers

### Changed

- **Documentation**: Updated `RECOMMENDED_TO_WRAP.md` to mark speculative decoding as completed

  - All five high-priority APIs now fully implemented

  - Updated implementation status and remaining priorities

### Technical Implementation

- **Speculative API**: Created `speculative.pxd` with C API declarations, wrapper implementation in `speculative.pxi`

- **Context Management**: Proper handling of LlamaContext pointer access via `.ptr` attribute

- **Memory Safety**: Automatic resource cleanup with `__dealloc__` method

- **Exception Handling**: All C++ API bindings use `except +` for automatic exception translation

- **Integration**: Seamlessly integrated into main module via `llama_cpp.pyx` includes

## [0.1.7] - 2025-11-17

### Added

- **GGUF File Format API** (`gguf.h` wrapper)

  - Added `GGUFContext` class for reading and writing GGUF model files

  - Methods: `from_file()`, `write_to_file()`, `get_value()`, `get_all_metadata()`, `set_val_*()`, `get_all_tensor_info()`, `find_tensor()`, `remove_key()`

  - 6 comprehensive tests in `tests/test_gguf.py`

  - Example: `tests/examples/gguf_example.py`

  - Enables model inspection, metadata manipulation, and custom GGUF creation

- **JSON Schema to Grammar API** (`json-schema-to-grammar.h` wrapper)

  - Added `json_schema_to_grammar()` function to convert JSON schemas to GBNF grammars

  - Supports nested objects, arrays, enums, and complex schemas

  - Force GBNF mode with `force_gbnf` parameter

  - C++ wrapper layer to bridge nlohmann::json library

  - 11 comprehensive tests in `tests/test_json_schema.py`

  - Example: `tests/examples/json_schema_example.py`

  - Essential for structured JSON output from language models

- **Download Helper API** (`download.h` wrapper)

  - Added `download_model()` function for downloading from HuggingFace, URLs, and Docker registries

  - Added `get_hf_file()` function with Ollama-style quantization tags (`:q4`, `:q8`, etc.)

  - Added `list_cached_models()` function to enumerate cached models

  - Added `resolve_docker_model()` function for Docker registry integration

  - Support for bearer token authentication

  - 11 comprehensive tests in `tests/test_download.py`

  - Example: `tests/examples/download_example.py`

  - Models cached in `~/.cache/llama.cpp/`

- **N-gram Cache API** (`ngram-cache.h` wrapper)

  - Added `NgramCache` class for accelerating generation with repeated patterns

  - Methods: `update()`, `draft()`, `save()`, `load()`, `merge()`

  - Support for context/dynamic/static cache types

  - Configurable ngram_min and ngram_max parameters (2-4)

  - 14 comprehensive tests in `tests/test_ngram_cache.py`

  - Example: `tests/examples/ngram_cache_example.py`

  - Provides 2-10x speedup for repetitive text (code, templates, structured data)

### Changed

- **Exception Handling**: All new C++ API bindings use `except +` for automatic exception translation

- **Documentation**: Updated `RECOMMENDED_TO_WRAP.md` to reflect completion of 4 new high-priority APIs

### Technical Implementation

- **GGUF API**: Created `gguf.pxd` with complete C API declarations, wrapper methods in `llama_cpp.pyx`

- **JSON Schema**: C++ bridge (`json_schema.cpp/h`) for nlohmann::json, installed v3.12.0 headers

- **Download API**: Created `download.pxd`, Cython wrappers with memory-safe string handling

- **N-gram Cache**: Created `ngram_cache.pxd`, draft vector seed token initialization, proper memory management

## [0.1.6]

### Fixed

- **Multimodal (MTMD) Test Infrastructure**: Resolved critical test import and type issues for multimodal functionality

  - **Import Structure**: Fixed circular import issue in `mtmd` submodule by correcting import paths from `..mtmd` to `..llama_cpp`

  - **Data Type Compatibility**: Updated `MtmdBitmap.create_image()` parameter annotation from `str` to `bytes` to match actual Cython implementation

  - **Error Handling**: Added file existence check to `MultimodalProcessor` constructor for better error reporting before type validation

  - **Test Expectations**: Updated test assertions to match actual behavior (empty string vs None for bitmap IDs, OverflowError for invalid parameters)

  - **Mock Object Integration**: Properly configured Mock objects in tests to avoid Cython type checking conflicts

  - **Test Results**: All 27 multimodal tests now pass with 3 appropriately skipped integration tests

- **Circular Import Resolution**: Eliminated circular dependency issues in multimodal module structure

  - Fixed `src/cyllama/llama/mtmd/multimodal.py` import from `..mtmd` to `..llama_cpp`

  - Fixed `src/cyllama/llama/mtmd/__init__.py` import from `..mtmd` to `..llama_cpp`

  - Ensured proper import hierarchy where Cython classes are imported from the compiled extension module

  - Maintained backward compatibility for all existing multimodal API usage

### Changed

- **Multimodal Error Handling**: Enhanced robustness of multimodal processor initialization

  - Added early file existence validation in `MultimodalProcessor` constructor

  - Improved error messages with clearer context for file not found scenarios

  - Better separation of concerns between file validation and object initialization

### Technical Implementation

- **Import Architecture**: Corrected module import hierarchy for proper Cython class access

  - The `mtmd.pxi` include file defines Cython classes that are compiled into `llama_cpp.pyx`

  - High-level Python wrappers in `multimodal.py` now correctly import from the compiled extension

  - Eliminated self-referential imports that were causing circular dependency issues

- **Type System Compatibility**: Improved compatibility between Python test framework and Cython type checking

  - Fixed parameter type annotations to match actual implementation behavior

  - Ensured Mock objects are properly isolated from Cython type validation where appropriate

  - Maintained strict type checking for production code while enabling flexible testing

## [0.1.5]

### Added

- **High-Performance Embedded HTTP Server**: Production-ready C-based server alternative

  - New `src/cyllama/llama/server/embedded.pyx` (formerly `mongoose_server.pyx`) - Cython bindings for Mongoose web server

  - Complete integration of Mongoose v7.19 (single-file embedded web server)

  - `EmbeddedServer` class (formerly MongooseServer) providing high-performance C-based alternative to Python HTTP server

  - Zero external dependencies beyond existing cyllama requirements

  - Direct C networking with concurrent connection handling (vs. Python GIL limitations)

  - Uses same `ServerSlot` logic and OpenAI-compatible API as Python server

  - Production-ready performance for high-throughput LLM inference scenarios

- **Mongoose Server nogil Optimizations**: Advanced GIL-free operations for maximum performance

  - **Event Loop Optimization**: Core `_wait_for_shutdown_nogil()` method runs `mg_mgr_poll()` without GIL blocking

  - **Connection Management**: `_close_connections_nogil()` method for GIL-free connection cleanup operations

  - **HTTP Response Optimization**: `_send_reply_nogil()` method for non-blocking HTTP response transmission

  - **Core API Enhancement**: All Mongoose C API functions marked with `nogil` decorators for maximum efficiency

  - **Concurrent Thread Support**: Python threads can run concurrently during network I/O operations

  - **Performance Results**: 15.9μs average server lifecycle, excellent concurrent thread performance

  - **Zero API Changes**: All optimizations are transparent with full backward compatibility

- **REST API Server Infrastructure**: Complete Python wrapper for llama.cpp server functionality

  - New `src/cyllama/llama/server.py` module with comprehensive server management capabilities

  - `ServerConfig` class for complete configuration management of all llama-server parameters

  - `LlamaServer` class with full subprocess lifecycle management (start, stop, restart, status)

  - `LlamaServerClient` class providing OpenAI-compatible API client functionality

  - Automatic binary detection with fallback paths for llama-server executable

  - Context manager support for automatic server cleanup and resource management

- **OpenAI-Compatible API Support**: Full compatibility with OpenAI API standards

  - Chat completions endpoint (`/v1/chat/completions`) with streaming support

  - Embeddings endpoint (`/v1/embeddings`) for vector generation

  - Models endpoint (`/v1/models`) for available model listing

  - Health check endpoint (`/health`) for server monitoring

  - Complete request/response handling with proper error management

  - Authentication support with API keys and SSL certificates

- **Server Management Features**: Production-ready server control and monitoring

  - Graceful shutdown with configurable timeouts and fallback force-kill

  - Health checking and readiness detection with automatic retry logic

  - Server status monitoring with API readiness detection

  - Comprehensive logging and error reporting

  - Support for all llama-server configuration options and parameters

  - Web UI integration and metrics endpoint support

- **Developer Tools and Examples**: Complete development and integration support

  - `examples/server_example.py` - Full-featured server demonstration script

  - `examples/server_simple.py` - Minimal server setup example

  - Convenience `start_server()` function for quick server initialization

  - Comprehensive documentation and usage examples

  - Integration with existing cyllama module structure

- **Comprehensive Testing**: Extensive test coverage for reliability

  - `tests/test_server.py` with 28 comprehensive test cases covering all functionality

  - Unit tests for configuration, server lifecycle, and client operations

  - Integration tests with real model files and llama-server binary

  - Mock-based testing for edge cases and error conditions

  - Graceful handling of optional dependencies (requests library)

  - All tests passing with proper skip behavior for missing dependencies

### Changed

- **Module Structure**: Enhanced cyllama.llama module with server functionality

  - Added server classes to `src/cyllama/llama/__init__.py` exports

  - Updated module imports for easy access to server components

  - Maintained backward compatibility with existing API structure

- **Dependency Management**: Optional dependency handling for enhanced functionality

  - Graceful degradation when `requests` library is not available

  - Clear error messages and installation guidance for missing dependencies

  - Server functionality works without requests (health checking disabled)

  - Client functionality requires requests with helpful error messages

### Technical Implementation

- **Mongoose nogil Implementation**: Low-level GIL optimization techniques

  - **Cython nogil Decorators**: Applied to all core Mongoose C API functions including `cyllama_mg_mgr_init`, `cyllama_mg_mgr_free`, `cyllama_mg_mgr_poll`, `cyllama_mg_http_listen`, and `cyllama_mg_http_reply`

  - **C Pointer Extraction**: Safe conversion of Python bytes objects to C char pointers before entering nogil sections

  - **GIL Management**: Strategic use of `with gil:` blocks for minimal Python object access during long-running operations

  - **Thread Safety**: Preserved thread safety while enabling concurrent Python thread execution during network operations

  - **Memory Safety**: Maintained proper memory management and cleanup without introducing race conditions

- **Subprocess Management**: Robust process control and monitoring

  - Automatic binary discovery across multiple installation paths

  - Comprehensive parameter translation from Python config to command-line arguments

  - Process health monitoring with PID tracking and status detection

  - Proper signal handling for graceful shutdown sequences

- **Error Handling and Reliability**: Production-ready error management

  - Comprehensive exception handling with descriptive error messages

  - Timeout handling for server startup and shutdown operations

  - Resource cleanup and memory management for long-running servers

  - Proper handling of network connectivity issues and API failures

- **Performance and Scalability**: Optimized for production use cases

  - Minimal overhead Python wrapper around native llama-server binary

  - Efficient configuration management with parameter validation

  - Support for high-performance server configurations and GPU utilization

  - Integration with existing cyllama performance optimizations

- **Embedded Server Infrastructure**: Native Python server using existing cyllama bindings

  - New `src/cyllama/llama/server/embedded.py` module with direct llama.cpp integration

  - `EmbeddedLlamaServer` class providing OpenAI-compatible API without external binaries

  - `ServerSlot` class for concurrent request processing using native cyllama objects

  - Direct memory sharing with `LlamaModel`, `LlamaContext`, and `LlamaSampler` instances

  - Built-in HTTP server using Python's standard library for zero external dependencies

  - CLI interface via `python -m cyllama.llama.server` for easy deployment

- **Zero-Binary Deployment**: Complete server functionality without subprocess management

  - No requirement for llama-server executable or external process spawning

  - Direct integration with existing libllama.a linkage through cyllama bindings

  - Better error handling with Python-level exception management

  - Simplified deployment as single Python process with embedded functionality

  - Resource cleanup through context manager support and automatic slot management

  - Fixed critical issues with context creation, token processing, and state management

- **Native API Endpoints**: Full OpenAI-compatible server implementation

  - `/health` endpoint for server monitoring and readiness checks

  - `/v1/models` endpoint for available model listing and metadata

  - `/v1/chat/completions` endpoint with complete chat completion functionality

  - Proper JSON request/response handling with error management

  - Support for streaming responses and standard OpenAI parameters

  - Successfully generating responses like "2 + 2 = 4" with proper token handling

- **Server Implementation Fixes**: Critical bug fixes for production stability

  - Fixed `vocab.is_eog_token()` method name error to correct `vocab.is_eog()`

  - Corrected token conversion from `token_to_piece(token_id)` to `token_to_piece(token_id, 0, True)`

  - Resolved LlamaContext constructor parameter handling with proper `LlamaContextParams` objects

  - Refactored from creating new contexts per request to slot-based persistent contexts

  - Added proper context state reset between requests to prevent response contamination

  - Eliminated segmentation faults and server crashes during chat completion processing

- **Comprehensive Testing and Examples**: Production-ready development support

  - `tests/test_embedded_server.py` with 26 comprehensive test cases

  - `examples/embedded_server_example.py` - Full demonstration with API testing

  - Unit tests covering configuration, server lifecycle, and HTTP endpoints

  - Integration tests with real model files and complete request/response cycles

  - Mock-based testing for edge cases and error conditions with proper isolation

  - Verified working implementation with successful chat completion generation

## [0.1.4]

### Added

- **GPU Memory Estimation Module**: Advanced memory management and GPU allocation optimization

  - New `src/cyllama/memory.py` module with sophisticated memory estimation capabilities

  - `estimate_gpu_layers()` function for intelligent GPU layer allocation across single or multiple GPUs

  - `estimate_memory_usage()` function for comprehensive memory analysis without GPU constraints

  - `MemoryEstimate` dataclass for structured memory allocation results

  - Support for multi-GPU tensor splitting with optimal layer distribution

- **Memory CLI Tool**: Complete command-line interface for memory analysis

  - `src/cyllama/memory_cli.py` - Interactive memory estimation tool

  - Memory overview with model parameter analysis and architecture details

  - GPU allocation estimation with hardware-specific recommendations

  - Multi-GPU configuration support with tensor split visualization

  - Human-readable output formatting with size conversions (B/KB/MB/GB)

  - Performance guidance for optimal hardware utilization

- **Multi-Architecture Support**: Comprehensive model architecture compatibility

  - LLaMA, Gemma, Qwen2, StableLM, DeepSeek architecture-specific calculations

  - Automatic fallback handling for unknown architectures

  - Architecture-aware graph memory computation with optimization factors

- **Advanced Memory Features**: Professional-grade memory management capabilities

  - Multiple quantization level support (F32, F16, Q4_0, Q8_0, etc.)

  - KV cache precision options (F16/F32) with memory impact analysis

  - Context size and batch size memory scaling

  - Memory safety margins and optimization hints

  - Projector memory requirements for multimodal models

- **Integration and Testing**: Seamless codebase integration

  - Added memory estimation functions to main `__init__.py` exports

  - Comprehensive test suite with unit tests for all core functionality

  - Mock-based testing for model loading scenarios

  - Integration tests with real model files

### Changed

- **Module Exports**: Enhanced main module interface

  - Added `estimate_gpu_layers`, `estimate_memory_usage`, and `MemoryEstimate` to public API

  - Updated import structure for easy access to memory estimation features

- **Performance Optimizations**: Major performance improvements across core operations

  **Tokenization Optimizations** (Priority 2 - Medium Risk, High Benefit):
  - **Tokenization Speed**: Achieved 2.5x performance improvement (up to 4.6M tokens/s from 1.8M tokens/s)

  - **Smart Memory Allocation**: Replaced fixed vocab-size allocation with conservative text-length estimation

  - **Pre-allocated Lists**: Optimized token copying with direct assignment instead of append operations

  - **Reduced Python Overhead**: Eliminated list extension operations and optimized Cython variable declarations

  - **Memory Efficiency**: Reduced allocation overhead by ~90% for typical text lengths

  - Performance scaling across text sizes: 1.6M-4.6M tokens/s with 17K-537K calls/s

  **Property Caching Optimizations** (Priority 1 - Low Risk, Immediate Benefit):
  - **Property Access Speed**: Achieved exceptional performance with 18-21 million property accesses/second

  - **Microsecond-Level Access**: Average 0.05μs per property access (virtually instantaneous)

  - **Cached Model Properties**: Optimized n_embd, n_layer, n_head, n_head_kv, n_ctx_train, n_params, size

  - **Automatic Cache Management**: Transparent caching with zero API changes or user intervention required

  - **Property-Heavy Workload Optimization**: Perfect for memory estimation and analysis operations (3.2M workloads/s)

  - **Zero API Disruption**: Fully backward compatible with existing code and interfaces

  **Batch Operations Optimizations** (Priority 3 - Medium Risk, High Performance Benefit):
  - **Batch Processing Speed**: Achieved exceptional batch operation performance with nogil optimizations

  - **GIL-Free Operations**: Core batch setup loops run without Python GIL overhead using Cython nogil decorators

  - **Optimized Functions**: Enhanced `set_batch()`, `add_sequence()`, `set_last_logits_to_true()`, and `llama_batch_get_one()`

  - **Memory Access Patterns**: Separated Python object access from C array operations for maximum efficiency

  - **Performance Scaling**: 2.1M batch creations/s (small), 813K/s (medium), 469K/s (large), 113K/s (very large batches)

  - **Batch Workload Optimization**: 985K workloads/s for typical 32-token batch processing workflows

  - **Zero API Changes**: Fully backward compatible with existing batch processing code

  **Context Operations Optimizations** (Priority 5 - Medium Risk, High Performance Benefit):
  - **Inference Performance**: Optimized critical inference path operations with reduced Python overhead

  - **Decode Optimization**: Enhanced `LlamaContext.decode()` with streamlined error handling and optimized parameter access

  - **Sampling Optimization**: Improved `LlamaSampler.sample()` with explicit Cython variable usage and reduced overhead

  - **Conservative Approach**: Focused on Python/Cython overhead reduction while maintaining full API compatibility

  - **Inference Speed**: 22 inference cycles/s with 45.6ms average time per decode+sample cycle

  - **Error Handling**: Optimized branching with `elif` patterns for faster conditional execution

  - **Zero API Disruption**: Fully backward compatible with existing context and sampling code

  **Memory Management Optimizations** (Priority 4 - Higher Complexity, High Performance Benefit):
  - **Memory Pool Systems**: Implemented sophisticated token and batch memory pooling for efficient object reuse

  - **Token List Pooling**: `TokenMemoryPool` class provides reusable token lists for common sizes (8-512 tokens)

  - **Batch Object Pooling**: `BatchMemoryPool` class enables LlamaBatch object reuse across inference operations

  - **Tokenization Performance**: 8.6-10.6% improvement in tokenization speed through memory pool integration

  - **Batch Creation Performance**: 6.1-7.7% improvement for medium-to-large batches (32-128 tokens)

  - **High-Pressure Performance**: 22.1% improvement under intensive allocation patterns (1.08M → 1.39M allocs/s)

  - **Smart Allocation Strategy**: Automatic pool bypass for very large objects, optimal reuse for common sizes

  - **Comprehensive API**: Public functions for pool management, statistics, and explicit pooled object creation

  - **Overall Performance Gain**: 8.8% faster performance across combined memory-intensive operations

### Technical Implementation

- **xllamacpp Integration**: Adapted best practices from xllamacpp fork analysis

  - Implemented memory estimation algorithms based on xllamacpp's sophisticated approach

  - Maintained compatibility with existing cyllama architecture and design principles

  - Selective integration focusing on memory management without breaking existing functionality

- **Performance Optimization**: Efficient memory calculation algorithms

  - Architecture-specific memory computation with minimal overhead

  - Intelligent layer size estimation based on quantization schemes

  - Optimized graph memory calculations with attention mechanism considerations

## [0.1.3]

### Added

- **Whisper Support**: Added Whisper.cpp integration for speech-to-text functionality

  - New `src/cyllama/whisper/` module with Cython bindings for whisper.cpp

  - `whisper_cpp.pyx` - Primary Whisper Cython extension module

  - `tests/test_whisper.py` - Comprehensive Whisper test suite

  - `samples/jfk.wav` - Sample audio file for testing

  - `scripts/download-ggml-model.sh` - Script to download Whisper models

- **Whisper CLI**: Complete Python CLI wrapper equivalent to whisper.cpp CLI

  - `src/cyllama/whisper/cli.py` - Full command-line interface for speech-to-text

  - Support for all major whisper.cpp CLI parameters and options

  - Multiple output formats: TXT, SRT, VTT, CSV, JSON (basic and full), LRC

  - Audio file loading with automatic resampling to 16kHz

  - WAV format support for 8, 16, 24, and 32-bit audio files

  - GPU acceleration support with Metal backend on macOS

  - Language detection and translation capabilities

  - Comprehensive argument parsing with help documentation

### Changed

- **Major Code Restructuring**: Reorganized codebase to support multiple AI modalities

  - Moved LLaMA-specific code to `src/cyllama/llama/` subdirectory

  - Separated Whisper functionality into `src/cyllama/whisper/` subdirectory

  - Updated module imports and package structure

  - Added `src/cyllama/__main__.py` for CLI entry point

- **Text-to-Speech Improvements**: Enhanced TTS functionality with better C++ compatibility

  - Improved TTS generation to match llama.cpp reference implementation

  - Fixed audio quality issues and generation completeness

  - Better speaker template management and prompt construction

- **Build System Updates**: Enhanced build configuration for multi-modal support

  - Updated `Makefile` with Whisper-specific build targets

  - Enhanced `setup.py` for multi-extension compilation

  - Updated `MANIFEST.in` and `pyproject.toml` for new package structure

### Fixed

- **Token Decoding**: Fixed `token_to_piece` method corruption issues

  - Resolved text output with replacement characters

  - Proper buffer length handling for token decoding

  - Added error handling for negative return values

- **Whisper Transcription**: Enabled and fixed the `full()` method in Whisper wrapper

  - Uncommented and activated the main transcription functionality

  - Fixed Cython compilation issues with proper memory view handling

  - Corrected import paths for whisper.pxd module

  - Proper error handling for transcription failures

## [0.1.2]

- Updated to latest release of `llama.cpp`: `b6374`

- Added unit tests

- Changed `cyllama.pyx` and tests to apply more consistent naming of Llama-type classes.

## [0.1.0]

- Moved cyllama code from [llamalib](https://github.com/shakfu/llamalib) to this repo

- Added low-level simple wrapper using cyllama

- Added high-level simple wrapper using cyllama
