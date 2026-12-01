# CLI Cheatsheet

Complete reference for all cyllama command-line interfaces.

## Two Ways to Run

| Form | Description |
|------|-------------|
| `cyllama <command>` | Unified CLI (recommended) |
| `python -m cyllama.<module>` | Direct sub-module invocation |

The unified CLI delegates to sub-module CLIs for `server`, `transcribe`, `tts`, `sd`, `agent`, and `memory`. The high-level commands (`generate`, `chat`, `embed`, `rag`) are implemented directly in the unified CLI using the Python API.

---

## cyllama generate

**Alias**: `gen`

Generate text from a prompt.

```bash
cyllama gen -m models/llama.gguf -p "What is Python?" --stream
cyllama gen -m models/llama.gguf -f prompt.txt --json
echo "Hello" | cyllama gen -m models/llama.gguf
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF model |
| `-p, --prompt` | string | | Text prompt |
| `-f, --file` | string | | Read prompt from file (or stdin if `-p` and `-f` omitted) |
| `-n, --max-tokens` | int | 512 | Maximum tokens to generate |
| `--temperature` | float | 0.8 | Sampling temperature |
| `--top-k` | int | 40 | Top-k sampling |
| `--top-p` | float | 0.95 | Nucleus sampling |
| `--min-p` | float | 0.05 | Minimum probability threshold |
| `--repeat-penalty` | float | 1.0 | Repetition penalty (1.0 = disabled) |
| `-ngl, --n-gpu-layers` | int | -1 | GPU layers to offload (-1 = all) |
| `-c, --ctx-size` | int | (auto) | Context window size |
| `-t, --threads` | int | -1 | Threads for generation (-1 = physical cores) |
| `-tb, --threads-batch` | int | -1 | Threads for prompt processing (-1 = physical cores) |
| `--seed` | int | 4294967295 | Random seed (0xFFFFFFFF = random) |
| `--stream` | flag | | Stream tokens to stdout |
| `--json` | flag | | Output as JSON with stats |
| `--stats` | flag | | Show session statistics on exit |
| `--verbose` | flag | | Enable verbose logging |

---

## cyllama chat

Interactive or single-turn chat with a model.

```bash
cyllama chat -m models/llama.gguf                          # interactive
cyllama chat -m models/llama.gguf -p "Explain gravity"     # single-turn
cyllama chat -m models/llama.gguf -s "You are a physicist" # with system prompt
cyllama chat -m models/llama.gguf -n 1024 --template chatml
```

Interactive mode streams tokens by default. Single-turn mode (`-p`) buffers the full response.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF model |
| `-p, --prompt` | string | | Single-turn message (omit for interactive) |
| `-s, --system` | string | | System prompt |
| `--template` | string | | Chat template (e.g. chatml, llama3) |
| `-n, --max-tokens` | int | 512 | Maximum tokens per response |
| `--temperature` | float | 0.8 | Sampling temperature |
| `--top-k` | int | 40 | Top-k sampling |
| `--top-p` | float | 0.95 | Nucleus sampling |
| `--min-p` | float | 0.05 | Minimum probability threshold |
| `--repeat-penalty` | float | 1.0 | Repetition penalty (1.0 = disabled) |
| `-ngl, --n-gpu-layers` | int | -1 | GPU layers to offload (-1 = all) |
| `-c, --ctx-size` | int | 2048 | Context window size |
| `-t, --threads` | int | -1 | Threads for generation (-1 = physical cores) |
| `-tb, --threads-batch` | int | -1 | Threads for prompt processing (-1 = physical cores) |
| `--seed` | int | 4294967295 | Random seed (0xFFFFFFFF = random) |
| `--stream` | flag | | Stream tokens in single-turn mode (`-p`) |
| `--no-stream` | flag | | Buffer full response in interactive mode |
| `--json` | flag | | Output as JSON with stats (requires `-p`) |
| `--stats` | flag | | Show session statistics on exit |
| `--verbose` | flag | | Enable verbose logging |

---

## cyllama embed

Generate embeddings and compute similarity.

```bash
cyllama embed -m models/bge-small.gguf -t "hello world" -t "another text"
cyllama embed -m models/bge-small.gguf -f texts.txt
cyllama embed -m models/bge-small.gguf --dim
cyllama embed -m models/bge-small.gguf --similarity "machine learning" -f corpus.txt --threshold 0.5
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF embedding model |
| `-t, --text` | string | | Text to embed (repeatable) |
| `-f, --file` | string | | Read texts from file (one per line) |
| `-ngl, --n-gpu-layers` | int | -1 | GPU layers to offload (-1 = all) |
| `-c, --ctx-size` | int | 512 | Context window size |
| `--pooling` | choice | mean | Pooling strategy: `mean`, `cls`, `last` |
| `--no-normalize` | flag | | Skip L2 normalization |
| `--dim` | flag | | Print embedding dimensions and exit |
| `--similarity` | string | | Rank texts by similarity to this query |
| `--threshold` | float | 0.0 | Minimum similarity score to display |

---

## cyllama rag

Retrieval-augmented generation over local documents.

```bash
# Single query, ephemeral in-memory index (default)
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    -d docs/ -p "How do I configure X?" --stream

# Interactive mode (omit -p)
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    -f guide.md -f faq.md --sources

# With system instruction and retrieval tuning
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    -d docs/ -s "Answer in one paragraph" -k 3 --threshold 0.4
```

### Persistent index (`--db`)

By default the vector index is held in memory and rebuilt on every run. For corpora large enough that re-embedding is expensive, pass `--db PATH` to persist the index to a SQLite file and reuse it on subsequent runs:

```bash
# First run: index the corpus into a file
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    -f docs/corpus.txt --db ./rag.db

# Subsequent runs: reuse the index, no -f needed
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    --db ./rag.db

# Append more files to the existing index
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    -f docs/new.txt --db ./rag.db

# Rebuild from scratch (e.g. after switching embedding model)
cyllama rag -m models/llama.gguf -e models/bge-small.gguf \
    -f docs/corpus.txt --db ./rag.db --rebuild
```

The DB records the embedding model fingerprint (basename + file size), chunk size, and chunk overlap when it's first created. Reopening with a different embedding model, vector metric, or chunking config raises a clear error rather than silently producing wrong rankings -- pass `--rebuild` to recreate the index against the new config.

### Corpus deduplication (automatic)

Each indexed file is hashed (md5 of its raw bytes) and the hash is recorded in the DB's `embeddings_sources` table. Re-running with the same `-f` files is a no-op on the indexing side -- the files are silently skipped and the user goes straight to query mode. The status line surfaces the skip count:

```bash
$ cyllama rag -m ... -e ... -f corpus.txt --db ./rag.db
128 chunks indexed -> ./rag.db                          # first run

$ cyllama rag -m ... -e ... -f corpus.txt --db ./rag.db
reusing 128 chunks from ./rag.db (1 unchanged)          # second run, dedup fired

$ cyllama rag -m ... -e ... -f corpus.txt -f new.txt --db ./rag.db
3 new chunks appended to ./rag.db (128 existing, 131 total) (1 unchanged)
```

Editing a file in place (same basename, different content) is detected as a hash mismatch and refused with a clear error message -- rename the file (treat it as a new source) or use `--rebuild` to recreate the whole index from the new content. This prevents the index from silently ending up with two versions of the same logical source.

`add_texts` (the directory-loading path used by `-d`) deduplicates the same way, using a `text:<hash-prefix>` synthetic label since text strings don't have a meaningful name.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF generation model |
| `-e, --embedding-model` | string | (required) | Path to GGUF embedding model |
| `-f, --file` | string | | File to index (repeatable) |
| `-d, --dir` | string | | Directory to index (repeatable) |
| `--glob` | string | `**/*` | Glob pattern for directory loading |
| `-p, --prompt` | string | | Single query (omit for interactive) |
| `-s, --system` | string | | System instruction (system prompt in chat mode) |
| `-n, --max-tokens` | int | 512 | Maximum tokens to generate |
| `--temperature` | float | 0.8 | Sampling temperature |
| `-k, --top-k` | int | 5 | Number of chunks to retrieve |
| `--threshold` | float | (none) | Minimum similarity threshold |
| `-ngl, --n-gpu-layers` | int | -1 | GPU layers to offload (-1 = all) |
| `--stream` | flag | | Stream output tokens |
| `--sources` | flag | | Show source chunks with similarity scores |
| `--db` | string | (none) | Path to persistent SQLite vector store |
| `--rebuild` | flag | | Delete `--db` and recreate from `-f`/`-d` |
| `--no-chat-template` | flag | | Use raw-completion path instead of chat template |
| `--show-think` | flag | | Show `<think>` reasoning blocks (default: stripped) |
| `--repetition-threshold` | int | 2 | Stop generation after n-gram repeats this many times (0 disables) |
| `--repetition-ngram` | int | 5 | Word-level n-gram length for repetition detection |
| `--repetition-window` | int | 300 | Number of recent words tracked by the repetition detector |

At least one document source (`-f`/`-d`) **or** an existing `--db` is required.

---

## cyllama server

Start an OpenAI-compatible HTTP server.

**Also**: `python -m cyllama.llama.server`

```bash
cyllama server -m models/llama.gguf
cyllama server -m models/llama.gguf --port 9090 --server-type python
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF model |
| `--host` | string | 127.0.0.1 | Host to bind to |
| `--port` | int | 8080 | Port to listen on |
| `--ctx-size` | int | 2048 | Context window size |
| `--gpu-layers` | int | -1 | GPU layers to offload |
| `--n-parallel` | int | 1 | Number of parallel processing slots |
| `--server-type` | choice | embedded | `embedded` (cpp-httplib, thread pool) or `python` (stdlib `http.server`) |
| `--api-key-file` | string | | File holding the API key clients must send as `Authorization: Bearer <key>`; overrides `CYLLAMA_API_KEY` |

Both server types stream chat completions when the request sets `"stream": true`. Each slot uses physical cores divided by `--n-parallel` as its thread count.

Request fields default as in llama-server: `temperature` 0.8, `top_k` 40, `top_p` 0.95, `min_p` 0.05, a random `seed`, and `max_tokens` up to the context size.

---

## cyllama transcribe

Transcribe audio files using whisper.cpp.

**Also**: `python -m cyllama.whisper.cli`

```bash
cyllama transcribe -m models/ggml-base.en.bin -f audio.wav
cyllama transcribe -m models/ggml-base.en.bin -f audio.wav -l auto -tr
cyllama transcribe -m models/ggml-base.en.bin -f audio.wav -osrt -o output
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-f, --file` | string | | Input audio file (repeatable) |
| `-o, -of, --output, --output-file` | string | | Output file path (repeatable) |
| `-m, --model` | string | models/ggml-base.en.bin | Path to whisper model |
| `-t, --threads` | int | physical cores | Number of threads |
| `-p, --processors` | int | 1 | Number of processors |
| `-l, --language` | string | en | Language code (or `auto`) |
| `-tr, --translate` | flag | | Translate to English |
| `-dl, --detect-language` | flag | | Detect language |
| `--prompt` | string | | Initial prompt |
| `--suppress-regex` | string | | Regular expression of tokens to suppress |
| `-tdrz, --tinydiarize` | flag | | Speaker-turn detection (needs a tdrz model) |
| `-debug, --debug-mode` | flag | | Enable debug mode |

**Timing**:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-ot, --offset-t` | int | 0 | Time offset in milliseconds |
| `-on, --offset-n` | int | 0 | Segment offset |
| `-d, --duration` | int | 0 | Duration in milliseconds |
| `-mc, --max-context` | int | -1 | Maximum context |
| `-ml, --max-len` | int | 0 | Maximum segment length |
| `-sow, --split-on-word` | flag | | Split on word rather than on token |
| `-ac, --audio-ctx` | int | 0 | Audio context size, 0 = all |

**Sampling**:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-bo, --best-of` | int | 5 | Best of N samples |
| `-bs, --beam-size` | int | 5 | Beam search size |
| `-wt, --word-thold` | float | 0.01 | Word probability threshold |
| `-et, --entropy-thold` | float | 2.40 | Entropy threshold |
| `-lpt, --logprob-thold` | float | -1.00 | Log probability threshold |
| `-tp, --temperature` | float | 0.0 | Temperature |
| `-tpi, --temperature-inc` | float | 0.2 | Temperature increment |
| `-nf, --no-fallback` | flag | | No temperature fallback |
| `-nth, --no-speech-thold` | float | 0.6 | No-speech threshold |
| `-sns, --suppress-nst` | flag | | Suppress non-speech tokens |

**Output formats** (flags, all off by default):

| Flag | Format |
|------|--------|
| `-otxt, --output-txt` | Plain text |
| `-ovtt, --output-vtt` | WebVTT |
| `-osrt, --output-srt` | SRT subtitles |
| `-owts, --output-words, --output-wts` | Word timestamps |
| `-ocsv, --output-csv` | CSV |
| `-oj, --output-json` | JSON |
| `-ojf, --output-json-full` | Full JSON with token detail, written to `<base>.json` |
| `-olrc, --output-lrc` | LRC lyrics |

**Display**:

| Flag | Description |
|------|-------------|
| `-np, --no-prints` | Suppress output |
| `-ps, --print-special` | Print special tokens |
| `-pc, --print-colors` | Colorized output |
| `-pp, --print-progress` | Show progress |
| `-nt, --no-timestamps` | Omit timestamps |
| `-ng, --no-gpu` | Disable GPU |
| `-fa, --flash-attn` / `-nfa, --no-flash-attn` | Flash attention on (default) / off |
| `-dtw, --dtw MODEL` | DTW token timestamps with MODEL's alignment heads (`tiny` ... `large.v3.turbo`). Turns flash attention off; `-ojf` then adds `t_dtw` (seconds) per token |
| `-v, --verbose` | Show C-level log output from whisper.cpp/ggml |

---

## cyllama tts

Text-to-speech synthesis.

**Also**: `python -m cyllama.llama.tts`

```bash
cyllama tts -m models/tts.gguf -mv models/vocoder.gguf -p "Hello world"
cyllama tts -m models/tts.gguf -mv models/vocoder.gguf -p "Hello" -o speech.wav
# libmtmd TTS: Qwen3-TTS, Pocket TTS, LFM3-Audio, Chatterbox (backbone + mmproj)
cyllama tts -m models/Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf -mm models/mmproj-Qwen3-TTS-12Hz-1.7B-Base-Q8_0.gguf -p "Hello" -o speech.wav
```

`-mv` selects OuteTTS + WavTokenizer; `-mm` selects libmtmd audio generation. Exactly one is required.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to text-to-codes or backbone model |
| `-mv, --vocoder-model` | string | | OuteTTS: path to codes-to-speech model |
| `-mm, --mmproj` | string | | libmtmd TTS: path to mmproj |
| `-p, --prompt` | string | (required) | Text to synthesize |
| `-o, --output` | string | output.wav | Output WAV file |
| `-c, --context` | int | 8192 (`-mm`: 4096) | Context size |
| `-b, --batch` | int | 8192 (`-mm`: 2048) | Batch size |
| `-ngl, --n-gpu-layers` | int | -1 | GPU layers to offload (-1 = all) |
| `-n, --n-predict` | int | 4096 (`-mm`: 512) | Max tokens, or audio frames with `-mm` |
| `--speaker-file` | string | | OuteTTS: speaker profile JSON; `-mm`: reference audio for voice cloning |
| `--lang` | string | | `-mm` only: language code (Qwen3-TTS, LFM3-Audio) |
| `--voice` | string | first | `-mm` only: predefined voice name; exclusive with `--speaker-file` |
| `--use-guide-tokens` | flag | (on) | Use guide tokens (prevents hallucinations) |
| `--no-guide-tokens` | flag | | Disable guide tokens |

---

## cyllama sd

Stable Diffusion image and video generation.

**Also**: `python -m cyllama.sd`

### Subcommands

- `txt2img` (alias: `generate`) -- Text to image

- `img2img` -- Image to image

- `inpaint` -- Inpainting with mask

- `controlnet` -- ControlNet guided generation

- `video` -- Video generation (Wan, LTX-2, HunyuanVideo, LingBot-Video, MiniMax-H3)

- `upscale` -- ESRGAN upscaling

- `convert` -- Model format conversion

- `info` -- System info

### txt2img / generate

```bash
cyllama sd txt2img -m models/sd.gguf -p "a sunset" -o sunset.png
cyllama sd txt2img --diffusion-model models/z_image.gguf --llm models/qwen.gguf \
    --vae models/ae.safetensors -p "a cat" -H 1024 -W 512 --diffusion-fa
```

### img2img

```bash
cyllama sd img2img -m models/sd.gguf -i input.png -p "oil painting style" --strength 0.7
```

### inpaint

```bash
cyllama sd inpaint -m models/sd.gguf -i input.png --mask mask.png -p "fill with flowers"
```

### controlnet

```bash
cyllama sd controlnet -m models/sd.gguf --control-net models/cn.gguf \
    --control-image edges.png -p "a house" --control-strength 0.9
```

### video

```bash
cyllama sd video -m models/wan.gguf -p "a cat walking" --video-frames 16 --fps 24
```

### Common Model Options

All generation subcommands (`txt2img`, `img2img`, `inpaint`, `controlnet`, `video`) share:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | | Path to model (or use `--diffusion-model`) |
| `--diffusion-model` | string | | Path to diffusion model |
| `--high-noise-diffusion-model` | string | | Path to high-noise diffusion model |
| `--vae` | string | | Path to VAE model |
| `--taesd` | string | | Path to TAESD model (fast preview) |
| `--clip-l` | string | | Path to CLIP-L model |
| `--clip-g` | string | | Path to CLIP-G model |
| `--clip-vision` | string | | Path to CLIP vision model |
| `--t5xxl` | string | | Path to T5-XXL model |
| `--llm` | string | | Path to LLM text encoder |
| `--llm-vision` | string | | Path to LLM vision encoder |
| `--tensor-type-rules` | string | | Tensor type rules |
| `--tokenizer` | string | | `tokenizer.json` path, or `main=FILE,clip-l=FILE,clip-g=FILE`; required for PiD and Lens |

### Common Generation Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-p, --prompt` | string | (required) | Text prompt |
| `-n, --negative` | string | | Negative prompt |
| `-o, --output` | string | output.png | Output path |
| `-W, --width` | int | 512, or the input image's | Image width |
| `-H, --height` | int | 512, or the input image's | Image height |
| `--steps` | int | 20 | Sampling steps |
| `--cfg-scale` | float | 7.0 | Classifier-free guidance scale |
| `-s, --seed` | int | -1 | Random seed (-1 = random) |
| `-b, --batch` | int | 1 | Batch count |
| `--clip-skip` | int | -1 | CLIP skip layers |

### Subcommand-Specific Options

**img2img / inpaint**:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-i, --init-img` | string | (required) | Path to init image |
| `--strength` | float | 0.75 (img2img), 1.0 (inpaint) | Denoising strength (0.0-1.0) |
| `--mask` | string | (inpaint only, required) | Path to mask image (white=inpaint) |

**controlnet**:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--control-net` | string | (required) | Path to ControlNet model |
| `--control-image` | string | (required) | Path to control image |
| `--control-strength` | float | 0.9 | Control strength (0.0-1.0+) |
| `--canny` | flag | | Apply Canny edge detection to control image |

**video**:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--video-frames` | int | 16 | Number of video frames |
| `--fps` | int | 24 | Accepted but has no effect; frames are saved as PNG files |
| `-i, --init-img` | string | | Path to init image |
| `--end-img` | string | | Path to end image (for flf2v) |
| `--moe-boundary` | float | 0.875 | MoE boundary for Wan2.2 |

`video` saves numbered PNG frames, `<output base>_0000.png` onward. It has no `-b`, `--clip-skip`, `--slg-scale`, VAE tiling or preview options. Its `-W`/`-H` default to 512.

### Sampler Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--sampler` | string | | Method: `euler`, `euler_a`, `heun`, `dpm2`, `dpm++2s_a`, `dpm++2m`, `dpm++2mv2`, `ipndm`, `ipndm_v`, `lcm`, `ddim_trailing`, `tcd`, `res_multistep`, `res_2s`, `er_sde`, `euler_cfg_pp`, `euler_a_cfg_pp`, `euler_ge`, `dpm++2m_sde`, `dpm++2m_sde_bt`, `lms` |
| `--scheduler` | string | | Schedule: `discrete`, `karras`, `exponential`, `ays`, `gits`, `sgm_uniform`, `simple`, `smoothstep`, `kl_optimal`, `lcm`, `bong_tangent`, `ltx2`, `logit_normal`, `flux2`, `flux`, `beta`, `llada_image` |
| `--eta` | float | inf | Eta for samplers (inf = auto-resolve per method) |
| `--rng` | choice | | RNG type: `std_default`, `cuda`, `cpu` |
| `--sampler-rng` | choice | | Sampler RNG type |
| `--prediction` | choice | | Prediction type: `eps`, `v`, `edm_v`, `sd3_flow`, `flux_flow`, `sefi_flow`, `minit2i_flow`, `sensenova_u1_flow`, `flux3_flow`, `h3_av_flow`, `ming_image_flow` |

`--sampler` and `--scheduler` also accept the lowercase enum member names (e.g. `dpmpp2m`, `dpmpp2mv2`).

### Guidance Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--slg-scale` | float | 0.0 | Skip layer guidance scale (0=disabled, 2.5 good for SD3.5) |

### Memory Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-t, --threads` | int | -1 (auto) | Number of threads |
| `--max-vram` | string | | Per-device GiB budget: `N` caps at N GiB, `-N` leaves N GiB free, `0` uses live free VRAM; per-device form `cuda0=6,vulkan0=4` |
| `--disable-prefetch` | flag | | Disable async prefetch of the next segment's weights |
| `--disable-segmented-compute` | flag | | Force monolithic graph execution |
| `--backend` | string | | Compute device for all modules (`cuda0`) or per module (`diffusion=cuda0,te=cpu`). Modules: `diffusion`, `te`, `vae`, `clip-vision`, `control-net`, `photomaker`, `upscaler`, `detector` |
| `--params-backend` | string | | Weight residency, same syntax as `--backend` plus `cpu`/`disk` targets |
| `--auto-fit` | choice | (upstream: on) | `on`/`off`; place modules by available memory. A non-empty `--params-backend` disables it |
| `--eager-load` | flag | | Load all params at model-load time instead of lazily |
| `--offload-to-cpu` | flag | | Keep all weights on CPU (low VRAM); alias for `--params-backend cpu` |
| `--clip-on-cpu` | flag | | Keep text encoder weights on CPU; alias for `--params-backend te=cpu` |
| `--vae-on-cpu` | flag | | Keep VAE weights on CPU; alias for `--params-backend vae=cpu` |
| `--control-net-cpu` | flag | | Keep ControlNet weights on CPU; alias for `--params-backend control-net=cpu` |
| `--diffusion-fa` | flag | | Flash attention in diffusion model |
| `--diffusion-conv-direct` | flag | | Direct convolution in diffusion |
| `--vae-conv-direct` | flag | | Direct convolution in VAE |

### VAE Tiling Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--vae-tiling` | flag | | Enable VAE tiling for large images |
| `--vae-tile-size` | string | 256x256 | VAE tile size in pixels, `WxH` |
| `--vae-tile-overlap` | float | 0.5 | VAE tile overlap fraction |

### Preview Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--preview` | choice | none | Preview mode: `none`, `proj`, `tae`, `vae` |
| `--preview-path` | string | ./preview.png | Preview output path |
| `--preview-interval` | int | 1 | Preview interval (steps) |
| `--preview-noisy` | flag | | Preview noisy instead of denoised |
| `--taesd-preview-only` | flag | | Use TAESD only for preview, not final decode |

### Misc Options

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--lora-apply-mode` | choice | | LoRA mode: `auto`, `immediately`, `at_runtime` |
| `--flow-shift` | float | | Flow shift for SD3.x/Wan models |
| `--chroma-disable-dit-mask` | flag | | Disable DiT mask for Chroma |
| `--chroma-enable-t5-mask` | flag | | Enable T5 mask for Chroma |
| `--chroma-t5-mask-pad` | int | | T5 mask pad for Chroma |
| `-v, --verbose` | flag | | Verbose output |
| `--progress` | flag | | Show progress bar |

### upscale

```bash
cyllama sd upscale -m models/esrgan.gguf -i input.png -o output.png
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to ESRGAN model |
| `-i, --input` | string | (required) | Input image path |
| `-o, --output` | string | (required) | Output image path |
| `-f, --factor` | int | (model default) | Upscale factor |
| `-r, --repeats` | int | 1 | Upscale repeats |
| `-t, --threads` | int | -1 (auto) | Number of threads |
| `-v, --verbose` | flag | | Verbose output |

### convert

```bash
cyllama sd convert -i models/sd.safetensors -o models/sd.gguf -t q8_0
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-i, --input` | string | (required) | Input model path |
| `-o, --output` | string | (required) | Output model path |
| `-t, --type` | string | f16 | Output type: `f32`, `f16`, `q4_0`, `q4_1`, `q5_0`, `q5_1`, `q8_0`, etc. |
| `--vae` | string | | Path to VAE model |
| `--tensor-type-rules` | string | | Tensor type rules |
| `-v, --verbose` | flag | | Verbose output |

### info

```bash
cyllama sd info
```

No arguments. Prints stable-diffusion.cpp system info and available backends.

---

## cyllama agent

Agent framework CLI.

**Also**: `python -m cyllama.agents.cli`

### Subcommands

#### run

Run a ReAct agent with optional tools.

```bash
cyllama agent run -m models/llama.gguf -p "What is 25 * 4?"
cyllama agent run -m models/llama.gguf -f task.txt --enable-shell
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF model |
| `-p, --prompt` | string | | Prompt to run |
| `-f, --prompt-file` | string | | File containing the prompt |
| `--system-prompt` | string | | Custom system prompt |
| `--max-iterations` | int | 10 | Maximum agent iterations |
| `--enable-shell` | flag | | Enable shell command tool |
| `-v, --verbose` | flag | | Verbose output |

#### acp

Start an ACP (Agent Client Protocol) server for editor integration. It speaks JSON-RPC over stdio and can connect MCP (Model Context Protocol) servers.

```bash
cyllama agent acp -m models/llama.gguf --mcp-stdio "calc:python:calc_server.py"
cyllama agent acp -m models/llama.gguf --mcp-http "api:http://localhost:3000"
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF model |
| `--inner-agent` | choice | react | `react` (free-text actions) or `constrained` (grammar-constrained JSON tool calls) |
| `--mcp-stdio` | string | | MCP server via stdio `name:command:arg1:...` (repeatable) |
| `--mcp-http` | string | | MCP server via Streamable HTTP `name:url` (repeatable) |
| `--session-storage` | choice | memory | Session storage: `memory`, `file`, `sqlite` |
| `--session-path` | string | | Path for file/sqlite session storage |
| `--system-prompt` | string | | Custom system prompt |
| `--max-iterations` | int | 10 | Maximum agent iterations |
| `-v, --verbose` | flag | | Verbose output |

#### mcp-test

Test MCP server connectivity and tool listing.

```bash
cyllama agent mcp-test --stdio "calc:python:calc_server.py"
cyllama agent mcp-test --http "api:http://localhost:3000" --call-tool "add:{\"a\":1,\"b\":2}"
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--stdio` | string | | MCP server via stdio `name:command:arg1:...` |
| `--http` | string | | MCP server via HTTP `name:url` |
| `--call-tool` | string | | Call a tool `tool_name:json_args` |
| `-v, --verbose` | flag | | Verbose output |

---

## cyllama memory

Estimate GPU memory requirements for a model.

**Also**: `python -m cyllama.memory`

```bash
cyllama memory models/llama.gguf
cyllama memory models/llama.gguf --gpu-memory 8192
cyllama memory models/llama.gguf --gpu-memory "4096,4096" --ctx-size 4096
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `model_path` | positional | (required) | Path to GGUF model file |
| `--gpu-memory` | string | | Available GPU memory in MB (multi-GPU: `"4096,4096"`) |
| `--ctx-size` | int | 2048 | Context size |
| `--batch-size` | int | 2048 | llama.cpp `n_batch` |
| `--n-parallel` | int | 1 | Number of parallel sequences |
| `--kv-cache-type` | choice | f16 | KV cache precision: `f16`, `f32` |
| `--overview-only` | flag | | Show only memory overview |
| `--verbose` | flag | | Verbose output |

---

## cyllama info

Show build configuration and available backends.

```bash
cyllama info
```

No arguments.

---

## cyllama version

Print version number.

```bash
cyllama version
```

No arguments.

---

## Advanced: python -m cyllama.llama.cli

Low-level port of llama.cpp's `llama-completion` (formerly `llama-cli`) with full parameter control. Not exposed through the unified `cyllama` command. Flags follow llama-completion; flags it does not have are rejected.

```bash
python -m cyllama.llama.cli -m models/llama.gguf -p "Hello" -n 128 -no-cnv           # plain completion
python -m cyllama.llama.cli -m models/llama.gguf -p "Hello" -n 128 -no-cnv --temp 0  # greedy
python -m cyllama.llama.cli -m models/llama.gguf -sys "You are a helpful assistant"  # chat
python -m cyllama.llama.cli -m models/llama.gguf -i -no-cnv -p "User:" -r "User:"     # interactive, raw text
```

Conversation mode is on by default when the model has a chat template, as upstream: `-p` becomes the first user turn and the CLI then reads further turns from stdin. Pass `-no-cnv` for plain completion, or `-st` to answer `-p` and exit.

### Model Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-m, --model` | string | (required) | Path to GGUF model |
| `--lora` | string | | LoRA adapter path, scale 1.0 (repeatable) |
| `--lora-scaled` | PATH SCALE | | LoRA adapter with custom scaling (repeatable) |

### Context Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-c, --ctx-size` | int | 4096 | Context size |
| `-b, --batch-size` | int | 2048 | Batch size for prompt processing |
| `--ubatch` | int | 512 | Physical batch size |
| `--keep` | int | 0 | Prompt tokens kept on a context shift (-1 = all) |
| `--ctx-shift, --context-shift` | flag | off | On a full context, discard half the tokens after `--keep` and continue |
| `--no-context-shift` | flag | | Stop when the context is full |
| `-gan, --grp-attn-n` | int | 1 | Self-extend group factor |
| `-gaw, --grp-attn-w` | int | 512 | Self-extend group width, a multiple of `-gan` |
| `-nkvo, --no-kv-offload` | flag | | Keep the KV cache and KQV ops on the CPU |
| `--no-flash-attn` | flag | | Disable flash attention (default: auto) |

### GPU Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-ngl, --n-gpu-layers` | int | -1 | GPU layers (-1 = default) |
| `-mg, --main-gpu` | int | 0 | GPU for the model (split mode `none`) or for intermediate results and KV (`row`) |
| `-ts, --tensor-split` | N0,N1,... | | Proportion of the model per GPU, e.g. `3,1` |
| `-sm, --split-mode` | choice | layer | `none`, `layer`, `row`, `tensor` |

### CPU Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-t, --threads` | int | -1 | Compute threads (-1 = physical cores) |
| `-tb, --threads-batch` | int | -1 | Batch processing threads (-1 = physical cores) |
| `--no-mmap` | flag | | Do not memory-map model |
| `--mlock` | flag | | Lock model in RAM |
| `--numa` | flag | | NUMA optimizations |

### Generation Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-n, --n-predict` | int | -1 | Tokens to predict (-1 = until EOG or a full context, -2 = until the context fills) |
| `--top-k` | int | 40 | Top-k sampling (0 = disabled) |
| `--top-p` | float | 0.95 | Top-p sampling (1.0 = disabled) |
| `--min-p` | float | 0.05 | Min-p sampling (0.0 = disabled) |
| `--typical` | float | 1.0 | Locally typical sampling |
| `--repeat-last-n` | int | 64 | Tokens considered for repeat penalty (0 = disabled, -1 = context size) |
| `--repeat-penalty` | float | 1.0 | Repeat penalty (1.0 = disabled) |
| `--frequency-penalty` | float | 0.0 | Frequency penalty |
| `--presence-penalty` | float | 0.0 | Presence penalty |
| `--mirostat` | choice | 0 | Mirostat mode: `0` (off), `1`, `2` |
| `--mirostat-lr` | float | 0.1 | Mirostat learning rate |
| `--mirostat-ent` | float | 5.0 | Mirostat target entropy |
| `-l, --logit-bias` | string | | Logit bias (`TOKEN+BIAS` or `TOKEN-BIAS`, repeatable) |
| `--temp` | float | 0.8 | Temperature (0 = greedy) |
| `--seed` | int | -1 | Random seed (< 0 = random) |

The sampler chain follows llama-cli's default order: logit bias, penalties, top-k, typical, top-p, min-p, temperature, then dist (greedy at `--temp 0`). `--mirostat 1|2` replaces everything after the logit bias with temperature and mirostat.

### RoPE Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--rope-freq-base` | float | (from model) | RoPE base frequency |
| `--rope-freq-scale` | float | (from model) | RoPE frequency scale |
| `--yarn-ext-factor` | float | -1.0 | YaRN extrapolation mix |
| `--yarn-attn-factor` | float | 1.0 | YaRN magnitude scale |
| `--yarn-beta-fast` | float | 32.0 | YaRN low correction dim |
| `--yarn-beta-slow` | float | 1.0 | YaRN high correction dim |
| `--yarn-orig-ctx` | int | 0 | YaRN original context length |

### Prompt Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-p, --prompt` | string | | Prompt text; the first user turn in conversation mode |
| `-f, --file` | string | | Prompt file |
| `-e, --escape` | flag | | Process escape sequences in the prompt and user input |
| `--prompt-cache` | string | | State file: reuses the prompt prefix it shares with this run, and is written when nothing matched |
| `--prompt-cache-all` | flag | | Also save the generated text to the state file (not with `-i`) |
| `--prompt-cache-ro` | flag | | Read the state file, never write it |
| `--verbose-prompt` | flag | | Print prompt tokens before generation |

### Interactive / Chat Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `-i, --interactive` | flag | | Interactive mode |
| `--interactive-first` | flag | | Interactive mode, wait for input immediately |
| `-cnv, --conversation` | flag | auto | Conversation mode: apply the chat template, read turns from stdin |
| `-no-cnv, --no-cnv, --no-conversation` | flag | | Disable conversation mode |
| `-st, --single-turn` | flag | | One conversation turn, then exit |
| `-sys, --sys, --system-prompt` | string | | System prompt |
| `--chat-template` | string | (model) | Built-in template name, or a Jinja template |
| `--jinja` / `--no-jinja` | flag | jinja | Render templates with Jinja, or with llama.cpp's built-in formatter |
| `-r, --reverse-prompt` | string | | Stop at this string; in interactive mode return control (repeatable) |
| `--in-prefix` | string | | Prefix for user inputs; disables the chat template |
| `--in-suffix` | string | | Suffix for user inputs; disables the chat template |
| `--in-prefix-bos` | flag | | BOS before user inputs; disables the chat template |
| `-mli, --multiline-input` | flag | | Lines join until one ends in `\` or `/` |
| `-co, --color` | on/off/auto | auto | Color the prompt and user input; auto colors a terminal |

In interactive mode a trailing `\` continues the input on the next line and a trailing `/` ends it; an empty line returns control to the model.

### Other Parameters

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--embedding` | flag | | Embedding mode |
| `--display-prompt` | flag | | Print prompt |
| `--no-display-prompt` | flag | | Don't print prompt |
| `--no-perf` | flag | | Disable performance metrics |
| `--log-disable` | flag | | Silence llama.cpp log messages (logged to stderr by default) |
| `--log-file` | string | | Also write llama.cpp log messages to this file |
