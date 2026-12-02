# SYCL crash with `--offload-to-cpu` (draft upstream report)

Status: draft, not filed. Target: llama.cpp (ggml-sycl). User-facing workaround: `docs/installation.md`, SYCL section.

## Report

**ggml-sycl: SIGSEGV in Level Zero `getAvailableCommandList` after a failed pinned host allocation**

Environment:

- ggml: llama.cpp `b12359`
- oneAPI 2025.3 (Level Zero adapter)
- Intel Arc 140T laptop iGPU, under WSL2
- Reached through stable-diffusion.cpp `master-1094`, via cyllama 1.0.0a0 (`cyllama-sycl` wheel)

Reproducer:

```bash
python -m cyllama.sd txt2img --diffusion-model z_image_turbo-Q6_K.gguf --vae ae.safetensors \
    --llm Qwen3-4B-Q8_0.gguf --steps 8 --cfg-scale 1.0 --seed 42 -H 1024 -W 512 \
    --offload-to-cpu --vae-on-cpu -p "a lovely cat"
```

`--offload-to-cpu` makes stable-diffusion.cpp give the scheduler's CPU backend the SYCL device's host buffer type (`src/core/compute_workspace.cpp:42` in stable-diffusion.cpp). The process crashes after step 1 of 8.

Every crashing run logs `ggml_backend_sycl_host_malloc: failed to allocate ~1000 MiB of pinned memory` just before the crash. On that failure, `ggml_backend_sycl_host_buffer_type_alloc_buffer` falls back to a plain CPU buffer (`ggml-sycl.cpp:1877-1884`).

Stack (gdb):

```text
SIGSEGV in ur_context_handle_t_::getAvailableCommandList (Level Zero adapter)
  <- urEnqueueKernelLaunch <- sycl::handler::finalize
  <- dnnl gen_gemm_t::execute / gemm_matmul_t::execute (oneDNN 2025.3)
  <- libggml-sycl <- ggml_backend_sched_graph_compute_async
  <- stable_diffusion generate_image
```

Results, same command, 3 runs each:

| Setting | Result |
|-|-|
| default | crashes after step 1 |
| `GGML_SYCL_ENABLE_DNN=0` | crashes |
| `GGML_SYCL_USE_ASYNC_MEM_OP=0` | 2 of 3 complete |
| `GGML_SYCL_ENABLE_DNN=0` + `GGML_SYCL_USE_ASYNC_MEM_OP=0` | 0 of 3 complete |
| `GGML_SYCL_ENABLE_HOST_PINNED_MEM=0` | 3 of 3 complete |
| `GGML_SYCL_NO_PINNED=1` | 3 of 3 complete |
| `--diffusion-fa` | completes |

Suspected cause, not confirmed: ggml-sycl mishandles the plain-CPU fallback buffer after the pinned allocation fails. oneDNN is where the crash surfaces, not the cause. WSL2 may limit pinned memory, which would explain why the allocation fails.

## Cost of disabling pinned memory

Measured without `--offload-to-cpu`, same machine. Text runs vary widely, so the text numbers are rough.

| Workload | Default | Async off | Pinned off |
|-|-|-|-|
| Llama-3.2-1B text (tok/s, average) | 18.4 | 16.9 | 18.9 |
| Qwen3-4B text (tok/s, 2 runs) | 12.0 | 10.0 | 9.5 |
| Image, sd-1, 1024x512, 8 steps (s) | 155 | 160 | 164 |

cyllama does not set `GGML_SYCL_ENABLE_HOST_PINNED_MEM=0` by default. ggml-sycl reads it once per process, so the default would cost every SYCL workload, not only offload runs.

## Before filing

- Run on native Linux, to show whether WSL2 matters.
- Run with `GGML_SYCL_DEBUG=1`, to capture the backend settings and the last op before the crash.
- Recheck against the current llama.cpp master.
