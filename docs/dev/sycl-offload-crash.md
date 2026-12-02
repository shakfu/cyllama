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

## `GGML_SYCL_DEBUG=1` run

The log is `sd2_crash_GGML_SYCL_DEBUG.log`: 43k lines, kept by the reporter, not committed.

- **Pinned allocations.**
  - Text encoder: 4 chunks, 3974 MiB, all pinned.
  - Diffusion model: 3 chunks pinned (3041 MiB). Then 1003.82 MiB and 993.46 MiB fail and fall back. A final 101.49 MiB chunk succeeds.
  - About 7.1 GiB is pinned when the first allocation fails. The log does not show whether the text-encoder chunks were freed before that.
- **Progress.** Step 1 of 8 completes at 15.3 s/it. The log ends in step 2, in diffusion layer 11 of 30, on a small `ggml_sycl_cpy` memcpy. There is no fatal-error line. Kernels run asynchronously, so the last logged op need not be the one that faults.
- **Free memory is unknown to ggml.** The device lacks `aspect::ext_intel_free_memory`, and the Level Zero query is compiled out (`GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no`). ggml-sycl therefore reports free = total = 35725 MB on every query. sd.cpp's `--auto-fit` and `--max-vram` planning cannot see memory pressure.

Source reading (llama.cpp `b1b770d`, sd.cpp `master-1094`):

- **The fallback changes the buffer type.** The fallback buffer gets the CPU buffer type. With `GGML_SYCL_ENABLE_HOST_PINNED_MEM=0`, pageable memory keeps the `SYCL_Host` buffer type. `ggml_backend_buffer_is_host()` is true for both.
- **Prefetch copies straight from the weight buffer.** sd.cpp's segment prefetch (`src/model_manager_prefetch.cpp`) copies host-resident weights to the device with `ggml_backend_tensor_set_async`. The source pointer is the weight buffer itself, on a separate transfer backend. A failed allocation therefore puts pinned and pageable sources in the same prefetch stream. With pinned memory off, every source is pageable.

Alternative hypothesis: the Arc 140T is integrated, so pinned host memory, device allocations and the rest of the process all draw on the same RAM. WSL2 caps that RAM, by default at 50% of the host. Under this reading:

- The failed pinned allocation is a symptom of memory exhaustion, not the cause.
- The SIGSEGV in `getAvailableCommandList` is the Level Zero adapter failing to create a command list and not checking the result.
- The workarounds fit. Pinned-off leaves pages swappable. `--diffusion-fa` avoids the non-FA attention scores, 520 MB per layer here (`[2080, 2080, 30]` f32). DNN-off changes neither.

Tests that separate the two hypotheses. `scripts/sycl_offload_crash_tests.sh` runs 1 and 3, and records `MemTotal` for 2:

1. `--disable-prefetch`, default settings. If the crash stops, the mixed pinned/pageable prefetch stream is the trigger.
2. Raise the WSL2 limit (`memory=` in `.wslconfig`) and rerun the default command. If the pinned allocations stop failing and the crash stops, memory pressure is the trigger.
3. Record `free -m` once a second during a default run. Little free memory and swap growth at step 2 support the pressure reading.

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
- Run the three tests above.
- Recheck against the current llama.cpp master.
