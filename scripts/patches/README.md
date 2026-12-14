# Patches

Fixes for vendored C++ dependencies, with their upstream rationale. Where the
issue can be handled from the Cython wrapper layer, cyllama does that and the
patch here is only a proposed upstream change. Where it cannot — e.g. a hard
`GGML_ABORT`/`abort()` that no Python-level code can intercept — the fix is
applied to the cloned source at build time by `Builder._apply_source_patches()`
in `scripts/manage.py`. An already-applied patch is skipped. A patch that no
longer applies fails the build with git's reason: rebase it, or delete it once
upstream merges the fix.

Naming decides where a patch lands. `ggml-*.patch` files are applied to
llama.cpp's and whisper.cpp's trees, which vendor upstream ggml. They are not
applied to stable-diffusion.cpp: shared mode compiles llama.cpp's patched tree,
and vendored mode compiles leejet's fork, whose layout they do not match. `<project>-*.patch` files
(e.g. `llama.cpp-*.patch`) are applied only to that project's tree.

`proposed/` holds patches that are **not** applied — the glob is non-recursive,
so anything in that subdirectory is inert. Use it for changes that are correct
in isolation but not safe to ship yet; keep the analysis alongside them here.

Note that stable-diffusion.cpp and whisper.cpp pull ggml in as a git
*submodule*, while llama.cpp vendors it in-tree. `git apply` writes through
the submodule boundary either way, but `git checkout <path>` from the
superproject does not — to undo a patch by hand there, run git from inside
`build/<project>/ggml`, not from `build/<project>`.

## Applied

### `ggml-metal-pin-msl-version-set-lang.patch`

**Target:** `ggml/src/ggml-metal/ggml-metal-device.m` -- llama.cpp `v0.4.0`+
and whisper.cpp `v1.9.4`+. By default SD compiles llama.cpp's ggml via
`SD_GGML_SOURCE_DIR` and gets the pin from it. An `SD_USE_VENDORED_GGML=1`
Metal build ships SD without it: the fork predates
`ggml_metal_compile_options_set_lang()`.

**Problem:** ggml compiles its embedded Metal shader library without setting
`languageVersion` except on the tensor branch of
`ggml_metal_compile_options_set_lang()`. Metal then derives the MSL version
from the SDK **the host process was linked against** -- not from the running
OS. ggml is a library loaded into whichever binary the user runs, so shader
compilation depended on the interpreter rather than the machine.

python.org's CPython 3.12 links the macOS **12.1** SDK. Under it the library
fails to compile outright:

```
ggml_metal_library_init: error: MTLLibraryErrorDomain Code=3
  program_source: error: no matching constructor for initialization of
  'threadgroup metal::half4x4[512]'
ggml_metal_device_init: error: failed to create library
```

The Metal backend never initializes, and the first `llama_context` creation
fails. Model loading succeeds first, so the traceback points at the context, not
at Metal. Below MSL 3.1 there is a quieter variant: `ggml-metal.metal:36`
`#undef`s the bf16 kernels while `props.has_bfloat` stays true.

This is not CI-only. `cp312-abi3` wheels are what 3.12 users install, and the
python.org installer is a mainstream way to get Python on macOS.

**Fix:** Pin `languageVersion` in `ggml_metal_compile_options_set_lang()` via
an `@available` ladder -- 3.2 on macOS 15+, 3.1 on macOS 14+, 3.0 on macOS 13+.
Versions are spelled numerically so the file still builds against SDKs
predating the enum constants, matching the existing `MTLGPUFamilyMetal4_GGML`
precedent.

**Why the ladder stops below MSL 4.0:** 4.0 makes the Metal 4 tensor headers
available, which enables the tensor matmul kernels that blank stable-diffusion
output -- the reason `proposed/llama.cpp-metal-tensor-msl4.patch` is not
applied. Upstream enables the tensor API on M5/M6/A19/A20 and asks for MSL 4.0
to get its headers, so the cap overrides an upstream default. Capping at 3.2
makes the tensor probe's dummy-kernel compile fail, so `ggml_metal_device_init`
clears `props.has_tensor` and the backend keeps the simdgroup kernels.
`GGML_METAL_TENSOR_ENABLE=1` cannot override it. Untested on Metal 4 hardware.

**Verified** against the exact failing interpreter (the `actions/python-versions`
3.12.10 darwin-arm64 build, expanded with `pkgutil --expand-full`): before the
fix it reproduces the CI failure; after it, `ggml_metal_library_init` succeeds
with `has bfloat = true` and `has tensor = false`. This was measured with the
predecessor patch, which set the same ladder at the two bare
`[MTLCompileOptions new]` sites that pre-`v0.4.0` ggml had.

**History:** that predecessor, `ggml-metal-pin-msl-version.patch`, stopped
applying when llama.cpp `v0.4.0` introduced `ggml_metal_compile_options_set_lang()`.
A skipped patch was silent then, so this surfaced as nothing at all; a
non-matching patch now fails the build. It was removed
once whisper.cpp `v1.9.4`, the last tree on the old shape, adopted the new one.

Rebased for llama.cpp `b12977`, which inserted `MTLGPUFamilyApple10_GGML` next
to `MTLLanguageVersion4_0_GGML` (ggml-org/llama.cpp#33272, tensor-API detection
by GPU family instead of chip name). The hunk that marked that constant unused is
gone; a `(void)` reference replaces it. A context-only rebase would have broken
the patch on whisper.cpp `v1.9.5`, which lacks the new line.

### `llama.cpp-metal-norm-fusion-reused-intermediate.patch`

**Target:** `ggml/src/ggml-metal/ggml-metal-fusion.cpp` (llama.cpp `b12977`).
A `llama.cpp-*` patch, not `ggml-*`: whisper.cpp `v1.9.5`'s bundled ggml
predates #32300, so the patch does not apply there. whisper compiles llama.cpp's
ggml anyway (`scripts/cmake/whisper-use-llama-ggml.cmake`).

**Problem:** [#32300](https://github.com/ggml-org/llama.cpp/pull/32300) let the
norm output be either operand of a fused MUL/ADD, but did not check that the
other operand is independent of the chain. The fused kernel writes only the
last node. Z-Image's final layer is `add(norm(x), mul(norm(x), scale))`: the
ADD's other operand is the norm output, which is never written. On Metal every
`z_image_turbo` render beyond 256x256 at 2 steps came out uniform white
(`rwt.py` sd 1-3, 1.1.1). Diffusion on CPU, or `GGML_METAL_FUSION_DISABLE=1`,
rendered correctly.

**Fix:** backport of [#34108](https://github.com/ggml-org/llama.cpp/pull/34108)
(`a420321aa`, first in `b13104`): each elided intermediate must have exactly
one use. Drop the patch once llama.cpp vendors it.

### `llama.cpp-cuda-mmq-force-tiling-hip-only.patch`

**Target:** `ggml/src/ggml-cuda/mmq.cuh` (llama.cpp `b12977`)

**Problem:** [#30022](https://github.com/ggml-org/llama.cpp/pull/30022) added a
`force_tiling` template parameter to `mul_mat_q`, which doubled its
instantiations. The host sets it only on AMD GCN/CDNA (`multi_block_cu`), but
the choice is made at run time, so CUDA builds compile the full kernel for
every `force_tiling=true` variant. With `75-real;80-virtual` that is 880
unused variants: 30.8 MB of fatbin, 14.4 MB compressed. It accounts for most
of the CUDA wheel's growth from 110.7 MB (1.0.0) to 129.6 MB.

**Fix:** add `force_tiling` to the existing device-side `NO_DEVICE_CODE`
guard for non-HIP builds, as upstream already does for `has_fusion` and, in
[#32921](https://github.com/ggml-org/llama.cpp/pull/32921), for
`iter_order`. Each variant becomes a stub of at most 640 B; all other kernels
compile identically.

The patch is only safe while the host selects `force_tiling` on AMD alone.
Open PR [#33351](https://github.com/ggml-org/llama.cpp/pull/33351) enables it
on NVIDIA for MoE; NVIDIA would then launch the stubs. Its edit is about 500
lines from the kernel guard, so the patch also adds a comment above the host's
`force_tiling` line. Any upstream change to that line makes the patch fail to
apply and stops the build. If #33351 has merged, drop the patch. Upstream PR
draft: `docs/dev/issues/llama.cpp-mmq-force-tiling-hip-only.md`.

### `stable-diffusion.cpp-graph-view-unexported.patch`

**Target:** `src/core/ggml_compat.cpp` (stable-diffusion.cpp `master-1094-3bad892`, shared ggml)

**Problem:** with llama.cpp's ggml, SD's compat layer implements
`ggml_backend_graph_compute_async_range` by calling `ggml_graph_view`. That
function is internal to ggml (`ggml-impl.h`, no `GGML_API`). Static builds and
ELF/Mach-O shared builds resolve it; a shared `ggml-base.dll` does not export
it, so Windows dynamic builds fail to link `stable_diffusion.pyd` (LNK2019).

**Fix:** build the view in place from the public `ggml_cgraph` fields, setting
the same fields `ggml_graph_view` sets. The function's only caller,
`sd_backend_graph_compute_with_eval_callback`, has no callers at this pin, so
the change affects linking only. Upstreamable: any Windows `BUILD_SHARED_LIBS`
build of SD against upstream ggml hits it.

### `stable-diffusion.cpp-diag-mask-inf-removed.patch`

**Target:** `src/model/vae/minimax_h3_audio_vae.hpp` (stable-diffusion.cpp
`master-1094-3bad892`, built against llama.cpp `b12359`)

**Problem:** llama.cpp `b12359` removed `ggml_diag_mask_inf` and its op
(`GGML_OP_DIAG_MASK_INF`). The MiniMax H3 audio VAE still calls it, so the
shared-ggml build fails to compile.

**Fix:** Build the causal mask as `ggml_tri(ggml_fill(zeros, -inf), UPPER)`.
Both write -inf where `i0 > i1` and 0 elsewhere. The CPU and Metal `tri`
kernels select rather than multiply, so there is no `-inf * 0` NaN. Both ggml
trees have `ggml_tri` and `ggml_fill`, so the patch is unconditional and
upstreamable. Untested on a model: no test exercises this VAE.

Two stable-diffusion.cpp patches were dropped at `master-1094-3bad892`, both
fixed upstream:

- `msvc-bigobj`: upstream adds `/bigobj` to the SD library target.
- `upstream-ggml-removed-ops` (precision-setter half): SD now calls
  `ggml_prec_set_acc`. Its `ggml_diag_mask_inf` half is the patch above.

Two stable-diffusion.cpp patches were dropped at `master-898-2bb7294`, both
fixed upstream:

- `graph-cut-budget-clamp`: the budgeted plan it clamped is gone. Segmentation
  is now decided per run against live free VRAM
  ([#1905](https://github.com/leejet/stable-diffusion.cpp/pull/1905),
  [#1940](https://github.com/leejet/stable-diffusion.cpp/pull/1940)).
- `conditioner-compute-failure`: the LLM conditioner logs and returns an empty
  condition instead of asserting, and the pipeline turns it into a failed
  generation ([#1958](https://github.com/leejet/stable-diffusion.cpp/pull/1958),
  [#1973](https://github.com/leejet/stable-diffusion.cpp/pull/1973),
  [#2020](https://github.com/leejet/stable-diffusion.cpp/pull/2020)).

An earlier llama.cpp patch is no longer carried: the gemma4a
`clip_n_mmproj_embd()` abort fix was merged upstream in
[ggml-org/llama.cpp#24091](https://github.com/ggml-org/llama.cpp/pull/24091)
(released in `b9503`).

### `sqlite-vector-cyllama.patch`

**Target:** `src/sqlite-vector.c`, `src/distance-cpu.c`, `src/distance-avx2.c` (sqlite-vector `1.2.0`)

**Problem:** four build failures, each marked `cyllama:` in the source:

- glibc declares `strcasestr` only under `_GNU_SOURCE`, so manylinux (AlmaLinux 8) fails.
- MSVC has no `strcasecmp` / `strncasecmp`.
- MSVC has no `<cpuid.h>`; `__cpuidex` and `_xgetbv` come from `<intrin.h>`.
- MSVC has no `__builtin_popcount`, used in the AVX2 Hamming tail. Upstream guards the same loop in `distance-sse2.c`. Unguarded, `vector.dll` fails to link with LNK2019.

The 1.2.0 refresh first dropped the fourth fix: it was marked `cyllama patch:`, and the refresh searched for `cyllama:`. `tests/test_check_vendor_sqlite_vector.py` now fails on any `__builtin_*` call outside a `__GNUC__` / `__clang__` guard.

**Applied twice:** `SqliteVectorBuilder` applies it to `build/sqlite-vector`.
Wheels compile `thirdparty/sqlite-vector/`, which holds the patched files.
`manage.py check_vendor` applies the patch to a clone at the pin and requires
the vendored tree to match byte for byte. After a bump, copy the new `src/`
files into `thirdparty/sqlite-vector/`, then run
`git apply -p2 --directory=thirdparty/sqlite-vector scripts/patches/sqlite-vector-cyllama.patch`.

## Not applied

### `proposed/llama.cpp-metal-tensor-msl4.patch`

**Target:** `ggml/src/ggml-metal/ggml-metal-device.m` (llama.cpp `c0bc859`, ggml 0.17.0)

**Status:** correct in isolation, **not applied** — it enables ggml's Metal
tensor kernels, which produce blank images in stable-diffusion.cpp. See
"Why this is not applied" below.

**Problem:** On M5/A19-class hardware ggml probes for Metal 4 tensor API support
by compiling a small kernel at runtime, then compiles its main shader library
from embedded source (`GGML_METAL_EMBED_LIBRARY=ON`, the cyllama default).
Neither call sets `MTLCompileOptions.languageVersion`, so Metal picks a default
derived from the SDK that the *host process* was linked against — not from the
running OS. Loaded into a Python interpreter built against an older SDK (uv's
CPython 3.13 links the macOS 15.5 SDK), the default falls below MSL 4.0 and the
tensor headers are unavailable, so the probe fails with `use of undeclared
identifier 'mpp'`, ggml logs `the tensor API is not supported in this
environment - disabling`, and falls back to simdgroup kernels. Measured on an
M5 Pro / macOS 26.5 with Z-Image Turbo at 512x1024: 13.99 s/it disabled vs
7.78 s/it enabled, a ~1.8x loss.

**Fix:** Request MSL 4.0 explicitly on both compile paths when the device
reports the Metal 4 GPU family. `MTLLanguageVersion4_0` is spelled as a local
constant, matching ggml's existing `MTLGPUFamilyMetal4_GGML` workaround for
building against SDKs that predate the symbol.

**Not fixable from the wrapper layer:** the language version is chosen inside
ggml before any cyllama code runs.

**Why this is not applied.** The language version bump is numerically inert on
its own: with the tensor path off, forcing MSL 4.0 on every compile produces
bit-identical output (verified by SHA over generated PNGs). What it does is
*enable* ggml's tensor matmul kernels — and those break stable-diffusion.cpp.
Measured on M5 Pro / macOS 26.5:

- llama.cpp, ggml 0.17.0: greedy output bit-identical with the tensor path on
  and off (Llama-3.2-1B-Q8_0, Qwen3-4B-Q8_0). Correct, and faster.
- stable-diffusion.cpp: blank white image whenever the tensor path is on.
  Reproduced on **both** SD's old vendored ggml 0.15.3 and the shared ggml
  0.17.0, at 512x512 and 512x1024, with and without `--diffusion-fa` /
  `--vae-on-cpu`, cfg 1.0 and 7.0. Tensor off renders correctly every time.
  The speedup is real (13.99 -> 7.78 s/it) and the output is worthless.

So this is not a stale-ggml problem, as first suspected — ggml's tensor
kernels are simply wrong for something in SD's graph, in a way llama.cpp's
text path never hits. Worth reporting upstream with the repro above.

There is no per-extension escape hatch: since SD shares llama.cpp's ggml, both
extensions link the same `libggml-metal.a`, and ggml's Metal device (and its
`has_tensor` decision) is initialised once per process. Tensor kernels are
therefore all-or-nothing for a process that loads both. Correct-and-slower
wins, so the patch stays in `proposed/`.

**Failure mode to watch for:** nothing is logged. The image is simply blank —
an ~8K PNG where a real 512x512 render is ~300K. A build can look completely
healthy and still be producing white squares.

To re-evaluate after a ggml bump: apply the patch, rebuild, and render with a
fixed seed. `GGML_METAL_TENSOR_DISABLE=1` toggles the tensor path at runtime
without rebuilding, which makes the A/B cheap.

## stable-diffusion.cpp

**Target:** commit `545fac4` (tag `master-537-545fac4`)

**Upstream issue:** https://github.com/leejet/stable-diffusion.cpp/issues/1367

**Problem:** `alloc_params_buffer()` in `GGMLRunner` (ggml_extend.hpp) returns `bool`, but all wrapper classes in `DiffusionModel`, `Conditioner`, `T5Embedder`, and `LLM` declare their overrides as `void`, discarding the return value. The call sites in `stable-diffusion.cpp` also never check the result. When allocation fails (e.g. CUDA out of memory), execution silently continues with unallocated tensors, producing garbage output.

**Current cyllama workaround:** The Cython wrapper (`stable_diffusion.pyx`) validates each generated `SDImage.is_valid` and raises `RuntimeError` when all images have invalid data.
