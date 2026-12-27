# Upstream PR draft: skip AMD-only `force_tiling` MMQ variants in CUDA builds

Status: obsolete, never submitted. As of `b13368` upstream compiles the `force_tiling` launch only under `GGML_USE_HIP`. The local patch is removed (see `scripts/patches/README.md`).

## Notes for the submitter (not part of the PR)

- Conflict: open PR [#33351](https://github.com/ggml-org/llama.cpp/pull/33351) enables `force_tiling` on NVIDIA for MoE (`GGML_CUDA_CC_IS_NVIDIA(cc) && args.ids_dst != nullptr`). If it merges, this change is wrong: NVIDIA would launch `NO_DEVICE_CODE` stubs. The MoE path is chosen at run time, so no compile-time guard can keep both. Raise the size cost on #33351 first; submit this PR only if #33351 is closed or reworked.
- The same applies to the local patch: after #33351 merges it still applies cleanly, because #33351 edits a host line about 500 lines away. Check #33351 at every llama.cpp sync.
- `build/llama.cpp/AGENTS.md` rules that apply: duplicate check (done 2026-12-11: only #30022 and #33351 touch `force_tiling`), run `skills/code-review/SKILL.md` on the diff, commit trailer `Assisted-by:`, one open PR at a time for new contributors, and the submitter owns every line.
- The diff below targets master `7bc9394`, which includes #32921 (`iter_order`). The local patch targets `b12977` and differs in context only.
- Measurements were taken at `b12977` with nvcc 12.0; re-measure on master before submitting.

Diff against master `7bc939427c7bb76d770e90d944790db5bc3eabfd`:

```diff
--- a/ggml/src/ggml-cuda/mmq.cuh
+++ b/ggml/src/ggml-cuda/mmq.cuh
@@ -1073,12 +1073,18 @@ static __global__ void mul_mat_q(
 #else
     constexpr bool jiwz_available = false;
 #endif // __CUDA_ARCH__ == GGML_CUDA_CC_GB10
+#if defined(GGML_USE_HIP)
+    constexpr bool force_tiling_available = true;
+#else
+    constexpr bool force_tiling_available = false;
+#endif // defined(GGML_USE_HIP)
 
     // Skip unused template specializations for faster compilation (the host only uses 4-bit src1 with native FP4
-    // and the JIWZ order on GB10):
+    // the JIWZ order on GB10, and force_tiling on AMD GCN/CDNA):
     if (ggml_cuda_mmq_get_config(type, J, fallback, prec_src1).type == GGML_TYPE_COUNT ||
             (has_fusion && (!fusion_available || (prec_src1 == GGML_PREC_Q4 && !native_fp4_available))) ||
-            (iter_order == MMQ_ITER_ORDER_JIWZ && !jiwz_available)) {
+            (iter_order == MMQ_ITER_ORDER_JIWZ && !jiwz_available) ||
+            (force_tiling && !force_tiling_available)) {
         NO_DEVICE_CODE;
         return;
     }
```

## PR text

Title: `CUDA: skip force_tiling MMQ variants outside HIP builds`

```markdown
## Overview

CUDA builds now compile the `force_tiling=true` variants of `mul_mat_q` as `NO_DEVICE_CODE` stubs, the same way the `iter_order` variants are skipped outside GB10. The host only selects `force_tiling` on GCN/CDNA, so NVIDIA builds carried the full kernels without using them.

The host-side choice is made at run time, so the compiler cannot drop the `true` variants on its own:

https://github.com/ggml-org/llama.cpp/blob/7bc939427c7bb76d770e90d944790db5bc3eabfd/ggml/src/ggml-cuda/mmq.cuh#L1561-L1572

The change adds `force_tiling` to the existing skip condition in the kernel, next to the `jiwz_available` check from #32921:

https://github.com/ggml-org/llama.cpp/blob/7bc939427c7bb76d770e90d944790db5bc3eabfd/ggml/src/ggml-cuda/mmq.cuh#L1071-L1084

Host code does not change. With `CMAKE_CUDA_ARCHITECTURES="75-real;80-virtual"`, `libggml-cuda.so` drops from 298.9 MB to 268.1 MB (30.8 MB of fatbin, 14.4 MB after deflate). All other kernels compile to the same size.

## Additional information

This conflicts with #33351, which enables `force_tiling` on NVIDIA for MoE. If that approach is preferred, this PR should be closed; the size cost above is the trade-off to weigh there.

<details>
<summary>Measurements</summary>

Built at b12977 with nvcc 12.0, `-DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES="75-real;80-virtual"`, Release, shared libs. Two builds that differ only in `mmq.cuh`.

| | before | after |
|-|-|-|
| `libggml-cuda.so` (stripped) | 298.9 MB | 268.1 MB |
| `.nv_fatbin` | 273.4 MB | 242.5 MB |
| `.text` | 18.37 MB | 18.37 MB |
| deflate level 6 | 106.67 MB | 92.25 MB |
| `force_tiling=true` sm_75 code, 880 variants | 18.74 MB | 0.56 MB (max 640 B each) |
| all other sm_75 kernels | 129,838,272 B | 129,837,984 B |

Functional check on an RTX 4060 (sm_89, running the sm_80 PTX): greedy generation with Llama-3.2-1B Q8_0 and a ~600-token prompt gives the same text on CUDA and CPU.

TODO before submitting: re-measure on master and run `test-backend-ops -o MUL_MAT` and `-o MUL_MAT_ID` on CUDA.

</details>

## Requirements

- I have read and agree with the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- AI usage disclosure: YES - an AI assistant found the size increase, wrote the change, ran the size measurements and drafted this description. I reviewed the change and the measurements.

_Written with Claude Code (Claude Opus 5.5)_
```
