"""GPU Memory estimation for cyllama models.

This module provides functionality to estimate GPU memory requirements
for different model architectures and configurations, helping users
optimize model loading for their hardware.

Adapted from xllamacpp's memory estimation functionality.
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Module logger for error and diagnostic reporting
logger = logging.getLogger(__name__)


@dataclass
class MemoryEstimate:
    """Memory estimation results for model loading."""

    layers: int
    graph_size: int
    vram: int
    vram_kv: int
    total_size: int
    tensor_split: Optional[List[int]] = None


def get_file_host_endian(file_path: Union[str, Path]) -> Tuple[str, str]:
    """Determine file and host endianness."""

    # Host endianness
    host_endian = "little" if sys.byteorder == "little" else "big"

    # File endianness (check GGUF magic)
    try:
        with open(file_path, "rb") as f:
            magic = f.read(4)
            if magic == b"GGUF":
                file_endian = "little"
            elif magic == b"FUGG":
                file_endian = "big"
            else:
                logger.warning("Unrecognized GGUF magic bytes %r in %s, assuming little-endian", magic, file_path)
                file_endian = "little"  # default
    except (OSError, IOError) as e:
        logger.error("Failed to read file %s: %s, assuming little-endian", file_path, e)
        file_endian = "little"  # default

    return file_endian, host_endian


_DEFAULT_METADATA: Dict[str, Any] = {
    "general.architecture": "llama",
    "llama.context_length": 2048,
    "llama.embedding_length": 4096,
    "llama.block_count": 32,
    "llama.feed_forward_length": 11008,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 32,
    "llama.attention.sliding_window": 0,
    "llama.attention.sliding_window_pattern": 0,
    "general.file_type": 1,
}


# Bits per weight of the dominant tensor type for each llama_ftype (llama.h),
# from the ggml block sizes. Used only when the GGUF tensor table is unavailable.
_FTYPE_BITS_PER_WEIGHT: Dict[int, float] = {
    0: 32.0,  # ALL_F32
    1: 16.0,  # MOSTLY_F16
    2: 4.5,  # Q4_0
    3: 5.0,  # Q4_1
    7: 8.5,  # Q8_0
    8: 5.5,  # Q5_0
    9: 6.0,  # Q5_1
    10: 2.625,  # Q2_K
    11: 3.4375,  # Q3_K_S
    12: 3.4375,  # Q3_K_M
    13: 3.4375,  # Q3_K_L
    14: 4.5,  # Q4_K_S
    15: 4.5,  # Q4_K_M
    16: 5.5,  # Q5_K_S
    17: 5.5,  # Q5_K_M
    18: 6.5625,  # Q6_K
    30: 4.25,  # IQ4_XS
    32: 16.0,  # BF16
    38: 4.25,  # MXFP4_MOE
    143: 1.75,  # PTQ1_0
}
_INPUT_TENSOR_PREFIXES = ("token_embd.", "per_layer_token_embd.", "token_types.", "position_embd.")


def _tensor_bytes(model_path: Union[str, Path], n_layer: int) -> Dict[str, Any]:
    """Weight bytes per block, for the input layer and for the output layer.

    llama.cpp keeps the input embeddings on the CPU and offloads the output
    layer first. A model with tied embeddings has no ``output.weight``; it
    loads a GPU copy of ``token_embd.weight`` instead.
    """
    try:
        from .llama.llama_cpp import GGUFContext

        with GGUFContext.from_file(str(model_path)) as ctx:
            tensors = ctx.get_all_tensor_info()
    except Exception as e:
        logger.warning("Failed to read tensor table from %s: %s", model_path, e)
        return {}

    layers = [0] * n_layer
    input_bytes = output_bytes = 0
    names = {t["name"]: t["size"] for t in tensors}
    for name, size in names.items():
        if name.startswith("blk."):
            bid = int(name.split(".", 2)[1])
            if bid < n_layer:
                layers[bid] += size
            else:
                output_bytes += size  # not a counted block; charge it with the output layer
        elif name.startswith(_INPUT_TENSOR_PREFIXES):
            input_bytes += size
        else:
            output_bytes += size
    if "output.weight" not in names:
        output_bytes += names.get("token_embd.weight", 0)
    return {
        "tensors.layer_bytes": layers,
        "tensors.input_bytes": input_bytes,
        "tensors.output_bytes": output_bytes,
        "tensors.total_bytes": sum(names.values()),
    }


def dump_metadata_json(model_path: Union[str, Path]) -> Dict[str, Any]:
    """Extract shape metadata from a GGUF model file.

    Keys are returned under the ``llama.*`` prefix regardless of the model's
    actual architecture, so callers get one stable set of names. Values come
    from the loaded model rather than from string parsing, which is why the
    architecture-specific gguf prefix (``gemma4.*``, ``qwen3.*``, ...) does
    not leak into the result.

    ``llama.attention.sliding_window`` is 0 for full-attention models. The
    companion ``sliding_window_pattern`` is 0 unless the file states it: it
    is a per-architecture default upstream, and guessing it would risk
    under-estimating the KV cache.

    The ``tensors.*`` keys hold weight sizes read from the GGUF tensor table;
    they are absent when the table cannot be read (see ``_tensor_bytes``).
    """
    metadata = dict(_DEFAULT_METADATA)
    try:
        from .llama.llama_cpp import LLAMA_LOAD_MODE_NONE, LlamaModel, LlamaModelParams, ggml_backend_load_all

        # Load backends. Without this llama.cpp refuses to load the model at
        # all ("no backends are loaded"), and the except below would quietly
        # return _DEFAULT_METADATA -- an estimate for a different model.
        ggml_backend_load_all()

        # read the metadata without allocating the weights, as llama.cpp's fit does;
        # no_alloc requires a load mode that does not mmap
        params = LlamaModelParams()
        params.no_alloc = True
        params.load_mode = LLAMA_LOAD_MODE_NONE
        model = LlamaModel(str(model_path), params)
        try:
            raw = model.metadata()
            arch = raw.get("general.architecture", "llama")

            metadata["general.architecture"] = arch
            metadata["llama.context_length"] = model.n_ctx_train
            metadata["llama.embedding_length"] = model.n_embd
            metadata["llama.block_count"] = model.n_layer
            metadata["llama.attention.head_count"] = model.n_head
            metadata["llama.attention.head_count_kv"] = model.n_head_kv
            metadata["llama.attention.sliding_window"] = model.n_swa

            # No accessor for these two, so read them from the raw gguf kv
            # under the model's own architecture prefix.
            for key, target in (
                ("feed_forward_length", "llama.feed_forward_length"),
                ("attention.sliding_window_pattern", "llama.attention.sliding_window_pattern"),
                ("attention.key_length", "llama.attention.key_length"),
                ("attention.value_length", "llama.attention.value_length"),
            ):
                value = raw.get(f"{arch}.{key}")
                if value is not None:
                    try:
                        metadata[target] = int(value)
                    except (TypeError, ValueError):
                        pass

            file_type = raw.get("general.file_type")
            if file_type is not None:
                try:
                    metadata["general.file_type"] = int(file_type)
                except (TypeError, ValueError):
                    pass

            metadata["general.parameter_count"] = model.n_params
            metadata["tokenizer.ggml.tokens"] = [f"token_{i}" for i in range(model.get_vocab().n_vocab)]
        finally:
            model.close()

        metadata.update(_tensor_bytes(model_path, metadata["llama.block_count"]))
        return metadata

    except Exception as e:
        # Fallback metadata for when model can't be loaded
        logger.warning("Failed to load model metadata from %s: %s, using default values", model_path, e)
        metadata["tokenizer.ggml.tokens"] = [f"token_{i}" for i in range(32000)]
        return metadata


def graph_size(
    architecture: str,
    n_layers: int,
    n_embd: int,
    n_ff: int,
    n_head: int,
    n_head_kv: int,
    n_vocab: int,
    n_ctx: int,
    n_batch: int,
    f16_kv: bool = True,
    mul_mat_q: bool = True,
    offload_kqv: bool = True,
    flash_attn: bool = False,
) -> int:
    """Estimate the compute buffer llama.cpp reserves, in bytes.

    ``n_batch`` is the number of tokens per micro-batch (llama.cpp's
    ``n_ubatch``, default 512); ``n_ctx`` is the KV cell count. The buffer
    peaks at the larger of two phases, both holding f32 activations per token:

    - logits: ``n_vocab`` values per token
    - attention without flash attention: the ``n_ctx x n_head`` KQ matrix

    Each phase also holds the FFN and residual activations and the KQ mask.
    Fitted to the "compute buffer size" llama.cpp logs on the CPU backend
    for llama, qwen3, olmo, lfm2, qwen35 and gemma4 models (within 10%).
    ``architecture``, ``n_layers``, ``n_head_kv``, ``f16_kv``, ``mul_mat_q``
    and ``offload_kqv`` are accepted for compatibility and unused.
    """
    if n_embd <= 0 or n_ctx <= 0 or n_batch <= 0:
        logger.warning("Invalid graph_size parameters: n_embd=%d, n_ctx=%d, n_batch=%d", n_embd, n_ctx, n_batch)
        return 0

    F32 = 4
    mask = n_ctx * n_batch * (2 if flash_attn else F32)  # f16 mask with flash attention
    base = n_batch * F32 * (n_ff + 2 * n_embd) + mask
    logits = n_batch * F32 * n_vocab
    kq = 0 if flash_attn else n_batch * F32 * n_ctx * n_head
    return base + max(logits, kq)


def _pad(n: int, to: int = 256) -> int:
    return (n + to - 1) // to * to


def _kv_cells(n_ctx: int, n_parallel: int = 1, n_swa: int = 0, n_ubatch: int = 512) -> int:
    """KV cells one layer allocates, summed over all sequences.

    Follows upstream's default non-unified cache: n_ctx is split into
    n_parallel streams of n_ctx_seq cells, each padded to 256, so the total
    stays ~n_ctx. A sliding-window layer keeps n_swa + n_ubatch cells per
    stream, capped at n_ctx_seq. See llama-context.cpp and
    llama-kv-cache-iswa.cpp.
    """
    n_ctx_seq = _pad(max(1, _pad(n_ctx) // n_parallel))
    if n_swa > 0:
        return n_parallel * _pad(min(n_ctx_seq, n_swa + n_ubatch))
    return n_parallel * n_ctx_seq


def projector_memory_requirements(metadata: Dict[str, Any]) -> int:
    """Calculate memory requirements for projector tensors (multimodal models).

    Multimodal models (e.g., LLaVA) use a projector network to map vision
    encoder outputs to the LLM's embedding space. The projector is typically
    a 2-layer MLP with ~100M parameters.

    The 100MB estimate is based on typical CLIP-to-LLM projector sizes:
    - LLaVA 1.5: 2-layer MLP, ~80-120MB depending on hidden dim
    - Reference: LLaVA paper (Liu et al., 2023)
    """
    # Check if this is a multimodal model
    if "clip" in metadata.get("general.architecture", "").lower():
        # Estimate CLIP projector size: ~100MB for typical 2-layer MLP projector
        # Based on LLaVA architecture with 4096 hidden dim
        PROJECTOR_SIZE_BYTES = 100 * 1024 * 1024  # 100MB
        return PROJECTOR_SIZE_BYTES

    # No projector for text-only models
    return 0


_MIB = 1024 * 1024


def _empty() -> MemoryEstimate:
    return MemoryEstimate(layers=0, graph_size=0, vram=0, vram_kv=0, total_size=0)


def _shape(metadata: Dict[str, Any]) -> Dict[str, int]:
    """Model dimensions from ``dump_metadata_json`` output, with Llama defaults."""
    n_embd = metadata.get("llama.embedding_length", 4096)
    n_head = metadata.get("llama.attention.head_count", 32)
    n_head_kv = metadata.get("llama.attention.head_count_kv", 32)
    # Head size is its own key upstream (qwen3: 128 with n_embd / n_head = 64).
    head_k = metadata.get("llama.attention.key_length") or (n_embd // n_head if n_head > 0 else n_embd)
    head_v = metadata.get("llama.attention.value_length") or head_k
    return {
        "n_embd": n_embd,
        "n_layer": metadata.get("llama.block_count", 32),
        "n_ff": metadata.get("llama.feed_forward_length", 11008),
        "n_head": n_head,
        "n_vocab": len(metadata.get("tokenizer.ggml.tokens", [None] * 32000)),
        "q_dim": head_k * n_head if n_head > 0 else n_embd,
        "n_embd_k": head_k * n_head_kv if n_head_kv > 0 else n_embd,
        "n_embd_v": head_v * n_head_kv if n_head_kv > 0 else n_embd,
    }


def _layer_params(s: Dict[str, int]) -> int:
    """Weights of one dense block: Q, K, V, O projections and gate/up/down FFN."""
    attn = s["n_embd"] * (s["q_dim"] + s["n_embd_k"] + s["n_embd_v"]) + s["q_dim"] * s["n_embd"]
    return attn + 3 * s["n_embd"] * s["n_ff"]


def _weights(metadata: Dict[str, Any], s: Dict[str, int]) -> Tuple[List[int], int, int]:
    """Per-block bytes, output-layer bytes and total bytes of the model weights.

    Uses the GGUF tensor table when present, else a dense-model formula scaled
    by the bits per weight of ``general.file_type``.
    """
    layers = metadata.get("tensors.layer_bytes")
    if layers and len(layers) == s["n_layer"]:
        return list(layers), metadata["tensors.output_bytes"], metadata["tensors.total_bytes"]
    file_type = metadata.get("general.file_type", 1)
    bytes_per_weight = _FTYPE_BITS_PER_WEIGHT.get(file_type, 16.0) / 8
    layer = int(_layer_params(s) * bytes_per_weight)
    embd = int(s["n_vocab"] * s["n_embd"] * bytes_per_weight)
    return [layer] * s["n_layer"], embd, s["n_layer"] * layer + 2 * embd


def estimate_gpu_layers(
    model_path: Union[str, Path],
    gpu_memory_mb: Union[int, List[int]],
    ctx_size: int = 2048,
    batch_size: int = 2048,
    n_parallel: int = 1,
    kv_cache_type: str = "f16",
    use_mmap: bool = True,
    verbose: bool = False,
    n_ubatch: int = 512,
    flash_attn: Optional[bool] = None,
) -> MemoryEstimate:
    """Estimate the ``n_gpu_layers`` value that fits the given GPU memory.

    Args:
        model_path: Path to the GGUF model file
        gpu_memory_mb: Available GPU memory in MiB (int for single GPU, list for multi-GPU)
        ctx_size: Context size for inference
        batch_size: llama.cpp ``n_batch``; with ``n_ubatch`` it sizes the compute graph
        n_parallel: Number of parallel sequences sharing ctx_size
        kv_cache_type: KV cache precision ('f16' or 'f32')
        use_mmap: Unused
        verbose: Enable verbose output
        n_ubatch: llama.cpp ``n_ubatch``
        flash_attn: Size the graph for flash attention. None (auto) assumes it
            is on, as llama.cpp's auto enables it when the backend supports it.

    Returns:
        MemoryEstimate. ``layers`` follows llama.cpp: it counts the output
        layer, which is offloaded first, so full offload is ``n_layer + 1``.
        ``vram`` is the estimated GPU memory in use, in bytes.

    Each offloaded block costs its weights plus its KV cache, where
    KV bytes per block = n_cells * (n_embd_k + n_embd_v) * precision_bytes,
    n_cells being ctx_size padded to 256 and split across n_parallel streams.
    Every GPU also holds one compute buffer (see ``graph_size``).
    """
    gpus = gpu_memory_mb if isinstance(gpu_memory_mb, list) else [gpu_memory_mb]
    if not gpus:
        logger.error("Empty GPU memory list provided")
        return _empty()
    if isinstance(gpu_memory_mb, list):
        if any(m <= 0 for m in gpu_memory_mb):
            logger.warning("Invalid GPU memory values in list: %s", gpu_memory_mb)
    elif gpu_memory_mb <= 0:
        logger.error("Invalid GPU memory: %d MB", gpu_memory_mb)
        return _empty()

    for name, value in (("context size", ctx_size), ("batch size", batch_size), ("n_parallel", n_parallel)):
        if value <= 0:
            logger.error("Invalid %s: %d", name, value)
            return _empty()
    if n_ubatch <= 0:
        logger.error("Invalid n_ubatch: %d", n_ubatch)
        return _empty()

    metadata = dump_metadata_json(model_path)
    architecture = metadata.get("general.architecture", "llama")
    s = _shape(metadata)
    n_layer = s["n_layer"]
    n_ctx_train = metadata.get("llama.context_length", 2048)

    # llama.cpp warns but allocates the requested context, so do not clamp.
    n_ctx = ctx_size
    if ctx_size > n_ctx_train:
        logger.warning("Requested context size %d exceeds training context %d", ctx_size, n_ctx_train)

    # Grouped-query attention shares each KV head across several query heads,
    # so n_embd_k/v follow n_head_kv, not n_embd.
    bytes_per_elem = 4 if kv_cache_type == "f32" else 2

    # Sliding-window attention caps each SWA layer's cache near the window
    # rather than the full context. Applied only when the file states the
    # SWA pattern: upstream defaults it per architecture, and assuming a
    # pattern we cannot verify would under-estimate the cache and risk OOM.
    # With no pattern we fall back to charging every layer full context.
    n_swa = metadata.get("llama.attention.sliding_window", 0) or 0
    swa_pattern = metadata.get("llama.attention.sliding_window_pattern", 0) or 0
    full_cells = _kv_cells(n_ctx, n_parallel)

    if n_swa > 0 and swa_pattern > 1:
        # set_swa_pattern(n): (n-1) of every n layers use the window.
        swa_fraction = (swa_pattern - 1) / swa_pattern
        swa_cells = _kv_cells(n_ctx, n_parallel, n_swa)
        effective_cells = swa_cells * swa_fraction + full_cells * (1 - swa_fraction)
    else:
        effective_cells = full_cells

    kv_per_layer = int(effective_cells * (s["n_embd_k"] + s["n_embd_v"]) * bytes_per_elem)

    graph_mem = graph_size(
        architecture=architecture,
        n_layers=n_layer,
        n_embd=s["n_embd"],
        n_ff=s["n_ff"],
        n_head=s["n_head"],
        n_head_kv=metadata.get("llama.attention.head_count_kv", 32),
        n_vocab=s["n_vocab"],
        n_ctx=full_cells,
        n_batch=min(n_ctx, batch_size, n_ubatch),
        f16_kv=(kv_cache_type == "f16"),
        flash_attn=flash_attn is not False,
    )
    projector_mem = projector_memory_requirements(metadata)
    layer_bytes, output_bytes, total_size = _weights(metadata, s)

    # llama.cpp offloads the output layer first, then blocks from the last one down.
    costs = [output_bytes] + [layer_bytes[i] + kv_per_layer for i in reversed(range(n_layer))]
    # Each GPU holds its own compute buffer; the projector goes on the first.
    budgets = [max(0, m * _MIB - graph_mem - (projector_mem if i == 0 else 0)) for i, m in enumerate(gpus)]
    budget = sum(budgets)
    used = 0
    layers = 0
    for cost in costs:
        if used + cost > budget:
            break
        used += cost
        layers += 1

    vram_kv = max(0, layers - 1) * kv_per_layer
    tensor_split = None
    n_used_gpus = 1 if layers > 0 else 0
    if isinstance(gpu_memory_mb, list):
        # Proportional to what each GPU has left, as llama.cpp's tensor_split is proportional.
        tensor_split, cum, prev = [], 0, 0
        for b in budgets:
            cum += b
            bound = layers * cum // budget if budget > 0 else 0
            tensor_split.append(bound - prev)
            prev = bound
        n_used_gpus = sum(1 for n in tensor_split if n > 0)
    vram = n_used_gpus * graph_mem + projector_mem + used if layers > 0 else 0

    if verbose:
        print(f"Model: {model_path}")
        print(f"Architecture: {architecture}")
        print(f"Layers: {n_layer}, Embedding: {s['n_embd']}, Vocab: {s['n_vocab']}")
        print(f"Mean block size: {sum(layer_bytes) // max(1, n_layer) // _MIB} MB")
        print(f"Graph memory: {graph_mem // _MIB} MB")
        print(f"GPU layers: {layers}/{n_layer + 1} (including the output layer)")
        if tensor_split:
            print(f"Tensor split: {tensor_split}")

    return MemoryEstimate(
        layers=layers,
        graph_size=graph_mem,
        vram=vram,
        vram_kv=vram_kv,
        total_size=total_size,
        tensor_split=tensor_split,
    )


def estimate_memory_usage(
    model_path: Union[str, Path],
    ctx_size: int = 2048,
    batch_size: int = 2048,
    verbose: bool = False,
    n_ubatch: int = 512,
    flash_attn: Optional[bool] = None,
) -> Dict[str, Any]:
    """Quick memory usage estimation without GPU constraints.

    Args:
        model_path: Path to the GGUF model file
        ctx_size: Context size for inference
        batch_size: llama.cpp ``n_batch``; with ``n_ubatch`` it sizes the compute graph
        verbose: Enable verbose output
        n_ubatch: llama.cpp ``n_ubatch``
        flash_attn: Size the graph for flash attention; None (auto) assumes it is on

    Returns:
        Dictionary with memory usage estimates including:
        - model_size_mb: weights at several precisions; ``file`` is the
          size of the weights in this GGUF
        - kv_cache_mb: KV cache size in f16 and f32
        - graph_mb: compute buffer
        - parameters: Model architecture parameters

    KV cache (f16) = n_layer * n_cells * (n_embd_k + n_embd_v) * 2 bytes,
    with n_cells = ctx_size padded to 256.
    """
    if ctx_size <= 0:
        logger.error("Invalid context size: %d", ctx_size)
        return {"error": "Invalid context size"}

    if batch_size <= 0 or n_ubatch <= 0:
        logger.error("Invalid batch size: %d / %d", batch_size, n_ubatch)
        return {"error": "Invalid batch size"}

    metadata = dump_metadata_json(model_path)
    architecture = metadata.get("general.architecture", "llama")
    s = _shape(metadata)
    n_layer, n_embd, n_vocab = s["n_layer"], s["n_embd"], s["n_vocab"]

    cells = _kv_cells(ctx_size)
    kv_elems = n_layer * cells * (s["n_embd_k"] + s["n_embd_v"])
    kv_cache_f16 = kv_elems * 2
    kv_cache_f32 = kv_elems * 4

    graph_mem = graph_size(
        architecture=architecture,
        n_layers=n_layer,
        n_embd=n_embd,
        n_ff=s["n_ff"],
        n_head=s["n_head"],
        n_head_kv=metadata.get("llama.attention.head_count_kv", 32),
        n_vocab=n_vocab,
        n_ctx=cells,
        n_batch=min(ctx_size, batch_size, n_ubatch),
        flash_attn=flash_attn is not False,
    )

    # Fallback counts untied input and output embeddings.
    total_params = metadata.get("general.parameter_count") or n_layer * _layer_params(s) + 2 * n_vocab * n_embd
    _, _, file_bytes = _weights(metadata, s)

    # Bytes per weight from the ggml block layouts: q4_0 is 18 bytes per 32, q8_0 34 per 32.
    sizes = {"f32": 4.0, "f16": 2.0, "q4_0": 18 / 32, "q8_0": 34 / 32}
    result: Dict[str, Any] = {
        "model_size_mb": {
            **{name: int(total_params * b) // _MIB for name, b in sizes.items()},
            "file": file_bytes // _MIB,
        },
        "kv_cache_mb": {
            "f16": kv_cache_f16 // _MIB,
            "f32": kv_cache_f32 // _MIB,
        },
        "graph_mb": graph_mem // _MIB,
        "parameters": {
            "n_embd": n_embd,
            "n_layer": n_layer,
            "n_ff": s["n_ff"],
            "n_vocab": n_vocab,
            "total_params": total_params,
        },
    }

    if verbose:
        print(f"Model: {model_path}")
        print(f"Architecture: {architecture}")
        print(f"Parameters: {total_params:,}")
        print("Model size estimates:")
        for precision, size in result["model_size_mb"].items():
            print(f"  {precision}: {size} MB")
        print(f"KV cache (ctx={ctx_size}):")
        for precision, size in result["kv_cache_mb"].items():
            print(f"  {precision}: {size} MB")
        print(f"Graph memory: {result['graph_mb']} MB")

    return result


def parse_gpu_memory(gpu_memory_str: str) -> Union[int, List[int]]:
    """Parse GPU memory specification.

    Args:
        gpu_memory_str: Memory specification like "8192" or "4096,4096"

    Returns:
        int or list of ints representing memory in MB

    Raises:
        ValueError: If the input string cannot be parsed as valid memory values
    """
    if not gpu_memory_str or not gpu_memory_str.strip():
        logger.error("Empty GPU memory string provided")
        raise ValueError("GPU memory string cannot be empty")

    try:
        if "," in gpu_memory_str:
            # Multi-GPU setup
            values = [int(x.strip()) for x in gpu_memory_str.split(",")]
            if any(v <= 0 for v in values):
                logger.warning("Non-positive GPU memory values in: %s", gpu_memory_str)
            return values
        else:
            # Single GPU setup
            value = int(gpu_memory_str.strip())
            if value <= 0:
                logger.warning("Non-positive GPU memory value: %d", value)
            return value
    except ValueError as e:
        logger.error("Failed to parse GPU memory string '%s': %s", gpu_memory_str, e)
        raise ValueError(f"Invalid GPU memory specification: {gpu_memory_str}") from e


def format_bytes(bytes_val: Union[int, float]) -> str:
    """Format bytes value in human readable format."""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_val < 1024:
            return f"{bytes_val:.1f} {unit}"
        bytes_val /= 1024
    return f"{bytes_val:.1f} TB"


def main() -> int:
    """Command-line interface for GPU memory estimation.

    This utility helps users estimate optimal GPU layer allocation for their models
    and hardware configurations.
    """
    parser = argparse.ArgumentParser(
        description="Estimate GPU memory requirements for cyllama models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic memory estimation
  cyllama memory models/model.gguf

  # With GPU memory constraint (8GB)
  cyllama memory models/model.gguf --gpu-memory 8192

  # Multi-GPU setup (2x 4GB GPUs)
  cyllama memory models/model.gguf --gpu-memory 4096,4096

  # Custom context and batch size
  cyllama memory models/model.gguf --gpu-memory 8192 --ctx-size 4096 --batch-size 512

  # Quick memory overview only
  cyllama memory models/model.gguf --overview-only
        """,
    )

    parser.add_argument("model_path", type=str, help="Path to the GGUF model file")

    parser.add_argument(
        "--gpu-memory", type=str, help='Available GPU memory in MB (single: "8192", multi: "4096,4096")'
    )

    parser.add_argument("--ctx-size", type=int, default=2048, help="Context size for inference (default: 2048)")

    parser.add_argument("--batch-size", type=int, default=2048, help="llama.cpp n_batch (default: 2048)")

    parser.add_argument("--n-parallel", type=int, default=1, help="Number of parallel sequences (default: 1)")

    parser.add_argument(
        "--kv-cache-type", choices=["f16", "f32"], default="f16", help="KV cache precision (default: f16)"
    )

    parser.add_argument("--overview-only", action="store_true", help="Show only memory overview without GPU allocation")

    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    args = parser.parse_args()

    # Validate model path
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model file not found: {model_path}", file=sys.stderr)
        return 1

    print(f"Analyzing model: {model_path}")
    print()

    try:
        # Always show memory overview
        overview = estimate_memory_usage(
            model_path=model_path, ctx_size=args.ctx_size, batch_size=args.batch_size, verbose=args.verbose
        )

        print("=== Memory Overview ===")
        print(f"Model parameters: {overview['parameters']['total_params']:,}")
        print(f"Architecture: {overview['parameters']['n_embd']}d x {overview['parameters']['n_layer']} layers")
        print(f"Vocabulary size: {overview['parameters']['n_vocab']:,}")
        print()

        print("Model size estimates:")
        for precision, size_mb in overview["model_size_mb"].items():
            print(f"  {precision.upper()}: {size_mb:,} MB ({format_bytes(size_mb * 1024 * 1024)})")
        print()

        print(f"KV cache (ctx={args.ctx_size}):")
        for precision, size_mb in overview["kv_cache_mb"].items():
            print(f"  {precision.upper()}: {size_mb:,} MB ({format_bytes(size_mb * 1024 * 1024)})")
        print()

        print(f"Graph memory: {overview['graph_mb']:,} MB ({format_bytes(overview['graph_mb'] * 1024 * 1024)})")
        print()

        # GPU allocation estimation if requested
        if not args.overview_only and args.gpu_memory:
            gpu_memory = parse_gpu_memory(args.gpu_memory)

            print("=== GPU Memory Allocation ===")

            estimate = estimate_gpu_layers(
                model_path=model_path,
                gpu_memory_mb=gpu_memory,
                ctx_size=args.ctx_size,
                batch_size=args.batch_size,
                n_parallel=args.n_parallel,
                kv_cache_type=args.kv_cache_type,
                verbose=args.verbose,
            )

            if isinstance(gpu_memory, list):
                print(f"Multi-GPU setup: {len(gpu_memory)} GPUs")
                for i, mem in enumerate(gpu_memory):
                    print(f"  GPU {i}: {mem:,} MB")
                print(f"Total GPU memory: {sum(gpu_memory):,} MB")
            else:
                print(f"Single GPU: {gpu_memory:,} MB")
            print()

            n_offloadable = overview["parameters"]["n_layer"] + 1  # blocks plus the output layer
            print(f"Recommended GPU layers: {estimate.layers}/{n_offloadable}")
            print(f"GPU layers: {estimate.layers * 100 / n_offloadable:.1f}% of model")
            print()

            print("Memory allocation:")
            print(f"  Graph memory: {format_bytes(estimate.graph_size)}")
            print(f"  KV cache: {format_bytes(estimate.vram_kv)}")
            print(f"  Total VRAM: {format_bytes(estimate.vram)}")
            print()

            if estimate.tensor_split:
                print("Tensor split across GPUs:")
                for i, layers in enumerate(estimate.tensor_split):
                    print(f"  GPU {i}: {layers} layers")
                print()

            # Performance estimates
            cpu_layers = n_offloadable - estimate.layers
            if cpu_layers > 0:
                print(f"CPU fallback: {cpu_layers} layers ({cpu_layers * 100 / n_offloadable:.1f}% of model)")
                print("Note: CPU layers will significantly impact inference speed")
            else:
                print("All layers fit in GPU memory - optimal performance expected")

        elif not args.overview_only:
            print("Use --gpu-memory to estimate GPU layer allocation")
            print("Example: --gpu-memory 8192 (for 8GB GPU)")

    except Exception as e:
        print(f"Error during estimation: {e}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
