"""Regression tests for the weight, compute-buffer and GPU-split parts of cyllama.memory."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from cyllama.memory import _tensor_bytes, estimate_gpu_layers, estimate_memory_usage

_ROOT = Path(__file__).resolve().parent.parent
_MODELS = [_ROOT / "models" / n for n in ("Llama-3.2-1B-Instruct-Q8_0.gguf", "Qwen3-0.6B-Q8_0.gguf")]
_MIB = 1024 * 1024

# Shape-only metadata, as dump_metadata_json returns when the tensor table is unreadable.
_META = {
    "general.architecture": "llama",
    "llama.context_length": 32768,
    "llama.embedding_length": 4096,
    "llama.block_count": 32,
    "llama.feed_forward_length": 11008,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "general.file_type": 7,  # llama_ftype Q8_0
    "tokenizer.ggml.tokens": ["t"] * 32000,
}


def _est(meta, **kw):
    kw.setdefault("gpu_memory_mb", 1 << 20)
    with patch("cyllama.memory.dump_metadata_json", return_value=meta):
        return estimate_gpu_layers("dummy.gguf", **kw)


def test_fallback_size_indexes_by_llama_ftype():
    """general.file_type is a llama_ftype: 7 is Q8_0 (8.5 bpw), not GGML type 7 (Q5_1)."""
    q8 = _est(_META).total_size
    q4 = _est(dict(_META, **{"general.file_type": 2})).total_size
    assert q8 / q4 == pytest.approx(8.5 / 4.5, rel=1e-3)
    # 32 blocks of Q,K,V,O (GQA) + gate/up/down, plus input and output embeddings.
    params = 32 * (4096 * (4096 + 2 * 1024) + 4096 * 4096 + 3 * 4096 * 11008) + 2 * 32000 * 4096
    assert q8 == pytest.approx(params * 8.5 / 8, rel=1e-3)


def test_kv_uses_key_length_not_n_embd_over_n_head():
    """qwen3-style head: n_embd / n_head = 64 but key_length = 128."""
    meta = dict(
        _META,
        **{
            "llama.embedding_length": 1024,
            "llama.attention.head_count": 16,
            "llama.attention.key_length": 128,
            "llama.attention.value_length": 128,
        },
    )
    assert _est(meta, ctx_size=2048).vram_kv == 32 * 2048 * (2 * 8 * 128) * 2


def test_ctx_above_training_length_is_not_clamped():
    """llama.cpp allocates the requested n_ctx even past n_ctx_train."""
    meta = dict(_META, **{"llama.context_length": 4096})
    assert _est(meta, ctx_size=8192).vram_kv == 2 * _est(meta, ctx_size=4096).vram_kv


def _tensor_meta(n_layer=8, block=100 * _MIB, output=50 * _MIB, embd=50 * _MIB):
    return dict(
        _META,
        **{
            "llama.block_count": n_layer,
            "tensors.layer_bytes": [block] * n_layer,
            "tensors.input_bytes": embd,
            "tensors.output_bytes": output,
            "tensors.total_bytes": n_layer * block + embd + output,
        },
    )


def test_gpu_layers_follow_llama_cpp_offload_order():
    """n_gpu_layers counts the output layer, which llama.cpp offloads first."""
    meta = _tensor_meta()
    graph = _est(meta).graph_size
    kv = _est(meta).vram_kv // 8
    # Room for the output layer only.
    one = _est(meta, gpu_memory_mb=(graph + 50 * _MIB + 1) // _MIB + 1)
    assert (one.layers, one.vram_kv) == (1, 0)
    full = _est(meta)
    assert full.layers == 9
    assert full.vram == graph + 8 * (100 * _MIB + kv) + 50 * _MIB
    assert full.total_size == 900 * _MIB


def test_gpu_layers_monotonic_and_within_budget():
    meta = _tensor_meta()
    prev = -1
    for mb in range(0, 3000, 25):
        est = _est(meta, gpu_memory_mb=max(mb, 1))
        assert prev <= est.layers <= 9
        assert est.vram <= max(mb, 1) * _MIB
        prev = est.layers
    assert prev == 9


def test_multi_gpu_split_skips_gpu_without_room_for_its_graph():
    meta = _tensor_meta()
    graph_mb = _est(meta).graph_size // _MIB
    est = _est(meta, gpu_memory_mb=[2000, graph_mb])
    assert est.tensor_split[1] == 0
    assert sum(est.tensor_split) == est.layers > 0
    even = _est(meta, gpu_memory_mb=[600, 600])
    assert sum(even.tensor_split) == even.layers
    assert abs(even.tensor_split[0] - even.tensor_split[1]) <= 1


@pytest.mark.skipif(not _MODELS[0].exists(), reason="test model not available")
def test_tied_embeddings_charge_token_embd_to_output():
    """Llama-3.2-1B has no output.weight; the GPU gets a copy of token_embd.weight."""
    t = _tensor_bytes(_MODELS[0], 16)
    assert t["tensors.input_bytes"] == 279085056
    assert t["tensors.output_bytes"] >= 279085056
    assert sum(t["tensors.layer_bytes"]) + t["tensors.input_bytes"] + 8192 + 128 == t["tensors.total_bytes"]


_PROBE = r"""
import json, re, sys
from cyllama.llama.llama_cpp import (LlamaContext, LlamaContextParams, LlamaModel,
    LlamaModelParams, ggml_backend_load_all, set_log_callback)
logs = []
set_log_callback(lambda level, text: logs.append(text))
ggml_backend_load_all()
mp = LlamaModelParams(); mp.n_gpu_layers = 0; mp.use_extra_bufts = False  # no CPU_REPACK copy
model = LlamaModel(sys.argv[1], mp)
mib = lambda pat, t: sum(float(x) for x in re.findall(pat + r"\s*=\s*([\d.]+) MiB", t))
res = {"model": mib("model buffer size", "".join(logs)), "ctx": []}
for n_ctx, fa in json.loads(sys.argv[2]):
    logs.clear()
    cp = LlamaContextParams(); cp.n_ctx = n_ctx; cp.n_batch = 2048; cp.n_ubatch = 512; cp.flash_attn_type = fa
    ctx = LlamaContext(model, cp)
    t = "".join(logs)
    res["ctx"].append([mib("llama_kv_cache: size", t), mib("compute buffer size", t)])
    del ctx
print(json.dumps(res))
"""


@pytest.mark.parametrize("model", _MODELS, ids=lambda p: p.stem)
def test_estimate_matches_llama_cpp(model):
    """Weights exact, KV exact, compute buffer within 10% of what llama.cpp logs (CPU backend)."""
    if not model.exists():
        pytest.skip("test model not available")
    cases = [(2048, 0), (8192, 0), (8192, 1)]
    res = subprocess.run(
        [sys.executable, "-c", _PROBE, str(model), json.dumps(cases)],
        capture_output=True,
        text=True,
        timeout=300,
        # n_gpu_layers=0 still gives a CUDA build a CUDA0 compute buffer; hide the GPU to measure the CPU backend
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    assert res.returncode == 0, res.stderr[-2000:]
    up = json.loads(res.stdout.strip().splitlines()[-1])

    usage = estimate_memory_usage(str(model), ctx_size=2048)
    assert usage["model_size_mb"]["file"] == int(up["model"])
    for (n_ctx, fa), (kv_mib, compute_mib) in zip(cases, up["ctx"]):
        est = estimate_gpu_layers(str(model), gpu_memory_mb=65536, ctx_size=n_ctx, flash_attn=bool(fa))
        assert est.total_size / _MIB == pytest.approx(up["model"], abs=0.01)
        assert est.vram_kv / _MIB == pytest.approx(kv_mib, abs=0.01)
        assert est.graph_size / _MIB == pytest.approx(compute_mib, rel=0.10), (n_ctx, fa)


def test_flash_attn_defaults_to_auto(model_path):
    # llama.cpp's flash_attn auto enables flash attention on CPU and CUDA
    from cyllama.memory import estimate_gpu_layers, estimate_memory_usage

    auto = estimate_memory_usage(model_path, ctx_size=2048)
    assert auto["graph_mb"] == estimate_memory_usage(model_path, ctx_size=2048, flash_attn=True)["graph_mb"]
    assert auto["graph_mb"] < estimate_memory_usage(model_path, ctx_size=2048, flash_attn=False)["graph_mb"]
    g = estimate_gpu_layers(model_path, 1024, ctx_size=2048)
    assert g.vram == estimate_gpu_layers(model_path, 1024, ctx_size=2048, flash_attn=True).vram
