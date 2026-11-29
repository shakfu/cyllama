"""Regression tests for the KV-cache estimate, create_rag_tool config and DirectoryLoader globbing."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from cyllama.memory import estimate_gpu_layers, estimate_memory_usage
from cyllama.rag.advanced import create_rag_tool
from cyllama.rag.loaders import DirectoryLoader
from cyllama.rag.pipeline import RAGConfig

_ROOT = Path(__file__).resolve().parent.parent
_MODEL = _ROOT / "models" / "Llama-3.2-1B-Instruct-Q8_0.gguf"

# 32 layers, 4096 embd, 32:8 GQA -> n_embd_kv = 128 * 8 = 1024.
_META = {
    "general.architecture": "llama",
    "llama.context_length": 32768,
    "llama.embedding_length": 4096,
    "llama.block_count": 32,
    "llama.feed_forward_length": 11008,
    "llama.attention.head_count": 32,
    "llama.attention.head_count_kv": 8,
    "general.file_type": 2,
    "tokenizer.ggml.tokens": ["t"] * 32000,
}
_N_EMBD_KV = 1024


def _kv(meta, **kw):
    with patch("cyllama.memory.dump_metadata_json", return_value=meta):
        return estimate_gpu_layers("dummy.gguf", gpu_memory_mb=1 << 20, **kw)


# -- memory: KV cache estimate ------------------------------------------------


def test_kv_estimate_ignores_batch_size():
    one = _kv(_META, ctx_size=2048, batch_size=1)
    big = _kv(_META, ctx_size=2048, batch_size=512)
    assert big.vram_kv == one.vram_kv == 32 * 2048 * _N_EMBD_KV * 2 * 2


def test_kv_estimate_n_parallel_shares_ctx():
    """Upstream splits n_ctx across sequences; the total does not grow with n_parallel."""
    one = _kv(_META, ctx_size=4096, n_parallel=1)
    four = _kv(_META, ctx_size=4096, n_parallel=4)
    assert four.vram_kv == one.vram_kv == 32 * 4096 * _N_EMBD_KV * 2 * 2


def test_kv_estimate_pads_to_256():
    # 1000 -> 1024; with 3 seqs: n_ctx_seq = pad(1024 // 3) = 512, total 1536.
    assert _kv(_META, ctx_size=1000).vram_kv == 32 * 1024 * _N_EMBD_KV * 4
    assert _kv(_META, ctx_size=1000, n_parallel=3).vram_kv == 32 * 1536 * _N_EMBD_KV * 4


def test_kv_estimate_swa_scales_with_n_parallel():
    meta = dict(_META, **{"llama.attention.sliding_window": 1024, "llama.attention.sliding_window_pattern": 2})
    # Half the layers are SWA: pad(min(n_ctx_seq, 1024 + 512)) cells per stream.
    one = _kv(meta, ctx_size=8192, n_parallel=1)
    assert one.vram_kv == 32 * int(1536 * 0.5 + 8192 * 0.5) * _N_EMBD_KV * 4
    two = _kv(meta, ctx_size=8192, n_parallel=2)
    assert two.vram_kv == 32 * int(2 * 1536 * 0.5 + 8192 * 0.5) * _N_EMBD_KV * 4


def test_kv_estimate_rejects_bad_n_parallel():
    assert _kv(_META, ctx_size=2048, n_parallel=0).layers == 0


def test_memory_usage_kv_uses_gqa_and_ignores_batch():
    with patch("cyllama.memory.dump_metadata_json", return_value=_META):
        one = estimate_memory_usage("dummy.gguf", ctx_size=2048, batch_size=1)
        big = estimate_memory_usage("dummy.gguf", ctx_size=2048, batch_size=8)
    expected_mb = 32 * 2048 * _N_EMBD_KV * 2 * 2 // (1024 * 1024)
    assert one["kv_cache_mb"]["f16"] == big["kv_cache_mb"]["f16"] == expected_mb == 256
    assert one["kv_cache_mb"]["f32"] == 2 * expected_mb


_PROBE = r"""
import json, sys
from cyllama.llama.llama_cpp import (LlamaContext, LlamaContextParams, LlamaModel,
    LlamaModelParams, ggml_backend_load_all, set_log_callback)
logs = []
set_log_callback(lambda level, text: logs.append(text))
ggml_backend_load_all()
mp = LlamaModelParams(); mp.n_gpu_layers = 0
model = LlamaModel(sys.argv[1], mp)
out = []
for n_ctx, n_seq in json.loads(sys.argv[2]):
    logs.clear()
    cp = LlamaContextParams(); cp.n_ctx = n_ctx; cp.n_seq_max = n_seq
    ctx = LlamaContext(model, cp)
    line = next(l for l in "".join(logs).splitlines() if "llama_kv_cache: size" in l)
    out.append(float(line.split("size =")[1].split("MiB")[0]))
    del ctx
print(json.dumps(out))
"""


@pytest.mark.skipif(not _MODEL.exists(), reason="test model not available")
def test_kv_estimate_matches_llama_cpp():
    """Compare against the KV size llama.cpp logs; run in a subprocess to keep the log callback local."""
    cases = [(512, 1), (1000, 1), (2048, 1), (4096, 4), (1000, 3)]
    res = subprocess.run(
        [sys.executable, "-c", _PROBE, str(_MODEL), json.dumps(cases)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert res.returncode == 0, res.stderr[-2000:]
    upstream_mib = json.loads(res.stdout.strip().splitlines()[-1])
    for (n_ctx, n_seq), mib in zip(cases, upstream_mib):
        est = estimate_gpu_layers(str(_MODEL), gpu_memory_mb=65536, ctx_size=n_ctx, n_parallel=n_seq)
        assert est.vram_kv / 2**20 == pytest.approx(mib, abs=0.01), (n_ctx, n_seq)
        if n_seq == 1:
            assert estimate_memory_usage(str(_MODEL), ctx_size=n_ctx)["kv_cache_mb"]["f16"] == int(mib)


# -- create_rag_tool keeps rag.config -----------------------------------------


class _Reranker:
    def rerank(self, query, results, top_k=None):
        return results


class _FakeRAG:
    def __init__(self, config):
        self.config = config
        self.seen = None

    def retrieve(self, query, config=None):
        self.seen = config
        return []


def test_create_rag_tool_keeps_config_fields():
    reranker = _Reranker()
    base = RAGConfig(
        top_k=10,
        similarity_threshold=0.42,
        rerank=True,
        rerank_top_k=30,
        reranker=reranker,
        include_metadata=True,
    )
    rag = _FakeRAG(base)
    tool = create_rag_tool(rag, top_k=3)
    tool(query="anything")

    cfg = rag.seen
    assert cfg.top_k == 3
    assert cfg.similarity_threshold == 0.42
    assert cfg.rerank is True
    assert cfg.rerank_top_k == 30
    assert cfg.reranker is reranker
    assert cfg.include_metadata is True
    assert base.top_k == 10  # rag.config itself is not mutated


# -- DirectoryLoader globbing and exclude --------------------------------------


@pytest.fixture
def tree(tmp_path):
    for rel in [
        "top.txt",
        "top.log",
        "sub/a.txt",
        "sub/a.log",
        "sub/deep/b.txt",
        "build/out.txt",
        "src/build/gen.txt",
    ]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(rel)
    return tmp_path


def _rels(loader, root):
    return sorted(Path(d.metadata["source"]).relative_to(root).as_posix() for d in loader.load(root))


def _loader(**kw):
    loader = DirectoryLoader(**kw)
    loader.loaders[".log"] = loader.loaders[".txt"]
    return loader


ALL = ["build/out.txt", "src/build/gen.txt", "sub/a.log", "sub/a.txt", "sub/deep/b.txt", "top.log", "top.txt"]


def test_recursive_plain_pattern_descends(tree):
    assert _rels(_loader(glob="*.txt"), tree) == [
        "build/out.txt",
        "src/build/gen.txt",
        "sub/a.txt",
        "sub/deep/b.txt",
        "top.txt",
    ]


def test_recursive_default_pattern(tree):
    assert _rels(_loader(), tree) == ALL


def test_non_recursive_unchanged(tree):
    assert _rels(_loader(glob="*.txt", recursive=False), tree) == ["top.txt"]
    assert _rels(_loader(recursive=False), tree) == ["top.log", "top.txt"]


def test_exclude_matches_any_depth(tree):
    assert _rels(_loader(exclude=["*.log"]), tree) == [x for x in ALL if not x.endswith(".log")]


def test_exclude_directory(tree):
    assert _rels(_loader(exclude=["build/*"]), tree) == [x for x in ALL if "build/" not in x]


def test_exclude_root_anchored_doublestar_still_works(tree):
    assert _rels(_loader(exclude=["**/*.log"]), tree) == [x for x in ALL if not x.endswith(".log")]
    assert _rels(_loader(exclude=["sub/**/*"]), tree) == [x for x in ALL if not x.startswith("sub/")]


def test_async_search_knowledge_keeps_config_fields():
    import asyncio

    from cyllama.rag.advanced import async_search_knowledge

    base = RAGConfig(top_k=10, similarity_threshold=0.42, include_metadata=True)

    class _FakeAsyncRAG:
        def __init__(self):
            self._rag = _FakeRAG(base)
            self.seen = None

        async def retrieve(self, query, config=None):
            self.seen = config
            return []

    rag = _FakeAsyncRAG()
    asyncio.run(async_search_knowledge(rag, "anything", top_k=3))
    assert rag.seen.top_k == 3
    assert rag.seen.similarity_threshold == 0.42
    assert rag.seen.include_metadata is True
    assert base.top_k == 10
