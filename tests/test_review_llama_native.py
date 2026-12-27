"""Native-guard regressions from the 1.0 review: each call aborted or read freed memory.

The abort cases run in a subprocess so a regression fails one test instead of
killing the session.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from conftest import DEFAULT_MODEL, GEMMA4_MODEL, GEMMA4_MMPROJ, MODELS_DIR

BGE = MODELS_DIR / "bge-small-en-v1.5-q8_0.gguf"


def _run(code):
    src = "import cyllama.llama.llama_cpp as cy\ncy.ggml_backend_load_all(); cy.disable_logging()\n"
    r = subprocess.run([sys.executable, "-c", src + textwrap.dedent(code)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


PROCESS = """
m = cy.LlamaModel({path!r}, cy.LlamaModelParams())
cp = cy.LlamaContextParams(); cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 16
cp.embeddings = {embd}
c = cy.LlamaContext(m, cp)
b = cy.LlamaBatchExt(c)
for i in range(20):
    b.add_token(100 + i, i, 0, True)
try:
    c.process(b, {ptype})
except ValueError as e:
    print("ValueError", e)
"""


@pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")
def test_process_encode_over_n_ubatch_raises():
    # llama_process(ENCODE) GGML_ASSERTs n_ubatch >= n_tokens.
    out = _run(PROCESS.format(path=DEFAULT_MODEL, embd=False, ptype="cy.LLAMA_PROCESS_TYPE_ENCODE"))
    assert "n_ubatch=16" in out


@pytest.mark.skipif(not BGE.exists(), reason="bge model not found")
def test_process_decode_memoryless_over_n_ubatch_raises():
    # A context without memory runs decode as encode, which asserts n_ubatch.
    out = _run(PROCESS.format(path=str(BGE), embd=True, ptype="cy.LLAMA_PROCESS_TYPE_DECODE"))
    assert "n_ubatch=16" in out


@pytest.mark.skipif(not (GEMMA4_MODEL.exists() and GEMMA4_MMPROJ.exists()), reason="gemma-4 + mmproj not found")
def test_mtmd_eval_chunks_n_batch_over_context_raises():
    # The helper decodes text n_batch tokens at a time; llama_decode asserts the context's n_batch.
    out = _run(f"""
    p = cy.LlamaModelParams(); p.n_gpu_layers = 0
    m = cy.LlamaModel({str(GEMMA4_MODEL)!r}, p)
    cp = cy.LlamaContextParams(); cp.n_ctx = 512; cp.n_batch = 16; cp.n_ubatch = 16
    c = cy.LlamaContext(m, cp)
    mc = cy.MtmdContext({str(GEMMA4_MMPROJ)!r}, m)
    chunks = mc.tokenize("word " * 60, [], True, True)
    try:
        mc.eval_chunks(c, chunks, 0, 0, 64)
    except ValueError as e:
        print("ValueError", e)
    try:
        mc.eval_chunks(c, None)
    except TypeError as e:
        print("TypeError")
    """)
    assert "exceeds the context's n_batch=16" in out
    assert "TypeError" in out


@pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")
def test_closed_ctx_other_is_rejected():
    import cyllama.llama.llama_cpp as cy

    m = cy.LlamaModel(DEFAULT_MODEL, cy.LlamaModelParams(), verbose=False)
    p = cy.LlamaContextParams()
    p.n_ctx = 128
    target = cy.LlamaContext(m, p)
    dp = cy.LlamaContextParams()
    dp.n_ctx = 128
    dp.ctx_other = target
    dependent = cy.LlamaContext(m, dp)
    target.close()
    # llama.cpp holds the raw pointer and reads the target's memory and model
    with pytest.raises(RuntimeError, match="ctx_other"):
        dependent.kv_cache_clear()
    with pytest.raises(ValueError, match="ctx_other has been closed"):
        cy.LlamaContext(m, dp)


CTX_OTHER = """
m = cy.LlamaModel({path!r}, cy.LlamaModelParams())
p = cy.LlamaContextParams(); p.n_ctx = 128
target = cy.LlamaContext(m, p)
dp = cy.LlamaContextParams(); dp.n_ctx = 128; dp.ctx_other = target
dependent = cy.LlamaContext(m, dp)
"""


@pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")
@pytest.mark.parametrize("closer", ["target.close(); target.close()", "m.close()", "dependent.close(); target.close()"])
def test_ctx_other_close_order(closer):
    # llama_free asserts that a context has no live dependents.
    _run(CTX_OTHER.format(path=DEFAULT_MODEL) + closer + "\ndependent.close()\n")


@pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")
def test_ctx_other_shares_busy_lock():
    # Both contexts use the same compute buffers, so only one may run at a time.
    out = _run(
        CTX_OTHER.format(path=DEFAULT_MODEL)
        + """
with target._busy_lock:
    for call in (lambda: dependent.decode(cy.llama_batch_get_one([1])), target.close, lambda: cy.LlamaContext(m, dp)):
        try:
            call()
        except RuntimeError as e:
            assert "in use by a native call" in str(e), e
            print("busy")
dependent.decode(cy.llama_batch_get_one([1]))
target.decode(cy.llama_batch_get_one([1]))
"""
    )
    assert out.count("busy") == 3
