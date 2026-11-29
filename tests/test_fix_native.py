"""Regression tests for the native-binding fixes from docs/dev/261129-review.md."""

import json
import math
import sys
import threading
from array import array
from pathlib import Path

import pytest

from cyllama.whisper import cli

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
LLAMA_MODEL = MODELS / "Llama-3.2-1B-Instruct-Q8_0.gguf"
MTMD_MODEL = MODELS / "embeddinggemma-2-Q8_0.gguf"
MTMD_MMPROJ = MODELS / "mmproj-embeddinggemma-2-Q8_0.gguf"

needs_llama = pytest.mark.skipif(not LLAMA_MODEL.exists(), reason="Llama-3.2-1B model not available")
needs_mtmd = pytest.mark.skipif(
    not (MTMD_MODEL.exists() and MTMD_MMPROJ.exists()), reason="embeddinggemma-2 model or mmproj not available"
)


# --- llama: add_logit_bias -------------------------------------------------


@pytest.mark.parametrize("token", [-1, 32, 10_000])
def test_logit_bias_out_of_vocab_raises(token):
    # backend sampling GGML_ASSERTs on such a token; the CPU path skipped it silently
    from cyllama.llama.llama_cpp import LlamaSampler

    s = LlamaSampler()
    with pytest.raises(ValueError, match="out of range"):
        s.add_logit_bias(32, [(0, 1.0), (token, 1.0)])
    assert len(s) == 0


def test_logit_bias_in_vocab_accepted():
    from cyllama.llama.llama_cpp import LlamaSampler

    s = LlamaSampler()
    s.add_logit_bias(32, [(0, 1.0), (31, -1.0)])
    assert len(s) == 1


# --- llama: model pinned while a GIL-released init reads it ---------------


@pytest.fixture
def llama_model():
    from cyllama.llama.llama_cpp import LlamaModel, LlamaModelParams, disable_logging

    disable_logging()
    m = LlamaModel(str(LLAMA_MODEL), LlamaModelParams(), verbose=False)
    yield m
    m._n_inflight = 0
    m.close()


@needs_llama
def test_model_close_refuses_while_native_call_in_flight(llama_model):
    llama_model._n_inflight = 1
    with pytest.raises(RuntimeError, match="in use"):
        llama_model.close()
    assert llama_model.n_embd > 0  # still open
    llama_model._n_inflight = 0
    llama_model.close()


@needs_llama
def test_context_init_pins_model(llama_model):
    # llama_init_from_model runs without the GIL; close() freed the model under it
    from cyllama.llama.llama_cpp import LlamaContext, LlamaContextParams

    params = LlamaContextParams()
    params.n_ctx = 8192
    made = []
    t = threading.Thread(target=lambda: made.append(LlamaContext(llama_model, params)))
    t.start()
    seen = False
    while t.is_alive() and not seen:
        seen = llama_model._n_inflight == 1
    if seen:
        with pytest.raises(RuntimeError, match="in use"):
            llama_model.close()
    t.join()
    assert seen, "context init never observed in flight"
    assert llama_model._n_inflight == 0
    made[0].close()


# --- mtmd: busy lock --------------------------------------------------------


@pytest.fixture
def mtmd_ctx():
    from cyllama.llama.llama_cpp import LlamaModel, LlamaModelParams, MtmdContext, MtmdContextParams, disable_logging

    disable_logging()
    model = LlamaModel(str(MTMD_MODEL), LlamaModelParams(), verbose=False)
    ctx = MtmdContext(str(MTMD_MMPROJ), model, MtmdContextParams(use_gpu=False, n_threads=2, warmup=False))
    yield ctx, model
    ctx.close()
    model.close()


@needs_mtmd
def test_mtmd_concurrent_use_raises(mtmd_ctx):
    ctx, model = mtmd_ctx
    assert ctx._busy_lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="another thread"):
            ctx.tokenize("hello", [])
        with pytest.raises(RuntimeError, match="another thread"):
            ctx.close()
    finally:
        ctx._busy_lock.release()
    assert model._n_inflight == 0
    assert len(ctx.tokenize("hello", [])) >= 1  # usable again; pin released
    assert model._n_inflight == 0


@needs_mtmd
def test_model_close_refuses_during_mtmd_call(mtmd_ctx):
    ctx, model = mtmd_ctx
    seen = []

    def run():
        for _ in range(200):
            ctx.tokenize("hello " * 200, [])

    t = threading.Thread(target=run)
    t.start()
    while t.is_alive():
        if model._n_inflight:
            seen.append(True)
            with pytest.raises(RuntimeError, match="in use"):
                model.close()
            break
    t.join()
    assert seen
    assert model._n_inflight == 0


# --- tts: one accept per token ---------------------------------------------


def test_tts_accepts_each_token_once(monkeypatch):
    from cyllama.llama import tts

    EOS = 99

    class Sampler:
        def __init__(self):
            self.accepted = []
            self.seq = iter([5, 6, 7, EOS])

        def sample(self, ctx, idx):  # like LlamaSampler.sample: samples and accepts
            t = next(self.seq)
            self.accepted.append(t)
            return t

        def accept(self, t):
            self.accepted.append(t)

    class Vocab:
        def tokenize(self, text, add_special, parse_special):
            return [1]

        def is_control(self, t):
            return False

        def is_eog(self, t):
            return t == EOS

        def detokenize(self, toks):
            return ""

    class Ctx:
        n_ctx = 1024

        def decode(self, batch):
            return 0

    g = tts.TTSGenerator.__new__(tts.TTSGenerator)
    g.tts_version = "0.2"
    g.use_guide_tokens = False
    g.vocab = Vocab()
    g.audio_text = g.audio_data = ""
    g.speaker_file = None
    g.context_ttc = Ctx()
    g.sampler = Sampler()
    g.n_predict = 10
    g.guide_token_id = -1
    g.audio_code_range = (5, 7)
    codes = g.generate_codes("hi")
    assert len(codes) == 3  # audio codes, offset to the range start
    assert g.sampler.accepted == [5, 6, 7, EOS]


# --- whisper: string params pinned during full() ----------------------------


class _Str(str):
    """A str whose encode() returns a bytes object the test holds."""

    def encode(self, *a, **k):
        self.b = str.encode(self, *a, **k)
        return self.b


def test_full_pins_param_strings_set_from_a_callback(whisper_model_path, sample_audio_path):
    import numpy as np

    from cyllama.whisper import whisper_cpp as wh

    wh.disable_logging()
    samples, _ = cli.load_wav_file(sample_audio_path)
    samples = np.asarray(samples, dtype=np.float32)[: 16000 * 3]
    params = wh.WhisperFullParams()
    prompt = _Str("names: Kennedy")
    params.initial_prompt = prompt
    params.no_context = True
    refs = []

    def on_progress(p):
        if not refs:
            params.initial_prompt = "replaced"  # dropped the bytes whisper_full still reads
            refs.append(sys.getrefcount(prompt.b))

    params.set_progress_callback(on_progress)
    with wh.WhisperContext(whisper_model_path) as ctx:
        ctx.full(samples, params)
    assert refs, "progress callback did not run"
    # the attribute, getrefcount's argument, and the pin held by full()
    assert refs[0] >= 3


# --- whisper: busy lock on lang_auto_detect and VAD -------------------------


def test_lang_auto_detect_takes_busy_lock(whisper_model_path):
    from cyllama.whisper import whisper_cpp as wh

    wh.disable_logging()
    with wh.WhisperContext(whisper_model_path) as ctx:
        assert ctx._busy_lock.acquire(blocking=False)
        try:
            with pytest.raises(RuntimeError, match="another thread"):
                ctx.lang_auto_detect()
        finally:
            ctx._busy_lock.release()


@pytest.mark.parametrize("method", ["reset_state", "n_probs", "probs"])
def test_vad_methods_take_busy_lock(method):
    from cyllama.whisper import whisper_cpp as wh

    vad = wh.WhisperVadContext.__new__(wh.WhisperVadContext)
    assert vad._busy_lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="in use"):
            getattr(vad, method)()
    finally:
        vad._busy_lock.release()
    with pytest.raises(RuntimeError, match="closed"):
        getattr(vad, method)()


# --- whisper cli: resampler -------------------------------------------------

# miniaudio ma_decoder output (whisper-cli's decoder) for a 0.5 impulse at index 1
MA_44100 = [0.0, 0.06976154446601868, 0.14242544770240784, -0.04659617319703102, 0.018167059868574142]
MA_8000 = [0.0, 0.0, 0.0, 0.02349521405994892, 0.14097128808498383, 0.34100884199142456, 0.40138816833496094]


@pytest.mark.parametrize(
    "sr, n_in, n_out, head",
    [(44100, 48, 18, MA_44100), (8000, 6, 12, MA_8000)],
)
def test_resample_matches_miniaudio(sr, n_in, n_out, head):
    x = [0.0] * n_in
    x[1] = 0.5
    y = cli.resample_audio(x, sr, 16000)
    assert y.typecode == "f" and len(y) == n_out
    assert list(y[: len(head)]) == pytest.approx(head, rel=1e-6, abs=1e-9)


def test_resample_attenuates_aliasing():
    # a 15 kHz tone at 48 kHz folds to 1 kHz at 16 kHz; the low-pass removes it
    sr = 48000
    x = array("f", (math.sin(2 * math.pi * 15000 * i / sr) for i in range(sr)))
    y = cli.resample_audio(x, sr, 16000)
    rms = math.sqrt(sum(v * v for v in y[1000:]) / (len(y) - 1000))
    assert rms < 0.05  # linear interpolation alone left 0.51


def test_resample_numpy_input():
    np = pytest.importorskip("numpy")
    x = np.zeros(48, dtype=np.float64)
    x[1] = 0.5
    y = cli.resample_audio(x, 44100, 16000)
    assert list(y[:5]) == pytest.approx(MA_44100, rel=1e-6, abs=1e-9)


# --- whisper cli: upstream flag semantics -----------------------------------


def test_token_timestamps_off_by_default():
    # upstream: token_timestamps = output_wts || output_jsn_full || max_len > 0
    p = cli.WhisperParams()
    assert cli.create_whisper_params_from_args(p).token_timestamps is False
    p.output_jsn_full = True
    assert cli.create_whisper_params_from_args(p).token_timestamps is True


class _FakeCtx:
    def __init__(self):
        self.calls = []

    def full(self, samples, params):
        self.calls.append(("full",))
        return 0

    def full_parallel(self, samples, params, n):
        self.calls.append(("full_parallel", n))
        return 0

    def full_n_segments(self):
        return 0


def test_processors_runs_full_parallel(sample_audio_path, capsys):
    p = cli.WhisperParams()
    p.no_prints = True
    p.n_processors = 3
    ctx = _FakeCtx()
    cli.process_file(sample_audio_path, p, ctx=ctx)
    assert ctx.calls == [("full_parallel", 3)]
    cli.warn_unsupported(p)
    assert "--processors" not in capsys.readouterr().err


def test_ojf_writes_full_detail_to_plain_json(sample_audio_path, whisper_model_path, tmp_path):
    p = cli.WhisperParams()
    p.no_prints = True
    p.model = whisper_model_path
    p.output_jsn_full = True
    base = tmp_path / "out"
    cli.process_file(sample_audio_path, p, output_base=str(base))
    assert not (tmp_path / "out_full.json").exists()
    seg = json.loads((tmp_path / "out.json").read_text())["segments"][0]
    assert seg["tokens"]


# --- llama: LlamaContext busy guard -----------------------------------------


@pytest.fixture
def held_decode():
    """A context whose decode is held in flight on a thread by a waiting abort callback."""
    from cyllama.llama.llama_cpp import (
        LlamaContext,
        LlamaContextParams,
        LlamaModel,
        LlamaModelParams,
        disable_logging,
        llama_batch_get_one,
    )

    disable_logging()
    mparams = LlamaModelParams()
    mparams.n_gpu_layers = 0  # the abort callback is polled by the CPU backend
    model = LlamaModel(str(LLAMA_MODEL), mparams, verbose=False)
    cparams = LlamaContextParams()
    cparams.n_ctx = 256
    cparams.n_threads = 1
    cparams.n_threads_batch = 1
    ctx = LlamaContext(model, cparams, verbose=False)
    started, release = threading.Event(), threading.Event()

    def wait():
        started.set()
        release.wait(30)
        return False

    ctx.set_abort_callback(wait)
    errors = []

    def run():
        try:
            ctx.decode(llama_batch_get_one([1, 2, 3, 4], 0))
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    assert started.wait(30), "decode never reached the abort callback"
    yield ctx, model, llama_batch_get_one
    release.set()
    t.join(30)
    assert not errors, errors
    assert model._n_inflight == 0
    ctx.set_abort_callback(None)
    ctx.decode(llama_batch_get_one([5], 4))  # usable again; guard released
    ctx.close()
    model.close()


@needs_llama
def test_concurrent_decode_raises(held_decode):
    ctx, _, batch_get_one = held_decode
    with pytest.raises(RuntimeError, match="in use"):
        ctx.decode(batch_get_one([9], 10))


@needs_llama
def test_sample_during_decode_raises(held_decode):
    from cyllama.llama.llama_cpp import LlamaSampler

    ctx = held_decode[0]
    s = LlamaSampler()
    s.add_greedy()
    with pytest.raises(RuntimeError, match="in use"):
        s.sample(ctx, -1)


@needs_llama
def test_context_close_during_decode_raises(held_decode):
    ctx = held_decode[0]
    with pytest.raises(RuntimeError, match="in use"):
        ctx.close()
    with pytest.raises(RuntimeError, match="in use"):
        ctx.set_abort_callback(None)  # the decode is still polling the old callback
    assert ctx.n_ctx == 256  # still open


@needs_llama
def test_model_close_during_decode_raises(held_decode):
    _, model, _ = held_decode
    assert model._n_inflight == 1
    with pytest.raises(RuntimeError, match="in use"):
        model.close()
    assert model.n_embd > 0  # still open


@needs_llama
def test_decode_from_abort_callback_raises():
    # re-entrant use from a callback inside the decode is refused, not run on the same context
    from cyllama.llama.llama_cpp import (
        LlamaContext,
        LlamaContextParams,
        LlamaModel,
        LlamaModelParams,
        disable_logging,
        llama_batch_get_one,
    )

    disable_logging()
    mparams = LlamaModelParams()
    mparams.n_gpu_layers = 0
    with LlamaModel(str(LLAMA_MODEL), mparams, verbose=False) as model:
        cparams = LlamaContextParams()
        cparams.n_ctx = 256
        ctx = LlamaContext(model, cparams, verbose=False)
        seen = []

        def reenter():
            if not seen:
                try:
                    ctx.decode(llama_batch_get_one([7], 50))
                except RuntimeError as e:
                    seen.append(e)
            return False

        ctx.set_abort_callback(reenter)
        ctx.decode(llama_batch_get_one([1, 2], 0))
        assert seen and "in use" in str(seen[0])
        ctx.set_abort_callback(None)
        ctx.close()


@needs_mtmd
def test_mtmd_eval_chunks_marks_llama_ctx_busy(mtmd_ctx):
    from cyllama.llama.llama_cpp import LlamaContext, LlamaContextParams

    mctx, model = mtmd_ctx
    cparams = LlamaContextParams()
    cparams.n_ctx = 256
    cparams.n_threads = 1
    cparams.n_threads_batch = 1
    lctx = LlamaContext(model, cparams, verbose=False)
    chunks = mctx.tokenize("hello world", [])
    started, release = threading.Event(), threading.Event()

    def wait():
        started.set()
        release.wait(30)
        return False

    lctx.set_abort_callback(wait)
    errors = []

    def run():
        try:
            mctx.eval_chunks(lctx, chunks, 0)
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=run)
    t.start()
    try:
        assert started.wait(30), "eval_chunks never reached the abort callback"
        assert lctx._busy_lock.locked()
        with pytest.raises(RuntimeError, match="in use"):
            lctx.close()
    finally:
        release.set()
        t.join(30)
    assert not errors, errors
    assert not lctx._busy_lock.locked() and model._n_inflight == 0
    lctx.close()


# --- llama: vocab and save pin the model; sampler close guard ---------------


@needs_llama
@pytest.mark.parametrize("op", ["tokenize", "detokenize"])
def test_vocab_call_pins_model(llama_model, op):
    # llama_tokenize/llama_detokenize run without the GIL; close() freed the model under them
    vocab = llama_model.get_vocab()
    text = "the quick brown fox jumps over the lazy dog. " * 200_000
    if op == "tokenize":
        call = lambda: vocab.tokenize(text, add_special=False, parse_special=False)  # noqa: E731
    else:
        toks = vocab.tokenize(text, add_special=False, parse_special=False)
        call = lambda: vocab.detokenize(toks, text_len_max=len(text) + 16)  # noqa: E731
    t = threading.Thread(target=call)
    t.start()
    seen = False
    while t.is_alive() and not seen:
        seen = llama_model._n_inflight == 1
    if seen:
        with pytest.raises(RuntimeError, match="in use"):
            llama_model.close()
    t.join()
    assert seen, f"{op} never observed in flight"
    assert llama_model._n_inflight == 0


@needs_llama
def test_save_pins_model(llama_model, tmp_path):
    from cyllama.llama.llama_cpp import model_save_to_file

    t = threading.Thread(target=model_save_to_file, args=(llama_model, str(tmp_path / "out.gguf")))
    t.start()
    seen = False
    while t.is_alive() and not seen:
        seen = llama_model._n_inflight == 1
    if seen:
        with pytest.raises(RuntimeError, match="in use"):
            llama_model.close()
    t.join()
    assert seen, "save never observed in flight"
    assert llama_model._n_inflight == 0


def test_sampler_close_and_reuse_refused_while_busy():
    # close() freed the chain under a GIL-released sample/accept on another thread
    from cyllama.llama.llama_cpp import LlamaSampler

    s = LlamaSampler()
    s.add_greedy()
    s._n_busy = 1
    with pytest.raises(RuntimeError, match="in use"):
        s.close()
    with pytest.raises(RuntimeError, match="in use"):
        s.accept(0)
    s._n_busy = 0
    s.accept(0)
    s.close()


@needs_llama
def test_sampler_busy_released_after_sample_error(held_decode):
    # sample() on a busy context raises; the sampler must not stay marked busy
    from cyllama.llama.llama_cpp import LlamaSampler

    ctx, _, _ = held_decode
    s = LlamaSampler()
    s.add_greedy()
    with pytest.raises(RuntimeError, match="in use"):
        s.sample(ctx, -1)
    assert s._n_busy == 0
    s.close()


@needs_llama
@pytest.mark.parametrize(
    "call",
    [
        lambda c: c.kv_cache_clear(),
        lambda c: c.memory_seq_rm(0, 0, -1),
        lambda c: c.memory_seq_cp(0, 1, 0, -1),
        lambda c: c.memory_seq_keep(0),
        lambda c: c.memory_seq_add(0, 0, -1, 1),
        lambda c: c.memory_seq_pos_max(0),
        lambda c: c.get_logits(),
        lambda c: c.get_logits_ith(-1),
        lambda c: c.get_embeddings(),
        lambda c: c.get_state_size(),
        lambda c: c.get_state_data(),
        lambda c: c.set_n_threads(1, 1),
        lambda c: c.synchronize(),
    ],
)
def test_state_access_during_decode_raises(held_decode, call):
    # the decode thread writes the KV cache, logits and state these read or modify
    ctx, _, _ = held_decode
    with pytest.raises(RuntimeError, match="in use"):
        call(ctx)
