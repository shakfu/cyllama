# distutils: language = c++

from libc.stdlib cimport malloc, calloc, realloc, free
from libc.math cimport sin, cos, M_PI
from libcpp cimport bool as cppbool  # required for func pointer sigs

from . cimport whisper as wh

import threading

# Constants
class WHISPER:
    SAMPLE_RATE = wh.WHISPER_SAMPLE_RATE
    N_FFT = wh.WHISPER_N_FFT
    HOP_LENGTH = wh.WHISPER_HOP_LENGTH
    CHUNK_SIZE = wh.WHISPER_CHUNK_SIZE

# Enums
class WhisperSamplingStrategy:
    GREEDY = wh.WHISPER_SAMPLING_GREEDY
    BEAM_SEARCH = wh.WHISPER_SAMPLING_BEAM_SEARCH

class WhisperAheadsPreset:
    NONE = wh.WHISPER_AHEADS_NONE
    N_TOP_MOST = wh.WHISPER_AHEADS_N_TOP_MOST
    CUSTOM = wh.WHISPER_AHEADS_CUSTOM
    TINY_EN = wh.WHISPER_AHEADS_TINY_EN
    TINY = wh.WHISPER_AHEADS_TINY
    BASE_EN = wh.WHISPER_AHEADS_BASE_EN
    BASE = wh.WHISPER_AHEADS_BASE
    SMALL_EN = wh.WHISPER_AHEADS_SMALL_EN
    SMALL = wh.WHISPER_AHEADS_SMALL
    MEDIUM_EN = wh.WHISPER_AHEADS_MEDIUM_EN
    MEDIUM = wh.WHISPER_AHEADS_MEDIUM
    LARGE_V1 = wh.WHISPER_AHEADS_LARGE_V1
    LARGE_V2 = wh.WHISPER_AHEADS_LARGE_V2
    LARGE_V3 = wh.WHISPER_AHEADS_LARGE_V3
    LARGE_V3_TURBO = wh.WHISPER_AHEADS_LARGE_V3_TURBO


class WhisperGretype:
    END = wh.WHISPER_GRETYPE_END
    ALT = wh.WHISPER_GRETYPE_ALT
    RULE_REF = wh.WHISPER_GRETYPE_RULE_REF
    CHAR = wh.WHISPER_GRETYPE_CHAR
    CHAR_NOT = wh.WHISPER_GRETYPE_CHAR_NOT
    CHAR_RNG_UPPER = wh.WHISPER_GRETYPE_CHAR_RNG_UPPER
    CHAR_ALT = wh.WHISPER_GRETYPE_CHAR_ALT


def _validate_vad_params(WhisperFullParams params):
    """whisper_full loads params.vad_model_path itself; a non-VAD model aborts there."""
    if params.vad and params.vad_model_path:
        from cyllama.utils.validation import validate_whisper_vad_file

        validate_whisper_vad_file(params.vad_model_path)


def _validate_pcm_samples(samples):
    """Validate a mono 16 kHz float32 PCM buffer before binding a memoryview.

    Checked up front so the error message names the actual problem. Without
    it, mistyped numpy inputs raise a generic "Buffer dtype mismatch" from
    the memoryview cast, and a Python list raises "a bytes-like object is
    required" -- neither of which makes the audio-format requirement obvious.
    """
    try:
        import numpy as _np
    except ImportError:
        _np = None
    if _np is not None and isinstance(samples, _np.ndarray):
        if samples.dtype != _np.float32:
            raise TypeError(
                f"samples must be a float32 array, got dtype={samples.dtype}. "
                "Cast with samples.astype(np.float32) before calling."
            )
        if samples.ndim != 1:
            raise ValueError(
                f"samples must be 1-D mono PCM, got {samples.ndim}-D shape "
                f"{samples.shape}. For stereo input, mix down to mono first."
            )
        if not samples.flags["C_CONTIGUOUS"]:
            raise ValueError(
                "samples must be C-contiguous; "
                "use np.ascontiguousarray(samples) to fix."
            )
    if len(samples) == 0:
        raise ValueError("samples is empty; pass at least one PCM sample")


# Python wrapper classes
cdef class WhisperContextParams:
    cdef wh.whisper_context_params _c_params

    def __init__(self):
        self._c_params = wh.whisper_context_default_params()

    @property
    def use_gpu(self):
        return self._c_params.use_gpu

    @use_gpu.setter
    def use_gpu(self, bint value):
        self._c_params.use_gpu = value

    @property
    def flash_attn(self):
        return self._c_params.flash_attn

    @flash_attn.setter
    def flash_attn(self, bint value):
        self._c_params.flash_attn = value

    @property
    def gpu_device(self):
        return self._c_params.gpu_device

    @gpu_device.setter
    def gpu_device(self, int value):
        self._c_params.gpu_device = value

    @property
    def dtw_token_timestamps(self):
        return self._c_params.dtw_token_timestamps

    @dtw_token_timestamps.setter
    def dtw_token_timestamps(self, bint value):
        self._c_params.dtw_token_timestamps = value

    @property
    def dtw_aheads_preset(self):
        """Alignment-head preset (a `WhisperAheadsPreset` value) used by DTW."""
        return <int>self._c_params.dtw_aheads_preset

    @dtw_aheads_preset.setter
    def dtw_aheads_preset(self, int value):
        # CUSTOM needs a heads array that outlives the context; not exposed.
        if value == wh.WHISPER_AHEADS_CUSTOM:
            raise ValueError("WhisperAheadsPreset.CUSTOM is not supported")
        if not wh.WHISPER_AHEADS_NONE <= value <= wh.WHISPER_AHEADS_LARGE_V3_TURBO:
            raise ValueError(f"invalid dtw_aheads_preset: {value}")
        self._c_params.dtw_aheads_preset = <wh.whisper_alignment_heads_preset>value

    @property
    def dtw_n_top(self):
        """Number of top text layers used with `WhisperAheadsPreset.N_TOP_MOST`."""
        return self._c_params.dtw_n_top

    @dtw_n_top.setter
    def dtw_n_top(self, int value):
        self._c_params.dtw_n_top = value

    @property
    def dtw_mem_size(self):
        """Bytes reserved for the DTW computation (default 128 MiB)."""
        return self._c_params.dtw_mem_size

    @dtw_mem_size.setter
    def dtw_mem_size(self, size_t value):
        self._c_params.dtw_mem_size = value

cdef class WhisperVadParams:
    cdef wh.whisper_vad_params _c_params

    def __init__(self):
        self._c_params = wh.whisper_vad_default_params()

    @property
    def threshold(self):
        return self._c_params.threshold

    @threshold.setter
    def threshold(self, float value):
        self._c_params.threshold = value

    @property
    def min_speech_duration_ms(self):
        return self._c_params.min_speech_duration_ms

    @min_speech_duration_ms.setter
    def min_speech_duration_ms(self, int value):
        self._c_params.min_speech_duration_ms = value

    @property
    def min_silence_duration_ms(self):
        return self._c_params.min_silence_duration_ms

    @min_silence_duration_ms.setter
    def min_silence_duration_ms(self, int value):
        self._c_params.min_silence_duration_ms = value

    @property
    def max_speech_duration_s(self):
        return self._c_params.max_speech_duration_s

    @max_speech_duration_s.setter
    def max_speech_duration_s(self, float value):
        self._c_params.max_speech_duration_s = value

    @property
    def speech_pad_ms(self):
        return self._c_params.speech_pad_ms

    @speech_pad_ms.setter
    def speech_pad_ms(self, int value):
        self._c_params.speech_pad_ms = value

    @property
    def samples_overlap(self):
        return self._c_params.samples_overlap

    @samples_overlap.setter
    def samples_overlap(self, float value):
        self._c_params.samples_overlap = value


cdef class WhisperVadContextParams:
    """Load-time parameters for a standalone :class:`WhisperVadContext`."""
    cdef wh.whisper_vad_context_params _c_params

    def __init__(self):
        self._c_params = wh.whisper_vad_default_context_params()

    @property
    def n_threads(self):
        return self._c_params.n_threads

    @n_threads.setter
    def n_threads(self, int value):
        self._c_params.n_threads = value

    @property
    def use_gpu(self):
        return self._c_params.use_gpu

    @use_gpu.setter
    def use_gpu(self, bint value):
        self._c_params.use_gpu = value

    @property
    def gpu_device(self):
        return self._c_params.gpu_device

    @gpu_device.setter
    def gpu_device(self, int value):
        self._c_params.gpu_device = value


cdef class WhisperVadSegments:
    """Speech spans produced by :class:`WhisperVadContext`.

    Owns the underlying ``whisper_vad_segments``; freed by :meth:`close`,
    ``__exit__``, or ``__dealloc__``. Supports ``len()`` and indexing,
    yielding ``(t0, t1)`` pairs in **10 ms units** -- the same timebase as
    ``WhisperContext.full_get_segment_t0`` / ``_t1``. Divide by 100 for
    seconds. The values are floats rather than ints only because
    whisper.cpp declares the accessors that way.
    """
    cdef wh.whisper_vad_segments * _c_segments

    def __cinit__(self):
        self._c_segments = NULL

    cdef _check_open(self):
        if self._c_segments == NULL:
            raise RuntimeError("WhisperVadSegments is closed")

    def __len__(self):
        self._check_open()
        return wh.whisper_vad_segments_n_segments(self._c_segments)

    def __getitem__(self, int i):
        self._check_open()
        cdef int n = wh.whisper_vad_segments_n_segments(self._c_segments)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"VAD segment index {i} out of range")
        return (
            wh.whisper_vad_segments_get_segment_t0(self._c_segments, i),
            wh.whisper_vad_segments_get_segment_t1(self._c_segments, i),
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def close(self):
        """Release the native segments. Idempotent."""
        if self._c_segments != NULL:
            wh.whisper_vad_free_segments(self._c_segments)
            self._c_segments = NULL

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def __dealloc__(self):
        if self._c_segments != NULL:
            wh.whisper_vad_free_segments(self._c_segments)
            self._c_segments = NULL


cdef class WhisperVadContext:
    """Standalone voice-activity detection, independent of transcription.

    Loads a Silero VAD model converted to ggml and reports where speech
    occurs in an audio buffer. This is the separate path from
    ``WhisperFullParams.vad``, which runs VAD internally as part of
    :meth:`WhisperContext.full` and only exposes the resulting spans via
    :meth:`WhisperContext.full_n_vad_segments`. Use this class when you
    want the segments themselves -- to chunk long audio, to skip silence
    before transcribing, or to gate a streaming pipeline.

    Example:
        >>> with WhisperVadContext("models/ggml-silero-v5.1.2.bin") as vad:
        ...     with vad.segments_from_samples(pcm) as segs:
        ...         for t0, t1 in segs:  # 10 ms units
        ...             print(f"speech {t0/100:.2f}s -> {t1/100:.2f}s")

    Not thread-safe; create one instance per worker thread.
    """
    cdef wh.whisper_vad_context * _c_ctx
    # detect_speech() releases the GIL; close() from another thread freed the context under it.
    # readonly so tests can hold it.
    cdef readonly object _busy_lock

    def __cinit__(self):
        self._c_ctx = NULL
        self._busy_lock = threading.Lock()

    def __init__(self, model_path, WhisperVadContextParams params=None):
        from cyllama.utils.validation import validate_whisper_vad_file

        if params is None:
            params = WhisperVadContextParams()

        validate_whisper_vad_file(model_path)

        model_path_bytes = model_path.encode('utf-8')
        self._c_ctx = wh.whisper_vad_init_from_file_with_params(
            model_path_bytes, params._c_params)

        if self._c_ctx == NULL:
            raise RuntimeError(
                f"Failed to load VAD model from {model_path}. "
                "The file passed basic checks but whisper.cpp could not load it. "
                "Expected a Silero VAD model converted to ggml format."
            )

    cdef _check_open(self):
        if self._c_ctx == NULL:
            raise RuntimeError("WhisperVadContext is closed")

    cdef _acquire(self):
        # Every method touching the context state takes this; detect_speech() runs without the GIL.
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("WhisperVadContext is in use by another thread")
        if self._c_ctx == NULL:
            self._busy_lock.release()
            raise RuntimeError("WhisperVadContext is closed")

    def detect_speech(self, samples, bint reset_state=True):
        """Run the VAD network over PCM samples, producing per-frame probabilities.

        Call :meth:`probs` afterwards for the raw values, or
        :meth:`segments_from_probs` to turn them into spans.

        Args:
            samples: 1-D C-contiguous float32 mono PCM at 16 kHz.
            reset_state: Reset the LSTM state first. Leave True for
                one-shot buffers. Set False for streaming, where
                consecutive chunks of one utterance must share state, and
                call :meth:`reset_state` between utterances.

        Returns:
            True if the detection pass succeeded.
        """
        self._check_open()
        _validate_pcm_samples(samples)

        cdef float[::1] samples_view = samples
        cdef const float * c_samples = &samples_view[0]
        cdef int n_samples = len(samples)
        cdef wh.whisper_vad_context * ctx = self._c_ctx
        cdef bint result
        cdef bint c_reset = reset_state

        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("WhisperVadContext is in use by another thread")
        try:
            self._check_open()
            ctx = self._c_ctx
            with nogil:
                if c_reset:
                    result = wh.whisper_vad_detect_speech(ctx, c_samples, n_samples)
                else:
                    result = wh.whisper_vad_detect_speech_no_reset(
                        ctx, c_samples, n_samples)
        finally:
            self._busy_lock.release()
        return bool(result)

    def reset_state(self):
        """Reset the LSTM state between utterances in a streaming session."""
        self._acquire()
        try:
            wh.whisper_vad_reset_state(self._c_ctx)
        finally:
            self._busy_lock.release()

    def n_probs(self):
        """Number of per-frame speech probabilities from the last detection pass."""
        self._acquire()
        try:
            return wh.whisper_vad_n_probs(self._c_ctx)
        finally:
            self._busy_lock.release()

    def probs(self):
        """Per-frame speech probabilities from the last :meth:`detect_speech` call."""
        cdef int n
        cdef float * p
        self._acquire()
        try:
            n = wh.whisper_vad_n_probs(self._c_ctx)
            p = wh.whisper_vad_probs(self._c_ctx)
            if p == NULL or n <= 0:
                return []
            return [p[i] for i in range(n)]
        finally:
            self._busy_lock.release()

    def segments_from_probs(self, WhisperVadParams params=None):
        """Group the last detection pass's probabilities into speech segments.

        Requires a prior :meth:`detect_speech` call.

        Args:
            params: Segmentation thresholds; uses defaults if None.

        Returns:
            A :class:`WhisperVadSegments` owning the result.
        """
        self._check_open()
        if params is None:
            params = WhisperVadParams()

        cdef wh.whisper_vad_segments * segs
        self._acquire()
        try:
            segs = wh.whisper_vad_segments_from_probs(self._c_ctx, params._c_params)
        finally:
            self._busy_lock.release()
        if segs == NULL:
            raise RuntimeError("Failed to compute VAD segments from probabilities")

        cdef WhisperVadSegments result = WhisperVadSegments.__new__(WhisperVadSegments)
        result._c_segments = segs
        return result

    def segments_from_samples(self, samples, WhisperVadParams params=None):
        """Detect speech and return the segments in one call.

        Equivalent to :meth:`detect_speech` followed by
        :meth:`segments_from_probs`, but done natively in one pass.

        Args:
            samples: 1-D C-contiguous float32 mono PCM at 16 kHz.
            params: Segmentation thresholds; uses defaults if None.

        Returns:
            A :class:`WhisperVadSegments` owning the result.
        """
        self._check_open()
        if params is None:
            params = WhisperVadParams()

        _validate_pcm_samples(samples)

        cdef float[::1] samples_view = samples
        cdef const float * c_samples = &samples_view[0]
        cdef int n_samples = len(samples)
        cdef wh.whisper_vad_segments * segs
        self._acquire()
        try:
            segs = wh.whisper_vad_segments_from_samples(
                self._c_ctx, params._c_params, c_samples, n_samples)
        finally:
            self._busy_lock.release()
        if segs == NULL:
            raise RuntimeError("Failed to compute VAD segments from samples")

        cdef WhisperVadSegments result = WhisperVadSegments.__new__(WhisperVadSegments)
        result._c_segments = segs
        return result

    def close(self):
        """Release the native VAD context. Idempotent; waits for a detect_speech() in progress."""
        with self._busy_lock:
            if self._c_ctx != NULL:
                wh.whisper_vad_free(self._c_ctx)
                self._c_ctx = NULL

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def __dealloc__(self):
        if self._c_ctx != NULL:
            wh.whisper_vad_free(self._c_ctx)
            self._c_ctx = NULL


# =============================================================================
# Streaming-callback trampolines for WhisperFullParams.
#
# whisper.cpp invokes these from inside whisper_full() while the GIL is
# released. Each trampoline:
#   1. reacquires the GIL (`with gil`)
#   2. retrieves the WhisperFullParams instance from user_data
#   3. invokes the stored Python callable
#   4. catches any user-callback exception (raising across the C boundary
#      is undefined behaviour even with `noexcept with gil`) and prints
#      the traceback so failures surface for debugging
#
# The Python callable is stored on the params instance, and the params
# instance itself is the user_data pointer. Lifetime invariant: the
# params object must outlive the whisper_full() call -- which is the
# normal case, since `WhisperContext.full(samples, params)` holds a
# reference to `params` in its local frame for the duration of the call.
# =============================================================================

cdef void _whisper_new_segment_trampoline(
    wh.whisper_context * ctx, wh.whisper_state * state, int n_new, void * user_data
) noexcept with gil:
    cdef WhisperFullParams params = <WhisperFullParams>user_data
    cb = params._new_segment_callback
    if cb is None:
        return
    try:
        cb(n_new)
    except BaseException:
        import traceback
        traceback.print_exc()


cdef void _whisper_progress_trampoline(
    wh.whisper_context * ctx, wh.whisper_state * state, int progress, void * user_data
) noexcept with gil:
    cdef WhisperFullParams params = <WhisperFullParams>user_data
    cb = params._progress_callback
    if cb is None:
        return
    try:
        cb(progress)
    except BaseException:
        import traceback
        traceback.print_exc()


cdef bint _whisper_cancel_flag_callback(void * data) noexcept nogil:
    """Pure-C nogil ggml_abort_callback that reads a bint flag by pointer.

    Polled from whisper.cpp's encode/decode compute threads without
    reacquiring the GIL on every poll; non-zero means "abort the in-flight
    whisper_full". ``data`` is the address of ``WhisperContext._cancel_flag``.
    Mirrors the llama-side ``_cancel_flag_callback``.
    """
    return (<bint*>data)[0]


cdef cppbool _whisper_encoder_begin_trampoline(
    wh.whisper_context * ctx, wh.whisper_state * state, void * user_data
) noexcept with gil:
    cdef WhisperFullParams params = <WhisperFullParams>user_data
    cb = params._encoder_begin_callback
    if cb is None:
        # No callback set: proceed with encoding (the C-side default).
        return True
    try:
        result = cb()
        # Treat any non-False return as "proceed". This matches the
        # idiomatic Python use of bool() on user-returned values.
        return bool(result)
    except BaseException:
        import traceback
        traceback.print_exc()
        # Fail-safe: proceed with encoding rather than aborting on a
        # buggy filter -- consistent with progress_callback in the llama
        # side, which returns True on exception so model loading
        # continues.
        return True


cdef class WhisperFullParams:
    cdef wh.whisper_full_params _c_params
    cdef bytes _language_bytes  # Keep bytes object alive for language parameter
    cdef bytes _initial_prompt_bytes
    cdef bytes _suppress_regex_bytes
    cdef bytes _vad_model_path_bytes
    # Python callables for streaming callbacks. None when no callback
    # is registered. Held on the params instance so they outlive the
    # whisper_full() call as long as the params instance does.
    cdef object _new_segment_callback
    cdef object _progress_callback
    cdef object _encoder_begin_callback

    cdef tuple _pinned_strings(self):
        return (self._language_bytes, self._initial_prompt_bytes,
                self._suppress_regex_bytes, self._vad_model_path_bytes)

    def __init__(self, strategy=wh.WHISPER_SAMPLING_GREEDY):
        self._c_params = wh.whisper_full_default_params(strategy)
        self._language_bytes = None
        self._initial_prompt_bytes = None
        self._suppress_regex_bytes = None
        self._vad_model_path_bytes = None
        self._new_segment_callback = None
        self._progress_callback = None
        self._encoder_begin_callback = None

    @property
    def strategy(self):
        return self._c_params.strategy

    @strategy.setter
    def strategy(self, wh.whisper_sampling_strategy value):
        self._c_params.strategy = value

    @property
    def n_threads(self):
        return self._c_params.n_threads

    @n_threads.setter
    def n_threads(self, int value):
        self._c_params.n_threads = value

    @property
    def n_max_text_ctx(self):
        return self._c_params.n_max_text_ctx

    @n_max_text_ctx.setter
    def n_max_text_ctx(self, int value):
        self._c_params.n_max_text_ctx = value

    @property
    def offset_ms(self):
        return self._c_params.offset_ms

    @offset_ms.setter
    def offset_ms(self, int value):
        self._c_params.offset_ms = value

    @property
    def duration_ms(self):
        return self._c_params.duration_ms

    @duration_ms.setter
    def duration_ms(self, int value):
        self._c_params.duration_ms = value

    @property
    def translate(self):
        return self._c_params.translate

    @translate.setter
    def translate(self, bint value):
        self._c_params.translate = value

    @property
    def no_context(self):
        return self._c_params.no_context

    @no_context.setter
    def no_context(self, bint value):
        self._c_params.no_context = value

    @property
    def no_timestamps(self):
        return self._c_params.no_timestamps

    @no_timestamps.setter
    def no_timestamps(self, bint value):
        self._c_params.no_timestamps = value

    @property
    def single_segment(self):
        return self._c_params.single_segment

    @single_segment.setter
    def single_segment(self, bint value):
        self._c_params.single_segment = value

    @property
    def print_special(self):
        return self._c_params.print_special

    @print_special.setter
    def print_special(self, bint value):
        self._c_params.print_special = value

    @property
    def print_progress(self):
        return self._c_params.print_progress

    @print_progress.setter
    def print_progress(self, bint value):
        self._c_params.print_progress = value

    @property
    def print_realtime(self):
        return self._c_params.print_realtime

    @print_realtime.setter
    def print_realtime(self, bint value):
        self._c_params.print_realtime = value

    @property
    def print_timestamps(self):
        return self._c_params.print_timestamps

    @print_timestamps.setter
    def print_timestamps(self, bint value):
        self._c_params.print_timestamps = value

    @property
    def token_timestamps(self):
        return self._c_params.token_timestamps

    @token_timestamps.setter
    def token_timestamps(self, bint value):
        self._c_params.token_timestamps = value

    @property
    def temperature(self):
        return self._c_params.temperature

    @temperature.setter
    def temperature(self, float value):
        self._c_params.temperature = value

    @property
    def language(self):
        if self._c_params.language == NULL:
            return None
        return self._c_params.language.decode('utf-8')

    @language.setter
    def language(self, value):
        if value is None:
            self._c_params.language = NULL
            self._language_bytes = None
        else:
            self._language_bytes = value.encode('utf-8')
            self._c_params.language = <const char*>self._language_bytes

    # -----------------------------------------------------------------------
    # Token-level timestamp parameters
    # -----------------------------------------------------------------------

    @property
    def thold_pt(self):
        """timestamp token probability threshold"""
        return self._c_params.thold_pt

    @thold_pt.setter
    def thold_pt(self, float value):
        self._c_params.thold_pt = value

    @property
    def thold_ptsum(self):
        """timestamp token sum probability threshold"""
        return self._c_params.thold_ptsum

    @thold_ptsum.setter
    def thold_ptsum(self, float value):
        self._c_params.thold_ptsum = value

    @property
    def max_len(self):
        """max segment length in characters"""
        return self._c_params.max_len

    @max_len.setter
    def max_len(self, int value):
        self._c_params.max_len = value

    @property
    def split_on_word(self):
        """split on word rather than on token"""
        return self._c_params.split_on_word

    @split_on_word.setter
    def split_on_word(self, bint value):
        self._c_params.split_on_word = value

    @property
    def max_tokens(self):
        """max tokens per segment (0 = no limit)"""
        return self._c_params.max_tokens

    @max_tokens.setter
    def max_tokens(self, int value):
        self._c_params.max_tokens = value

    # -----------------------------------------------------------------------
    # Speed-up / debug
    # -----------------------------------------------------------------------

    @property
    def debug_mode(self):
        """enable debug mode (eg. dump log_mel)"""
        return self._c_params.debug_mode

    @debug_mode.setter
    def debug_mode(self, bint value):
        self._c_params.debug_mode = value

    @property
    def audio_ctx(self):
        """overwrite the audio context size (0 = use default)"""
        return self._c_params.audio_ctx

    @audio_ctx.setter
    def audio_ctx(self, int value):
        self._c_params.audio_ctx = value

    @property
    def tdrz_enable(self):
        """enable tinydiarize speaker turn detection"""
        return self._c_params.tdrz_enable

    @tdrz_enable.setter
    def tdrz_enable(self, bint value):
        self._c_params.tdrz_enable = value

    # -----------------------------------------------------------------------
    # Prompt / regex
    # -----------------------------------------------------------------------

    @property
    def suppress_regex(self):
        """regex to suppress tokens matching this pattern"""
        if self._c_params.suppress_regex == NULL:
            return None
        return self._c_params.suppress_regex.decode('utf-8')

    @suppress_regex.setter
    def suppress_regex(self, value):
        if value is None:
            self._c_params.suppress_regex = NULL
            self._suppress_regex_bytes = None
        else:
            self._suppress_regex_bytes = value.encode('utf-8')
            self._c_params.suppress_regex = <const char*>self._suppress_regex_bytes

    @property
    def initial_prompt(self):
        """initial prompt to condition the model (prepended to every decode window)"""
        if self._c_params.initial_prompt == NULL:
            return None
        return self._c_params.initial_prompt.decode('utf-8')

    @initial_prompt.setter
    def initial_prompt(self, value):
        if value is None:
            self._c_params.initial_prompt = NULL
            self._initial_prompt_bytes = None
        else:
            self._initial_prompt_bytes = value.encode('utf-8')
            self._c_params.initial_prompt = <const char*>self._initial_prompt_bytes

    @property
    def carry_initial_prompt(self):
        """if true, always prepend initial_prompt to every decode window"""
        return self._c_params.carry_initial_prompt

    @carry_initial_prompt.setter
    def carry_initial_prompt(self, bint value):
        self._c_params.carry_initial_prompt = value

    # -----------------------------------------------------------------------
    # Language detection
    # -----------------------------------------------------------------------

    @property
    def detect_language(self):
        """if true, auto-detect spoken language"""
        return self._c_params.detect_language

    @detect_language.setter
    def detect_language(self, bint value):
        self._c_params.detect_language = value

    # -----------------------------------------------------------------------
    # Decoding / suppression
    # -----------------------------------------------------------------------

    @property
    def suppress_blank(self):
        """suppress blank outputs at the beginning of sampling"""
        return self._c_params.suppress_blank

    @suppress_blank.setter
    def suppress_blank(self, bint value):
        self._c_params.suppress_blank = value

    @property
    def suppress_nst(self):
        """suppress non-speech tokens"""
        return self._c_params.suppress_nst

    @suppress_nst.setter
    def suppress_nst(self, bint value):
        self._c_params.suppress_nst = value

    @property
    def max_initial_ts(self):
        """max initial timestamp (1.0 = no limit)"""
        return self._c_params.max_initial_ts

    @max_initial_ts.setter
    def max_initial_ts(self, float value):
        self._c_params.max_initial_ts = value

    @property
    def length_penalty(self):
        """length penalty (-1.0 = default from model)"""
        return self._c_params.length_penalty

    @length_penalty.setter
    def length_penalty(self, float value):
        self._c_params.length_penalty = value

    # -----------------------------------------------------------------------
    # Temperature fallback
    # -----------------------------------------------------------------------

    @property
    def temperature_inc(self):
        """temperature increment on fallback (0.0 = disabled)"""
        return self._c_params.temperature_inc

    @temperature_inc.setter
    def temperature_inc(self, float value):
        self._c_params.temperature_inc = value

    @property
    def entropy_thold(self):
        """entropy threshold for decoder fail (triggers temperature fallback)"""
        return self._c_params.entropy_thold

    @entropy_thold.setter
    def entropy_thold(self, float value):
        self._c_params.entropy_thold = value

    @property
    def logprob_thold(self):
        """avg logprob threshold for decoder fail (triggers temperature fallback)"""
        return self._c_params.logprob_thold

    @logprob_thold.setter
    def logprob_thold(self, float value):
        self._c_params.logprob_thold = value

    @property
    def no_speech_thold(self):
        """no speech probability threshold"""
        return self._c_params.no_speech_thold

    @no_speech_thold.setter
    def no_speech_thold(self, float value):
        self._c_params.no_speech_thold = value

    # -----------------------------------------------------------------------
    # Greedy / beam search strategy params
    # -----------------------------------------------------------------------

    @property
    def greedy_best_of(self):
        """number of best candidates to keep for greedy strategy"""
        return wh.whisper_params_get_greedy_best_of(&self._c_params)

    @greedy_best_of.setter
    def greedy_best_of(self, int value):
        wh.whisper_params_set_greedy_best_of(&self._c_params, value)

    @property
    def beam_size(self):
        """beam size for beam search strategy"""
        return wh.whisper_params_get_beam_size(&self._c_params)

    @beam_size.setter
    def beam_size(self, int value):
        wh.whisper_params_set_beam_size(&self._c_params, value)

    @property
    def beam_patience(self):
        """beam search patience factor"""
        return wh.whisper_params_get_beam_patience(&self._c_params)

    @beam_patience.setter
    def beam_patience(self, float value):
        wh.whisper_params_set_beam_patience(&self._c_params, value)

    # -----------------------------------------------------------------------
    # Grammar
    # -----------------------------------------------------------------------

    @property
    def grammar_penalty(self):
        """penalty applied to grammar-violating tokens"""
        return self._c_params.grammar_penalty

    @grammar_penalty.setter
    def grammar_penalty(self, float value):
        self._c_params.grammar_penalty = value

    # -----------------------------------------------------------------------
    # VAD (Voice Activity Detection)
    # -----------------------------------------------------------------------

    @property
    def vad(self):
        """enable voice activity detection"""
        return self._c_params.vad

    @vad.setter
    def vad(self, bint value):
        self._c_params.vad = value

    @property
    def vad_model_path(self):
        """path to VAD model file"""
        if self._c_params.vad_model_path == NULL:
            return None
        return self._c_params.vad_model_path.decode('utf-8')

    @vad_model_path.setter
    def vad_model_path(self, value):
        if value is None:
            self._c_params.vad_model_path = NULL
            self._vad_model_path_bytes = None
        else:
            self._vad_model_path_bytes = value.encode('utf-8')
            self._c_params.vad_model_path = <const char*>self._vad_model_path_bytes

    # ------------------------------------------------------------------
    # Streaming callbacks
    #
    # Register a Python callable to be invoked from inside whisper_full().
    # Pass None to clear. Each callback runs while the GIL has been
    # reacquired by the trampoline, so the callable can do any normal
    # Python work -- but it executes in the middle of a transcription,
    # so keep the body short. A long callback blocks the decoder.
    #
    # The params instance itself is the user_data pointer passed to
    # whisper.cpp, so it must outlive the full() call. That's already
    # the natural case (callers hold a reference for the duration of
    # `ctx.full(samples, params)`), but if you stash params in a place
    # that gets GC'd mid-call, the callback fires on a freed object.
    # ------------------------------------------------------------------

    def set_new_segment_callback(self, callback):
        """Register a callback fired after each new segment is produced.

        Args:
            callback: ``Callable[[int], None]`` where the int is the
                number of *new* segments since the last invocation.
                Use it as an offset into :meth:`WhisperContext.full_n_segments`
                to read just the new segments::

                    def on_new_segments(n_new):
                        n_total = ctx.full_n_segments()
                        for i in range(n_total - n_new, n_total):
                            print(ctx.full_get_segment_text(i))

                    params.set_new_segment_callback(on_new_segments)
                    ctx.full(samples, params)

                Pass ``None`` to clear a previously-registered callback.

        Exceptions raised by the callback are caught and traceback-printed
        but otherwise swallowed -- raising into the C decoder is undefined
        behaviour. The callback runs while the busy-lock is held, so
        result accessors (``full_n_segments``, ``full_get_segment_text``,
        etc.) work but a re-entrant ``full()`` call would deadlock.
        """
        self._new_segment_callback = callback
        if callback is None:
            self._c_params.new_segment_callback = NULL
            self._c_params.new_segment_callback_user_data = NULL
        else:
            self._c_params.new_segment_callback = _whisper_new_segment_trampoline
            self._c_params.new_segment_callback_user_data = <void*>self

    def set_progress_callback(self, callback):
        """Register a callback fired periodically with progress percent.

        Args:
            callback: ``Callable[[int], None]`` where the int is in
                ``[0, 100]``. Pass ``None`` to clear.

        Same exception-handling and reentrancy notes as
        :meth:`set_new_segment_callback`.
        """
        self._progress_callback = callback
        if callback is None:
            self._c_params.progress_callback = NULL
            self._c_params.progress_callback_user_data = NULL
        else:
            self._c_params.progress_callback = _whisper_progress_trampoline
            self._c_params.progress_callback_user_data = <void*>self

    def set_encoder_begin_callback(self, callback):
        """Register a callback fired before encoder runs; return False to abort.

        Args:
            callback: ``Callable[[], bool]`` returning True to proceed
                with encoding or False to abort the current chunk.
                Pass ``None`` to clear.

        Useful for cooperative cancellation (e.g. checking a stop flag
        between chunks). Exceptions raised by the callback are caught,
        traceback-printed, and treated as ``True`` (proceed) -- aborting
        on a buggy filter would be more destructive than continuing.
        """
        self._encoder_begin_callback = callback
        if callback is None:
            self._c_params.encoder_begin_callback = NULL
            self._c_params.encoder_begin_callback_user_data = NULL
        else:
            self._c_params.encoder_begin_callback = _whisper_encoder_begin_trampoline
            self._c_params.encoder_begin_callback_user_data = <void*>self


cdef class WhisperTokenData:
    cdef wh.whisper_token_data _c_data

    def __init__(self):
        pass

    @property
    def id(self):
        return self._c_data.id

    @property
    def tid(self):
        return self._c_data.tid

    @property
    def p(self):
        return self._c_data.p

    @property
    def plog(self):
        return self._c_data.plog

    @property
    def pt(self):
        return self._c_data.pt

    @property
    def ptsum(self):
        return self._c_data.ptsum

    @property
    def t0(self):
        return self._c_data.t0

    @property
    def t1(self):
        return self._c_data.t1

    @property
    def t_dtw(self):
        return self._c_data.t_dtw

    @property
    def vlen(self):
        return self._c_data.vlen


cdef class WhisperContext:
    """Whisper transcription context.

    Loads a whisper.cpp model file and exposes the inference + accessor
    surface as Python methods. Method names mirror the underlying C API
    (``whisper_full`` -> :meth:`full`, ``whisper_full_get_segment_text``
    -> :meth:`full_get_segment_text`, etc.) so upstream documentation at
    https://github.com/ggml-org/whisper.cpp maps directly. The ``full_``
    prefix on accessor methods reflects that they read state populated by
    a prior :meth:`full` call -- it is part of the C symbol name, not a
    separate concept.

    Typical end-to-end usage::

        import numpy as np
        from cyllama.whisper.whisper_cpp import (
            WhisperContext, WhisperContextParams, WhisperFullParams,
        )

        with WhisperContext("ggml-base.en.bin", WhisperContextParams()) as ctx:
            samples = load_pcm_16khz_mono_float32(...)  # 1-D float32 ndarray
            ctx.full(samples, WhisperFullParams())
            for i in range(ctx.full_n_segments()):
                t0 = ctx.full_get_segment_t0(i)  # 10 ms units
                t1 = ctx.full_get_segment_t1(i)
                text = ctx.full_get_segment_text(i)
                print(f"[{t0/100:.2f} -> {t1/100:.2f}] {text}")

    Thread safety: a single ``WhisperContext`` is **not** thread-safe;
    :meth:`full` and :meth:`encode` release the GIL, so two threads
    racing on the same instance corrupt internal state. The non-blocking
    ``_busy_lock`` raises ``RuntimeError`` on contention rather than
    serializing or corrupting -- create one context per worker thread.
    """
    cdef wh.whisper_context * _c_ctx
    # `readonly` so external code (notably the concurrency-guard
    # regression tests) can call `_busy_lock.acquire(blocking=False)` /
    # `release()` to simulate "another thread is in flight" without
    # needing to actually run a slow whisper_full pass on a worker
    # thread. The lock is still set internally by __init__; readonly
    # only blocks Python-level rebinding.
    cdef readonly object _busy_lock
    # Cancellation flag polled by a nogil ggml_abort_callback installed for
    # the duration of full(). Plain bint rather than a C11 atomic: aligned
    # word writes are atomic on every CPU we target, and a transient stale
    # read just delays cancellation by one ggml op poll -- not a correctness
    # problem for a one-shot "abort now" signal. Mirrors LlamaContext.
    cdef bint _cancel_flag

    def __init__(self, model_path, WhisperContextParams params=None):
        import threading
        from cyllama.utils.validation import validate_whisper_file

        if params is None:
            params = WhisperContextParams()

        if params.dtw_token_timestamps:
            # whisper.cpp would silently turn DTW off, or fail with a generic load error.
            if params.flash_attn:
                raise ValueError("dtw_token_timestamps requires flash_attn=False")
            if params.dtw_aheads_preset == wh.WHISPER_AHEADS_NONE:
                raise ValueError("dtw_token_timestamps requires a dtw_aheads_preset other than NONE")

        # Whisper accepts both legacy ggml and newer GGUF magics. Validate
        # that the file exists, is readable, non-empty, AND has a known
        # whisper magic in its first 4 bytes -- otherwise whisper.cpp will
        # try to parse arbitrary garbage and may segfault before returning.
        validate_whisper_file(model_path, kind="whisper model")

        # Concurrent-use guard, created before the context so close() never
        # sees a live pointer with no lock. See _try_acquire_busy().
        self._busy_lock = threading.Lock()

        model_path_bytes = model_path.encode('utf-8')
        self._c_ctx = wh.whisper_init_from_file_with_params(model_path_bytes, params._c_params)

        if self._c_ctx == NULL:
            raise RuntimeError(
                f"Failed to load whisper model from {model_path}. "
                "The file passed basic checks but whisper.cpp could not load it. "
                "Possible causes: unsupported model format/version, corrupt file, "
                "or insufficient memory."
            )

        # The busy lock (created above) is non-blocking: legitimate
        # sequential ownership transfer (asyncio.to_thread,
        # ThreadPoolExecutor) keeps working, but real concurrent use raises
        # a clear RuntimeError. __dealloc__ is intentionally NOT guarded
        # because gc may run it on any thread.
        self._cancel_flag = 0

    def _try_acquire_busy(self):
        """Acquire the busy-lock or raise on contention."""
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError(
                "WhisperContext is currently being used by another thread. "
                "whisper.cpp contexts are not thread-safe -- create one "
                "WhisperContext per thread instead of sharing a single "
                "instance across threads."
            )

    def cancel(self):
        """Request cancellation of an in-flight :meth:`full` transcription.

        Sets a C-level flag polled by a nogil ggml abort-callback installed
        for the duration of :meth:`full`. The next compute-graph poll (inside
        encode/decode) aborts the transcription, which then raises
        ``InterruptedError``. Safe to call from a signal handler or another
        thread. No-op when nothing is running; the flag is cleared at the
        start of the next :meth:`full` call so a request does not carry over.

        Mirrors ``LLM.cancel()`` so the cancellation surface is uniform
        across subsystems.
        """
        self._cancel_flag = 1

    @property
    def cancel_requested(self):
        """Whether :meth:`cancel` has been called and not yet cleared."""
        return bool(self._cancel_flag)

    def install_sigint_handler(self):
        """Install a SIGINT (Ctrl-C) handler that calls :meth:`cancel`.

        Useful for CLI scripts: Ctrl-C interrupts an in-flight :meth:`full`
        cleanly -- it raises ``InterruptedError`` from :meth:`full` instead of
        being deferred until ``whisper_full`` returns. Must be called from the
        main Python thread. The returned handle restores the previous handler
        on ``.restore()`` or context-manager exit. Delegates to the shared
        helper so the surface matches ``LLM.install_sigint_handler()``.
        """
        from cyllama.utils.cancellation import install_sigint_handler
        return install_sigint_handler(self.cancel)

    def __dealloc__(self):
        if self._c_ctx != NULL:
            wh.whisper_free(self._c_ctx)
            self._c_ctx = NULL

    def close(self):
        """Release the underlying whisper context immediately. Idempotent.

        ``__exit__`` propagates the contention error rather than swallowing
        it: exiting while another thread is transcribing means the free is
        unsafe, and skipping it silently would leak the context instead.

        Takes ``_busy_lock`` first: freeing while another thread is inside
        a GIL-released native call (``full``, ``encode``) would free a
        pointer that call still holds, so contention raises rather than
        frees. ``__dealloc__`` needs no such guard -- an in-flight call's
        frame holds a reference, so refcounting already prevents it.

        Raises:
            RuntimeError: another thread is inside a guarded native call.
        """
        if self._c_ctx == NULL:
            return
        self._try_acquire_busy()
        try:
            if self._c_ctx != NULL:
                wh.whisper_free(self._c_ctx)
                self._c_ctx = NULL
        finally:
            self._busy_lock.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    cdef wh.whisper_context * _ptr(self) except NULL:
        # every method reads the pointer here, so none can pass NULL after close()
        if self._c_ctx == NULL:
            raise RuntimeError("WhisperContext is closed")
        return self._c_ctx

    def version(self):
        """whisper.cpp library version string (e.g. ``"1.7.0"``)."""
        return wh.whisper_version().decode('utf-8')

    def system_info(self):
        """Human-readable build/CPU/backend feature summary, multi-line.

        Includes whether AVX/AVX2/AVX512/NEON/Metal/CUDA are compiled in
        and which are active at runtime. Useful for bug reports.
        """
        return wh.whisper_print_system_info().decode('utf-8')

    def n_vocab(self):
        """Number of tokens in the model's vocabulary."""
        return wh.whisper_n_vocab(self._ptr())

    def n_text_ctx(self):
        """Maximum text-decoder context length in tokens."""
        return wh.whisper_n_text_ctx(self._ptr())

    def n_audio_ctx(self):
        """Audio-encoder context length in mel frames."""
        return wh.whisper_n_audio_ctx(self._ptr())

    def is_multilingual(self):
        """True if the loaded model supports non-English input.

        ``.en`` checkpoints (e.g. ``ggml-base.en.bin``) return False;
        the equivalent multilingual checkpoints return True.
        """
        return bool(wh.whisper_is_multilingual(self._ptr()))

    def model_n_vocab(self):
        return wh.whisper_model_n_vocab(self._ptr())

    def model_n_audio_ctx(self):
        return wh.whisper_model_n_audio_ctx(self._ptr())

    def model_n_audio_state(self):
        return wh.whisper_model_n_audio_state(self._ptr())

    def model_n_audio_head(self):
        return wh.whisper_model_n_audio_head(self._ptr())

    def model_n_audio_layer(self):
        return wh.whisper_model_n_audio_layer(self._ptr())

    def model_n_text_ctx(self):
        return wh.whisper_model_n_text_ctx(self._ptr())

    def model_n_text_state(self):
        return wh.whisper_model_n_text_state(self._ptr())

    def model_n_text_head(self):
        return wh.whisper_model_n_text_head(self._ptr())

    def model_n_text_layer(self):
        return wh.whisper_model_n_text_layer(self._ptr())

    def model_n_mels(self):
        return wh.whisper_model_n_mels(self._ptr())

    def model_ftype(self):
        return wh.whisper_model_ftype(self._ptr())

    def model_type(self):
        return wh.whisper_model_type(self._ptr())

    def model_type_readable(self):
        return wh.whisper_model_type_readable(self._ptr()).decode('utf-8')

    def token_to_str(self, int token):
        """Render a single token id back to its text fragment.

        Returns ``""`` for tokens with no string form (e.g. special tokens
        like ``<|endoftext|>`` if the model returns NULL for them).
        """
        # whisper.cpp reads id_to_token.at(token); an unknown id threw through the C ABI and aborted
        if not 0 <= token < wh.whisper_n_vocab(self._ptr()):
            raise IndexError(f"token id {token} out of range")
        cdef const char * result = wh.whisper_token_to_str(self._ptr(), token)
        if result == NULL:
            return ""
        # byte-level BPE: a token can hold part of a multi-byte UTF-8 character
        return result.decode('utf-8', errors='replace')

    def token_eot(self):
        """End-of-transcript special token id (``<|endoftext|>``)."""
        return wh.whisper_token_eot(self._ptr())

    def token_sot(self):
        """Start-of-transcript special token id (``<|startoftranscript|>``)."""
        return wh.whisper_token_sot(self._ptr())

    def token_solm(self):
        """Start-of-language-model special token id."""
        return wh.whisper_token_solm(self._ptr())

    def token_prev(self):
        """``<|prev|>`` special token id (used to feed prior context)."""
        return wh.whisper_token_prev(self._ptr())

    def token_nosp(self):
        """``<|nospeech|>`` special token id."""
        return wh.whisper_token_nosp(self._ptr())

    def token_not(self):
        """``<|notimestamps|>`` special token id."""
        return wh.whisper_token_not(self._ptr())

    def token_beg(self):
        """``<|0.00|>`` segment-begin special token id (timestamp anchor)."""
        return wh.whisper_token_beg(self._ptr())

    def token_lang(self, int lang_id):
        """Token id for the language tag corresponding to ``lang_id``.

        ``lang_id`` is the integer id from :meth:`lang_id`.
        """
        return wh.whisper_token_lang(self._ptr(), lang_id)

    def token_translate(self):
        """``<|translate|>`` task-token id."""
        return wh.whisper_token_translate(self._ptr())

    def token_transcribe(self):
        """``<|transcribe|>`` task-token id."""
        return wh.whisper_token_transcribe(self._ptr())

    def tokenize(self, str text, int max_tokens=512):
        """Tokenize ``text`` to a list of whisper token ids.

        The buffer is sized automatically, so long inputs no longer fail.
        whisper's tokenizer emits at most one token per input byte (every
        match consumes at least one byte of a word, and words partition
        the text), making ``len(text_bytes)`` a sufficient bound. The
        grow-and-retry path below is a backstop in case that upstream
        property ever changes.

        Args:
            text: Input string.
            max_tokens: Minimum buffer capacity. Retained for backward
                compatibility; it no longer caps the result.

        Raises:
            MemoryError: token buffer allocation failed.
        """
        cdef int n_tokens = 0
        cdef bytes text_bytes = text.encode('utf-8')
        cdef int cap = len(text_bytes)
        cdef int needed
        cdef wh.whisper_token * grown
        if max_tokens > cap:
            cap = max_tokens
        if cap < 1:
            cap = 1
        cdef wh.whisper_token * tokens = <wh.whisper_token *>malloc(cap * sizeof(wh.whisper_token))
        if tokens is NULL:
            raise MemoryError("Failed to allocate token buffer")

        try:
            n_tokens = wh.whisper_tokenize(self._ptr(), text_bytes, tokens, cap)
            # The C ABI returns -needed when the buffer is too small; grow
            # and retry once with the size it asked for.
            if n_tokens < 0:
                needed = -n_tokens
                grown = <wh.whisper_token *>realloc(
                    tokens, needed * sizeof(wh.whisper_token))
                if grown is NULL:
                    raise MemoryError("Failed to grow token buffer")
                tokens = grown
                n_tokens = wh.whisper_tokenize(self._ptr(), text_bytes, tokens, needed)
                if n_tokens < 0:
                    raise RuntimeError(
                        f"Tokenization failed: buffer of {needed} tokens still "
                        f"too small (needs {-n_tokens})")

            result = []
            for i in range(n_tokens):
                result.append(tokens[i])
            return result
        finally:
            free(tokens)

    def token_count(self, str text):
        """Count the tokens ``text`` would produce, without allocating."""
        text_bytes = text.encode('utf-8')
        return wh.whisper_token_count(self._ptr(), text_bytes)

    def lang_max_id(self):
        """Largest valid language id (use as upper bound when iterating)."""
        return wh.whisper_lang_max_id()

    def lang_id(self, str lang):
        """Convert an ISO 639-1 code (e.g. ``"en"``, ``"es"``) to its int id.

        Returns -1 if ``lang`` is not a recognised whisper language code.
        """
        lang_bytes = lang.encode('utf-8')
        return wh.whisper_lang_id(lang_bytes)

    def lang_str(self, int id):
        """Convert a language id back to its ISO 639-1 code (e.g. ``"en"``).

        Returns ``None`` if ``id`` is out of range.
        """
        cdef const char * result = wh.whisper_lang_str(id)
        if result == NULL:
            return None
        return result.decode('utf-8')

    def lang_str_full(self, int id):
        """Convert a language id to its English name (e.g. ``"english"``).

        Returns ``None`` if ``id`` is out of range.
        """
        cdef const char * result = wh.whisper_lang_str_full(id)
        if result == NULL:
            return None
        return result.decode('utf-8')

    def pcm_to_mel(self, samples, int n_threads=1):
        """Compute the log-mel spectrogram of PCM samples and store it in the context.

        Low-level building block used by :meth:`full` internally. Run this
        before :meth:`encode` or :meth:`lang_auto_detect` when driving the
        pipeline stage by stage; most callers should just use :meth:`full`.

        Args:
            samples: 1-D C-contiguous float32 mono PCM at 16 kHz.
            n_threads: CPU threads for the transform.

        Raises:
            RuntimeError: Conversion failed, or another thread is currently
                using this context.
        """
        _validate_pcm_samples(samples)

        cdef float[::1] samples_view = samples
        cdef const float * c_samples = &samples_view[0]
        cdef int n_samples = len(samples)
        cdef int result = 0

        self._try_acquire_busy()
        try:
            result = wh.whisper_pcm_to_mel(
                self._ptr(), c_samples, n_samples, n_threads)
        finally:
            self._busy_lock.release()
        if result != 0:
            raise RuntimeError(f"PCM to mel conversion failed with error {result}")
        return result

    def encode(self, int offset=0, int n_threads=1):
        """Run the audio encoder pass on already-mel'd input.

        Low-level building block used by :meth:`full` internally.
        Most callers should use :meth:`full` instead -- it runs the
        complete log-mel + encoder + decoder + segment-extraction
        pipeline in one call.

        Args:
            offset: Mel-frame offset to start encoding from.
            n_threads: CPU threads for the encoder pass.

        Raises:
            ValueError: ``offset`` is negative.
            RuntimeError: Encoding failed (non-zero return from
                ``whisper_encode``).
            RuntimeError: Another thread is currently using this context
                (``WhisperContext`` is not thread-safe).
        """
        if offset < 0:
            # whisper.cpp clamps the offset only from above; a negative one reads before the mel buffer
            raise ValueError(f"offset must be >= 0, got {offset}")
        self._try_acquire_busy()
        cdef int result = 0
        try:
            result = wh.whisper_encode(self._ptr(), offset, n_threads)
        finally:
            self._busy_lock.release()
        if result != 0:
            raise RuntimeError(f"Encoding failed with error {result}")

    def full(self, samples, WhisperFullParams params=None):
        """Run whisper transcription on PCM audio samples.

        Args:
            samples: 1-D C-contiguous float32 buffer of mono PCM samples
                at 16 kHz (typically a numpy array, but any object
                supporting the buffer protocol with the right layout
                works). Length must be > 0.
            params: Decoding parameters; uses defaults if None.

        Raises:
            TypeError: samples is not a numpy float32 array (when numpy
                is the input type) or fails the buffer-protocol bind.
            ValueError: samples is not 1-D, not C-contiguous, or empty,
                or ``params.vad_model_path`` is not a VAD model.
        """
        cdef const float * c_samples = NULL
        cdef int n_samples = 0
        cdef int result = 0
        cdef float[::1] samples_view
        cdef wh.whisper_context * ctx
        cdef wh.whisper_full_params c_params

        if params is None:
            params = WhisperFullParams()

        _validate_pcm_samples(samples)
        _validate_vad_params(params)

        samples_view = samples
        c_samples = &samples_view[0]
        n_samples = len(samples)

        c_params = params._c_params
        # c_params points into these; a callback that resets a string param must not free them mid-call
        pinned = params._pinned_strings()

        # Install the nogil cancellation abort-callback for the duration of
        # this call so cancel() (or a SIGINT handler that calls it) aborts an
        # in-flight transcription -- including mid encode/decode, where one
        # graph compute can take seconds. Clear any stale flag from a prior
        # call first so a cancel() does not carry over. Overrides any
        # abort_callback the user set on params (cyllama does not expose one).
        self._cancel_flag = 0
        c_params.abort_callback = <wh.ggml_abort_callback>&_whisper_cancel_flag_callback
        c_params.abort_callback_user_data = <void*>&self._cancel_flag

        self._try_acquire_busy()
        try:
            ctx = self._ptr()  # after the busy lock: close() cannot free it before the call
            with nogil:
                result = wh.whisper_full(ctx, c_params, c_samples, n_samples)
        finally:
            self._busy_lock.release()
        if result != 0:
            if self._cancel_flag:
                raise InterruptedError("whisper_full aborted by cancel()")
            raise RuntimeError(f"Whisper full processing failed with error {result}")
        return result

    def full_parallel(self, samples, WhisperFullParams params=None, int n_processors=1):
        """Run transcription split across ``n_processors`` worker contexts.

        whisper.cpp partitions the audio into ``n_processors`` chunks and
        decodes them concurrently, then stitches the segments back together
        into the same result accessors :meth:`full` populates. This trades
        some accuracy for throughput: the transcription is not identical to
        :meth:`full` because each chunk loses the preceding chunk's context,
        and boundary timestamps are less precise.

        ``n_processors = 1`` is equivalent to :meth:`full`.

        Args:
            samples: 1-D C-contiguous float32 buffer of mono PCM samples at
                16 kHz, as for :meth:`full`.
            params: Decoding parameters; uses defaults if None.
            n_processors: Number of parallel workers. Must be >= 1.

        Raises:
            ValueError: n_processors < 1, samples fails validation, or
                ``params.vad_model_path`` is not a VAD model.
            RuntimeError: whisper.cpp reported a failure.
        """
        cdef const float * c_samples = NULL
        cdef int n_samples = 0
        cdef int result = 0
        cdef int c_n_processors = n_processors
        cdef float[::1] samples_view
        cdef wh.whisper_context * ctx
        cdef wh.whisper_full_params c_params

        if n_processors < 1:
            raise ValueError(f"n_processors must be >= 1, got {n_processors}")

        if params is None:
            params = WhisperFullParams()

        _validate_pcm_samples(samples)
        _validate_vad_params(params)

        samples_view = samples
        c_samples = &samples_view[0]
        n_samples = len(samples)

        c_params = params._c_params
        pinned = params._pinned_strings()  # see full()

        # Same cancellation wiring as full(); whisper_full_parallel forwards
        # the abort callback to each worker state.
        self._cancel_flag = 0
        c_params.abort_callback = <wh.ggml_abort_callback>&_whisper_cancel_flag_callback
        c_params.abort_callback_user_data = <void*>&self._cancel_flag

        self._try_acquire_busy()
        try:
            ctx = self._ptr()  # after the busy lock: close() cannot free it before the call
            with nogil:
                result = wh.whisper_full_parallel(
                    ctx, c_params, c_samples, n_samples, c_n_processors)
        finally:
            self._busy_lock.release()
        if result != 0:
            if self._cancel_flag:
                raise InterruptedError("whisper_full_parallel aborted by cancel()")
            raise RuntimeError(f"Whisper parallel processing failed with error {result}")
        return result

    def lang_auto_detect(self, int offset_ms=0, int n_threads=4):
        """Detect the spoken language from the context's current mel spectrogram.

        Requires :meth:`pcm_to_mel` (or a prior :meth:`full`) to have
        populated the mel; the encoder pass is run internally. Only the
        first token is decoded, so this is far cheaper than transcribing
        just to discover the language.

        Args:
            offset_ms: Offset into the audio to analyse, in milliseconds.
            n_threads: Threads to use.

        Returns:
            A ``(lang_id, probs)`` tuple, where ``probs`` is a list of
            per-language probabilities indexed by language id. Pass
            ``lang_id`` to :meth:`lang_str` for the ISO code.

        Raises:
            RuntimeError: The model is English-only, or whisper.cpp
                reported a failure (bad offset, encoder failure).
        """
        cdef int max_langs = wh.whisper_lang_max_id() + 1
        cdef float * probs
        self._try_acquire_busy()
        try:
            # English-only checkpoints have no language tokens, so upstream
            # happily returns an arbitrary id with near-uniform probabilities
            # rather than failing. Refuse instead of handing back noise.
            if not wh.whisper_is_multilingual(self._ptr()):
                raise RuntimeError(
                    "lang_auto_detect requires a multilingual model; this "
                    "checkpoint is English-only (.en). Use a non-.en model."
                )
            probs = <float *>malloc(max_langs * sizeof(float))
            if probs == NULL:
                raise MemoryError("Failed to allocate language probability array")
            try:
                result = wh.whisper_lang_auto_detect(
                    self._ptr(), offset_ms, n_threads, probs)
                if result < 0:
                    raise RuntimeError(
                        f"Language auto-detection failed with error {result}")
                return result, [probs[i] for i in range(max_langs)]
            finally:
                free(probs)
        finally:
            self._busy_lock.release()

    # ------------------------------------------------------------------
    # Result accessors. Read state populated by the most recent full()
    # call. Calling these before full() is undefined-behavior territory
    # (whisper.cpp returns whatever the uninitialized state contains).
    # ------------------------------------------------------------------

    cdef int _check_segment(self, int i_segment) except -1:
        # whisper.cpp indexes its result vectors unchecked
        if not 0 <= i_segment < wh.whisper_full_n_segments(self._ptr()):
            raise IndexError(f"segment index {i_segment} out of range")
        return 0

    cdef int _check_token(self, int i_segment, int i_token) except -1:
        self._check_segment(i_segment)
        if not 0 <= i_token < wh.whisper_full_n_tokens(self._ptr(), i_segment):
            raise IndexError(f"token index {i_token} out of range for segment {i_segment}")
        return 0

    def full_n_vad_segments(self):
        """Number of speech segments the internal VAD kept.

        Only populated when the most recent :meth:`full` ran with
        ``params.vad = True``; otherwise returns 0. These are the raw
        VAD spans, distinct from the transcription segments counted by
        :meth:`full_n_segments`.
        """
        return wh.whisper_full_n_vad_segments(self._ptr())

    def full_get_vad_segment_t0(self, int i):
        """Start of VAD segment ``i`` in **10 ms units**, in original audio time.

        ``i`` must be in ``[0, full_n_vad_segments())``.
        """
        if not 0 <= i < wh.whisper_full_n_vad_segments(self._ptr()):
            raise IndexError(f"VAD segment index {i} out of range")
        return wh.whisper_full_get_vad_segment_t0(self._ptr(), i)

    def full_get_vad_segment_t1(self, int i):
        """End of VAD segment ``i`` in **10 ms units**, in original audio time.

        ``i`` must be in ``[0, full_n_vad_segments())``.
        """
        if not 0 <= i < wh.whisper_full_n_vad_segments(self._ptr()):
            raise IndexError(f"VAD segment index {i} out of range")
        return wh.whisper_full_get_vad_segment_t1(self._ptr(), i)

    def full_n_segments(self):
        """Number of segments in the most recent transcription.

        A segment is a contiguous span of recognized speech with its own
        start/end timestamps. Use as the upper bound for iterating with
        :meth:`full_get_segment_text`, :meth:`full_get_segment_t0`, etc.
        """
        return wh.whisper_full_n_segments(self._ptr())

    def full_lang_id(self):
        """Detected language id of the most recent transcription.

        Combine with :meth:`lang_str` for the ISO code (``"en"``) or
        :meth:`lang_str_full` for the English name (``"english"``).
        Returns -1 if the model didn't run language detection
        (e.g. ``.en`` checkpoint, or ``language`` was forced in params).
        """
        return wh.whisper_full_lang_id(self._ptr())

    def full_get_segment_t0(self, int i_segment):
        """Start time of segment ``i_segment`` in **10 ms units**.

        Divide by 100 to get seconds. This is whisper.cpp's native
        timebase -- not milliseconds. ``i_segment`` must be in
        ``[0, full_n_segments())``.
        """
        self._check_segment(i_segment)
        return wh.whisper_full_get_segment_t0(self._ptr(), i_segment)

    def full_get_segment_t1(self, int i_segment):
        """End time of segment ``i_segment`` in **10 ms units**.

        Divide by 100 to get seconds. See :meth:`full_get_segment_t0`.
        """
        self._check_segment(i_segment)
        return wh.whisper_full_get_segment_t1(self._ptr(), i_segment)

    def full_get_segment_text(self, int i_segment):
        """Transcribed text of segment ``i_segment`` as a UTF-8 string.

        Raises ``IndexError`` if ``i_segment`` is out of range.
        """
        self._check_segment(i_segment)
        cdef const char * result = wh.whisper_full_get_segment_text(self._ptr(), i_segment)
        if result == NULL:
            return ""
        # a segment split at a token boundary can end inside a multi-byte character
        return result.decode('utf-8', errors='replace')

    def full_n_tokens(self, int i_segment):
        """Number of tokens in segment ``i_segment``.

        Use as the upper bound for iterating with
        :meth:`full_get_token_text` / :meth:`full_get_token_id` / etc.
        """
        self._check_segment(i_segment)
        return wh.whisper_full_n_tokens(self._ptr(), i_segment)

    def full_get_token_text(self, int i_segment, int i_token):
        """Text fragment for token ``i_token`` of segment ``i_segment``.

        Returns ``""`` if the C side returned NULL.
        """
        self._check_token(i_segment, i_token)
        cdef const char * result = wh.whisper_full_get_token_text(self._ptr(), i_segment, i_token)
        if result == NULL:
            return ""
        # byte-level BPE: a token can hold part of a multi-byte UTF-8 character
        return result.decode('utf-8', errors='replace')

    def full_get_token_id(self, int i_segment, int i_token):
        """Vocabulary id for token ``i_token`` of segment ``i_segment``."""
        self._check_token(i_segment, i_token)
        return wh.whisper_full_get_token_id(self._ptr(), i_segment, i_token)

    def full_get_token_data(self, int i_segment, int i_token):
        """Full :class:`WhisperTokenData` for one token.

        Includes the token id, log-probability, sampled probability,
        timestamp probability, and (when DTW token-timestamps are
        enabled in :class:`WhisperContextParams`) the DTW-aligned start
        and end times.
        """
        self._check_token(i_segment, i_token)
        cdef wh.whisper_token_data c_data = wh.whisper_full_get_token_data(self._ptr(), i_segment, i_token)

        data = WhisperTokenData()
        data._c_data = c_data
        return data

    def full_get_token_p(self, int i_segment, int i_token):
        """Sampled probability of token ``i_token`` in ``[0.0, 1.0]``.

        Convenience accessor; same as ``full_get_token_data(...).p``.
        """
        self._check_token(i_segment, i_token)
        return wh.whisper_full_get_token_p(self._ptr(), i_segment, i_token)

    def full_get_segment_no_speech_prob(self, int i_segment):
        """No-speech probability for segment ``i_segment`` in ``[0.0, 1.0]``.

        High values indicate the segment is likely silence/noise rather
        than spoken content. Usable as a confidence filter to drop
        spurious segments from the output.
        """
        self._check_segment(i_segment)
        return wh.whisper_full_get_segment_no_speech_prob(self._ptr(), i_segment)

    def print_timings(self):
        """Print accumulated timing breakdown to stderr.

        Reports load / mel / sample / encode / decode / batchd / prompt
        wall-clock totals. Useful for profiling. Timings accumulate
        across calls; use :meth:`reset_timings` to zero them.
        """
        wh.whisper_print_timings(self._ptr())

    def reset_timings(self):
        """Zero out the timing counters reported by :meth:`print_timings`."""
        wh.whisper_reset_timings(self._ptr())

cdef class WhisperState:
    cdef wh.whisper_state * _c_state
    cdef WhisperContext _ctx

    def __init__(self, WhisperContext ctx):
        self._ctx = ctx
        self._c_state = wh.whisper_init_state(ctx._ptr())

        if self._c_state == NULL:
            raise RuntimeError("Failed to initialize whisper state")

    def __dealloc__(self):
        if self._c_state != NULL:
            wh.whisper_free_state(self._c_state)
            self._c_state = NULL

    def close(self):
        """Release the underlying whisper state immediately. Idempotent."""
        if self._c_state != NULL:
            wh.whisper_free_state(self._c_state)
            self._c_state = NULL

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

# Module-level functions
def ggml_backend_load_all():
    """Load all available ggml backends (CUDA, Metal, Vulkan, etc.).

    Must be called before creating a WhisperContext so that GPU backends
    are registered and available for inference.
    """
    import os
    from .._internal.backend_dl import libs_to_load
    _dir = os.path.dirname(os.path.abspath(__file__))
    # In dynamic builds the backend libs live alongside the llama extension
    _llama_dir = os.path.join(os.path.dirname(_dir), "llama")
    if os.path.isdir(_llama_dir):
        wh.ggml_backend_load_all_from_path(_llama_dir.encode())
    else:
        wh.ggml_backend_load_all_from_path(_dir.encode())
    # Wheel repair tools (auditwheel/delvewheel) place backend libs in a
    # cyllama_<variant>.libs/ directory and rename them with content hashes.
    # ggml's built-in discovery breaks on renamed files, so we load each
    # candidate individually — ggml_backend_load() silently skips files
    # that are not valid backends.
    _site = os.path.dirname(os.path.dirname(_dir))  # site-packages/
    for _path in libs_to_load(_site):
        wh.ggml_backend_load(_path)

cdef void _no_log_cb(wh.ggml_log_level level, const char * text, void * user_data) noexcept:
    pass

def disable_logging():
    """Suppress all C-level log output from whisper.cpp and ggml."""
    wh.whisper_log_set(_no_log_cb, NULL)

def version():
    return wh.whisper_version().decode('utf-8')

def print_system_info():
    return wh.whisper_print_system_info().decode('utf-8')

def lang_max_id():
    return wh.whisper_lang_max_id()

def lang_id(str lang):
    lang_bytes = lang.encode('utf-8')
    return wh.whisper_lang_id(lang_bytes)

def lang_str(int id):
    cdef const char * result = wh.whisper_lang_str(id)
    if result == NULL:
        return None
    return result.decode('utf-8')

def lang_str_full(int id):
    cdef const char * result = wh.whisper_lang_str_full(id)
    if result == NULL:
        return None
    return result.decode('utf-8')


cdef struct _Biquad:
    float b0, b1, b2, a1, a2, r1, r2


cdef inline float _biquad_step(_Biquad * q, float x) noexcept nogil:
    # direct form 2 transposed, as ma_biquad_process_pcm_frame_f32
    cdef float y = q.b0 * x + q.r1
    q.r1 = q.b1 * x - q.a1 * y + q.r2
    q.r2 = q.b2 * x - q.a2 * y
    return y


def resample_linear(const float[::1] samples not None, unsigned int rate_in, unsigned int rate_out):
    """Resample mono float32 PCM with miniaudio's default linear resampler.

    This is what whisper-cli decodes with: linear interpolation plus an
    order-4 Butterworth low-pass at min(rate_in, rate_out) / 2, applied to the
    input when downsampling and to the output when upsampling.

    Returns:
        ``array('f')`` of ``ceil(len(samples) * rate_out / rate_in)`` samples.
    """
    from array import array
    from math import gcd
    if rate_in == 0 or rate_out == 0:
        raise ValueError("sample rates must be positive")
    cdef Py_ssize_t n = samples.shape[0]
    if rate_in == rate_out or n == 0:
        return array("f", samples)
    cdef unsigned int g = gcd(rate_in, rate_out)
    cdef unsigned long long r_in = rate_in // g
    cdef unsigned long long r_out = rate_out // g
    cdef unsigned long long n_cap = (<unsigned long long>n * r_out + r_in - 1) // r_in
    out = array("f", bytes(4 * n_cap))
    cdef float[::1] o = out

    # ma_lpf order 4 = two ma_lpf2 sections, q = 1 / (2 cos((1 + 2i) * pi / 8))
    cdef _Biquad lpf[2]
    cdef double fs = max(rate_in, rate_out)
    cdef double fc = min(rate_in, rate_out) * 0.5
    cdef double w = 2 * M_PI * fc / fs
    cdef double s = sin(w), c = cos(w), a, q, a0
    cdef int i
    for i in range(2):
        q = 1 / (2 * cos((1 + 2 * i) * (M_PI / 8)))
        a = s / (2 * q)
        a0 = 1 + a
        lpf[i].b0 = <float>(((1 - c) / 2) / a0)
        lpf[i].b1 = <float>((1 - c) / a0)
        lpf[i].b2 = <float>(((1 - c) / 2) / a0)
        lpf[i].a1 = <float>((-2 * c) / a0)
        lpf[i].a2 = <float>((1 - a) / a0)
        lpf[i].r1 = 0
        lpf[i].r2 = 0

    cdef bint down = rate_in > rate_out
    cdef unsigned long long adv_int = r_in // r_out, adv_frac = r_in % r_out
    cdef unsigned long long t_int = 1, t_frac = 0  # 1 loads an input before the first output
    cdef Py_ssize_t n_in = 0, n_out = 0
    cdef float x0 = 0, x1 = 0, y, frac
    with nogil:
        while n_out < <Py_ssize_t>n_cap:
            while t_int > 0 and n_in < n:
                x0 = x1
                x1 = samples[n_in]
                if down:
                    x1 = _biquad_step(&lpf[1], _biquad_step(&lpf[0], x1))
                n_in += 1
                t_int -= 1
            if t_int > 0:
                break
            frac = <float>t_frac / <float>r_out
            y = x0 + (x1 - x0) * frac
            if not down:
                y = _biquad_step(&lpf[1], _biquad_step(&lpf[0], y))
            o[n_out] = y
            n_out += 1
            t_int += adv_int
            t_frac += adv_frac
            if t_frac >= r_out:
                t_frac -= r_out
                t_int += 1
    # n_out == n_cap by construction; slice (a copy) rather than resize the exported array
    return out if n_out == <Py_ssize_t>n_cap else out[:n_out]
