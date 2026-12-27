# mtmd.pyx - Cython implementation of libmtmd multimodal support
#
# This file provides Python/Cython wrappers for the mtmd C API from llama.cpp
# Includes support for vision and audio multimodal capabilities

# distutils: language = c++
# cython: language_level = 3

import os
import threading
from typing import List, Optional, Union, Tuple, Any
from enum import IntEnum

cimport cython
from cython cimport view
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy
from libc.stdint cimport uint32_t, int32_t
from libc.stddef cimport size_t

from .mtmd cimport *
# from .llama cimport llama_model, llama_context, llama_token, llama_pos, llama_seq_id
# from .ggml cimport ggml_log_level


class MtmdInputChunkType(IntEnum):
    """Enum for mtmd input chunk types."""
    TEXT = MTMD_INPUT_CHUNK_TYPE_TEXT
    IMAGE = MTMD_INPUT_CHUNK_TYPE_IMAGE
    AUDIO = MTMD_INPUT_CHUNK_TYPE_AUDIO


class MtmdGenAudioType(IntEnum):
    """Audio generation pipeline exposed by an mmproj."""
    NONE = MTMD_GEN_AUDIO_TYPE_NONE
    QWEN3TTS = MTMD_GEN_AUDIO_TYPE_QWEN3TTS
    POCKETTTS = MTMD_GEN_AUDIO_TYPE_POCKETTTS
    SOPRANO = MTMD_GEN_AUDIO_TYPE_SOPRANO
    LFM3A = MTMD_GEN_AUDIO_TYPE_LFM3A
    CHATTERBOX = MTMD_GEN_AUDIO_TYPE_CHATTERBOX
    DRAMA3 = MTMD_GEN_AUDIO_TYPE_DRAMA3
    ZONOS3 = MTMD_GEN_AUDIO_TYPE_ZONOS3
    YUE2 = MTMD_GEN_AUDIO_TYPE_YUE2
    MINIMAX_MUSIC3 = MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3
    FISH_S2 = MTMD_GEN_AUDIO_TYPE_FISH_S2
    MOSHI = MTMD_GEN_AUDIO_TYPE_MOSHI
    KOKORO = MTMD_GEN_AUDIO_TYPE_KOKORO
    TINY_VOCA = MTMD_GEN_AUDIO_TYPE_TINY_VOCA
    VOXCPM2 = MTMD_GEN_AUDIO_TYPE_VOXCPM2
    REVERB = MTMD_GEN_AUDIO_TYPE_REVERB


class MtmdMediaType(IntEnum):
    """Media kind reported by :func:`get_media_meta`."""
    UNKNOWN = MTMD_HELPER_MEDIA_TYPE_UNKNOWN
    IMAGE = MTMD_HELPER_MEDIA_TYPE_IMAGE
    AUDIO = MTMD_HELPER_MEDIA_TYPE_AUDIO
    VIDEO = MTMD_HELPER_MEDIA_TYPE_VIDEO


class MtmdGenAudioOutMode(IntEnum):
    """What a response that continues a sequence (``n_past > 0``) outputs."""
    AUTO = MTMD_HELPER_GEN_AUDIO_OUT_AUTO    # the model switches between text and audio itself
    TEXT = MTMD_HELPER_GEN_AUDIO_OUT_TEXT
    AUDIO = MTMD_HELPER_GEN_AUDIO_OUT_AUDIO
    MIXED = MTMD_HELPER_GEN_AUDIO_OUT_MIXED  # interleaved text and audio


cdef class MtmdContextParams:
    """Parameters for creating an mtmd context."""

    cdef mtmd_context_params _params
    # Retains the encoded media_marker so the const char* stored in
    # _params.media_marker stays valid for the lifetime of the params
    # object. Without this, the bytes object is collected as soon as the
    # __init__ frame returns and the C pointer dangles.
    cdef bytes _media_marker_bytes

    def __init__(self, use_gpu: bool = True, print_timings: bool = False,
                 n_threads: int = 1, media_marker: str = None,
                 flash_attn_type: int = 0, image_min_tokens: int = -1,
                 image_max_tokens: int = -1, warmup: bool = True,
                 batch_max_tokens: int = None):
        """Initialize mtmd context parameters.

        Args:
            use_gpu: Whether to use GPU acceleration
            print_timings: Whether to print timing information
            n_threads: Number of threads for processing
            media_marker: Custom media marker (defaults to mtmd default)
            flash_attn_type: Flash attention type (0=auto, see llama_flash_attn_type enum)
            image_min_tokens: Minimum number of tokens for image input (-1=from metadata)
            image_max_tokens: Maximum number of tokens for image input (-1=from metadata)
            warmup: Whether to run a warmup encode pass after initialization
            batch_max_tokens: Soft cap on output tokens per encode batch
                (None=keep mtmd default of 1024; the first image is always
                added even if it exceeds this limit)
        """
        self._params = mtmd_context_params_default()
        self._params.use_gpu = use_gpu
        self._params.print_timings = print_timings
        self._params.n_threads = n_threads
        self._params.flash_attn_type = <llama_flash_attn_type>flash_attn_type
        self._params.image_min_tokens = image_min_tokens
        self._params.image_max_tokens = image_max_tokens
        self._params.warmup = warmup

        if batch_max_tokens is not None:
            self._params.batch_max_tokens = batch_max_tokens

        if media_marker is not None:
            self._media_marker_bytes = media_marker.encode('utf-8')
            self._params.media_marker = self._media_marker_bytes

    @property
    def use_gpu(self) -> bool:
        return self._params.use_gpu

    @use_gpu.setter
    def use_gpu(self, value: bool):
        self._params.use_gpu = value

    @property
    def print_timings(self) -> bool:
        return self._params.print_timings

    @print_timings.setter
    def print_timings(self, value: bool):
        self._params.print_timings = value

    @property
    def n_threads(self) -> int:
        return self._params.n_threads

    @n_threads.setter
    def n_threads(self, value: int):
        self._params.n_threads = value

    @property
    def flash_attn_type(self) -> int:
        return self._params.flash_attn_type

    @flash_attn_type.setter
    def flash_attn_type(self, value: int):
        self._params.flash_attn_type = <llama_flash_attn_type>value

    @property
    def image_min_tokens(self) -> int:
        return self._params.image_min_tokens

    @image_min_tokens.setter
    def image_min_tokens(self, value: int):
        self._params.image_min_tokens = value

    @property
    def image_max_tokens(self) -> int:
        return self._params.image_max_tokens

    @image_max_tokens.setter
    def image_max_tokens(self, value: int):
        self._params.image_max_tokens = value

    @property
    def warmup(self) -> bool:
        """Whether to run a warmup encode pass after initialization."""
        return self._params.warmup

    @warmup.setter
    def warmup(self, value: bool):
        self._params.warmup = value

    @property
    def batch_max_tokens(self) -> int:
        """Soft cap on output tokens per encode batch (default: 1024)."""
        return self._params.batch_max_tokens

    @batch_max_tokens.setter
    def batch_max_tokens(self, value: int):
        self._params.batch_max_tokens = value


cdef class MtmdBitmap:
    """Wrapper for mtmd_bitmap structure."""

    cdef mtmd_bitmap * _bitmap
    cdef bint _owner

    def __init__(self):
        self._bitmap = NULL
        self._owner = False

    def __dealloc__(self):
        if self._bitmap is not NULL and self._owner:
            mtmd_bitmap_free(self._bitmap)

    @staticmethod
    def create_image(width: int, height: int, data: bytes) -> MtmdBitmap:
        """Create a bitmap from image data.

        Args:
            width: Image width in pixels
            height: Image height in pixels
            data: RGB image data (width * height * 3 bytes)

        Returns:
            MtmdBitmap instance
        """
        if width <= 0 or height <= 0:
            raise ValueError(
                f"width and height must be positive (got width={width}, height={height})"
            )
        # mtmd_bitmap_init takes a raw unsigned char* with no length and reads
        # width * height * 3 bytes (RGB, 1 byte/channel). Validate up front so
        # short buffers raise a clean Python error instead of letting the C
        # side read past the bytes object.
        cdef Py_ssize_t expected = <Py_ssize_t>width * <Py_ssize_t>height * 3
        if len(data) < expected:
            raise ValueError(
                f"data buffer too small for {width}x{height} RGB image: "
                f"need {expected} bytes, got {len(data)}"
            )
        cdef MtmdBitmap bitmap = MtmdBitmap()
        cdef bytes _data = <bytes>data
        cdef const unsigned char* data_ptr = <const unsigned char*>_data
        bitmap._bitmap = mtmd_bitmap_init(<uint32_t>width, <uint32_t>height, data_ptr)
        bitmap._owner = True

        if bitmap._bitmap is NULL:
            raise RuntimeError("Failed to create image bitmap")

        return bitmap

    @staticmethod
    def create_audio(samples: List[float]) -> MtmdBitmap:
        """Create a bitmap from audio data.

        Args:
            samples: List of float audio samples (PCM F32 format)

        Returns:
            MtmdBitmap instance
        """
        cdef MtmdBitmap bitmap = MtmdBitmap()
        cdef size_t n_samples = len(samples)
        cdef float* data_ptr = <float*>malloc(n_samples * sizeof(float))

        if data_ptr is NULL:
            raise MemoryError("Failed to allocate memory for audio data")

        try:
            # Copy samples to C array
            for i in range(n_samples):
                data_ptr[i] = samples[i]

            bitmap._bitmap = mtmd_bitmap_init_from_audio(n_samples, data_ptr)
            bitmap._owner = True

            if bitmap._bitmap is NULL:
                raise RuntimeError("Failed to create audio bitmap")

        finally:
            free(data_ptr)

        return bitmap

    @staticmethod
    def from_file(mtmd_ctx, file_path: str) -> MtmdBitmap:
        """Load bitmap from file.

        Args:
            mtmd_ctx: MtmdContext instance
            file_path: Path to image or audio file

        Returns:
            MtmdBitmap instance
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        cdef MtmdBitmap bitmap = MtmdBitmap()
        _require_mtmd(mtmd_ctx)
        cdef MtmdContext ctx = <MtmdContext>mtmd_ctx
        cdef bytes path_bytes = file_path.encode('utf-8')
        cdef mtmd_helper_init_opt opt = mtmd_helper_init_opt_default()

        bitmap._bitmap = mtmd_helper_bitmap_init_from_file(ctx._ctx, path_bytes, False, opt).bitmap
        bitmap._owner = True

        if bitmap._bitmap is NULL:
            raise RuntimeError(f"Failed to load bitmap from file: {file_path}")

        return bitmap

    @staticmethod
    def from_buffer(mtmd_ctx, data: bytes) -> MtmdBitmap:
        """Load bitmap from buffer.

        Args:
            mtmd_ctx: MtmdContext instance
            data: File data buffer

        Returns:
            MtmdBitmap instance
        """
        cdef MtmdBitmap bitmap = MtmdBitmap()
        _require_mtmd(mtmd_ctx)
        cdef MtmdContext ctx = <MtmdContext>mtmd_ctx
        cdef const unsigned char* buf_ptr = <const unsigned char*>data
        cdef size_t buf_len = len(data)
        cdef mtmd_helper_init_opt opt = mtmd_helper_init_opt_default()

        bitmap._bitmap = mtmd_helper_bitmap_init_from_buf(ctx._ctx, buf_ptr, buf_len, False, opt).bitmap
        bitmap._owner = True

        if bitmap._bitmap is NULL:
            raise RuntimeError("Failed to load bitmap from buffer")

        return bitmap

    @property
    def width(self) -> int:
        """Get bitmap width."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")
        return mtmd_bitmap_get_nx(self._bitmap)

    @property
    def height(self) -> int:
        """Get bitmap height."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")
        return mtmd_bitmap_get_ny(self._bitmap)

    @property
    def data(self) -> bytes:
        """Get bitmap data as bytes."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")

        cdef const unsigned char* data_ptr = mtmd_bitmap_get_data(self._bitmap)
        cdef size_t n_bytes = mtmd_bitmap_get_n_bytes(self._bitmap)

        return (<char*>data_ptr)[:n_bytes]

    @property
    def is_audio(self) -> bool:
        """Check if this is an audio bitmap."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")
        return mtmd_bitmap_is_audio(self._bitmap)

    @property
    def is_voice(self) -> bool:
        """Check if this is a predefined-voice bitmap (see :meth:`MtmdContext.gen_audio_voice`)."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")
        return mtmd_bitmap_is_voice(self._bitmap)

    @property
    def id(self) -> Optional[str]:
        """Get bitmap ID."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")

        cdef const char* id_ptr = mtmd_bitmap_get_id(self._bitmap)
        if id_ptr is NULL:
            return None
        return id_ptr.decode('utf-8')

    @id.setter
    def id(self, value: str):
        """Set bitmap ID."""
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")

        cdef bytes id_bytes = value.encode('utf-8')
        mtmd_bitmap_set_id(self._bitmap, id_bytes)

    def set_transcript(self, text: Optional[str]) -> None:
        """Set the transcript of an audio bitmap; None clears it.

        Some TTS models use it to clone a speaker reference more closely.
        Upstream has no getter.
        """
        if self._bitmap is NULL:
            raise RuntimeError("Bitmap not initialized")
        if text is None:
            mtmd_bitmap_set_transcript(self._bitmap, NULL)
            return
        cdef bytes text_bytes = text.encode('utf-8')
        mtmd_bitmap_set_transcript(self._bitmap, text_bytes)


cdef class MtmdInputChunk:
    """Wrapper for mtmd_input_chunk structure."""

    cdef const mtmd_input_chunk * _chunk
    cdef bint _owner
    cdef object _parent  # the MtmdInputChunks that owns a borrowed _chunk

    def __init__(self):
        self._chunk = NULL
        self._owner = False
        self._parent = None

    def __dealloc__(self):
        if self._chunk is not NULL and self._owner:
            mtmd_input_chunk_free(<mtmd_input_chunk*>self._chunk)

    @property
    def type(self) -> MtmdInputChunkType:
        """Get the chunk type."""
        if self._chunk is NULL:
            raise RuntimeError("Chunk not initialized")
        return MtmdInputChunkType(mtmd_input_chunk_get_type(self._chunk))

    @property
    def n_tokens(self) -> int:
        """Get number of tokens in this chunk."""
        if self._chunk is NULL:
            raise RuntimeError("Chunk not initialized")
        return mtmd_input_chunk_get_n_tokens(self._chunk)

    @property
    def n_pos(self) -> int:
        """Get number of positions in this chunk."""
        if self._chunk is NULL:
            raise RuntimeError("Chunk not initialized")
        return mtmd_input_chunk_get_n_pos(self._chunk)

    @property
    def id(self) -> Optional[str]:
        """Get chunk ID (None for text chunks)."""
        if self._chunk is NULL:
            raise RuntimeError("Chunk not initialized")

        cdef const char* id_ptr = mtmd_input_chunk_get_id(self._chunk)
        if id_ptr is NULL:
            return None
        return id_ptr.decode('utf-8')

    def get_text_tokens(self) -> List[int]:
        """Get text tokens from this chunk."""
        if self._chunk is NULL:
            raise RuntimeError("Chunk not initialized")

        if self.type != MtmdInputChunkType.TEXT:
            raise ValueError("This is not a text chunk")

        cdef size_t n_tokens_out
        cdef const llama_token* tokens = mtmd_input_chunk_get_tokens_text(self._chunk, &n_tokens_out)

        if tokens is NULL:
            return []

        return [tokens[i] for i in range(n_tokens_out)]


cdef class MtmdInputChunks:
    """Wrapper for mtmd_input_chunks structure."""

    cdef mtmd_input_chunks * _chunks
    cdef bint _owner

    def __init__(self):
        self._chunks = mtmd_input_chunks_init()
        self._owner = True

        if self._chunks is NULL:
            raise RuntimeError("Failed to initialize input chunks")

    def __dealloc__(self):
        if self._chunks is not NULL and self._owner:
            mtmd_input_chunks_free(self._chunks)

    def __len__(self) -> int:
        """Get number of chunks."""
        if self._chunks is NULL:
            return 0
        return mtmd_input_chunks_size(self._chunks)

    def __getitem__(self, idx: int) -> MtmdInputChunk:
        """Get chunk by index."""
        if self._chunks is NULL:
            raise RuntimeError("Chunks not initialized")

        cdef size_t size = mtmd_input_chunks_size(self._chunks)
        if idx < 0 or idx >= size:
            raise IndexError(f"Index {idx} out of range [0, {size})")

        cdef MtmdInputChunk chunk = MtmdInputChunk()
        chunk._chunk = mtmd_input_chunks_get(self._chunks, idx)
        chunk._owner = False  # Managed by chunks container
        chunk._parent = self

        return chunk

    @property
    def total_tokens(self) -> int:
        """Get total number of tokens across all chunks."""
        if self._chunks is NULL:
            return 0
        return mtmd_helper_get_n_tokens(self._chunks)

    @property
    def total_positions(self) -> int:
        """Get total number of positions across all chunks."""
        if self._chunks is NULL:
            return 0
        return mtmd_helper_get_n_pos(self._chunks)


cdef class MtmdContext:
    """Main multimodal context for libmtmd."""

    cdef mtmd_context * _ctx
    cdef object _model_ref  # Keep reference to prevent GC
    cdef size_t _encoded_tokens  # tokens of the chunk the last encode_chunk produced
    # Non-blocking guard for the GIL-released calls and close(); readonly so tests can hold it.
    cdef readonly object _busy_lock

    def __cinit__(self):
        self._busy_lock = threading.Lock()

    def __init__(self, mmproj_path: str, llama_model: LlamaModel, params: MtmdContextParams = None):
        """Initialize mtmd context.

        Args:
            mmproj_path: Path to multimodal projector file (.mmproj)
            llama_model: LlamaModel instance
            params: Optional context parameters
        """
        if not os.path.exists(mmproj_path):
            raise FileNotFoundError(f"Multimodal projector file not found: {mmproj_path}")

        if params is None:
            params = MtmdContextParams()

        if llama_model is None or llama_model.ptr is NULL:
            raise RuntimeError("LlamaModel is closed")
        self._model_ref = llama_model
        cdef bytes path_bytes = mmproj_path.encode('utf-8')
        cdef const char * c_path = path_bytes
        cdef llama.llama_model* model_ptr = llama_model.ptr
        cdef mtmd_context_params c_params = params._params
        cdef mtmd_context * created
        # Without the GIL: loading the projector and its warmup take seconds.
        llama_model._n_inflight += 1  # LlamaModel.close() raises until the load returns
        try:
            with nogil:
                created = mtmd_init_from_file(c_path, model_ptr, c_params)
        finally:
            llama_model._n_inflight -= 1
        self._ctx = created

        if self._ctx is NULL:
            raise RuntimeError(f"Failed to initialize mtmd context from: {mmproj_path}")

    def __dealloc__(self):
        if self._ctx is not NULL:
            mtmd_free(self._ctx)
            self._ctx = NULL

    cdef int _check_open(self) except -1:
        if self._ctx is NULL:
            raise RuntimeError("Context not initialized")
        # mtmd_context keeps the llama_model pointer; LlamaModel.close() frees it regardless
        if (<LlamaModel>self._model_ref).ptr is NULL:
            raise RuntimeError("LlamaModel is closed")
        return 0

    cdef int _enter(self) except -1:
        # Take the busy lock and pin the model for a GIL-released call; pair with _release().
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError(
                "MtmdContext is currently being used by another thread; "
                "mtmd contexts are not thread-safe, create one per thread")
        try:
            self._check_open()
        except BaseException:
            self._busy_lock.release()
            raise
        (<LlamaModel>self._model_ref)._n_inflight += 1
        return 0

    cdef void _release(self):
        (<LlamaModel>self._model_ref)._n_inflight -= 1
        self._busy_lock.release()

    def close(self):
        """Release the underlying mtmd context immediately. Idempotent.

        Raises:
            RuntimeError: another thread is inside a GIL-released call on this context.
        """
        if self._ctx is NULL:
            return
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("MtmdContext is in use by another thread; cannot close it")
        try:
            if self._ctx is not NULL:
                mtmd_free(self._ctx)
                self._ctx = NULL
        finally:
            self._busy_lock.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @property
    def supports_vision(self) -> bool:
        """Check if the model supports vision input."""
        if self._ctx is NULL:
            return False
        return mtmd_support_vision(self._ctx)

    @property
    def supports_audio(self) -> bool:
        """Check if the model supports audio input."""
        if self._ctx is NULL:
            return False
        return mtmd_support_audio(self._ctx)

    @property
    def audio_sample_rate(self) -> int:
        """Get audio sample rate in Hz (-1 if audio not supported)."""
        if self._ctx is NULL:
            return -1
        return mtmd_get_audio_sample_rate(self._ctx)

    @property
    def gen_audio_info(self) -> dict:
        """Audio generation pipeline: ``type`` (MtmdGenAudioType), ``sample_rate``, ``n_channels``, ``model_variant``, ``n_voices``."""
        self._check_open()
        cdef mtmd_gen_audio_info inf = mtmd_gen_audio_get_info(self._ctx)
        return {
            "type": MtmdGenAudioType(inf.type),
            "sample_rate": inf.sample_rate,
            "n_channels": inf.n_channels,
            "model_variant": inf.model_variant.decode('utf-8') if inf.model_variant is not NULL else None,
            "n_voices": inf.n_voices,
        }

    def gen_audio_voices(self) -> list:
        """Names of the predefined voices of the audio generation pipeline; empty if none."""
        self._check_open()
        names = []
        cdef int32_t i = 0
        cdef const char * name = mtmd_gen_audio_voice_name(self._ctx, i)
        while name is not NULL:
            names.append(name.decode('utf-8'))
            i += 1
            name = mtmd_gen_audio_voice_name(self._ctx, i)
        return names

    def gen_audio_g2p(self, word: str) -> Optional[str]:
        """Pronunciation of ``word`` from the mmproj's letter-to-sound model, phonemes separated by spaces.

        Returns None if the model has no letter-to-sound model or no pronunciation for ``word``.
        """
        self._check_open()
        cdef bytes word_b = word.encode('utf-8')
        cdef size_t cap = 256
        cdef char * buf
        cdef int32_t n
        while True:
            buf = <char *>malloc(cap)
            if buf is NULL:
                raise MemoryError("Failed to allocate g2p buffer")
            try:
                n = mtmd_gen_audio_g2p(self._ctx, word_b, buf, cap)
                if n >= 0:
                    return buf[:n].decode('utf-8', errors='replace') if n > 0 else None
            finally:
                free(buf)
            # -1: buffer too small; no size hint upstream
            if cap >= (1 << 20):
                raise RuntimeError(f"g2p output for {word!r} exceeds {cap} bytes")
            cap *= 4

    def gen_audio_voice(self, name: str) -> MtmdBitmap:
        """Predefined voice as a bitmap, to pass as ``speaker`` to :meth:`MtmdAudioGenerator.set_input`.

        Names match case-insensitively. Raises ValueError for an unknown name.
        """
        self._check_open()
        cdef bytes name_b = name.encode('utf-8')
        cdef mtmd_bitmap * bmp = mtmd_gen_audio_get_voice(self._ctx, name_b)
        if bmp is NULL:
            raise ValueError(f"unknown voice {name!r}; available: {self.gen_audio_voices()}")
        cdef MtmdBitmap bitmap = MtmdBitmap()
        bitmap._bitmap = bmp
        bitmap._owner = True
        return bitmap

    @property
    def marker(self) -> str:
        """Get the media marker string used by this context.

        This is the marker (e.g. the default from ``get_default_media_marker``
        or a custom one set via ``MtmdContextParams``) that must appear in the
        prompt text wherever media is to be inserted.
        """
        self._check_open()
        cdef const char* marker = mtmd_get_marker(self._ctx)
        if marker is NULL:
            raise RuntimeError("Failed to get media marker")
        return marker.decode('utf-8')

    @property
    def uses_non_causal(self) -> bool:
        """Check if model requires non-causal attention for decode."""
        if self._ctx is NULL:
            return False
        return mtmd_decode_use_non_causal(self._ctx, NULL)

    @property
    def uses_mrope(self) -> bool:
        """Check if model uses M-RoPE for decode."""
        if self._ctx is NULL:
            return False
        return mtmd_decode_use_mrope(self._ctx)

    @property
    def capabilities(self) -> dict:
        """Model/mmproj capabilities: ``chat``, ``vision``, ``audio``, ``video``,
        ``audio_stream``, ``audio_duplex``, ``text_gen``, ``audio_gen``, ``audio_gen_spk_ref``.

        ``video`` is also False when the build lacks MTMD_VIDEO.
        ``audio_duplex`` means the model speaks while it listens (e.g. Hibiki).
        ``audio_gen_spk_ref`` means a speaker reference is used for voice cloning.
        """
        self._check_open()
        cdef LlamaModel model = self._model_ref
        cdef mtmd_helper_cap c = mtmd_helper_get_capabilities(model.ptr, self._ctx)
        return {
            "chat": c.chat, "vision": c.vision, "audio": c.audio, "video": c.video,
            "audio_stream": c.audio_stream, "audio_duplex": c.audio_duplex, "text_gen": c.text_gen,
            "audio_gen": c.audio_gen, "audio_gen_spk_ref": c.audio_gen_spk_ref,
        }

    def model_can_chat(self, LlamaContext llama_ctx) -> bool:
        """Whether the paired text model can be used for chat.

        Some mmproj/model pairings are encode-only (embedding or
        classification projectors) and have no usable chat path.
        """
        self._check_open()
        _require_llama_ctx(llama_ctx)
        return mtmd_helper_get_capabilities(llama.llama_get_model(llama_ctx.ptr), self._ctx).chat

    def batch(self) -> MtmdBatch:
        """Create a batch for encoding several media chunks in one pass.

        See :class:`MtmdBatch`.
        """
        self._check_open()
        cdef mtmd_batch * b = mtmd_batch_init(self._ctx)
        if b is NULL:
            raise RuntimeError("Failed to create mtmd batch")
        cdef MtmdBatch batch = MtmdBatch.__new__(MtmdBatch)
        batch._batch = b
        batch._ctx_ref = self
        return batch

    cdef mtmd_helper_video_init_params _video_params(self, float fps_target, int64_t timestamp_interval_ms,
                                                     bint no_soundtrack, const char * ffmpeg_bin_dir):
        cdef mtmd_helper_video_init_params params = mtmd_helper_video_init_params_default()
        if fps_target > 0:
            params.fps_target = fps_target
        if timestamp_interval_ms > 0:
            params.timestamp_interval_ms = timestamp_interval_ms
        params.no_soundtrack = no_soundtrack
        params.ffmpeg_bin_dir = ffmpeg_bin_dir
        return params

    cdef MtmdVideo _wrap_video(self, mtmd_helper_video * vid, str source):
        if vid is NULL:
            raise RuntimeError(
                f"Failed to open video: {source}. Check that it is a readable video "
                "and that ffmpeg/ffprobe are installed and on PATH "
                "(or pass ffmpeg_bin_dir)."
            )
        cdef MtmdVideo video = MtmdVideo.__new__(MtmdVideo)
        video._video = vid
        video._ctx_ref = self
        return video

    def open_video(self, path: str, fps_target: float = 0.0,
                   ffmpeg_bin_dir: Optional[str] = None,
                   timestamp_interval_ms: int = 0,
                   no_soundtrack: bool = False) -> MtmdVideo:
        """Open a video file and iterate it as frames plus timestamp text.

        Requires ``ffmpeg`` and ``ffprobe`` on the system. See
        :class:`MtmdVideo` for the read loop.

        Args:
            path: Path to the video file.
            fps_target: Sampling rate in frames per second; <= 0 uses the
                helper default (4 fps).
            ffmpeg_bin_dir: Directory holding the ffmpeg/ffprobe binaries;
                None searches PATH.
            timestamp_interval_ms: Emit a text chunk like ``"[10m50.5s]"``
                at this interval; <= 0 uses the helper default (5000 ms).
            no_soundtrack: Read frames only, also for models that hear a
                video's soundtrack (LFM3-Omni).
        """
        self._check_open()
        if not os.path.exists(path):
            raise FileNotFoundError(f"Video file not found: {path}")
        cdef bytes dir_bytes = ffmpeg_bin_dir.encode('utf-8') if ffmpeg_bin_dir is not None else None
        cdef mtmd_helper_video_init_params params = self._video_params(
            fps_target, timestamp_interval_ms, no_soundtrack,
            <const char *>dir_bytes if dir_bytes is not None else NULL)
        cdef bytes path_bytes = path.encode('utf-8')
        cdef const char * c_path = <const char*>path_bytes
        cdef mtmd_context * ctx
        cdef mtmd_helper_video * vid
        self._enter()
        try:
            ctx = self._ctx
            with nogil:
                vid = mtmd_helper_video_init(ctx, c_path, params)
        finally:
            self._release()
        return self._wrap_video(vid, path)

    def open_video_buffer(self, data: bytes, fps_target: float = 0.0,
                          ffmpeg_bin_dir: Optional[str] = None,
                          timestamp_interval_ms: int = 0,
                          no_soundtrack: bool = False) -> MtmdVideo:
        """Open an in-memory video (e.g. MP4 bytes); otherwise as :meth:`open_video`.

        Upstream copies the buffer and pipes it to ffmpeg, which cannot seek a
        pipe, so seeking decodes and discards frames up to the target.
        """
        self._check_open()
        if not data:
            raise ValueError("data is empty")
        cdef bytes dir_bytes = ffmpeg_bin_dir.encode('utf-8') if ffmpeg_bin_dir is not None else None
        cdef mtmd_helper_video_init_params params = self._video_params(
            fps_target, timestamp_interval_ms, no_soundtrack,
            <const char *>dir_bytes if dir_bytes is not None else NULL)
        cdef bytes buf = bytes(data)
        cdef const unsigned char * c_buf = <const unsigned char *>buf
        cdef size_t n = len(buf)
        cdef mtmd_context * ctx
        cdef mtmd_helper_video * vid
        self._enter()
        try:
            ctx = self._ctx
            with nogil:
                vid = mtmd_helper_video_init_from_buf(ctx, c_buf, n, params)
        finally:
            self._release()
        return self._wrap_video(vid, f"<{n}-byte buffer>")

    def tokenize(self, text: str, bitmaps: List[MtmdBitmap],
                 add_special: bool = True, parse_special: bool = True) -> MtmdInputChunks:
        """Tokenize text with multimodal content.

        Args:
            text: Input text with media markers
            bitmaps: List of MtmdBitmap objects (images/audio)
            add_special: Whether to add special tokens
            parse_special: Whether to parse special tokens

        Returns:
            MtmdInputChunks containing the tokenized input
        """
        cdef MtmdBitmap bitmap_obj
        self._check_open()

        # Prepare input text structure
        cdef mtmd_input_text input_text
        cdef bytes text_bytes = text.encode('utf-8')
        input_text.text = text_bytes
        input_text.text_len = len(text_bytes)
        input_text.add_special = add_special
        input_text.parse_special = parse_special

        # Prepare bitmap pointers
        cdef size_t n_bitmaps = len(bitmaps)
        cdef mtmd_bitmap** bitmap_ptrs = NULL

        if n_bitmaps > 0:
            bitmap_ptrs = <mtmd_bitmap**>malloc(n_bitmaps * sizeof(mtmd_bitmap*))
            if bitmap_ptrs is NULL:
                raise MemoryError("Failed to allocate bitmap pointers")

            # Pre-declare the variable outside the loop
            for i in range(n_bitmaps):
                bitmap_obj = bitmaps[i]
                if bitmap_obj is None or bitmap_obj._bitmap is NULL:
                    free(bitmap_ptrs)
                    raise ValueError(f"bitmaps[{i}] is not initialized")
                bitmap_ptrs[i] = bitmap_obj._bitmap

        # Create output chunks
        cdef MtmdInputChunks chunks = MtmdInputChunks()
        cdef int32_t result
        cdef mtmd_context * ctx_ptr
        cdef mtmd_input_chunks * out_chunks

        try:
            # Perform tokenization
            self._enter()
            try:
                ctx_ptr = self._ctx
                out_chunks = chunks._chunks
                with nogil:  # image preprocessing
                    result = mtmd_tokenize(ctx_ptr, out_chunks, &input_text,
                                           <const mtmd_bitmap**>bitmap_ptrs, n_bitmaps)
            finally:
                self._release()

            if result != 0:
                if result == 1:
                    raise ValueError("Number of bitmaps does not match number of markers in text")
                elif result == 2:
                    raise RuntimeError("Image preprocessing error")
                else:
                    raise RuntimeError(f"Tokenization failed with error code: {result}")

            return chunks

        finally:
            if bitmap_ptrs is not NULL:
                free(bitmap_ptrs)

    def encode_chunk(self, chunk: MtmdInputChunk) -> int:
        """Encode a single input chunk.

        Args:
            chunk: Input chunk to encode

        Returns:
            0 on success, non-zero on error
        """
        self._check_open()
        if chunk is None or chunk._chunk is NULL:
            raise ValueError("chunk is not initialized")
        cdef mtmd_context * ctx_ptr
        cdef const mtmd_input_chunk * c_chunk = chunk._chunk
        cdef int32_t rc
        self._enter()
        try:
            ctx_ptr = self._ctx
            with nogil:  # runs the vision/audio encoder
                rc = mtmd_encode_chunk(ctx_ptr, c_chunk)
            self._encoded_tokens = mtmd_input_chunk_get_n_tokens(chunk._chunk) if rc == 0 else 0
        finally:
            self._release()
        return rc

    def get_output_embeddings(self, n_tokens: int, n_embd: int) -> List[List[float]]:
        """Get output embeddings from the last encode pass.

        Args:
            n_tokens: Number of tokens
            n_embd: Input embedding dimension of the text model,
                ``LlamaModel.n_embd_inp``

        Returns:
            List of embedding vectors
        """
        self._check_open()
        # The buffer holds the last encoded chunk: n_tokens rows of the text
        # model's n_embd_inp floats. Larger values read past it.
        cdef int n_embd_inp = (<LlamaModel>self._model_ref).n_embd_inp
        if n_embd != n_embd_inp:
            raise ValueError(f"n_embd must be the text model's n_embd_inp ({n_embd_inp}), got {n_embd}")
        if not 0 <= n_tokens <= <long long>self._encoded_tokens:
            raise ValueError(f"n_tokens must be in [0, {self._encoded_tokens}] (the last encoded chunk), got {n_tokens}")

        cdef float* embd_ptr = mtmd_get_output_embd(self._ctx)
        if embd_ptr is NULL:
            raise RuntimeError("No embeddings available")

        # Convert to Python list of lists
        embeddings = []
        for i in range(n_tokens):
            token_embd = []
            for j in range(n_embd):
                token_embd.append(embd_ptr[i * n_embd + j])
            embeddings.append(token_embd)

        return embeddings

    def eval_chunks(self, LlamaContext llama_ctx, MtmdInputChunks chunks not None, n_past: int = 0,
                    seq_id: int = 0, n_batch: Optional[int] = None, logits_last: bool = True) -> int:
        """Evaluate chunks using helper function.

        Args:
            llama_ctx: LlamaContext instance
            chunks: Input chunks to evaluate
            n_past: Number of past tokens
            seq_id: Sequence ID
            n_batch: Tokens per decode call; the context's n_batch when None
            logits_last: Whether to compute logits only for last token

        Returns:
            New n_past value after evaluation

        Raises:
            ValueError: a media chunk needs non-causal attention and does not
                fit in one batch (``n_batch`` and the context's ``n_ubatch``).
        """
        self._check_open()
        _require_llama_ctx(llama_ctx)
        if n_batch is None:
            n_batch = llama.llama_n_batch(llama_ctx.ptr)
        if n_batch <= 0:
            raise ValueError("n_batch must be positive")
        # the helper decodes text in batches of n_batch; llama_decode asserts the context's n_batch
        if n_batch > llama.llama_n_batch(llama_ctx.ptr):
            raise ValueError(f"n_batch={n_batch} exceeds the context's n_batch={llama.llama_n_batch(llama_ctx.ptr)}")
        self._check_non_causal_fit(llama_ctx, chunks, n_batch)

        cdef llama_context* ctx_ptr = llama_ctx.ptr

        cdef llama_pos new_n_past
        cdef mtmd_context * mctx
        cdef const mtmd_input_chunks * c_chunks = chunks._chunks
        cdef llama_pos c_n_past = <llama_pos>n_past
        cdef llama_seq_id c_seq = <llama_seq_id>seq_id
        cdef int32_t c_n_batch = <int32_t>n_batch
        cdef bint c_last = logits_last
        cdef int32_t result
        llama_ctx._enter()  # LlamaContext.close() raises until the decodes return
        try:
            self._enter()
            try:
                mctx = self._ctx
                with nogil:  # encoder plus llama_decode for every chunk
                    result = mtmd_helper_eval_chunks(mctx, ctx_ptr, c_chunks, c_n_past, c_seq, c_n_batch, c_last, &new_n_past)
            finally:
                self._release()
        finally:
            llama_ctx._release()

        if result != 0:
            raise RuntimeError(f"Chunk evaluation failed with error code: {result}")

        return new_n_past

    cdef int _check_non_causal_fit(self, LlamaContext llama_ctx, MtmdInputChunks chunks, int n_batch) except -1:
        # A non-causal media chunk must be decoded in one ubatch: split across
        # decode calls its tokens cannot attend to each other, and over n_ubatch
        # llama.cpp aborts the process (GGML_ASSERT).
        cdef uint32_t n_ubatch = llama.llama_n_ubatch(llama_ctx.ptr)
        cdef size_t i, n
        cdef const mtmd_input_chunk * chunk
        cdef size_t limit = min(<size_t>n_batch, <size_t>n_ubatch)
        for i in range(mtmd_input_chunks_size(chunks._chunks)):
            chunk = mtmd_input_chunks_get(chunks._chunks, i)
            if mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT:
                continue
            if not mtmd_decode_use_non_causal(self._ctx, chunk):
                continue
            n = mtmd_input_chunk_get_n_tokens(chunk)
            if n > limit:
                raise ValueError(
                    f"chunk {i} needs {n} tokens in one batch because this model uses non-causal "
                    f"attention on media (n_batch={n_batch}, n_ubatch={n_ubatch}); raise both to at "
                    f"least {n}, or lower MtmdContextParams.image_max_tokens")
        return 0


cdef int _require_mtmd(object ctx) except -1:
    """Raise if a child's MtmdContext, or its LlamaModel, was closed explicitly."""
    cdef MtmdContext c = <MtmdContext?>ctx  # TypeError, not a crash, for a wrong type
    if c is None or c._ctx is NULL:
        raise RuntimeError("MtmdContext is closed")
    return c._check_open()


cdef int _require_llama_ctx(LlamaContext ctx) except -1:
    if ctx is None or ctx.ptr is NULL:
        raise RuntimeError("LlamaContext is closed")
    if ctx.model is not None and ctx.model.ptr is NULL:
        raise RuntimeError("LlamaModel is closed")
    return 0


cdef class MtmdBatch:
    """Encode several media chunks in a single mmproj pass.

    The per-chunk :meth:`MtmdContext.encode` path runs the projector once
    per image; batching amortises that over several chunks, which matters
    for multi-image prompts and for video, where every sampled frame is
    its own chunk.

    The batch never frees its chunks but keeps them, and so their
    :class:`MtmdInputChunks`, alive until :meth:`close`.

    Create via :meth:`MtmdContext.batch`; a batch belongs to the context
    that made it and cannot be shared across contexts.

    Example:
        >>> with ctx.batch() as batch:
        ...     for chunk in chunks:
        ...         if chunk.type != MtmdInputChunkType.TEXT:
        ...             batch.add_chunk(chunk)
        ...     batch.encode()
        ...     embd = batch.get_output_embd(chunks[1], model.n_embd_inp)
    """

    cdef mtmd_batch * _batch
    cdef object _ctx_ref  # keeps the owning MtmdContext alive
    cdef list _chunks     # mtmd_batch holds raw pointers to these

    def __cinit__(self):
        self._batch = NULL
        self._ctx_ref = None
        self._chunks = []

    def __dealloc__(self):
        if self._batch is not NULL:
            mtmd_batch_free(self._batch)
            self._batch = NULL

    def add_chunk(self, MtmdInputChunk chunk not None) -> None:
        """Add a media chunk to the batch.

        Text chunks are rejected -- they need no projector pass.

        Raises:
            ValueError: The chunk is a text chunk, or does not fit.
            RuntimeError: The batch is closed or the chunk is uninitialized.
        """
        if self._batch is NULL:
            raise RuntimeError("Batch is closed")
        _require_mtmd(self._ctx_ref)
        if chunk._chunk is NULL:
            raise RuntimeError("Chunk not initialized")

        cdef int32_t result = mtmd_batch_add_chunk(self._batch, chunk._chunk)
        if result == 0:
            self._chunks.append(chunk)
            return
        if result == 2:
            raise ValueError(
                "Chunk does not fit in the batch; encode the batch and start a new one"
            )
        if result == 3:
            raise ValueError(
                "Chunk cannot be batched with the chunks already added "
                "(incompatible media type or geometry); use a separate batch"
            )
        raise ValueError(
            f"Failed to add chunk to batch (error {result}); "
            "note that text chunks are not accepted"
        )

    def encode(self) -> None:
        """Run the projector over every chunk added so far.

        Raises:
            RuntimeError: Encoding failed.
        """
        if self._batch is NULL:
            raise RuntimeError("Batch is closed")
        _require_mtmd(self._ctx_ref)

        cdef mtmd_batch * b = self._batch
        cdef int32_t result
        cdef MtmdContext owner = <MtmdContext>self._ctx_ref
        owner._enter()  # mtmd_batch_encode runs the owner's encoder
        try:
            with nogil:
                result = mtmd_batch_encode(b)
        finally:
            owner._release()
        if result != 0:
            raise RuntimeError(f"Batch encoding failed with error code: {result}")

    def get_output_embd(self, MtmdInputChunk chunk not None, n_embd: int) -> List[List[float]]:
        """Embeddings produced for ``chunk`` by the last :meth:`encode`.

        Args:
            chunk: A chunk previously passed to :meth:`add_chunk`.
            n_embd: Input embedding dimension of the text model, i.e.
                ``LlamaModel.n_embd_inp``. mtmd does not expose it on the batch,
                so it must be supplied -- same convention as
                :meth:`MtmdContext.get_output_embd`.

        Returns:
            ``chunk.n_tokens`` vectors of ``n_embd`` floats each. The native
            buffer is owned by the batch and invalidated by the next
            :meth:`encode` or by :meth:`close`, so values are copied out.
        """
        if self._batch is NULL:
            raise RuntimeError("Batch is closed")
        _require_mtmd(self._ctx_ref)
        if chunk._chunk is NULL:
            raise RuntimeError("Chunk not initialized")
        cdef int n_embd_inp = (<LlamaModel>(<MtmdContext>self._ctx_ref)._model_ref).n_embd_inp
        if n_embd != n_embd_inp:
            raise ValueError(f"n_embd must be the text model's n_embd_inp ({n_embd_inp}), got {n_embd}")

        cdef float * embd = mtmd_batch_get_output_embd(self._batch, chunk._chunk)
        if embd is NULL:
            raise RuntimeError(
                "No output embeddings for this chunk; was it added to the "
                "batch and was encode() called?"
            )

        cdef size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk._chunk)
        cdef size_t i, j
        cdef size_t c_n_embd = <size_t>n_embd
        embeddings = []
        for i in range(n_tokens):
            embeddings.append([embd[i * c_n_embd + j] for j in range(c_n_embd)])
        return embeddings

    def close(self) -> None:
        """Release the native batch. Idempotent."""
        if self._batch is not NULL:
            mtmd_batch_free(self._batch)
            self._batch = NULL
        self._chunks = []
        self._ctx_ref = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


cdef class MtmdVideo:
    """Frame-by-frame reader over a video file, decoded via ffmpeg.

    Video exists only at the mtmd helper level: this yields ordinary image
    bitmaps that the vision projector handles like any other image, plus
    optional timestamp text chunks so the model can reason about when a
    frame occurred.

    Create via :meth:`MtmdContext.open_video`. Iterating yields
    ``(kind, value)`` pairs where ``kind`` is ``"image"`` with an
    :class:`MtmdBitmap`, or ``"text"`` with a ``str``.

    Example:
        >>> with ctx.open_video("clip.mp4", fps_target=1.0) as video:
        ...     print(video.info)
        ...     for kind, value in video:
        ...         ...
    """

    cdef mtmd_helper_video * _video
    cdef object _ctx_ref  # keeps the owning MtmdContext alive

    def __cinit__(self):
        self._video = NULL
        self._ctx_ref = None

    def __dealloc__(self):
        if self._video is not NULL:
            mtmd_helper_video_free(self._video)
            self._video = NULL

    @property
    def info(self) -> dict:
        """Video geometry: ``width``, ``height``, ``fps``, ``n_frames``.

        ``fps`` is the effective sampling rate, and ``n_frames`` is an
        estimate at that rate (-1 when ffprobe could not determine it).
        """
        if self._video is NULL:
            raise RuntimeError("Video is closed")
        _require_mtmd(self._ctx_ref)
        cdef mtmd_helper_video_info inf = mtmd_helper_video_get_info(self._video)
        return {
            "width": inf.width,
            "height": inf.height,
            "fps": inf.fps,
            "n_frames": inf.n_frames,
        }

    def read_next(self):
        """Read the next item from the stream.

        Returns:
            ``("image", MtmdBitmap)``, ``("audio", MtmdBitmap)`` (soundtrack, for
            models that hear it) or ``("text", str)`` for each item, or ``None``
            at end of stream.

        Raises:
            RuntimeError: The decoder reported an error.
        """
        if self._video is NULL:
            raise RuntimeError("Video is closed")
        _require_mtmd(self._ctx_ref)

        cdef mtmd_bitmap * out_bitmap = NULL
        cdef char * out_text = NULL
        cdef mtmd_helper_video * vid = self._video
        cdef int32_t result
        with nogil:
            result = mtmd_helper_video_read_next(vid, &out_bitmap, &out_text)

        if result == -1:
            return None
        if result != 0:
            raise RuntimeError(f"Video read failed with error code: {result}")

        if out_bitmap is not NULL:
            bitmap = MtmdBitmap()
            bitmap._bitmap = out_bitmap
            bitmap._owner = True
            return ("audio" if mtmd_bitmap_is_audio(out_bitmap) else "image", bitmap)

        if out_text is not NULL:
            try:
                text = out_text.decode('utf-8')
            finally:
                # Documented as heap-allocated via strdup/malloc.
                free(out_text)
            return ("text", text)

        # Neither output set: treat as end of stream rather than looping.
        return None

    def __iter__(self):
        while True:
            item = self.read_next()
            if item is None:
                return
            yield item

    def close(self) -> None:
        """Release the native video reader. Idempotent."""
        if self._video is not NULL:
            mtmd_helper_video_free(self._video)
            self._video = NULL
        self._ctx_ref = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


cdef class MtmdResampler:
    """Streaming resampler for raw mono float32 PCM.

    Filter state carries across :meth:`process` calls, so use one instance per
    stream. Typical use converts capture-rate audio to
    :attr:`MtmdContext.audio_sample_rate`.

    Example:
        >>> with MtmdResampler(44100, ctx.audio_sample_rate) as rs:
        ...     for chunk in mic_chunks:
        ...         pcm = rs.process(chunk)
    """

    cdef mtmd_helper_resampler * _rs
    cdef readonly int32_t rate_in
    cdef readonly int32_t rate_out

    def __cinit__(self, int32_t rate_in, int32_t rate_out):
        self._rs = NULL
        if rate_in <= 0 or rate_out <= 0:
            raise ValueError(f"sample rates must be > 0, got {rate_in} -> {rate_out}")
        self.rate_in = rate_in
        self.rate_out = rate_out
        self._rs = mtmd_helper_resampler_init(rate_in, rate_out)
        if self._rs is NULL:
            raise RuntimeError(f"Failed to initialize resampler {rate_in} -> {rate_out}")

    def __dealloc__(self):
        if self._rs is not NULL:
            mtmd_helper_resampler_free(self._rs)
            self._rs = NULL

    def process(self, samples) -> array.array:
        """Resample one chunk.

        Args:
            samples: float32 buffer (``array('f')``, contiguous float32 numpy
                array) or an iterable of floats.

        Returns:
            ``array('f')`` of output samples; may be empty while the filter fills.

        Raises:
            RuntimeError: The resampler is closed or upstream reported an error.
        """
        if self._rs is NULL:
            raise RuntimeError("Resampler is closed")
        cdef const float[::1] view = _as_float_view(samples)
        cdef size_t n_in = view.shape[0]
        cdef const float * out = NULL
        # Holds the GIL: the call mutates filter state, and close() must not race it.
        cdef int64_t n_out = mtmd_helper_resampler_process(
            self._rs, &view[0] if n_in > 0 else NULL, n_in, &out)
        if n_out < 0:
            raise RuntimeError(f"Resampling failed with error code: {n_out}")
        result = array.array("f")
        if n_out > 0:
            # out may alias the input (equal rates) or an internal buffer reused next call
            result.frombytes((<const char *>out)[:n_out * sizeof(float)])
        return result

    def close(self) -> None:
        """Release the native resampler. Idempotent."""
        if self._rs is not NULL:
            mtmd_helper_resampler_free(self._rs)
            self._rs = NULL

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


cdef class MtmdAudioGenerator:
    """Audio generation (TTS) driven by a backbone LlamaContext and an mmproj.

    EXPERIMENTAL upstream API. The caller owns backbone sampling: after
    the prompt is processed, sample a token from ``llama_ctx`` and pass it
    to :meth:`step_gen` once per frame. The context must output embeddings
    (``llama_ctx.set_embeddings_mode(True)``).

    Example:
        >>> gen = MtmdAudioGenerator(llama_ctx, mtmd_ctx)
        >>> gen.set_input("Hello")
        >>> while gen.step_prompt(512) > 0: pass
        >>> while gen.step_gen(sampler.sample(llama_ctx, -1)): pass
        >>> wav = gen.get_output()
    """

    cdef mtmd_helper_gen_audio * _gen
    cdef llama.llama_context * _lctx
    cdef const float * _h_state  # backbone hidden state fed to the next step_gen()
    cdef bint _prompt_done
    cdef object _llama_ctx_ref
    cdef object _mtmd_ctx_ref
    # Non-blocking guard for the GIL-released calls, close() and reset()
    cdef readonly object _busy_lock

    def __cinit__(self):
        self._busy_lock = threading.Lock()
        self._gen = NULL
        self._lctx = NULL
        self._h_state = NULL
        self._prompt_done = False

    def __init__(self, LlamaContext llama_ctx, MtmdContext mtmd_ctx):
        _require_mtmd(mtmd_ctx)
        _require_llama_ctx(llama_ctx)
        if mtmd_gen_audio_get_info(mtmd_ctx._ctx).type == MTMD_GEN_AUDIO_TYPE_NONE:
            raise ValueError("mmproj does not support audio generation")
        self._gen = mtmd_helper_gen_audio_init(llama_ctx.ptr, mtmd_ctx._ctx)
        if self._gen is NULL:
            raise RuntimeError("Failed to initialize audio generator")
        self._lctx = llama_ctx.ptr
        self._llama_ctx_ref = llama_ctx
        self._mtmd_ctx_ref = mtmd_ctx

    def __dealloc__(self):
        if self._gen is not NULL:
            mtmd_helper_gen_audio_free(self._gen)
            self._gen = NULL

    cdef _check_open(self):
        if self._gen is NULL:
            raise RuntimeError("Audio generator is closed")
        # the helper holds raw pointers to both contexts
        _require_mtmd(self._mtmd_ctx_ref)
        _require_llama_ctx(self._llama_ctx_ref)

    cdef int _enter(self) except -1:
        # Guard the generator and both contexts it drives; pair with _release().
        if not self._busy_lock.acquire(False):
            raise RuntimeError("MtmdAudioGenerator is in use by another thread")
        try:
            self._check_open()
            (<LlamaContext>self._llama_ctx_ref)._enter()
            try:
                (<MtmdContext>self._mtmd_ctx_ref)._enter()
            except BaseException:
                (<LlamaContext>self._llama_ctx_ref)._release()
                raise
        except BaseException:
            self._busy_lock.release()
            raise
        return 0

    cdef void _release(self):
        (<MtmdContext>self._mtmd_ctx_ref)._release()
        (<LlamaContext>self._llama_ctx_ref)._release()
        self._busy_lock.release()

    cdef int _check_idle(self) except -1:
        if self._busy_lock.locked():
            raise RuntimeError("MtmdAudioGenerator is in use by another thread")
        return 0

    def set_input(self, prompt: str, MtmdBitmap speaker = None,
                  lang: Optional[str] = None, int top_k = 0, float top_p = 0.0,
                  float temp = -1.0, uint32_t seed = 0xFFFFFFFF, wav: bool = True, stream: bool = False,
                  int32_t n_past = 0, out_mode = MtmdGenAudioOutMode.AUTO,
                  speaker_text: Optional[str] = None, speed: Optional[float] = None,
                  loudness: Optional[float] = None, cfg_scale: Optional[float] = None,
                  flow_steps: Optional[int] = None) -> None:
        """Start a new utterance or response; discards any previous generator state.

        Args:
            prompt: Text to speak.
            speaker: Optional reference audio bitmap for voice cloning, or a voice
                bitmap from :meth:`MtmdContext.gen_audio_voice`.
            lang: Optional language code or name (pipeline-dependent).
            top_k: Code-predictor top-k; 0 uses the pipeline default.
            top_p: Code-predictor top-p; 0 uses the pipeline default.
            temp: Audio frame temperature, if the model supports it; < 0 uses
                the model default, 0 is greedy.
            seed: Code-predictor seed; 0xFFFFFFFF for random.
            wav: Output 16-bit WAV bytes if True, else raw float32 PCM.
            stream: If True, each :meth:`get_output` returns only audio produced
                since the previous call, possibly empty. WAV output then sends the
                header once, with an unknown-length size. Call :meth:`flush`
                after the last :meth:`step_gen`.
            n_past: > 0 continues sequence 0 after ``n_past`` positions, with
                ``prompt`` as raw text (LFM3-Audio only). The response may then mix
                text and audio; see :meth:`next_is_text` and :meth:`get_logit_bias`.
            out_mode: What a continuation outputs (:class:`MtmdGenAudioOutMode`).
                Requires ``n_past > 0``. LFM3-Audio speaks answers only in ``MIXED``
                mode with the system prompt ``Respond with interleaved text and
                audio.``; ``AUDIO`` under another system prompt yields unintelligible
                speech. See the LFM3-Audio-2B model card.
            speaker_text: Transcript of ``speaker``; models such as Fish S2 and
                Qwen3-TTS use it to clone the voice more closely.
            speed: Speaking speed relative to the model's own pace, > 0.
            loudness: Target loudness in LUFS, < 0.
            cfg_scale: Classifier-free guidance scale of the audio codes, > 0.
            flow_steps: Flow-matching ODE solver steps, in [1, 1024]; fewer is faster.

        ``speed``, ``loudness``, ``cfg_scale`` and ``flow_steps`` apply only to
        models that support them. None keeps the model default; other models
        reject a non-default value.

        Raises:
            ValueError: ``n_past`` is negative, ``out_mode`` is set without ``n_past``,
                or upstream rejected a delivery setting (return code 2).
            RuntimeError: Upstream rejected the input, e.g. a continuation on a
                pipeline other than LFM3-Audio.
        """
        self._check_open()
        if n_past < 0:
            raise ValueError(f"n_past must be >= 0, got {n_past}")
        cdef int c_out_mode = int(MtmdGenAudioOutMode(out_mode))
        if n_past == 0 and c_out_mode != MTMD_HELPER_GEN_AUDIO_OUT_AUTO:
            # upstream reads out_mode only when continuing a sequence
            raise ValueError("out_mode requires n_past > 0")
        cdef bytes prompt_b = prompt.encode('utf-8')
        cdef bytes lang_b = lang.encode('utf-8') if lang else b""
        cdef bytes speaker_text_b = speaker_text.encode('utf-8') if speaker_text else b""
        # start from upstream defaults so fields added upstream are initialized
        cdef mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default()
        inp.seq_id = 0
        inp.prompt = prompt_b
        inp.prompt_len = len(prompt_b)
        inp.speaker_ref = NULL
        if speaker is not None:
            inp.speaker_ref = speaker._bitmap
        inp.lang = NULL
        if lang:
            inp.lang = lang_b
        inp.top_k = top_k
        inp.top_p = top_p
        inp.temp = temp
        inp.seed = seed
        inp.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV if wav else MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        inp.stream = stream
        inp.n_past = n_past
        inp.out_mode = <mtmd_helper_gen_audio_out_mode>c_out_mode
        # upstream reads speaker_ref_text only inside set_input
        if speaker_text:
            inp.speaker_ref_text = speaker_text_b
        if speed is not None:
            inp.speed = speed
        if loudness is not None:
            inp.loudness = loudness
        if cfg_scale is not None:
            inp.cfg_scale = cfg_scale
        if flow_steps is not None:
            inp.flow_steps = flow_steps
        self._h_state = NULL
        self._prompt_done = False
        cdef int32_t result
        self._enter()
        try:
            with nogil:
                result = mtmd_helper_gen_audio_set_input(self._gen, &inp)
        finally:
            self._release()
        if result == 2:
            raise ValueError(
                "Audio generator rejected the delivery settings (speed, loudness, cfg_scale or flow_steps): "
                "out of range, or not supported by this model"
            )
        if result != 0:
            hint = " (only LFM3-Audio can continue a sequence)" if n_past > 0 else ""
            raise RuntimeError(f"Audio generator set_input failed with error code: {result}{hint}")

    @property
    def max_frames(self) -> int:
        """Frame limit of the model, for a caller with none of its own; 0 means :meth:`step_gen` stops by itself."""
        self._check_open()
        return mtmd_helper_gen_audio_max_frames(self._gen)

    def next_is_text(self) -> bool:
        """True if the next :meth:`step_gen` takes a text token sampled from the backbone logits.

        False if it generates an audio frame; then pass ``LLAMA_TOKEN_NULL``.
        Only a continuation (``n_past > 0``) has text steps.
        """
        self._check_open()
        return mtmd_helper_gen_audio_next_is_text(self._gen)

    def get_logit_bias(self) -> list:
        """``(token, bias)`` pairs to apply when sampling text tokens, for :meth:`LlamaSampler.add_logit_bias`.

        For example, a text-only response suppresses the switch to audio. Valid after
        :meth:`set_input`; empty when the pipeline sets none.
        """
        self._check_open()
        cdef size_t n = 0
        cdef const llama_logit_bias * bias = mtmd_helper_gen_audio_get_logit_bias(self._gen, &n)
        if bias is NULL:
            return []
        return [(bias[i].token, bias[i].bias) for i in range(n)]

    def step_prompt(self, int32_t n_batch) -> int:
        """Decode up to ``n_batch`` prompt tokens. Returns the number remaining."""
        self._check_open()
        if n_batch <= 0:
            raise ValueError("n_batch must be positive")
        # the prompt is decoded n_batch tokens at a time; llama.cpp asserts the context's n_batch
        if <uint32_t>n_batch > llama.llama_n_batch(self._lctx):
            raise ValueError(f"n_batch={n_batch} exceeds the context's n_batch={llama.llama_n_batch(self._lctx)}")
        cdef int32_t result
        self._enter()
        try:
            with nogil:
                result = mtmd_helper_gen_audio_step_prompt(self._gen, n_batch)
        finally:
            self._release()
        if result < 0:
            raise RuntimeError(f"Audio generator prompt processing failed with error code: {result}")
        if result == 0:
            self._prompt_done = True
        return result

    def step_gen(self, int sampled) -> bool:
        """Advance one step. Returns False when generation ends.

        ``sampled`` is the backbone token: a text token when :meth:`next_is_text`
        is True, else the pipeline's audio token, or ``LLAMA_TOKEN_NULL`` for
        pipelines that generate from the hidden state alone.
        """
        self._check_open()
        if not self._prompt_done:
            raise RuntimeError("step_prompt() must return 0 before step_gen()")
        if self._h_state is NULL:
            self._h_state = llama.llama_get_embeddings_ith(self._lctx, -1)
            if self._h_state is NULL:
                raise RuntimeError("No backbone embeddings; enable embeddings on the LlamaContext")
        cdef const float * h_next = NULL
        cdef cppbool stop = False
        cdef int32_t result
        self._enter()
        try:
            with nogil:
                result = mtmd_helper_gen_audio_step_gen(self._gen, sampled, self._h_state, &h_next, &stop)
        finally:
            self._release()
        if result != 0:
            raise RuntimeError(f"Audio generator step_gen failed with error code: {result}")
        self._h_state = h_next
        return not stop and h_next is not NULL

    def get_output(self) -> bytes:
        """Vocode the generated frames. Returns WAV or float32 PCM bytes per set_input().

        In stream mode, returns only new audio; see :meth:`set_input`.
        """
        self._check_open()
        cdef int32_t sample_rate = 0
        cdef const char * data = NULL
        cdef size_t data_len = 0
        cdef int32_t result
        self._enter()
        try:
            with nogil:
                result = mtmd_helper_gen_audio_get_output(self._gen, &sample_rate, &data, &data_len, NULL)
        finally:
            self._release()
        if result != 0:
            raise RuntimeError(f"Audio generator get_output failed with error code: {result}")
        return data[:data_len] if data_len > 0 else b""

    def flush(self) -> None:
        """Vocode buffered frames now. In stream mode, call before the last get_output()."""
        self._check_open()
        cdef int32_t result
        self._enter()
        try:
            with nogil:
                result = mtmd_helper_gen_audio_flush(self._gen)
        finally:
            self._release()
        if result != 0:
            raise RuntimeError(f"Audio generator flush failed with error code: {result}")

    def reset(self) -> None:
        """Discard the current utterance."""
        self._check_open()
        self._check_idle()
        mtmd_helper_gen_audio_reset(self._gen)
        self._h_state = NULL
        self._prompt_done = False

    def close(self) -> None:
        """Release the native generator. Idempotent."""
        self._check_idle()
        if self._gen is not NULL:
            mtmd_helper_gen_audio_free(self._gen)
            self._gen = NULL
        self._h_state = NULL
        self._llama_ctx_ref = None
        self._mtmd_ctx_ref = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def get_default_media_marker() -> str:
    """Get the default media marker string."""
    cdef const char* marker = mtmd_default_marker()
    return marker.decode('utf-8')


def get_media_meta(data: bytes) -> Optional[dict]:
    """Metadata of an image, audio or video file held in ``data``, without decoding it.

    Returns a dict with ``type`` (:class:`MtmdMediaType`), ``width``, ``height``
    (image, video frame), ``sample_rate`` (audio, at the source rate), ``duration``
    (audio, video; seconds, -1 if unknown) and ``n_frames`` (video; -1 if unknown),
    or None if the format is not recognized. Video and webp need an ``MTMD_VIDEO``
    build with ffprobe on PATH.
    """
    cdef bytes buf = bytes(data)
    cdef const unsigned char * ptr = <const unsigned char *>buf
    cdef size_t n = len(buf)
    cdef mtmd_helper_init_opt opt = mtmd_helper_init_opt_default()
    cdef mtmd_helper_media_meta meta
    cdef int32_t rc
    with nogil:
        rc = mtmd_helper_get_media_meta(ptr, n, opt, &meta)
    if rc != 0:
        return None
    return {
        "type": MtmdMediaType(meta.type),
        "width": meta.width,
        "height": meta.height,
        "sample_rate": meta.sample_rate,
        "duration": meta.duration,
        "n_frames": meta.n_frames,
    }


def get_mmproj_caps(mmproj_path: str) -> dict:
    """Report an mmproj file's input modalities without loading a full context.

    Cheap way to decide whether a projector is usable for a given input
    before paying for :class:`MtmdContext` initialization.

    Returns:
        A dict with ``vision``, ``audio`` (inputs) and ``gen_audio`` (TTS) booleans.
    """
    if not os.path.exists(mmproj_path):
        raise FileNotFoundError(f"Multimodal projector file not found: {mmproj_path}")

    cdef bytes path_bytes = mmproj_path.encode('utf-8')
    cdef mtmd_caps caps = mtmd_get_cap_from_file(<const char*>path_bytes)
    return {"vision": bool(caps.inp_vision), "audio": bool(caps.inp_audio), "gen_audio": bool(caps.gen_audio)}