# distutils: language = c++
"""cyllama: a thin cython wrapper of llama.cpp"""


from libc.stdint cimport int8_t, uint8_t, int32_t, int64_t, uint32_t, uint64_t
from libc.string cimport strlen, strcmp, memset, memcpy
from libc.stdlib cimport malloc, calloc, realloc, free
from libc.math cimport INFINITY
from libc.stdio cimport FILE, fdopen, fclose
from libcpp.vector cimport vector as std_vector
from libcpp.string cimport string as std_string
from libcpp.set cimport set as std_set
from libcpp cimport bool as cppbool  # required for func pointer sigs
cimport cython

cimport ggml
cimport llama
cimport gguf


import array
import io
import os
import stat
import struct
import traceback
import threading
import weakref
# from enum import Enum
from typing import Optional, Sequence, Callable

# exports
# -----------------------------------------------------------------------------

# __all__ = [
#     'GgmlBackendDevice',
#     'GgmlBackend',
#     'GgmlTensor',
#     'GgmlThreadPoolParams',
#     'GgmlThreadPool',
#     
#     'LlamaTokenData',
#     'LlamaTokenDataArray',
#     'LlamaBatch',
#     'LlamaModelTensorBuftOverride',
#     'LlamaModelParams',
#     'LlamaContextParams',
#     'LlamaModelQuantizeParams',
#     'LlamaLogitBias',
#     'LlamaSamplerChainParams',
#     'LlamaChatMessage',
#     'LlamaVocab',
#     'LlamaModel',
#     'LlamaContext',
#     'LlamaSampler',
#     'LlamaAdapterLora',
# ]

# includes
# -----------------------------------------------------------------------------

include "tts_helpers.pxi"
include "mtmd.pxi"
include "speculative.pxi"


# constants
# -----------------------------------------------------------------------------

LLAMA_TOKEN_NULL = llama.LLAMA_TOKEN_NULL

cpdef enum:
    GGML_DEFAULT_N_THREADS = 4
    GGML_MAX_DIMS = 4
    GGML_MAX_N_THREADS = 16
    GGML_MAX_NAME = 64
    GGML_MAX_OP_PARAMS = 64
    GGML_MAX_SRC = 10

cpdef enum:
    GGML_ROPE_TYPE_NEOX = 2
    GGML_ROPE_TYPE_MROPE = 8
    GGML_ROPE_TYPE_VISION = 24

cpdef enum:
    LLAMA_POOLING_TYPE_UNSPECIFIED = -1 # use the model's own default
    LLAMA_POOLING_TYPE_NONE = 0
    LLAMA_POOLING_TYPE_MEAN = 1
    LLAMA_POOLING_TYPE_CLS = 2
    LLAMA_POOLING_TYPE_LAST = 3
    LLAMA_POOLING_TYPE_RANK = 4    # reranking models: attaches the classification head

cpdef enum:
    LLAMA_LOAD_MODE_AUTO = -1      # auto-detect based on device capabilities (default)
    LLAMA_LOAD_MODE_NONE = 0       # no special loading mode
    LLAMA_LOAD_MODE_MMAP = 1       # memory map the model
    LLAMA_LOAD_MODE_MLOCK = 2      # force system to keep model in RAM
    LLAMA_LOAD_MODE_MMAP_MLOCK = 3 # mmap + force system to keep model in RAM
    LLAMA_LOAD_MODE_DIRECT_IO = 4  # use direct I/O if available

cpdef enum:
    LLAMA_LAZY_MODE_OFF = 0        # always read the whole tensor up front
    LLAMA_LAZY_MODE_AUTO = 1       # lazy only for marked tensors larger than 4 GiB (requires mmap)
    LLAMA_LAZY_MODE_ON = 2         # read the rows of tensors marked by the arch on demand (requires mmap)

cpdef enum:
    GGUF_TYPE_UINT8 = 0
    GGUF_TYPE_INT8 = 1
    GGUF_TYPE_UINT16 = 2
    GGUF_TYPE_INT16 = 3
    GGUF_TYPE_UINT32 = 4
    GGUF_TYPE_INT32 = 5
    GGUF_TYPE_FLOAT32 = 6
    GGUF_TYPE_BOOL = 7
    GGUF_TYPE_STRING = 8
    GGUF_TYPE_ARRAY = 9
    GGUF_TYPE_UINT64 = 10
    GGUF_TYPE_INT64 = 11
    GGUF_TYPE_FLOAT64 = 12

cpdef enum:
    LLAMA_CONTEXT_TYPE_DEFAULT = 0
    LLAMA_CONTEXT_TYPE_MTP = 1

cpdef enum:
    LLAMA_PROCESS_TYPE_ENCODE = 0
    LLAMA_PROCESS_TYPE_DECODE = 1

cpdef enum:
    LLAMA_DFLASH_VARIANT_NONE = -1     # not a DFlash draft model
    LLAMA_DFLASH_VARIANT_DFLASH = 0
    LLAMA_DFLASH_VARIANT_DFLASH2 = 1
    LLAMA_DFLASH_VARIANT_DSPARK = 2
    LLAMA_DFLASH_VARIANT_LILICORR = 3


# callbacks
# -----------------------------------------------------------------------------

cdef void log_callback(ggml.ggml_log_level level, const char * text, void * py_log_callback) noexcept with gil:
    """ggml_log_callback wrapper to enabling python callbacks to be used.

    Acquires the GIL because llama.cpp may invoke this from background
    ggml worker threads that do not hold it. Errors from the user-supplied
    callback (or from decoding non-UTF-8 log text) are caught and
    traceback-printed so they cannot leak across the C boundary.
    """
    try:
        (<object>py_log_callback)(level, text.decode("utf-8", errors="replace"))
    except BaseException:
        traceback.print_exc()

# Hold a reference to the active log callback to prevent garbage collection
# while the C code still holds a pointer to it.
_active_log_callback = None

def set_log_callback(object py_log_callback):
    """Set callback for all future logging events.

    If this is not called, or NULL is supplied, everything is output on stderr.
    """
    global _active_log_callback
    _active_log_callback = py_log_callback
    llama.llama_log_set(<ggml.ggml_log_callback>&log_callback, <void*>py_log_callback)


cdef bint abort_callback(void * py_abort_callback) noexcept with gil:
    """ggml_abort_callback wrapper enabling python callbacks to be used.

    Acquires the GIL because ggml polls this from compute threads that
    do not hold it. On error from the user callback we return False
    (don't abort), print the traceback, and let computation continue --
    safer default than silently aborting whatever decode is in flight.
    """
    try:
        return (<object>py_abort_callback)()
    except BaseException:
        traceback.print_exc()
        return False


cdef bint _cancel_flag_callback(void * data) noexcept nogil:
    """Pure-C nogil ggml_abort_callback that reads a bint flag by pointer.

    Designed to be polled from worker threads inside ggml's compute graph
    without acquiring the GIL on every poll. ``data`` is the address of a
    ``bint`` field embedded in a LlamaContext instance; non-zero means
    "abort the current llama_decode batch".
    """
    return (<bint*>data)[0]


cdef cppbool sched_eval_callback(ggml.ggml_tensor * t, cppbool ask, void * py_sched_eval_callback) noexcept with gil:
    """ggml_backend_sched_eval_callback wrapper enabling python callbacks to be used.

    Returns False on error so the scheduler does not request tensor
    observation it cannot deliver.
    """
    cdef GgmlTensor tensor
    try:
        tensor = GgmlTensor.from_ptr(t)
        return (<object>py_sched_eval_callback)(tensor, ask)
    except BaseException:
        traceback.print_exc()
        return False


cdef cppbool progress_callback(float progress, void * py_progress_callback) noexcept with gil:
    """llama_progress_callback callback wrapper enabling python callbacks to be used.

    Returns True on error so model loading is not aborted by a buggy
    user-supplied progress UI -- the load itself is independent of the
    callback's success.
    """
    try:
        # None (a callback that only reports) continues; it converted to False and aborted the load.
        return (<object>py_progress_callback)(progress) is not False
    except BaseException:
        traceback.print_exc()
        return True


# Memory Pool System for Performance Optimization
# ==============================================

cdef class TokenMemoryPool:
    """Memory pool for efficient token list reuse

    Reduces frequent small allocations by maintaining pools of
    reusable token lists for common sizes.
    """
    cdef dict _pools          # dict[int, list] - pools by size
    cdef dict _usage_count   # dict[int, int] - usage statistics
    cdef int _max_pool_size  # maximum items per pool
    cdef int _max_token_size # maximum token list size to pool

    def __init__(self, max_pool_size: int = 10, max_token_size: int = 1024):
        """Initialize token memory pool

        Args:
            max_pool_size: Maximum number of lists to cache per size
            max_token_size: Maximum token list size to pool (larger allocations not pooled)
        """
        self._pools = {}
        self._usage_count = {}
        self._max_pool_size = max_pool_size
        self._max_token_size = max_token_size

        # Pre-populate pools for common sizes
        common_sizes = [8, 16, 32, 64, 128, 256, 512]
        for size in common_sizes:
            if size <= max_token_size:
                self._pools[size] = []

    cdef list[int] get_token_list(self, int size):
        """Get a reusable token list of specified size

        Returns either a pooled list or creates a new one if pool is empty.
        """
        cdef list[int] token_list

        # Don't pool very large allocations
        if size > self._max_token_size:
            return [0] * size

        # Track usage for this size
        self._usage_count[size] = self._usage_count.get(size, 0) + 1

        # Try to get from pool
        if size in self._pools and self._pools[size]:
            token_list = self._pools[size].pop()
            # Ensure correct size (lists may have been resized)
            if len(token_list) != size:
                token_list = [0] * size
            else:
                # Clear existing data
                for i in range(size):
                    token_list[i] = 0
            return token_list
        else:
            # Create new list
            return [0] * size

    cdef void return_token_list(self, list[int] token_list):
        """Return a token list to the pool for reuse

        Args:
            token_list: Token list to return to pool
        """
        cdef int size = len(token_list)

        # Don't pool very large allocations
        if size > self._max_token_size:
            return

        # Initialize pool for this size if needed
        if size not in self._pools:
            self._pools[size] = []

        # Only pool if under the limit
        if len(self._pools[size]) < self._max_pool_size:
            self._pools[size].append(token_list)

    def get_stats(self):
        """Get pool usage statistics"""
        stats = {
            "pool_sizes": {size: len(pool) for size, pool in self._pools.items()},
            "usage_count": dict(self._usage_count),
            "total_pools": len(self._pools),
            "total_pooled_lists": sum(len(pool) for pool in self._pools.values())
        }
        return stats

# Global token memory pool instance
cdef TokenMemoryPool _global_token_pool = TokenMemoryPool()

def get_token_pool_stats():
    """Get statistics from the global token memory pool"""
    return _global_token_pool.get_stats()

def reset_token_pool():
    """Reset the global token memory pool (useful for testing)"""
    global _global_token_pool
    _global_token_pool = TokenMemoryPool()

cdef class BatchMemoryPool:
    """Memory pool for efficient LlamaBatch reuse

    Reduces frequent batch object allocations by maintaining pools of
    reusable batch objects for common configurations.
    """
    cdef dict _pools          # dict[tuple, list] - pools by (n_tokens, embd, n_seq_max)
    cdef dict _usage_count   # dict[tuple, int] - usage statistics
    cdef int _max_pool_size  # maximum items per pool
    cdef int _max_batch_size # maximum batch size to pool

    def __init__(self, max_pool_size: int = 5, max_batch_size: int = 512):
        """Initialize batch memory pool

        Args:
            max_pool_size: Maximum number of batches to cache per configuration
            max_batch_size: Maximum batch size to pool (larger allocations not pooled)
        """
        self._pools = {}
        self._usage_count = {}
        self._max_pool_size = max_pool_size
        self._max_batch_size = max_batch_size

    cdef LlamaBatch get_batch(self, int n_tokens, int embd, int n_seq_max):
        """Get a reusable batch of specified configuration

        Returns either a pooled batch or creates a new one if pool is empty.
        """
        cdef tuple key = (n_tokens, embd, n_seq_max)
        cdef LlamaBatch batch

        # Don't pool very large allocations
        if n_tokens > self._max_batch_size:
            return LlamaBatch(n_tokens=n_tokens, embd=embd, n_seq_max=n_seq_max)

        # Track usage for this configuration
        self._usage_count[key] = self._usage_count.get(key, 0) + 1

        # Try to get from pool
        if key in self._pools and self._pools[key]:
            batch = self._pools[key].pop()
            # Reset batch state for reuse
            batch._count = 0  # Will be set by user
            return batch
        else:
            # Create new batch
            return LlamaBatch(n_tokens=n_tokens, embd=embd, n_seq_max=n_seq_max)

    cdef void return_batch(self, LlamaBatch batch):
        """Return a batch to the pool for reuse

        Args:
            batch: Batch object to return to pool
        """
        cdef tuple key = (batch._n_tokens, batch.embd, batch.n_seq_max)

        # A closed batch has freed arrays; handing it out again would reuse them.
        if batch._closed:
            return

        # Don't pool very large allocations
        if batch._n_tokens > self._max_batch_size:
            return

        # Initialize pool for this configuration if needed
        if key not in self._pools:
            self._pools[key] = []

        # Only pool if under the limit
        if len(self._pools[key]) < self._max_pool_size:
            self._pools[key].append(batch)

    def get_stats(self):
        """Get pool usage statistics"""
        stats = {
            "pool_configs": {str(config): len(pool) for config, pool in self._pools.items()},
            "usage_count": {str(config): count for config, count in self._usage_count.items()},
            "total_pools": len(self._pools),
            "total_pooled_batches": sum(len(pool) for pool in self._pools.values())
        }
        return stats

# Global batch memory pool instance
cdef BatchMemoryPool _global_batch_pool = BatchMemoryPool()

def get_batch_pool_stats():
    """Get statistics from the global batch memory pool"""
    return _global_batch_pool.get_stats()

def reset_batch_pool():
    """Reset the global batch memory pool (useful for testing)"""
    global _global_batch_pool
    _global_batch_pool = BatchMemoryPool()

def return_batch_to_pool(LlamaBatch batch):
    """Return a batch to the memory pool for reuse

    This should be called when a batch is no longer needed to allow
    it to be reused, reducing memory allocation overhead.

    Args:
        batch: The LlamaBatch object to return to the pool
    """
    _global_batch_pool.return_batch(batch)

def get_pooled_batch(int n_tokens, int embd = 0, int n_seq_max = 1) -> LlamaBatch:
    """Get a batch from the memory pool

    This is an alternative to LlamaBatch() constructor that uses pooling
    for better performance on frequently allocated batch sizes.

    Args:
        n_tokens: Number of tokens in the batch
        embd: Embedding dimension (0 for token mode)
        n_seq_max: Maximum number of sequences

    Returns:
        A LlamaBatch object (either from pool or newly created)
    """
    return _global_batch_pool.get_batch(n_tokens, embd, n_seq_max)

# high-level api
# -----------------------------------------------------------------------------


# def ask(str prompt, str model, n_predict=512, n_ctx=2048, disable_log=True, n_threads=4) -> str:
#     """ask/prompt a llama model"""

#     cdef str result = llama.simple_prompt(
#         model.encode(),
#         prompt.encode(),
#         n_predict,
#         n_ctx,
#         disable_log,
#         n_threads).decode()
#     return result.strip()


# ggml wrapper classes
# -----------------------------------------------------------------------------

cdef class GgmlBackendDevice:
    cdef ggml.ggml_backend_dev_t ptr

    def __cinit__(self):
        self.ptr = NULL

    def __init__(self):
        # Prevent accidental instantiation from normal Python code
        # since we cannot pass a struct pointer into a Python constructor.
        raise TypeError("This class cannot be instantiated directly.")

    @staticmethod
    cdef GgmlBackendDevice from_ptr(ggml.ggml_backend_dev_t ptr):
        cdef GgmlBackendDevice wrapper = GgmlBackendDevice.__new__(GgmlBackendDevice)
        wrapper.ptr = ptr
        return wrapper


cdef class GgmlBackend:
    cdef ggml.ggml_backend_t ptr
    cdef bint owner

    def __cinit__(self, GgmlBackendDevice dev, str params):
        self.ptr = ggml.ggml_backend_dev_init(dev.ptr, params.encode())
        self.owner = True

    def __dealloc__(self):
        if self.ptr is not NULL and self.owner is True:
            ggml.ggml_backend_free(self.ptr)
            self.ptr = NULL


cdef class GgmlTensor:
    # Tensors are always owned by a ggml_context; this wrapper is a non-owning view.
    cdef ggml.ggml_tensor * ptr

    def __cinit__(self):
        self.ptr = NULL

    def __init__(self):
        # Prevent accidental instantiation from normal Python code
        # since we cannot pass a struct pointer into a Python constructor.
        raise TypeError("This class cannot be instantiated directly.")

    @staticmethod
    cdef GgmlTensor from_ptr(ggml.ggml_tensor *ptr):
        # Fast call to __new__() that bypasses the __init__() constructor.
        cdef GgmlTensor wrapper = GgmlTensor.__new__(GgmlTensor)
        wrapper.ptr = ptr
        return wrapper

    cdef int _check(self) except -1:
        if self.ptr is NULL:
            raise ValueError("tensor view is no longer valid")
        return 0

    @property
    def name(self) -> str:
        self._check()
        return ggml.ggml_get_name(self.ptr).decode("utf-8", errors="replace")

    @property
    def type(self) -> int:
        """ggml_type of the tensor data."""
        self._check()
        return self.ptr.type

    @property
    def type_name(self) -> str:
        self._check()
        return ggml.ggml_type_name(self.ptr.type).decode()

    @property
    def shape(self) -> tuple:
        """Elements per dimension, innermost first (ggml ``ne`` order)."""
        self._check()
        return tuple(self.ptr.ne[i] for i in range(ggml.ggml_n_dims(self.ptr)))

    @property
    def n_elements(self) -> int:
        self._check()
        return ggml.ggml_nelements(self.ptr)

    @property
    def nbytes(self) -> int:
        self._check()
        return ggml.ggml_nbytes(self.ptr)

    def set_data(self, data):
        """Copy ``data`` (any contiguous buffer of exactly ``nbytes`` bytes) into the tensor."""
        self._check()
        cdef const unsigned char[::1] view = memoryview(data).cast("B")
        cdef size_t n = view.shape[0]
        if n != ggml.ggml_nbytes(self.ptr):
            raise ValueError(f"tensor '{self.name}' needs {ggml.ggml_nbytes(self.ptr)} bytes, got {n}")
        if n:
            ggml.ggml_backend_tensor_set(self.ptr, &view[0], 0, n)


cdef class GgmlThreadPoolParams:
    # NOTE: should this be a * ptr
    cdef ggml.ggml_threadpool_params p


    def __init__(self, int n_threads):
        self.p = ggml.ggml_threadpool_params_default(n_threads)

    # cdef void ggml_threadpool_params_init(ggml_threadpool_params * p, int n_threads)

    @staticmethod
    cdef GgmlThreadPoolParams from_instance(ggml.ggml_threadpool_params params):
        cdef GgmlThreadPoolParams wrapper = GgmlThreadPoolParams.__new__(GgmlThreadPoolParams)
        wrapper.p = params
        return wrapper

    # @staticmethod
    # def from_cpu_params(CpuParams params) -> GgmlThreadPoolParams:
    #     cdef ggml.ggml_threadpool_params tparams = ggml.ggml_threadpool_params_from_cpu_params(params.ptr[0])
    #     return GgmlThreadPoolParams.from_instance(tparams)

    def match(self, GgmlThreadPoolParams other) -> bool:
        return ggml.ggml_threadpool_params_match(&self.p, &other.p)

    @property
    def cpumask(self) -> list[bool]:
        """mask of cpu cores (all-zeros means use default affinity settings)

        cpumask[GGML_MAX_N_THREADS] is (by default) of size 16
        """
        res = []
        for i in range(GGML_MAX_N_THREADS):
            res.append(<bint>self.p.cpumask[i])
        return res

    @cpumask.setter
    def cpumask(self, values: list[bool]):
        assert len(values) == GGML_MAX_N_THREADS
        for i in range(GGML_MAX_N_THREADS):
            self.p.cpumask[i] = <bint>values[i]

    @property
    def n_threads(self) -> int:
        """number of threads"""
        return self.p.n_threads

    @n_threads.setter
    def n_threads(self, int value):
        self.p.n_threads = value

    @property
    def prio(self) -> ggml.ggml_sched_priority:
        """thread priority"""
        return self.p.prio

    @prio.setter
    def prio(self, ggml.ggml_sched_priority value):
        self.p.prio = value

    @property
    def poll(self) -> uint32_t:
        """polling level (0 - no polling, 100 - aggressive polling)"""
        return self.p.poll

    @poll.setter
    def poll(self, uint32_t value):
        self.p.poll = value

    @property
    def strict_cpu(self) -> bool:
        """strict cpu placement"""
        return self.p.strict_cpu

    @strict_cpu.setter
    def strict_cpu(self, bint value):
        self.p.strict_cpu = value

    @property
    def paused(self) -> bool:
        """start in paused state"""
        return self.p.paused

    @paused.setter
    def paused(self, bint value):
        self.p.paused = value


cdef class GgmlThreadPool:
    cdef ggml.ggml_threadpool * ptr
    cdef bint owner

    def __cinit__(self):
        self.ptr = NULL
        self.owner = False

    def __init__(self, GgmlThreadPoolParams params):
        self.ptr = ggml.ggml_threadpool_new(&params.p)
        if self.ptr is NULL:
            raise MemoryError
        self.owner = True

    def __dealloc__(self):
        # De-allocate if not null and flag is set
        if self.ptr is not NULL and self.owner is True:
            ggml.ggml_threadpool_free(self.ptr)
            self.ptr = NULL

    # def get_n_threads(self) -> int:
    #     return ggml.ggml_threadpool_get_n_threads(self.ptr)

    cdef int _check_open(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("GgmlThreadPool was not created with GgmlThreadPool(params)")
        return 0

    def pause(self):
        self._check_open()
        return ggml.ggml_threadpool_pause(self.ptr)

    def resume(self):
        self._check_open()
        return ggml.ggml_threadpool_resume(self.ptr)


# llama wrapper classes
# -----------------------------------------------------------------------------

cdef class LlamaTokenData:
    cdef public llama.llama_token id
    cdef public float logit
    cdef public float p

    def __cinit__(self, llama.llama_token id, float logit, float p):
        self.id = id
        self.logit = logit
        self.p = p


cdef class LlamaTokenDataArray:
    cdef list[LlamaTokenData] data
    cdef size_t size
    cdef int64_t selected
    cdef bint is_sorted


cdef class LlamaBatch:
    """Token input for :meth:`LlamaContext.decode` and :meth:`LlamaContext.encode`.

    Holds up to ``n_tokens`` entries. Each has a token id, a position, up to
    ``n_seq_max`` sequence ids, and an output flag that requests its logits
    (and embeddings). The context copies the entries into a ``llama_batch_ext``
    and runs ``llama_process``. For embedding input use :class:`LlamaBatchExt`.
    """
    cdef llama.llama_token * _token
    cdef llama.llama_pos * _pos
    cdef int32_t * _n_seq_id
    cdef llama.llama_seq_id * _seq_id  # n_seq_max slots per entry, row-major
    cdef int8_t * _logits
    cdef int _count     # entries in use
    cdef int _n_tokens  # capacity
    # `_embd` and `_n_seq_max` are fixed at allocation time; the wrapper
    # exposes them read-only via @property because mutating them from Python
    # would desynchronize cached pool keys (see BatchMemoryPool.return_batch)
    # and lie about the actual array sizes.
    cdef int _embd
    cdef int _n_seq_max
    cdef public bint verbose
    cdef bint _closed

    def __cinit__(self):
        self._token = NULL
        self._pos = NULL
        self._n_seq_id = NULL
        self._seq_id = NULL
        self._logits = NULL
        self._count = 0
        self._n_tokens = 0

    def __init__(self, *, n_tokens: int, n_seq_max: int, embd: int = 0, verbose: bool = True):
        """Allocates a batch that can hold a maximum of `n_tokens` tokens

        Each token can be assigned up to `n_seq_max sequence` ids

        `embd` must be 0. An embedding batch (`embd != 0`) had no way to fill
        its embedding array and no token array; use :class:`LlamaBatchExt`.
        """
        if n_tokens < 0:
            raise ValueError(f"n_tokens must be >= 0, got {n_tokens}")
        if embd != 0:
            raise ValueError("LlamaBatch holds tokens only (embd must be 0); use LlamaBatchExt.add_embd for embeddings")
        if n_seq_max < 1:
            raise ValueError(f"n_seq_max must be >= 1, got {n_seq_max}")
        self._free()
        cdef size_t n = n_tokens if n_tokens > 0 else 1
        self._token = <llama.llama_token *>malloc(n * sizeof(llama.llama_token))
        self._pos = <llama.llama_pos *>malloc(n * sizeof(llama.llama_pos))
        self._n_seq_id = <int32_t *>malloc(n * sizeof(int32_t))
        self._seq_id = <llama.llama_seq_id *>malloc(n * n_seq_max * sizeof(llama.llama_seq_id))
        self._logits = <int8_t *>calloc(n, sizeof(int8_t))
        if (self._token is NULL or self._pos is NULL or self._n_seq_id is NULL
                or self._seq_id is NULL or self._logits is NULL):
            self._free()
            raise MemoryError(f"cannot allocate a LlamaBatch of {n_tokens} tokens")
        self._n_tokens = n_tokens
        self._embd = embd
        self._n_seq_max = n_seq_max
        self._count = 0
        self._closed = False
        self.verbose = verbose

    cdef void _free(self) noexcept:
        free(self._token)
        free(self._pos)
        free(self._n_seq_id)
        free(self._seq_id)
        free(self._logits)
        self._token = NULL
        self._pos = NULL
        self._n_seq_id = NULL
        self._seq_id = NULL
        self._logits = NULL

    def __dealloc__(self):
        self._free()

    def close(self):
        """Release the underlying arrays immediately. Idempotent."""
        self._free()
        self._count = 0
        self._n_tokens = 0
        self._closed = True

    cdef int _check_writable(self) except -1:
        if self._closed:
            raise RuntimeError("LlamaBatch is closed")
        return 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    cdef int32_t _fill_ext(self, llama.llama_batch_ext * ext) noexcept:
        """Copy the entries into ``ext``. Returns 0, or -1 full, -2 bad token, -3 bad seq_id, -4 no seq_id."""
        cdef int i, j
        cdef int32_t idx
        cdef llama.llama_seq_id * sids
        llama.llama_batch_ext_clear(ext)
        for i in range(self._count):
            if self._n_seq_id[i] < 1:
                return -4
            sids = &self._seq_id[i * self._n_seq_max]
            idx = llama.llama_batch_ext_add_token(ext, sids[0], self._token[i])
            if idx < 0:
                return idx
            # add_seq must precede the set_* calls
            for j in range(1, self._n_seq_id[i]):
                if not llama.llama_batch_ext_add_seq(ext, idx, sids[j]):
                    return -3
            llama.llama_batch_ext_set_pos(ext, idx, &self._pos[i])
            llama.llama_batch_ext_set_output_logits(ext, idx, self._logits[i] != 0)
        return 0

    @property
    def n_tokens(self) -> int:
        return self._count

    @property
    def embd(self) -> int:
        """Always 0: LlamaBatch holds tokens only. Kept for pool keys and old callers."""
        return self._embd

    @property
    def n_seq_max(self) -> int:
        """Max sequences per token allocated for this batch. Read-only; set at construction."""
        return self._n_seq_max

    def reset(self):
        self._count = 0

    def add(self, llama.llama_token id, llama.llama_pos pos, list[int] seq_ids, bint logits):
        """Add a single token to the batch with position and sequence ID tracking.

        Args:
            id: Token ID to add
            pos: Position in the sequence
            seq_ids: List of sequence IDs this token belongs to
            logits: Whether to compute logits for this token

        Raises:
            IndexError: If batch is full
        """
        self._check_writable()
        cdef int n = self._count
        cdef int n_seq = len(seq_ids)
        cdef int i
        if n >= self._n_tokens:
            raise IndexError(f"Batch is full (capacity={self._n_tokens})")
        if n_seq > self._n_seq_max:
            raise ValueError(
                f"len(seq_ids)={n_seq} exceeds n_seq_max={self._n_seq_max}"
            )
        self._token[n] = id
        self._pos[n] = pos
        self._n_seq_id[n] = <int32_t>n_seq
        for i in range(n_seq):
            self._seq_id[n * self._n_seq_max + i] = <llama.llama_seq_id>seq_ids[i]
        self._logits[n] = logits
        self._count += 1

    def clear(self):
        """Clear the batch, resetting n_tokens to 0."""
        self._count = 0

    def set_batch(self, batch: Sequence[int], n_past: int, logits_all: bool):
        cdef int n_tokens = len(batch)
        cdef int i
        cdef int past_pos = n_past
        cdef bint logits_flag = logits_all

        self._check_writable()
        if n_tokens > self._n_tokens:
            raise IndexError(
                f"len(batch)={n_tokens} exceeds capacity={self._n_tokens}"
            )

        self._count = n_tokens

        with nogil:
            for i in range(n_tokens):
                self._pos[i] = past_pos + i
                self._seq_id[i * self._n_seq_max] = 0
                self._n_seq_id[i] = 1
                self._logits[i] = logits_flag

        # Set tokens (requires GIL for Python sequence access)
        for i in range(n_tokens):
            self._token[i] = batch[i]

        # Ensure last token generates logits
        if n_tokens > 0:
            self._logits[n_tokens - 1] = True

    def add_sequence(self, batch: Sequence[int], seq_id: int, logits_all: bool):
        cdef int n_tokens = len(batch)
        cdef int n_tokens0 = self._count
        cdef int i, j
        cdef int seq_id_val = seq_id
        cdef bint logits_flag = logits_all

        self._check_writable()
        if n_tokens0 + n_tokens > self._n_tokens:
            raise IndexError(
                f"add_sequence overflow: n_tokens0={n_tokens0} + len(batch)={n_tokens} "
                f"exceeds capacity={self._n_tokens}"
            )

        self._count += n_tokens

        with nogil:
            for i in range(n_tokens):
                j = n_tokens0 + i
                self._pos[j] = i
                self._seq_id[j * self._n_seq_max] = seq_id_val
                self._n_seq_id[j] = 1
                self._logits[j] = logits_flag

        # Set tokens (requires GIL for Python sequence access)
        for i in range(n_tokens):
            j = n_tokens0 + i
            self._token[j] = batch[i]

        # Ensure last token generates logits
        if n_tokens0 + n_tokens > 0:
            self._logits[n_tokens0 + n_tokens - 1] = True

    def set_last_logits_to_true(self):
        if self._count <= 0:
            return
        self._logits[self._count - 1] = True


cdef const float[::1] _as_float_view(object data):
    try:
        return data
    except (TypeError, ValueError):
        return array.array("f", data)


cdef class LlamaBatchExt:
    """Extended batch bound to one context; run it with :meth:`LlamaContext.process`.

    Entries carry a token id or an input embedding. Embedding entries of
    M-RoPE models take ``GGML_MROPE_SECTIONS`` (4) positions; all other
    entries take one. Embedding data is copied into the batch.
    """
    cdef llama.llama_batch_ext * ptr
    cdef readonly LlamaContext ctx
    cdef readonly int n_pos_per_embd
    cdef int _n_tokens
    cdef bint _rejected

    def __cinit__(self):
        self.ptr = NULL
        self._n_tokens = 0
        self._rejected = False

    def __init__(self, LlamaContext ctx not None):
        if ctx.ptr is NULL:
            raise ValueError("context has been freed or is invalid (NULL pointer)")
        self.ptr = llama.llama_batch_ext_init(ctx.ptr)
        if self.ptr is NULL:
            raise MemoryError("llama_batch_ext_init returned NULL")
        # the batch keeps pointers into the context (memory, vocab)
        self.ctx = ctx
        rt = llama.llama_get_model_rope_type(llama.llama_get_model(ctx.ptr))
        self.n_pos_per_embd = 4 if rt in (llama.LLAMA_ROPE_TYPE_MROPE, llama.LLAMA_ROPE_TYPE_IMROPE) else 1

    def __dealloc__(self):
        if self.ptr is not NULL:
            llama.llama_batch_ext_free(self.ptr)
            self.ptr = NULL

    def __len__(self):
        return self._n_tokens

    cdef int _check_usable(self) except -1:
        # the batch holds pointers into its context's memory and vocab
        self.ctx._check_open()
        if self._rejected:
            raise ValueError("batch holds a rejected entry; call clear()")
        return 0

    cdef int _check_add(self, int32_t idx) except -1:
        if idx == -2:
            # upstream keeps the rejected entry in the batch
            self._rejected = True
        if idx == -1:
            raise ValueError("batch is full (n_batch entries)")
        if idx == -2:
            raise ValueError("invalid token id or embedding size")
        if idx == -3:
            raise ValueError("invalid seq_id (must be in [0, n_seq_max))")
        if idx < 0:
            raise RuntimeError(f"llama_batch_ext add failed with code {idx}")
        self._n_tokens += 1
        return 0

    @staticmethod
    def _positions(pos, int n_pos) -> list:
        positions = [pos] if isinstance(pos, int) else list(pos)
        if len(positions) != n_pos:
            raise ValueError(f"expected {n_pos} position(s), got {len(positions)}")
        return positions

    cdef int _set_pos(self, int32_t idx, list positions) except -1:
        # upstream reads 1 or n_pos_per_embd entries; a full local array keeps that in bounds
        cdef llama.llama_pos buf[4]
        cdef int i
        for i in range(4):
            buf[i] = positions[i] if i < len(positions) else 0
        if not llama.llama_batch_ext_set_pos(self.ptr, idx, buf):
            raise IndexError(f"invalid batch index {idx}")
        return 0

    def clear(self):
        """Remove all entries."""
        self.ctx._check_open()
        llama.llama_batch_ext_clear(self.ptr)
        self._n_tokens = 0
        self._rejected = False

    def add_token(self, int token, pos, int seq_id=0, bint output=False) -> int:
        """Add a token entry at position ``pos``. Returns the batch index."""
        self._check_usable()
        positions = LlamaBatchExt._positions(pos, 1)
        cdef int32_t idx = llama.llama_batch_ext_add_token(self.ptr, seq_id, token)
        self._check_add(idx)
        self._set_pos(idx, positions)
        self.set_output(idx, output)
        return idx

    def add_embd(self, data, pos, int seq_id=0, bint output=False) -> int:
        """Add an embedding entry of ``n_embd_inp`` floats. Returns the batch index.

        ``pos`` is an int, or ``n_pos_per_embd`` positions for M-RoPE models.
        """
        self._check_usable()
        positions = LlamaBatchExt._positions(pos, self.n_pos_per_embd)
        cdef const float[::1] view = _as_float_view(data)
        cdef llama.llama_embd embd
        embd.data = &view[0] if view.shape[0] else NULL
        embd.n_rows = 1
        embd.n_embd = view.shape[0]
        cdef int32_t idx = llama.llama_batch_ext_add_embd(self.ptr, seq_id, embd)
        self._check_add(idx)
        self._set_pos(idx, positions)
        self.set_output(idx, output)
        return idx

    def add_seq(self, int idx, int seq_id):
        """Add the entry at ``idx`` to another sequence; call before the set_* methods."""
        self.ctx._check_open()
        if not llama.llama_batch_ext_add_seq(self.ptr, idx, seq_id):
            raise ValueError(f"invalid batch index {idx} or seq_id {seq_id}")

    def set_embd_token(self, int idx, data):
        """Attach a token embedding to a token entry; can be set once per entry."""
        self.ctx._check_open()
        cdef const float[::1] view = _as_float_view(data)
        cdef llama.llama_embd embd
        embd.data = &view[0] if view.shape[0] else NULL
        embd.n_rows = 1
        embd.n_embd = view.shape[0]
        if not llama.llama_batch_ext_set_embd_token(self.ptr, idx, embd):
            raise ValueError(f"cannot set embedding at index {idx} (bad index, size, or already set)")

    def set_embd_state(self, int idx, data, int n_rows=1):
        """Attach extra hidden state (MTP, deepstack) to the entry at ``idx``."""
        self.ctx._check_open()
        cdef const float[::1] view = _as_float_view(data)
        cdef llama.llama_embd embd
        if n_rows <= 0 or view.shape[0] % n_rows:
            raise ValueError(f"data length {view.shape[0]} is not a multiple of n_rows={n_rows}")
        embd.data = &view[0] if view.shape[0] else NULL
        embd.n_rows = n_rows
        embd.n_embd = view.shape[0] // n_rows
        if not llama.llama_batch_ext_set_embd_state(self.ptr, idx, embd):
            raise RuntimeError(
                "llama_batch_ext_set_embd_state failed: bad index, size mismatch, state already set, "
                "or the context takes no state embeddings"
            )

    def set_output(self, int idx, bint value=True):
        """Request logits and embeddings for the entry at ``idx``."""
        self.ctx._check_open()
        if not llama.llama_batch_ext_set_output_logits(self.ptr, idx, value):
            raise IndexError(f"invalid batch index {idx}")

    def set_output_embd(self, int idx, bint value=True):
        """Upstream currently treats this the same as :meth:`set_output`."""
        self.ctx._check_open()
        if not llama.llama_batch_ext_set_output_embd(self.ptr, idx, value):
            raise IndexError(f"invalid batch index {idx}")

    def set_pos(self, int idx, pos):
        """Overwrite the position(s) of an embedding entry, or the position of a token entry."""
        self.ctx._check_open()
        if not 0 <= idx < self._n_tokens:
            raise IndexError(f"invalid batch index {idx}")
        n = len(pos) if not isinstance(pos, int) else 1
        if n not in (1, self.n_pos_per_embd):
            raise ValueError(f"expected 1 or {self.n_pos_per_embd} position(s), got {n}")
        self._set_pos(idx, LlamaBatchExt._positions(pos, n))


cdef class LlamaModelTensorBuftOverride:
    cdef llama.llama_model_tensor_buft_override * ptr

    @property
    def pattern(self) -> str:
        if self.ptr is NULL or self.ptr.pattern is NULL:
            raise RuntimeError("LlamaModelTensorBuftOverride is not bound to an override")
        return self.ptr.pattern.decode()

    # @property
    # def buft(self) -> ggml.ggml_backend_buffer_type_t:
    #     return self.ptr.buft




cdef class _KvOverrides:
    """Key-terminated ``llama_model_kv_override`` array built from a dict of metadata key to value."""
    cdef llama.llama_model_kv_override * ptr
    cdef readonly dict values

    def __cinit__(self):
        self.ptr = NULL

    def __init__(self, value):
        if not isinstance(value, dict):
            raise TypeError(f"kv_overrides must be a dict of metadata key to value, got {type(value).__name__}")
        # calloc zeroes the extra last entry, whose empty key terminates the list
        self.ptr = <llama.llama_model_kv_override *>calloc(len(value) + 1, sizeof(llama.llama_model_kv_override))
        if self.ptr is NULL:
            raise MemoryError("cannot allocate kv_overrides")
        cdef bytes b
        cdef size_t i = 0
        for key, v in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"kv_overrides keys must be non-empty strings, got {key!r}")
            b = key.encode("utf-8")
            if len(b) > 127:
                raise ValueError(f"kv_overrides key longer than 127 bytes: {key!r}")
            memcpy(self.ptr[i].key, <const char *>b, len(b))
            if isinstance(v, bool):  # before int: bool is an int subclass
                self.ptr[i].tag = llama.LLAMA_KV_OVERRIDE_TYPE_BOOL
                self.ptr[i].val_bool = v
            elif isinstance(v, int):
                self.ptr[i].tag = llama.LLAMA_KV_OVERRIDE_TYPE_INT
                self.ptr[i].val_i64 = v
            elif isinstance(v, float):
                self.ptr[i].tag = llama.LLAMA_KV_OVERRIDE_TYPE_FLOAT
                self.ptr[i].val_f64 = v
            elif isinstance(v, str):
                b = v.encode("utf-8")
                if len(b) > 127:
                    raise ValueError(f"kv_overrides value for {key!r} longer than 127 bytes")
                self.ptr[i].tag = llama.LLAMA_KV_OVERRIDE_TYPE_STR
                memcpy(self.ptr[i].val_str, <const char *>b, len(b))
            else:
                raise TypeError(f"kv_overrides value for {key!r} must be bool, int, float or str, got {type(v).__name__}")
            i += 1
        self.values = dict(value)

    def __dealloc__(self):
        free(self.ptr)


cdef class LlamaModelParams:
    cdef llama.llama_model_params p
    cdef object _progress_callback  # prevent garbage collection of Python callback
    cdef float * _tensor_split      # owned buffer for tensor_split values
    cdef _KvOverrides _kv_overrides  # p.kv_overrides points into this

    def __init__(self):
        self.p = llama.llama_model_default_params()
        self._progress_callback = None
        self._tensor_split = NULL

    def __dealloc__(self):
        if self._tensor_split != NULL:
            free(self._tensor_split)
            self._tensor_split = NULL

    @staticmethod
    cdef LlamaModelParams from_instance(llama.llama_model_params params):
        cdef LlamaModelParams wrapper = LlamaModelParams.__new__(LlamaModelParams)
        wrapper.p = params
        wrapper._progress_callback = None
        wrapper._tensor_split = NULL
        return wrapper

    @property
    def devices(self) -> list[GgmlBackendDevice]:
        """list of devices to use for offloading"""

    @devices.setter
    def devices(self, devs: list[GgmlBackendDevice]):
        """NULL-terminated list of devices to use for offloading (if NULL, all available devices are used)"""

    @property
    def tensor_buft_overrides(self) -> list[LlamaModelTensorBuftOverride]:
        """NULL-terminated list of buffer types to use for tensors that match a pattern"""

    @property
    def n_gpu_layers(self) -> int:
        """Number of layers to store in VRAM."""
        return self.p.n_gpu_layers

    @n_gpu_layers.setter
    def n_gpu_layers(self, value: int):
        self.p.n_gpu_layers = value

    @property
    def split_mode(self) -> llama.llama_split_mode:
        """How to split the model across multiple GPUs."""
        return self.p.split_mode

    @split_mode.setter
    def split_mode(self, llama.llama_split_mode value):
        self.p.split_mode = value

    @property
    def load_mode(self) -> llama.llama_load_mode:
        """How to load the model (none / mmap / mlock / direct-io)."""
        return self.p.load_mode

    @load_mode.setter
    def load_mode(self, int value):
        # llama_load_mode_name aborts on a value outside the enum
        if not llama.LLAMA_LOAD_MODE_AUTO <= value <= llama.LLAMA_LOAD_MODE_DIRECT_IO:
            raise ValueError(f"unknown load mode {value}")
        self.p.load_mode = <llama.llama_load_mode>value

    @property
    def load_mode_name(self) -> str:
        """Name of the current load mode."""
        return llama.llama_load_mode_name(self.p.load_mode).decode()

    @property
    def lazy_mode(self) -> llama.llama_lazy_mode:
        """On-demand reading of tensors marked by the arch (off / auto / on)."""
        return self.p.lazy_mode

    @lazy_mode.setter
    def lazy_mode(self, llama.llama_lazy_mode value):
        self.p.lazy_mode = value

    @property
    def main_gpu(self) -> int:
        """The GPU that is used for the entire model when split_mode is LLAMA_SPLIT_MODE_NONE"""
        return self.p.main_gpu

    @main_gpu.setter
    def main_gpu(self, value: int):
        self.p.main_gpu = value

    @property
    def tensor_split(self) -> list[float]:
        """Proportion of the model (layers or rows) to offload to each GPU, size: llama_max_devices()

        Each value represents the proportion of work to assign to each GPU.
        Values are normalized automatically by llama.cpp, so [1, 1] and [0.5, 0.5]
        are equivalent (50% each). Use [1, 2] to assign 1/3 to GPU 0 and 2/3 to GPU 1.

        Example:
            params = LlamaModelParams()
            params.split_mode = 1  # LLAMA_SPLIT_MODE_LAYER
            params.tensor_split = [0.5, 0.5]  # Split equally between 2 GPUs
        """
        cdef size_t length = llama.llama_max_devices()
        results = []
        if self.p.tensor_split:
            for i in range(length):
                n = <float>self.p.tensor_split[i]
                results.append(n)
        return results

    @tensor_split.setter
    def tensor_split(self, values):
        """Set tensor split proportions for multi-GPU inference.

        Args:
            values: List of floats representing proportions for each GPU.
                    Length should not exceed llama_max_devices().
                    Pass None or empty list to clear (use default distribution).
        """
        cdef size_t max_devices = llama.llama_max_devices()
        cdef size_t i

        # Handle None or empty list - clear the tensor_split
        if values is None or len(values) == 0:
            if self._tensor_split != NULL:
                free(self._tensor_split)
                self._tensor_split = NULL
            self.p.tensor_split = NULL
            return

        if len(values) > max_devices:
            raise ValueError(f"tensor_split has {len(values)} elements but max devices is {max_devices}")

        # Allocate buffer if not already allocated
        if self._tensor_split == NULL:
            self._tensor_split = <float *>calloc(max_devices, sizeof(float))
            if self._tensor_split == NULL:
                raise MemoryError("Failed to allocate tensor_split buffer")

        # Copy values to buffer, zero-fill remaining slots
        for i in range(max_devices):
            if i < len(values):
                self._tensor_split[i] = <float>values[i]
            else:
                self._tensor_split[i] = 0.0

        # Point the params to our buffer
        self.p.tensor_split = self._tensor_split

    @property
    def progress_callback(self) -> Callable[[float], bool]:
        """Called with a progress value between 0.0 and 1.0. Pass None to disable.

        If the provided progress_callback returns true, model loading continues.
        If it returns false, model loading is immediately aborted.

        Example:
            def on_progress(progress: float) -> bool:
                print(f"Loading: {progress * 100:.1f}%")
                return True  # continue loading

            params = LlamaModelParams()
            params.progress_callback = on_progress
        """
        return self._progress_callback

    @progress_callback.setter
    def progress_callback(self, object py_progress_callback):
        if py_progress_callback is None:
            self._progress_callback = None
            self.p.progress_callback = NULL
            self.p.progress_callback_user_data = NULL
        else:
            self._progress_callback = py_progress_callback
            self.p.progress_callback = <llama.llama_progress_callback>&progress_callback
            self.p.progress_callback_user_data = <void*>py_progress_callback

    @property
    def kv_overrides(self):
        """Model metadata overrides applied at load: dict of key to bool, int, float or str, or None.

        Keys and string values are limited to 127 bytes.
        """
        return None if self._kv_overrides is None else dict(self._kv_overrides.values)

    @kv_overrides.setter
    def kv_overrides(self, value):
        self._kv_overrides = None if value is None else _KvOverrides(value)
        if self._kv_overrides is None:
            self.p.kv_overrides = NULL
        else:
            self.p.kv_overrides = self._kv_overrides.ptr




    @property
    def vocab_only(self) -> bool:
        """Load only the vocabulary, no weights"""
        return self.p.vocab_only

    @vocab_only.setter
    def vocab_only(self, value: bool):
        self.p.vocab_only = value

    @property
    def check_tensors(self) -> bool:
        """Validate model tensor data"""
        return self.p.check_tensors

    @check_tensors.setter
    def check_tensors(self, value: bool):
        self.p.check_tensors = value

    @property
    def use_extra_bufts(self) -> bool:
        """Use extra buffer types (used for weight repacking)"""
        return self.p.use_extra_bufts

    @use_extra_bufts.setter
    def use_extra_bufts(self, value: bool):
        self.p.use_extra_bufts = value

    @property
    def no_host(self) -> bool:
        """Bypass host buffer allowing extra buffers to be used"""
        return self.p.no_host

    @no_host.setter
    def no_host(self, value: bool):
        self.p.no_host = value

    @property
    def no_alloc(self) -> bool:
        """Only load metadata and simulate memory allocations"""
        return self.p.no_alloc

    @no_alloc.setter
    def no_alloc(self, value: bool):
        self.p.no_alloc = value

    @property
    def load_mtp(self) -> bool:
        """Load MTP (multi-token prediction) layers"""
        return self.p.load_mtp

    @load_mtp.setter
    def load_mtp(self, value: bool):
        self.p.load_mtp = value


cdef class LlamaContextParams:
    cdef llama.llama_context_params p
    cdef LlamaContext _ctx_other
    cdef bytes _kv_offload_dir  # owns the string p.kv_offload_dir points to

    def __init__(self):
        self.p = llama.llama_context_default_params()

    @property
    def n_ctx(self) -> int:
        """text context, 0 = from model."""
        return self.p.n_ctx

    @n_ctx.setter
    def n_ctx(self, value: int):
        # n_ctx is uint32_t in the C struct. Cython would catch a negative
        # value with the opaque "can't convert negative value to uint32_t",
        # so intercept it first to point users at the correct sentinel.
        if value < 0:
            raise ValueError(
                f"n_ctx must be >= 0 (use 0 to inherit the model's training "
                f"context length), got {value}"
            )
        self.p.n_ctx = value

    @property
    def n_batch(self) -> int:
        """logical maximum batch size that can be submitted to llama_decode."""
        return self.p.n_batch

    @n_batch.setter
    def n_batch(self, value: int):
        self.p.n_batch = value

    @property
    def n_ubatch(self) -> int:
        """physical maximum batch size."""
        return self.p.n_ubatch

    @n_ubatch.setter
    def n_ubatch(self, value: int):
        self.p.n_ubatch = value

    @property
    def n_seq_max(self) -> int:
        """max number of sequences (i.e. distinct states for recurrent models)."""
        return self.p.n_seq_max

    @n_seq_max.setter
    def n_seq_max(self, value: int):
        self.p.n_seq_max = value

    @property
    def n_rs_seq(self) -> int:
        """recurrent-state snapshots per seq for rollback, 0 = no rollback [EXPERIMENTAL]."""
        return self.p.n_rs_seq

    @n_rs_seq.setter
    def n_rs_seq(self, value: int):
        self.p.n_rs_seq = value

    @property
    def n_outputs_max(self) -> int:
        """max outputs in a ubatch, 0 = n_batch."""
        return self.p.n_outputs_max

    @n_outputs_max.setter
    def n_outputs_max(self, value: int):
        self.p.n_outputs_max = value

    @property
    def n_outputs_max_per_seq(self) -> int:
        """max outputs per sequence, 0 = n_outputs_max."""
        return self.p.n_outputs_max_per_seq

    @n_outputs_max_per_seq.setter
    def n_outputs_max_per_seq(self, value: int):
        self.p.n_outputs_max_per_seq = value

    @property
    def ctx_type(self) -> int:
        """context type, LLAMA_CONTEXT_TYPE_DEFAULT or LLAMA_CONTEXT_TYPE_MTP."""
        return self.p.ctx_type

    @ctx_type.setter
    def ctx_type(self, int value):
        if value not in (LLAMA_CONTEXT_TYPE_DEFAULT, LLAMA_CONTEXT_TYPE_MTP):
            raise ValueError(f"invalid ctx_type {value}")
        self.p.ctx_type = <llama.llama_context_type>value

    @property
    def ctx_other(self):
        """source/target/parent context, e.g. the target of an MTP context."""
        return self._ctx_other

    @ctx_other.setter
    def ctx_other(self, LlamaContext value):
        if value is not None and value.ptr is NULL:
            raise ValueError("ctx_other has been freed or is invalid (NULL pointer)")
        self._ctx_other = value
        self.p.ctx_other = value.ptr if value is not None else NULL

    @property
    def n_threads(self) -> int:
        """number of threads to use for generation."""
        return self.p.n_threads

    @n_threads.setter
    def n_threads(self, value: int):
        self.p.n_threads = value

    @property
    def n_threads_batch(self) -> int:
        """number of threads to use for batch processing"""
        return self.p.n_threads_batch

    @n_threads_batch.setter
    def n_threads_batch(self, value: int):
        self.p.n_threads_batch = value

    @property
    def rope_scaling_type(self) -> llama.llama_rope_scaling_type:
        """number of threads to use for batch processing"""
        return <llama.llama_rope_scaling_type>self.p.rope_scaling_type

    @rope_scaling_type.setter
    def rope_scaling_type(self, llama.llama_rope_scaling_type value):
        self.p.rope_scaling_type = value

    @property
    def pooling_type(self) -> llama.llama_pooling_type:
        """whether to pool (sum) embedding results by sequence id"""
        return <llama.llama_pooling_type>self.p.pooling_type

    @pooling_type.setter
    def pooling_type(self, llama.llama_pooling_type value):
        self.p.pooling_type = value

    @property
    def attention_type(self) -> llama.llama_attention_type:
        """attention type to use for embeddings"""
        return <llama.llama_attention_type>self.p.attention_type

    @attention_type.setter
    def attention_type(self, llama.llama_attention_type value):
        self.p.attention_type = value

    @property
    def rope_freq_base(self) -> float:
        """RoPE base frequency, 0 = from model"""
        return self.p.rope_freq_base

    @rope_freq_base.setter
    def rope_freq_base(self, float value):
        self.p.rope_freq_base = value

    @property
    def rope_freq_scale(self) -> float:
        """RoPE frequency scaling factor."""
        return self.p.rope_freq_scale

    @rope_freq_scale.setter
    def rope_freq_scale(self, value: float):
        self.p.rope_freq_scale = value

    @property
    def yarn_ext_factor(self) -> float:
        """YaRN extrapolation mix factor."""
        return self.p.yarn_ext_factor

    @yarn_ext_factor.setter
    def yarn_ext_factor(self, value: float):
        self.p.yarn_ext_factor = value

    @property
    def yarn_attn_factor(self) -> float:
        """YaRN magnitude scaling factor."""
        return self.p.yarn_attn_factor

    @yarn_attn_factor.setter
    def yarn_attn_factor(self, value: float):
        self.p.yarn_attn_factor = value

    @property
    def yarn_beta_fast(self) -> float:
        """YaRN low correction dim."""
        return self.p.yarn_beta_fast

    @yarn_beta_fast.setter
    def yarn_beta_fast(self, value: float):
        self.p.yarn_beta_fast = value

    @property
    def yarn_beta_slow(self) -> float:
        """YaRN high correction dim."""
        return self.p.yarn_beta_slow

    @yarn_beta_slow.setter
    def yarn_beta_slow(self, value: float):
        self.p.yarn_beta_slow = value

    @property
    def yarn_orig_ctx(self) -> int:
        """YaRN original context length."""
        return self.p.yarn_orig_ctx

    @yarn_orig_ctx.setter
    def yarn_orig_ctx(self, value: int):
        self.p.yarn_orig_ctx = value

    # ggml.ggml_backend_sched_eval_callback cb_eval;

    # @property
    # def cb_eval(self) -> py_sched_eval_callback:
    #     """get/set python ggml backend sched eval callback."""
    #     return <object>self.p.cb_eval_user_data

    # @cb_eval.setter
    # def cb_eval(self, object py_sched_eval_callback):
    #     self.p.cb_eval_user_data = <void*>py_sched_eval_callback

    @property
    def type_k(self) -> ggml.ggml_type:
        """data type for K cache"""
        return <ggml.ggml_type>self.p.type_k

    @type_k.setter
    def type_k(self, ggml.ggml_type value):
        self.p.type_k = value

    @property
    def type_v(self) -> ggml.ggml_type:
        """data type for V cache"""
        return <ggml.ggml_type>self.p.type_v

    @type_v.setter
    def type_v(self, ggml.ggml_type value):
        self.p.type_v = value

    @property
    def type_act(self) -> ggml.ggml_type:
        """data type for activations: F32, or BF16 where the model and the devices support it [EXPERIMENTAL]"""
        return <ggml.ggml_type>self.p.type_act

    @type_act.setter
    def type_act(self, ggml.ggml_type value):
        self.p.type_act = value

    @property
    def moe_cache_size(self) -> int:
        """device cache in bytes for the experts kept in host memory, 0 = disabled [EXPERIMENTAL]"""
        return self.p.moe_cache_size

    @moe_cache_size.setter
    def moe_cache_size(self, size_t value):
        self.p.moe_cache_size = value

    @property
    def moe_cache_cpu_share(self) -> float:
        """share of the MoE cache misses computed on the CPU instead of uploaded, 0 = all uploaded [EXPERIMENTAL]"""
        return self.p.moe_cache_cpu_share

    @moe_cache_cpu_share.setter
    def moe_cache_cpu_share(self, float value):
        self.p.moe_cache_cpu_share = value

    @property
    def moe_cache_host_size(self) -> int:
        """host RAM tier in bytes between the device cache and the model files, 0 = disabled [EXPERIMENTAL]"""
        return self.p.moe_cache_host_size

    @moe_cache_host_size.setter
    def moe_cache_host_size(self, size_t value):
        self.p.moe_cache_host_size = value

    @property
    def kv_offload_dir(self) -> Optional[str]:
        """Directory for a memory-mapped file holding the K/V of sparse attention layers, or None [EXPERIMENTAL]

        Linux and macOS only; context creation fails on a model without such layers.
        """
        return self._kv_offload_dir.decode("utf-8") if self._kv_offload_dir else None

    @kv_offload_dir.setter
    def kv_offload_dir(self, value: Optional[str]):
        self._kv_offload_dir = value.encode("utf-8") if value else None
        self.p.kv_offload_dir = <const char *>self._kv_offload_dir if value else NULL

    # @property
    # def logits_all(self) -> bool:
    #     """the llama_decode() call computes all logits, not just the last one (DEPRECATED - set llama_batch.logits instead)"""
    #     return self.p.logits_all

    # @logits_all.setter
    # def logits_all(self, value: bool):
    #     self.p.logits_all = value

    @property
    def offload_kqv(self) -> bool:
        """whether to offload the KQV ops (including the KV cache) to GPU"""
        return self.p.offload_kqv

    @offload_kqv.setter
    def offload_kqv(self, value: bool):
        self.p.offload_kqv = value

    @property
    def flash_attn_type(self) -> int:
        """when to enable Flash Attention (-1=auto, 0=disabled, 1=enabled)"""
        return self.p.flash_attn_type

    @flash_attn_type.setter
    def flash_attn_type(self, value: int):
        self.p.flash_attn_type = <llama.llama_flash_attn_type>value

    @property
    def embeddings(self) -> bool:
        """if true, extract embeddings (together with logits)"""
        return self.p.embeddings

    @embeddings.setter
    def embeddings(self, value: bool):
        self.p.embeddings = value

    @property
    def no_perf(self) -> bool:
        """whether to measure performance timings"""
        return self.p.no_perf

    @no_perf.setter
    def no_perf(self, value: bool):
        self.p.no_perf = value

    @property
    def op_offload(self) -> bool:
        """offload host tensor operations to device"""
        return self.p.op_offload

    @op_offload.setter
    def op_offload(self, value: bool):
        self.p.op_offload = value

    @property
    def swa_full(self) -> bool:
        """use full-size SWA cache (may improve perf when n_seq_max > 1)"""
        return self.p.swa_full

    @swa_full.setter
    def swa_full(self, value: bool):
        self.p.swa_full = value

    @property
    def kv_unified(self) -> bool:
        """use a unified buffer across input sequences for attention"""
        return self.p.kv_unified

    @kv_unified.setter
    def kv_unified(self, value: bool):
        self.p.kv_unified = value

    # ggml.ggml_abort_callback abort_callback;
    # void *              abort_callback_data;


cdef class _ImatrixArray:
    """NULL-terminated ``llama_model_imatrix_data`` array built from a dict of tensor name to floats."""
    cdef llama.llama_model_imatrix_data * ptr
    cdef list _keep   # name bytes and float arrays the entries point into
    cdef readonly dict values

    def __cinit__(self):
        self.ptr = NULL

    def __init__(self, value, str what):
        if not isinstance(value, dict):
            raise TypeError(f"{what} must be a dict of tensor name to floats, got {type(value).__name__}")
        cdef dict values = {}
        for name, data in value.items():
            if not isinstance(name, str) or not name:
                raise TypeError(f"{what} keys must be non-empty tensor names, got {name!r}")
            values[name] = array.array("f", data)
        # calloc zeroes the extra last entry, which terminates the list
        self.ptr = <llama.llama_model_imatrix_data *>calloc(len(values) + 1, sizeof(llama.llama_model_imatrix_data))
        if self.ptr is NULL:
            raise MemoryError(f"cannot allocate {what} entries")
        self._keep = []
        cdef const float[::1] view
        cdef bytes name_b
        cdef size_t i = 0
        for name, arr in values.items():
            name_b = name.encode("utf-8")
            self._keep.append(name_b)
            self._keep.append(arr)
            view = arr
            self.ptr[i].name = name_b
            self.ptr[i].data = &view[0] if view.shape[0] else NULL
            self.ptr[i].size = view.shape[0]
            i += 1
        self.values = values

    def __dealloc__(self):
        free(self.ptr)


cdef class LlamaModelQuantizeParams:
    cdef llama.llama_model_quantize_params p
    cdef object _abort_callback
    # p.imatrix / p.activations / p.statistics / p.stats_schema point into these
    cdef _ImatrixArray _imatrix
    cdef _ImatrixArray _activations
    cdef _ImatrixArray _statistics
    cdef const char ** _schema_ptrs
    cdef list _schema
    cdef _KvOverrides _kv_overrides  # p.kv_overrides points into this

    def __cinit__(self):
        self._schema_ptrs = NULL

    def __init__(self):
        self.p = llama.llama_model_quantize_default_params()

    def __dealloc__(self):
        free(self._schema_ptrs)

    @staticmethod
    cdef LlamaModelQuantizeParams from_instance(llama.llama_model_quantize_params params):
        cdef LlamaModelQuantizeParams wrapper = LlamaModelQuantizeParams.__new__(LlamaModelQuantizeParams)
        wrapper.p = params
        # the source's buffers are not ours to keep alive
        wrapper.p.imatrix = NULL
        wrapper.p.activations = NULL
        wrapper.p.statistics = NULL
        wrapper.p.stats_schema = NULL
        wrapper.p.kv_overrides = NULL
        return wrapper

    cdef _ImatrixArray _entries(self, value, str what):
        return None if value is None else _ImatrixArray(value, what)

    @staticmethod
    cdef dict _as_dict(_ImatrixArray arr):
        return None if arr is None else {k: list(v) for k, v in arr.values.items()}

    @property
    def nthread(self) -> int:
        """number of threads to use for quantizing.

        if <=0 will use std::thread::hardware_concurrency().
        """
        return self.p.nthread

    @nthread.setter
    def nthread(self, value: int):
        self.p.nthread = value

    @property
    def ftype(self) -> llama.llama_ftype:
        """quantize to this llama_ftype"""
        return self.p.ftype

    @ftype.setter
    def ftype(self, value: int):
        self.p.ftype = value

    @property
    def output_tensor_type(self) -> int:
        """output tensor type"""
        return self.p.output_tensor_type

    @output_tensor_type.setter
    def output_tensor_type(self, value: int):
        self.p.output_tensor_type = value

    @property
    def token_embedding_type(self) -> int:
        """token embeddings tensor type"""
        return self.p.token_embedding_type

    @token_embedding_type.setter
    def token_embedding_type(self, value: int):
        self.p.token_embedding_type = value

    @property
    def allow_requantize(self) -> bool:
        """allow quantizing non-f32/f16 tensors"""
        return self.p.allow_requantize

    @allow_requantize.setter
    def allow_requantize(self, value: bool):
        self.p.allow_requantize = value

    @property
    def quantize_output_tensor(self) -> bool:
        """quantize output.weight"""
        return self.p.quantize_output_tensor

    @quantize_output_tensor.setter
    def quantize_output_tensor(self, value: bool):
        self.p.quantize_output_tensor = value

    @property
    def only_copy(self) -> bool:
        """only copy tensors - ftype, allow_requantize and quantize_output_tensor are ignored"""
        return self.p.only_copy

    @only_copy.setter
    def only_copy(self, value: bool):
        self.p.only_copy = value

    @property
    def pure(self) -> bool:
        """quantize all tensors to the default type"""
        return self.p.pure

    @pure.setter
    def pure(self, value: bool):
        self.p.pure = value

    @property
    def keep_split(self) -> bool:
        """quantize to the same number of shards"""
        return self.p.keep_split

    @keep_split.setter
    def keep_split(self, value: bool):
        self.p.keep_split = value

    @property
    def dry_run(self) -> bool:
        """calculate and show the final quantization size without performing quantization"""
        return self.p.dry_run

    @dry_run.setter
    def dry_run(self, value: bool):
        self.p.dry_run = value

    @property
    def imatrix(self):
        """Importance matrix: dict of tensor name to its per-column values, or None.

        Required by :attr:`target_bpw` and :attr:`target_size`. The values are
        copied; upstream rejects non-finite ones. :meth:`load_imatrix` fills it
        from ``llama-imatrix`` output.
        """
        return LlamaModelQuantizeParams._as_dict(self._imatrix)

    @imatrix.setter
    def imatrix(self, value):
        self._imatrix = self._entries(value, "imatrix")
        if self._imatrix is None:
            self.p.imatrix = NULL
        else:
            self.p.imatrix = self._imatrix.ptr

    @property
    def activations(self):
        """Mean activations per tensor (dict of name to floats), or None; used by the target-bpw search."""
        return LlamaModelQuantizeParams._as_dict(self._activations)

    @activations.setter
    def activations(self, value):
        self._activations = self._entries(value, "activations")
        if self._activations is None:
            self.p.activations = NULL
        else:
            self.p.activations = self._activations.ptr

    @property
    def statistics(self):
        """Per-tensor statistics (dict of name to floats, laid out by :attr:`stats_schema`), or None."""
        return LlamaModelQuantizeParams._as_dict(self._statistics)

    @statistics.setter
    def statistics(self, value):
        self._statistics = self._entries(value, "statistics")
        if self._statistics is None:
            self.p.statistics = NULL
        else:
            self.p.statistics = self._statistics.ptr

    @property
    def stats_schema(self):
        """Names of the columns of each :attr:`statistics` entry, or None."""
        return None if self._schema is None else [b.decode("utf-8") for b in self._schema]

    @stats_schema.setter
    def stats_schema(self, value):
        if value is None:
            free(self._schema_ptrs)
            self._schema_ptrs = NULL
            self._schema = None
            self.p.stats_schema = NULL
            return
        cdef list names = [str(v).encode("utf-8") for v in value]
        cdef const char ** ptrs = <const char **>calloc(len(names) + 1, sizeof(const char *))
        if ptrs is NULL:
            raise MemoryError("cannot allocate stats_schema")
        cdef size_t i
        for i in range(len(names)):
            ptrs[i] = <bytes>names[i]
        free(self._schema_ptrs)
        self._schema_ptrs = ptrs
        self._schema = names
        self.p.stats_schema = ptrs

    def load_imatrix(self, path):
        """Load ``llama-imatrix`` output (GGUF or legacy) into :attr:`imatrix`, :attr:`activations`,
        :attr:`statistics` and :attr:`stats_schema`, and record the file's ``quantize.imatrix.*``
        keys in :attr:`kv_overrides`, as ``llama-quantize`` does. Returns the
        :class:`~cyllama.llama.imatrix.Imatrix`.
        """
        import os
        from .imatrix import load_imatrix
        im = load_imatrix(path)

        def name(p):
            return os.path.basename(os.fspath(p)).encode("utf-8")[:127].decode("utf-8", "ignore")

        meta = {"quantize.imatrix.file": name(path)}
        if im.datasets:
            meta["quantize.imatrix.dataset"] = name(im.datasets[0])
        meta["quantize.imatrix.entries_count"] = len(im.values)
        if im.chunk_count > 0:
            meta["quantize.imatrix.chunks_count"] = im.chunk_count
        kept = {k: v for k, v in (self.kv_overrides or {}).items() if not k.startswith("quantize.imatrix.")}
        self.kv_overrides = {**kept, **meta}
        self.imatrix = im.values
        self.activations = im.activations or None
        if im.statistics:
            self.statistics = im.statistics
            self.stats_schema = im.stats_schema
        else:
            self.statistics = None
            self.stats_schema = None
        return im

    @property
    def target_bpw(self) -> float:
        """Target bits per weight for an automatic per-tensor type mix; -1 disables. Requires :attr:`imatrix`."""
        return self.p.target_bpw

    @target_bpw.setter
    def target_bpw(self, float value):
        self.p.target_bpw = value

    @property
    def target_size(self) -> int:
        """Target file size in bytes, instead of :attr:`target_bpw`; -1 disables. Requires :attr:`imatrix`."""
        return self.p.target_size

    @target_size.setter
    def target_size(self, int64_t value):
        self.p.target_size = value

    @property
    def kv_overrides(self):
        """Metadata written to the output: dict of key to bool, int, float or str, or None.

        Keys and string values are limited to 127 bytes. Upstream writes ints as uint32.
        """
        return None if self._kv_overrides is None else dict(self._kv_overrides.values)

    @kv_overrides.setter
    def kv_overrides(self, value):
        self._kv_overrides = None if value is None else _KvOverrides(value)
        if self._kv_overrides is None:
            self.p.kv_overrides = NULL
        else:
            self.p.kv_overrides = self._kv_overrides.ptr

    @property
    def tt_overrides(self) -> None:
        """pointer to tensor overrides"""

    @property
    def max_buf_size(self) -> int:
        """max bytes of tensor rows kept in memory at once, 0 = default (8 GiB)"""
        return self.p.max_buf_size

    @max_buf_size.setter
    def max_buf_size(self, value: int):
        self.p.max_buf_size = value

    @property
    def abort_callback(self):
        """Callable polled between tensors; returning True stops :func:`model_quantize`. None disables it."""
        return self._abort_callback

    @abort_callback.setter
    def abort_callback(self, value):
        if value is not None and not callable(value):
            raise TypeError(f"abort_callback must be callable or None, got {type(value).__name__}")
        # model_quantize installs the C trampoline; the struct never holds this object
        self._abort_callback = value


cdef class LlamaLogitBias:
    cdef llama.llama_logit_bias p

    @property
    def token(self) -> int:
        """token token"""
        return self.p.token

    @token.setter
    def token(self, int value):
        self.p.token = value

    @property
    def bias(self) -> float:
        """bias"""
        return self.p.bias

    @bias.setter
    def bias(self, float value):
        self.p.bias = value


cdef class LlamaSamplerChainParams:
    cdef llama.llama_sampler_chain_params p

    def __init__(self):
        self.p = llama.llama_sampler_chain_default_params()

    @staticmethod
    cdef LlamaSamplerChainParams from_instance(llama.llama_sampler_chain_params params):
        cdef LlamaSamplerChainParams wrapper = LlamaSamplerChainParams.__new__(LlamaSamplerChainParams)
        wrapper.p = params
        return wrapper

    @property
    def no_perf(self) -> bool:
        """whether to measure performance timings."""
        return self.p.no_perf

    @no_perf.setter
    def no_perf(self, value: bool):
        self.p.no_perf = value


cdef class LlamaChatMessage:
    """cython wrapper for llama.llama_chat_message

    members role and content are const char *
    """
    cdef llama.llama_chat_message p
    cdef bytes _role_bytes
    cdef bytes _content_bytes

    def __init__(self, str role, str content):
        self._role_bytes = role.encode('utf-8')
        self._content_bytes = content.encode('utf-8')
        self.p.role = <const char *>self._role_bytes
        self.p.content = <const char *>self._content_bytes

    @staticmethod
    cdef LlamaChatMessage from_instance(llama.llama_chat_message msg):
        cdef LlamaChatMessage wrapper = LlamaChatMessage.__new__(LlamaChatMessage)
        wrapper.p = msg
        # Store copies of the strings to ensure proper lifetime management
        if msg.role is not NULL:
            wrapper._role_bytes = msg.role
        else:
            wrapper._role_bytes = b""
        if msg.content is not NULL:
            wrapper._content_bytes = msg.content  
        else:
            wrapper._content_bytes = b""
        return wrapper

    cdef llama.llama_chat_message copy(self):
        return self.p

    @property
    def role(self) -> str:
        """chat role"""
        return self.p.role.decode()

    @property
    def content(self) -> str:
        """chat content"""
        return self.p.content.decode()


cdef class LlamaVocab:
    """cython wrapper for llama.llama_vocab.

    The vocab is always borrowed from a parent llama_model and freed via
    llama_model_free; this wrapper never owns the pointer.
    """
    cdef llama.llama_vocab * ptr
    cdef bint owner
    cdef object _model  # the LlamaModel that owns ptr

    cdef int _check_open(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("LlamaVocab is not initialized")
        # the vocab is freed with its model
        if self._model is not None and (<LlamaModel>self._model).ptr is NULL:
            raise RuntimeError("LlamaModel is closed")
        return 0

    cdef object _pin(self):
        # Pin the model for a GIL-released call so LlamaModel.close() raises; pair with _unpin().
        if self._model is not None:
            (<LlamaModel>self._model)._n_inflight += 1
        return self._model

    cdef void _unpin(self, object model):
        if model is not None:
            (<LlamaModel>model)._n_inflight -= 1

    cdef int _check_token(self, long long token) except -1:
        # llama.cpp indexes token tables with .at(); an out-of-range id throws
        # std::out_of_range, which terminates the process across the C ABI.
        cdef int32_t n = llama.llama_vocab_n_tokens(self.ptr)
        if token < 0 or token >= n:
            raise IndexError(f"token id {token} is outside the vocabulary [0, {n})")
        return 0

    def __cinit__(self):
        self.ptr = NULL
        self.owner = False
        self._model = None

    @staticmethod
    cdef LlamaVocab from_ptr(llama.llama_vocab *ptr, bint owner=False):
        cdef LlamaVocab wrapper = LlamaVocab.__new__(LlamaVocab)
        wrapper.ptr = ptr
        wrapper.owner = owner
        return wrapper

    @property
    def vocab_type(self) -> llama_vocab_type:
        self._check_open()
        return int(llama.llama_get_vocab_type(self.ptr))

    @property
    def n_vocab(self) -> int:
        self._check_open()
        return llama.llama_vocab_n_tokens(self.ptr)

    def get_text(self, long long token) -> str:
        self._check_open()
        self._check_token(token)
        return llama.llama_vocab_get_text(self.ptr, <llama.llama_token>token).decode("utf-8")

    def get_score(self, long long token) -> float:
        self._check_open()
        self._check_token(token)
        return llama.llama_vocab_get_score(self.ptr, <llama.llama_token>token)

    def get_attr(self, long long token) -> llama.llama_token_attr:
        self._check_open()
        self._check_token(token)
        return llama.llama_vocab_get_attr(self.ptr, <llama.llama_token>token)

    def is_eog(self, llama.llama_token token) -> bool:
        """Check if the token is supposed to end generation (end-of-generation, eg. EOS, EOT, etc.)"""
        self._check_open()
        return llama.llama_vocab_is_eog(self.ptr, token)

    def is_control(self, long long token) -> bool:
        """Identify if Token Id is a control token or a render-able token"""
        self._check_open()
        self._check_token(token)
        return llama.llama_vocab_is_control(self.ptr, <llama.llama_token>token)

    # Special tokens

    def token_bos(self) -> int:
        """beginning-of-sentence"""
        self._check_open()
        return llama.llama_vocab_bos(self.ptr)

    def token_eos(self) -> int:
        """end-of-sentence"""
        self._check_open()
        return llama.llama_vocab_eos(self.ptr)

    def token_eot(self) -> int:
        """end-of-turn"""
        self._check_open()
        return llama.llama_vocab_eot(self.ptr)

    def token_sep(self) -> int:
        """sentence separator"""
        self._check_open()
        return llama.llama_vocab_sep(self.ptr)

    def token_mask(self) -> int:
        """mask"""
        self._check_open()
        return llama.llama_vocab_mask(self.ptr)

    def token_nl(self) -> int:
        """next-line"""
        self._check_open()
        return llama.llama_vocab_nl(self.ptr)

    def token_pad(self) -> int:
        """padding"""
        self._check_open()
        return llama.llama_vocab_pad(self.ptr)

    def get_add_bos(self) -> bool:
        """add beginning-of-sentence token"""
        self._check_open()
        return llama.llama_vocab_get_add_bos(self.ptr)

    def get_add_eos(self) -> bool:
        """add end-of-sentence token"""
        self._check_open()
        return llama.llama_vocab_get_add_eos(self.ptr)

    def get_add_sep(self) -> bool:
        """add separator token"""
        self._check_open()
        return llama.llama_vocab_get_add_sep(self.ptr)

    def get_suppress_tokens(self) -> list[int]:
        """Tokens the model declares should never be sampled.

        Read from the ``tokenizer.ggml.suppress_tokens`` gguf key; returns an
        empty list for models that don't declare any. Feed these to
        :meth:`LlamaSampler.add_logit_bias` with a large negative bias to
        honour them.
        """
        self._check_open()
        cdef int32_t n_suppress = 0
        cdef const llama.llama_token * toks = llama.llama_vocab_get_suppress_tokens(
            self.ptr, &n_suppress)
        if toks is NULL or n_suppress <= 0:
            return []
        return [toks[i] for i in range(n_suppress)]

    # infill tokens

    def fim_prefix(self) -> int:
        self._check_open()
        return llama.llama_vocab_fim_pre(self.ptr)

    def fim_middle(self) -> int:
        self._check_open()
        return llama.llama_vocab_fim_mid(self.ptr)

    def fim_suffix(self) -> int:
        self._check_open()
        return llama.llama_vocab_fim_suf(self.ptr)

    def fim_pad(self) -> int:
        self._check_open()
        return llama.llama_vocab_fim_pad(self.ptr)

    def fim_rep(self) -> int:
        self._check_open()
        return llama.llama_vocab_fim_rep(self.ptr)

    def fim_sep(self) -> int:
        self._check_open()
        return llama.llama_vocab_fim_sep(self.ptr)

    # Tokenization

    def tokenize(self, text: str, add_special: bool, parse_special: bool) -> list[int]:
        """Convert the provided text into tokens.

        text: string to be converted into token.
        add_special: Allow to add BOS and EOS tokens if model is configured to do so.
        parse_special: Allow tokenizing special and/or control tokens which otherwise
                       are not exposed and treated as plaintext. Does not insert a leading space.
        Returns the number of tokens on success, no more than n_tokens_max
        Returns a negative number on failure - the number of tokens that would have been returned
        """
        self._check_open()
        # Pre-allocate with reasonable maximum (most texts are much shorter than vocab size)
        cdef int max_tokens = min(self.n_vocab, len(text) * 2 + 100)  # Conservative estimate
        cdef llama.llama_token * tokens = <llama.llama_token *>malloc(sizeof(llama.llama_token) * max_tokens)
        if tokens is NULL:
            raise MemoryError("Failed to allocate token buffer")
        cdef bytes text_bytes = text.encode()
        cdef int text_len = len(text_bytes)
        cdef const char* text_ptr = <const char*>text_bytes
        cdef int n_tokens
        cdef int i
        cdef const llama.llama_vocab * vocab_ptr = self.ptr
        cdef bint add_special_c = add_special
        cdef bint parse_special_c = parse_special

        cdef list[int] _tokens
        cdef int needed
        cdef llama.llama_token * grown
        cdef object pinned = self._pin()
        try:
            with nogil:
                n_tokens = llama.llama_tokenize(
                    vocab_ptr, text_ptr, text_len, tokens, max_tokens,
                    add_special_c, parse_special_c
                )

            # The C ABI returns -needed when the buffer is too small; retry once
            # with the size it asked for.
            if n_tokens < 0:
                needed = -n_tokens
                grown = <llama.llama_token *>realloc(
                    tokens, sizeof(llama.llama_token) * needed
                )
                if grown is NULL:
                    raise MemoryError("Failed to grow token buffer")
                tokens = grown
                max_tokens = needed
                with nogil:
                    n_tokens = llama.llama_tokenize(
                        vocab_ptr, text_ptr, text_len, tokens, max_tokens,
                        add_special_c, parse_special_c
                    )
                if n_tokens < 0:
                    raise RuntimeError(
                        f'Failed to tokenize after retry: text="{text}" n_tokens={n_tokens}'
                    )

            # Get token list from memory pool for better performance
            _tokens = _global_token_pool.get_token_list(n_tokens)

            # Optimized token copying loop - direct assignment instead of append
            for i in range(n_tokens):
                _tokens[i] = tokens[i]
        finally:
            self._unpin(pinned)
            free(tokens)
        return _tokens

    def token_to_piece(self, token: int, lstrip: int = 0, special: bool = False) -> str:
        """Token Id -> Piece.

        special: If true, special tokens are rendered in the output.
        Uses the vocabulary in the provided context.
        Does not write null terminator to the buffer.
        User can skip up to 'lstrip' leading spaces before copying
        (useful when encoding/decoding multiple tokens with 'add_space_prefix')

        A token may hold part of a multi-byte UTF-8 character, which decodes
        to U+FFFD here. Streaming callers should use
        ``cyllama.llama.token_decoder.TokenDecoder``.
        """
        return self.token_to_bytes(token, lstrip, special).decode("utf-8", errors="replace")

    def token_to_bytes(self, token: int, lstrip: int = 0, special: bool = False) -> bytes:
        """Token Id -> raw piece bytes, as ``token_to_piece`` without decoding."""
        self._check_open()
        self._check_token(token)
        cdef char stackbuf[128]
        cdef int32_t length = llama.llama_token_to_piece(
            self.ptr, token, stackbuf, 128, lstrip, special
        )
        if length >= 0:
            return stackbuf[:length]

        # The C ABI returns -needed when the buffer is too small; retry on heap.
        cdef int32_t needed = -length
        cdef char * heapbuf = <char *>malloc(<size_t>needed)
        if heapbuf is NULL:
            raise MemoryError("Failed to allocate token-piece buffer")
        cdef bytes payload
        try:
            length = llama.llama_token_to_piece(
                self.ptr, token, heapbuf, needed, lstrip, special
            )
            if length < 0:
                raise ValueError(
                    f"Failed to convert token {token} to piece after retry"
                )
            payload = heapbuf[:length]
        finally:
            free(heapbuf)
        return payload

    def detokenize(self, tokens: list[int], text_len_max: int = 1024, remove_special: bool = False, unparse_special: bool = False) -> str:
        """Convert the provided tokens into text (inverse of llama_tokenize()).

        @param text The char pointer must be large enough to hold the resulting text.
        @param remove_special Allow to remove BOS and EOS tokens if model is configured to do so.
        @param unparse_special If true, special tokens are rendered in the output.

        @return Returns the number of chars/bytes on success, no more than text_len_max.
        @return Returns a negative number on failure - the number of chars/bytes that would have been returned.
        """
        self._check_open()
        cdef str result = ""
        cdef char * buf = <char *>malloc(sizeof(char) * text_len_max)
        if buf is NULL:
            raise MemoryError("Failed to allocate detokenize buffer")
        cdef std_vector[int] vec
        cdef const llama.llama_vocab * vocab_ptr
        cdef const llama.llama_token * tokens_ptr
        cdef int32_t n_tokens_in
        cdef int32_t text_len_max_c
        cdef bint remove_special_c
        cdef bint unparse_special_c
        cdef int32_t res
        cdef int32_t needed
        cdef char * grown
        cdef object pinned = self._pin()

        try:
            for i in tokens:
                self._check_token(i)
                vec.push_back(i)

            vocab_ptr = self.ptr
            tokens_ptr = <const llama.llama_token *>vec.data()
            n_tokens_in = <int32_t>vec.size()
            text_len_max_c = text_len_max
            remove_special_c = remove_special
            unparse_special_c = unparse_special
            with nogil:
                res = llama.llama_detokenize(
                    vocab_ptr,
                    tokens_ptr,
                    n_tokens_in,
                    buf,
                    text_len_max_c,
                    remove_special_c,
                    unparse_special_c)

            # The C ABI returns -needed when the buffer is too small; retry once.
            if res < 0:
                needed = -res
                grown = <char *>realloc(buf, sizeof(char) * needed)
                if grown is NULL:
                    raise MemoryError("Failed to grow detokenize buffer")
                buf = grown
                text_len_max_c = needed
                with nogil:
                    res = llama.llama_detokenize(
                        vocab_ptr,
                        tokens_ptr,
                        n_tokens_in,
                        buf,
                        text_len_max_c,
                        remove_special_c,
                        unparse_special_c)
                if res < 0:
                    raise RuntimeError(
                        f'Failed to detokenize after retry: rc={res} n_tokens={vec.size()}'
                    )
            result = buf[:res].decode("utf-8", errors="replace")
        finally:
            self._unpin(pinned)
            free(buf)
        # Not stripped: leading whitespace and newlines are part of the text.
        return result


cdef class _GgufFileHandle:
    """C ``FILE*`` over a dup of a caller's fd, positioned at a GGUF offset.

    llama.cpp borrows the ``FILE*`` only for the duration of the load call.
    ``close()`` releases it and restores the fd's OS offset, which the dup
    shares. The raw offset is restored, not ``fileobj.seek()``: a buffered
    reader may satisfy that seek from its buffer without an ``lseek``.
    """
    cdef FILE * fp
    cdef int fd
    cdef object saved

    def __cinit__(self):
        self.fp = NULL
        self.fd = -1
        self.saved = None

    def __init__(self, fileobj, offset, str kind, bint check_header=True):
        from cyllama.utils.validation import check_gguf_header

        if isinstance(fileobj, io.TextIOBase):
            raise TypeError(f"{kind} file must be opened in binary mode")
        if isinstance(fileobj, int):
            fd = fileobj
        else:
            fd = fileobj.fileno()
            flush = getattr(fileobj, "flush", None)
            if flush is not None:
                flush()

        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{kind} fd {fd} is not a regular file")

        saved = os.lseek(fd, 0, os.SEEK_CUR)
        if offset is None:
            offset = saved if isinstance(fileobj, int) else fileobj.tell()
        if not 0 <= offset < st.st_size:
            raise ValueError(f"{kind} offset {offset} is outside fd {fd} (size {st.st_size})")

        self.fd = fd
        self.saved = saved
        try:
            if check_header:
                os.lseek(fd, offset, os.SEEK_SET)
                check_gguf_header(os.read(fd, 24), f"{kind} fd {fd} at offset {offset}")
            os.lseek(fd, offset, os.SEEK_SET)

            dup_fd = os.dup(fd)
            self.fp = fdopen(dup_fd, "rb")
            if self.fp is NULL:
                os.close(dup_fd)
                raise OSError(f"fdopen failed for {kind} fd {fd}")
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.fp is not NULL:
            fclose(self.fp)
            self.fp = NULL
        if self.saved is not None:
            saved, self.saved = self.saved, None
            os.lseek(self.fd, saved, os.SEEK_SET)

    def __dealloc__(self):
        if self.fp is not NULL:
            fclose(self.fp)
            self.fp = NULL


cdef void _set_tensor_data_trampoline(ggml.ggml_tensor * tensor, void * user_data) noexcept with gil:
    # Errors cannot cross the C boundary: keep the first one, skip later tensors,
    # and let LlamaModel.from_user free the model and re-raise it.
    cdef list state = <list>user_data
    cdef GgmlTensor view
    if state[1] is not None:
        return
    view = GgmlTensor.from_ptr(tensor)
    try:
        state[0](view)
    except BaseException as e:
        state[1] = e
    finally:
        view.ptr = NULL


cdef class LlamaModel:
    """cython wrapper for llama.llama_model."""
    cdef llama.llama_model * ptr
    cdef public LlamaModelParams params
    cdef public str path_model
    cdef public bint verbose
    cdef bint owner

    # Cached property values for performance optimization
    cdef int _cached_n_embd
    cdef int _cached_n_embd_inp
    cdef int _cached_n_layer
    cdef int _cached_n_head
    cdef int _cached_n_head_kv
    cdef int _cached_n_ctx_train
    cdef uint64_t _cached_n_params
    cdef uint64_t _cached_size
    cdef bint _cache_initialized
    cdef object _contexts  # WeakSet of live LlamaContexts on this model
    # GIL-released calls in flight that read ptr (context/mtmd init, mtmd ops); close() refuses while > 0
    cdef public int _n_inflight  # public so tests can simulate an in-flight call

    cdef int _check_open(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("LlamaModel is closed")
        return 0

    def __cinit__(self):
        self.ptr = NULL
        self.owner = True
        self._contexts = weakref.WeakSet()
        self._n_inflight = 0
        self._cache_initialized = False
        # Initialize cached values to -1/0 to indicate they need to be computed
        self._cached_n_embd = -1
        self._cached_n_embd_inp = -1
        self._cached_n_layer = -1
        self._cached_n_head = -1
        self._cached_n_head_kv = -1
        self._cached_n_ctx_train = -1
        self._cached_n_params = 0
        self._cached_size = 0

    def __init__(self, path_model: str, params: Optional[LlamaModelParams] = None, verbose: bool = True):
        from cyllama.utils.validation import validate_gguf_file

        self.path_model = path_model
        self.params = params if params else LlamaModelParams()
        self.verbose = verbose

        # Surface clear, typed errors *before* handing the path to llama.cpp.
        # This validates not just the magic but also the GGUF version and the
        # tensor/kv counts, so a truncated or corrupt header is rejected here
        # rather than crashing inside the C++ GGUF parser.
        validate_gguf_file(path_model, kind="GGUF model")

        # Without the GIL: a load takes seconds and stalled every other Python thread.
        cdef bytes c_path_bytes = self.path_model.encode("utf-8")
        cdef const char * c_path = c_path_bytes
        cdef llama.llama_model_params c_mparams = self.params.p
        cdef llama.llama_model * loaded
        with nogil:
            loaded = llama.llama_model_load_from_file(c_path, c_mparams)
        self.ptr = loaded

        if self.ptr is NULL:
            raise ValueError(
                f"Failed to load model from file: {path_model}. "
                "The file passed format checks but llama.cpp could not load it. "
                "Possible causes: unsupported GGUF version or quantization, "
                "insufficient memory, an aborted progress callback, or a corrupt "
                "tensor section. Run with verbose=True to see detailed errors "
                "from llama.cpp."
            )

        # Initialize property cache after model is loaded
        self._initialize_cache()

    def __dealloc__(self):
        if self.ptr is not NULL and self.owner is True:
            llama.llama_model_free(self.ptr)
            self.ptr = NULL

    def close(self):
        """Release the underlying model immediately. Idempotent.

        Contexts created on this model are closed first: freeing a
        llama_context reads its model.
        """
        if self.ptr is not NULL and self.owner is True:
            if self._n_inflight:
                raise RuntimeError(
                    "LlamaModel is in use by a native call on another thread "
                    "(context creation, decode, tokenize, save or mtmd); close it after that call returns")
            for ctx in list(self._contexts):
                (<LlamaContext>ctx).close()
            llama.llama_model_free(self.ptr)
            self.ptr = NULL

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @staticmethod
    def from_fileobj(fileobj, offset: Optional[int] = None,
                     params: Optional[LlamaModelParams] = None,
                     verbose: bool = True) -> LlamaModel:
        """Load a model from an open binary file or fd.

        The GGUF may be embedded in a larger file. The caller's file
        position is unchanged on return.

        Args:
            fileobj: Binary file object with ``fileno()``, or an int fd.
            offset: Byte offset of the GGUF. Defaults to the current position.
            params: Model parameters.
            verbose: Stored on the model, as for the path constructor.

        Returns:
            LlamaModel: The loaded model.

        Raises:
            TypeError: If ``fileobj`` is a text-mode file.
            ValueError: If the fd is not a regular file, the offset is out of
                range, the GGUF header is invalid, or llama.cpp fails to load.
        """
        cdef LlamaModel model = LlamaModel.__new__(LlamaModel)
        cdef _GgufFileHandle fh = _GgufFileHandle(fileobj, offset, "GGUF model")
        name = getattr(fileobj, "name", None)
        model.path_model = name if isinstance(name, str) else None
        model.params = params if params else LlamaModelParams()
        model.verbose = verbose
        cdef FILE * c_fp = fh.fp
        cdef llama.llama_model_params c_mparams = model.params.p
        cdef llama.llama_model * loaded = NULL
        try:
            with nogil:
                loaded = llama.llama_model_load_from_file_ptr(c_fp, c_mparams)
            model.ptr = loaded
        finally:
            fh.close()
        if model.ptr is NULL:
            raise ValueError(
                "Failed to load model from file object. The header passed "
                "format checks but llama.cpp could not load it. With mmap, the "
                "GGUF data section must sit at a 32-byte aligned file offset. "
                "Run with verbose=True to see detailed errors from llama.cpp."
            )
        model._initialize_cache()
        return model

    @staticmethod
    def from_user(GGUFContext metadata not None, set_tensor_data not None,
                  params: Optional[LlamaModelParams] = None, verbose: bool = True) -> LlamaModel:
        """Build a model from GGUF metadata, with tensor data supplied by a callback.

        llama.cpp creates the architecture's tensors (F32 unless ``metadata``
        lists a tensor of the same name with another type) and calls
        ``set_tensor_data(tensor)`` once per tensor with a :class:`GgmlTensor`
        view, valid only during that call. Useful for synthetic test models.

        Raises:
            ValueError: llama.cpp rejected the metadata.
            Exception: the first exception raised by ``set_tensor_data``.
        """
        if not callable(set_tensor_data):
            raise TypeError("set_tensor_data must be callable")
        if metadata.ptr is NULL:
            raise ValueError("GGUF context has been freed or is invalid (NULL pointer)")
        cdef LlamaModel model = LlamaModel.__new__(LlamaModel)
        model.path_model = None
        model.params = params if params else LlamaModelParams()
        model.verbose = verbose
        state = [set_tensor_data, None]  # [callback, first exception]
        model.ptr = llama.llama_model_init_from_user(
            metadata.ptr, _set_tensor_data_trampoline, <void *>state, model.params.p)
        if state[1] is not None:
            model.close()
            raise state[1]
        if model.ptr is NULL:
            raise ValueError(
                "llama_model_init_from_user failed; run with a log callback "
                "to see llama.cpp's reason (often a missing metadata key)")
        model._initialize_cache()
        return model

    @staticmethod
    cdef LlamaModel from_ptr(llama.llama_model *ptr, bint owner=False):
        cdef LlamaModel wrapper = LlamaModel.__new__(LlamaModel)
        wrapper.ptr = ptr
        wrapper.owner = owner
        if ptr is not NULL:
            wrapper._initialize_cache()
        return wrapper

    cdef void _initialize_cache(self):
        """Initialize cached property values for performance optimization."""
        if self.ptr is not NULL and not self._cache_initialized:
            self._cached_n_embd = llama.llama_model_n_embd(self.ptr)
            self._cached_n_embd_inp = llama.llama_model_n_embd_inp(self.ptr)
            self._cached_n_layer = llama.llama_model_n_layer(self.ptr)
            # the head counts are per-layer; upstream aborts on a model with no layers (vocab_only)
            self._cached_n_head = llama.llama_model_n_head(self.ptr) if self._cached_n_layer > 0 else 0
            self._cached_n_head_kv = llama.llama_model_n_head_kv(self.ptr) if self._cached_n_layer > 0 else 0
            self._cached_n_ctx_train = llama.llama_model_n_ctx_train(self.ptr)
            self._cached_n_params = llama.llama_model_n_params(self.ptr)
            self._cached_size = llama.llama_model_size(self.ptr)
            self._cache_initialized = True

    @property
    def rope_type(self) -> llama_rope_type:
        self._check_open()
        return int(llama.llama_get_model_rope_type(self.ptr))

    @property
    def n_ctx_train(self) -> int:
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_ctx_train
        return llama.llama_model_n_ctx_train(self.ptr)

    @property
    def n_embd(self) -> int:
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_embd
        return llama.llama_model_n_embd(self.ptr)

    @property
    def n_embd_inp(self) -> int:
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_embd_inp
        return llama.llama_model_n_embd_inp(self.ptr)

    @property
    def n_layer(self) -> int:
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_layer
        return llama.llama_model_n_layer(self.ptr)

    @property
    def dflash_variant(self) -> int:
        """DFlash head of a draft model (``LLAMA_DFLASH_VARIANT_*``); ``LLAMA_DFLASH_VARIANT_NONE`` otherwise."""
        self._check_open()
        return llama.llama_model_dflash_variant(self.ptr)

    @property
    def n_layer_nextn(self) -> int:
        """Number of nextn (multi-token-prediction) layers in the model."""
        self._check_open()
        return llama.llama_model_n_layer_nextn(self.ptr)

    @property
    def n_layer_swa(self) -> int:
        """Number of layers that use sliding-window attention."""
        self._check_open()
        return llama.llama_model_n_layer_swa(self.ptr)

    @property
    def n_embd_nextn(self) -> int:
        """Row width of the NextN/MTP hidden state; :attr:`n_embd_out` unless the model sets it."""
        self._check_open()
        return llama.llama_model_n_embd_nextn(self.ptr)

    @property
    def n_head(self) -> int:
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_head
        return llama.llama_model_n_head(self.ptr)

    @property
    def n_head_kv(self) -> int:
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_head_kv
        return llama.llama_model_n_head_kv(self.ptr)

    @property
    def n_embd_out(self) -> int:
        """Output embedding dimension.

        Differs from :attr:`n_embd` for models whose output projection is
        not square with the residual stream.
        """
        self._check_open()
        return llama.llama_model_n_embd_out(self.ptr)

    @property
    def n_swa(self) -> int:
        """Sliding-window attention span, or 0 when the model uses full attention.

        Models with SWA (Gemma 3, gpt-oss, Ministral, ...) only keep this
        many positions of KV per SWA layer, so the KV cache is far smaller
        than ``n_ctx`` would suggest.
        """
        self._check_open()
        return llama.llama_model_n_swa(self.ptr)

    @property
    def n_cls_out(self) -> int:
        """Number of classifier outputs.

        Only meaningful for classifier/reranker models; upstream leaves this
        undefined for generative models, where it reads as 1.
        """
        self._check_open()
        return llama.llama_model_n_cls_out(self.ptr)

    def cls_label(self, uint32_t i) -> Optional[str]:
        """Label of classifier output ``i``, or ``None`` if the model has no labels.

        Valid for ``i < n_cls_out``.
        """
        self._check_open()
        if i >= llama.llama_model_n_cls_out(self.ptr):
            raise IndexError(f"classifier output index {i} out of range")
        cdef const char * label = llama.llama_model_cls_label(self.ptr, i)
        if label is NULL:
            return None
        return label.decode("utf-8")

    @property
    def rope_freq_scale_train(self) -> float:
        """Get the model's RoPE frequency scaling factor"""
        self._check_open()
        return llama.llama_model_rope_freq_scale_train(self.ptr)

    @property
    def desc(self) -> str:
        """Get a string describing the model type"""
        self._check_open()
        cdef char buf[1024]
        llama.llama_model_desc(self.ptr, buf, 1024)
        return buf.decode("utf-8")

    @property
    def size(self) -> int:
        """Returns the total size of all the tensors in the model in bytes"""
        self._check_open()
        if self._cache_initialized:
            return self._cached_size
        return <uint64_t>llama.llama_model_size(self.ptr)

    @property
    def n_params(self) -> int:
        """Returns the total number of parameters in the model"""
        self._check_open()
        if self._cache_initialized:
            return self._cached_n_params
        return <uint64_t>llama.llama_model_n_params(self.ptr)

    @property
    def ftype(self) -> int:
        """Model file type (quantization) as a llama_ftype enum value."""
        self._check_open()
        return <int>llama.llama_model_ftype(self.ptr)

    @property
    def ftype_name(self) -> str:
        """Model file type (quantization) as a string, e.g. 'Q8_0'."""
        self._check_open()
        cdef const char* name = llama.llama_ftype_name(
            llama.llama_model_ftype(self.ptr))
        if name is NULL:
            return ""
        return name.decode("utf-8")

    # def get_tensor(self, name: str) -> GgmlTensor:
    #     """Get a llama model tensor"""
    #     cdef llama.ggml_tensor * tensor = llama.llama_get_model_tensor(
    #         self.ptr, name.encode("utf-8"))
    #     return GgmlTensor.from_ptr(tensor)

    # vocab

    def get_vocab(self) -> LlamaVocab:
        self._check_open()
        cdef llama.llama_vocab * vocab = <llama.llama_vocab *>llama.llama_model_get_vocab(self.ptr)
        cdef LlamaVocab wrapper = LlamaVocab.from_ptr(vocab)
        wrapper._model = self
        return wrapper

    # sampling



    # lora

    def lora_adapter_init(self, str path_lora) -> LlamaAdapterLora:
        """Load a LoRA adapter from file.

        The loaded adapter will be associated to the given model, and will be freed when the model is deleted.

        Args:
            path_lora: Path to the LoRA adapter file.

        Returns:
            LlamaAdapterLora: The loaded LoRA adapter.

        Raises:
            FileNotFoundError: If the LoRA adapter file does not exist.
            ValueError: If loading the LoRA adapter fails.
        """
        self._check_open()
        if not os.path.exists(path_lora):
            raise FileNotFoundError(f"LoRA adapter file not found: {path_lora}")

        cdef llama.llama_adapter_lora * ptr = llama.llama_adapter_lora_init(
            self.ptr, path_lora.encode())
        if ptr is NULL:
            raise ValueError(f"Failed to load LoRA adapter from: {path_lora}")
        # Pass self so the adapter keeps this model alive: the model's
        # destructor deletes every adapter registered to it.
        return LlamaAdapterLora.from_ptr(ptr, False, self)

    def lora_adapter_init_from_fileobj(self, fileobj, offset: Optional[int] = None) -> LlamaAdapterLora:
        """Load a LoRA adapter from an open binary file or fd.

        Ownership is as for :meth:`lora_adapter_init`. The caller's file
        position is unchanged on return.

        Args:
            fileobj: Binary file object with ``fileno()``, or an int fd.
            offset: Byte offset of the GGUF. Defaults to the current position.

        Returns:
            LlamaAdapterLora: The loaded LoRA adapter.

        Raises:
            TypeError: If ``fileobj`` is a text-mode file.
            ValueError: If the fd is not a regular file, the offset is out of
                range, the GGUF header is invalid, or llama.cpp fails to load.
        """
        self._check_open()
        cdef _GgufFileHandle fh = _GgufFileHandle(fileobj, offset, "LoRA adapter")
        cdef llama.llama_adapter_lora * ptr
        try:
            ptr = llama.llama_adapter_lora_init_from_file_ptr(self.ptr, fh.fp)
        finally:
            fh.close()
        if ptr is NULL:
            raise ValueError("Failed to load LoRA adapter from file object")
        return LlamaAdapterLora.from_ptr(ptr, False, self)
 
    # metadata

    def meta_val_str(self, str key) -> str:
        """Get metadata value as a string by key name.

        Grows the buffer on demand so values longer than the initial
        128 bytes (common for ``tokenizer.ggml.tokens`` etc.) are
        returned in full rather than silently truncated. Raises
        ``ValueError`` if the key is not present in the model.
        """
        self._check_open()
        cdef bytes key_bytes = key.encode("utf-8")
        cdef const char * key_c = key_bytes
        cdef size_t cap = 128
        cdef char * buf = <char *>malloc(cap)
        cdef char * tmp
        cdef int res
        if buf is NULL:
            raise MemoryError("Failed to allocate meta_val_str buffer")
        try:
            res = llama.llama_model_meta_val_str(self.ptr, key_c, buf, cap)
            if res == -1:
                raise ValueError(f"could not get metadata value from {key}")
            if res >= <int>cap:
                cap = res + 1
                tmp = <char *>realloc(buf, cap)
                if tmp is NULL:
                    raise MemoryError("Failed to grow meta_val_str buffer")
                buf = tmp
                res = llama.llama_model_meta_val_str(self.ptr, key_c, buf, cap)
                if res == -1:
                    raise ValueError(f"could not get metadata value from {key}")
            return buf[:res].decode("utf-8", errors="replace")
        finally:
            free(buf)

    def meta_count(self):
        """Get the number of metadata key/value pairs"""
        self._check_open()
        return llama.llama_model_meta_count(self.ptr)

    def meta_arr_str(self, str key):
        """String-array metadata ``key`` as a list, or None if the model has no such array.

        Upstream supports only ``tokenizer.tts_dicts`` and ``tokenizer.tts_dict.*``.
        """
        self._check_open()
        cdef bytes key_bytes = key.encode("utf-8")
        cdef const char * key_c = key_bytes
        cdef int32_t n = llama.llama_model_meta_arr_n(self.ptr, key_c)
        cdef int32_t i
        cdef const char * val
        if n < 0:
            return None
        out = []
        for i in range(n):
            val = llama.llama_model_meta_arr_str(self.ptr, key_c, i)
            out.append(val.decode("utf-8", errors="replace") if val is not NULL else "")
        return out

    def meta_key_by_index(self, int index) -> str:
        """Get metadata key name by index. Grows the buffer on demand."""
        self._check_open()
        cdef size_t cap = 128
        cdef char * buf = <char *>malloc(cap)
        cdef char * tmp
        cdef int res
        if buf is NULL:
            raise MemoryError("Failed to allocate meta_key buffer")
        try:
            res = llama.llama_model_meta_key_by_index(self.ptr, index, buf, cap)
            if res == -1:
                raise IndexError(f"metadata index {index} out of range")
            if res >= <int>cap:
                cap = res + 1
                tmp = <char *>realloc(buf, cap)
                if tmp is NULL:
                    raise MemoryError("Failed to grow meta_key buffer")
                buf = tmp
                res = llama.llama_model_meta_key_by_index(self.ptr, index, buf, cap)
                if res == -1:
                    raise IndexError(f"metadata index {index} out of range")
            return buf[:res].decode("utf-8", errors="replace")
        finally:
            free(buf)

    def meta_val_str_by_index(self, int index) -> str:
        """Get metadata value (as string) by index. Grows the buffer on demand."""
        self._check_open()
        cdef size_t cap = 128
        cdef char * buf = <char *>malloc(cap)
        cdef char * tmp
        cdef int res
        if buf is NULL:
            raise MemoryError("Failed to allocate meta_val buffer")
        try:
            res = llama.llama_model_meta_val_str_by_index(self.ptr, index, buf, cap)
            if res == -1:
                raise IndexError(f"metadata index {index} out of range")
            if res >= <int>cap:
                cap = res + 1
                tmp = <char *>realloc(buf, cap)
                if tmp is NULL:
                    raise MemoryError("Failed to grow meta_val buffer")
                buf = tmp
                res = llama.llama_model_meta_val_str_by_index(self.ptr, index, buf, cap)
                if res == -1:
                    raise IndexError(f"metadata index {index} out of range")
            return buf[:res].decode("utf-8", errors="replace")
        finally:
            free(buf)

    # encode / decode

    def has_encoder(self) -> bool:
        """Returns true if the model contains an encoder that requires llama_encode() call"""
        self._check_open()
        return llama.llama_model_has_encoder(self.ptr)

    def has_decoder(self) -> bool:
        """Returns true if the model contains a decoder that requires llama_decode() call."""
        self._check_open()
        return llama.llama_model_has_decoder(self.ptr)

    def decoder_start_token(self) -> int:
        """For encoder-decoder models, this function returns id of the token that must be provided
        to the decoder to start generating output sequence. For other models, it returns -1.
        """
        self._check_open()
        return llama.llama_model_decoder_start_token(self.ptr)

    def is_recurrent(self) -> bool:
        """Returns true if the model is recurrent (like Mamba, RWKV, etc.)"""
        self._check_open()
        return llama.llama_model_is_recurrent(self.ptr)

    def is_hybrid(self) -> bool:
        """Returns true if the model is hybrid (like Jamba, Granite, etc.)"""
        self._check_open()
        return llama.llama_model_is_hybrid(self.ptr)

    # chat template

    def chat_apply_template(self, str tmpl, list[LlamaChatMessage] msgs, bint add_assistant_msg) -> str:
        """Apply chat template. Inspired by hf apply_chat_template() on python.

        Both "model" and "custom_template" are optional, but at least one is required. "custom_template" has higher precedence than "model"
        NOTE: This function does not use a jinja parser. It only support a pre-defined list of template. See more: https://github.com/ggerganov/llama.cpp/wiki/Templates-supported-by-llama_chat_apply_template
        @param tmpl A Jinja template to use for this chat. If this is nullptr, the model's default chat template will be used instead.
        @param chat Pointer to a list of multiple llama_chat_message
        @param n_msg Number of llama_chat_message in this chat
        @param add_ass Whether to end the prompt with the token(s) that indicate the start of an assistant message.
        @param buf A buffer to hold the output formatted prompt. The recommended alloc size is 2 * (total number of characters of all messages)
        @param length The size of the allocated buffer
        @return The total number of bytes of the formatted prompt. If is it larger than the size of buffer, you may need to re-alloc it and then re-apply the template.
        """
        cdef std_vector[llama.llama_chat_message] vec
        cdef LlamaChatMessage msg
        vec.reserve(len(msgs))
        for i in range(len(msgs)):
            msg = msgs[i]
            vec.push_back(msg.p)

        # First call to get required buffer size
        cdef const char* tmpl_ptr = NULL
        cdef bytes tmpl_bytes
        if tmpl is not None:
            tmpl_bytes = tmpl.encode()
            tmpl_ptr = tmpl_bytes

        cdef int32_t required_size = llama.llama_chat_apply_template(
            tmpl_ptr,
            vec.data(),
            vec.size(),
            add_assistant_msg,
            NULL,
            0
        )

        if required_size < 0:
            raise RuntimeError("Failed to apply chat template")

        # Allocate buffer and apply template
        cdef char* buf = <char*>malloc(sizeof(char) * (required_size + 1))
        if buf is NULL:
            raise MemoryError("Failed to allocate buffer for chat template")

        cdef int32_t actual_size = llama.llama_chat_apply_template(
            tmpl_ptr,
            vec.data(),
            vec.size(),
            add_assistant_msg,
            buf,
            required_size
        )

        if actual_size < 0:
            free(buf)
            raise RuntimeError("Failed to apply chat template")

        # Ensure null termination
        buf[actual_size] = 0
        cdef str result = buf[:actual_size].decode("utf-8")
        free(buf)
        return result

    def get_default_chat_template(self) -> str:
        """Get the default chat template for the model.

        Return empty string if not present.
        """
        self._check_open()
        cdef const char * res = llama.llama_model_chat_template(self.ptr, NULL)
        if res:
            return res.decode()
        return ""

    def get_default_chat_template_by_name(self, str name) -> str:
        """Get the default chat template for the model by name

        Return empty string if not present.
        """
        self._check_open()
        cdef const char * res = llama.llama_model_chat_template(self.ptr, name.encode())
        if res:
            return res.decode()
        return ""

    # Extra

    def metadata(self) -> dict[str, str]:
        self._check_open()
        metadata: dict[str, str] = {}
        cdef size_t buffer_size = 1024
        cdef int nbytes
        cdef char * tmp
        cdef char * buffer = <char*>calloc(buffer_size, sizeof(char))
        if buffer is NULL:
            raise MemoryError("Failed to allocate metadata buffer")
        assert self.ptr is not NULL
        try:
            for i in range(llama.llama_model_meta_count(self.ptr)):
                nbytes = llama.llama_model_meta_key_by_index(
                    self.ptr, i, buffer, buffer_size
                )
                # nbytes excludes the NUL; nbytes == buffer_size means the value was truncated
                if nbytes >= <int>buffer_size:
                    buffer_size = nbytes + 1
                    tmp = <char*>realloc(buffer, buffer_size * sizeof(char))
                    if tmp is NULL:
                        # realloc returned NULL; original buffer is still valid
                        # and freed by the finally block. Raise rather than orphan.
                        raise MemoryError("Failed to grow metadata buffer")
                    buffer = tmp
                    nbytes = llama.llama_model_meta_key_by_index(
                        self.ptr, i, buffer, buffer_size
                    )
                if nbytes < 0:
                    continue
                key = buffer[:nbytes].decode("utf-8", errors="replace")
                nbytes = llama.llama_model_meta_val_str_by_index(
                    self.ptr, i, buffer, buffer_size
                )
                # nbytes excludes the NUL; nbytes == buffer_size means the value was truncated
                if nbytes >= <int>buffer_size:
                    buffer_size = nbytes + 1
                    tmp = <char*>realloc(buffer, buffer_size * sizeof(char))
                    if tmp is NULL:
                        raise MemoryError("Failed to grow metadata buffer")
                    buffer = tmp
                    nbytes = llama.llama_model_meta_val_str_by_index(
                        self.ptr, i, buffer, buffer_size
                    )
                value = buffer[:nbytes].decode("utf-8", errors="replace") if nbytes >= 0 else ""
                metadata[key] = value
        finally:
            free(buffer)
        return metadata

    @staticmethod
    def default_params() -> LlamaModelParams:
        """Get the default llama_model_params."""
        # return llama.llama_model_default_params()
        return LlamaModelParams()


# no_gc_clear: tp_clear would drop `model` before __dealloc__ frees the context,
# and llama_free reads the model. Keeping the reference orders the frees.
@cython.no_gc_clear
cdef class LlamaContext:
    """Intermediate Python wrapper for a llama.cpp llama_context."""
    cdef llama.llama_context * ptr
    cdef public LlamaModel model
    cdef public LlamaContextParams params
    cdef public bint verbose
    cdef public int n_tokens
    cdef bint owner
    # Cancellation flag polled by a nogil ggml_abort_callback. Plain bint
    # rather than a C11 atomic: aligned word writes are atomic on every
    # CPU we target, and a transient stale read just delays cancellation
    # by one ggml op poll -- not a correctness problem for a one-shot
    # "abort now" signal that is only ever set, never raced against
    # multiple concurrent setters.
    cdef bint _cancel_flag
    # Retain Python references to objects whose lifetime is implicitly
    # tied to native context state. The C side stores raw `void*` /
    # `ggml_threadpool*` pointers into these; if Python collects them
    # the next callback poll dereferences a dangling pointer.
    cdef object _abort_callback
    cdef object _threadpool
    cdef object _threadpool_batch
    # Adapters currently set on this context. The C side keeps only raw
    # pointers, and an adapter is deleted with the model that loaded it,
    # so holding the wrappers here (each of which holds its own model)
    # keeps those pointers valid even for an adapter borrowed from a
    # model other than self.model.
    cdef object _lora_adapters
    # seq_id -> LlamaSampler attached for backend sampling. llama.cpp keeps
    # only the raw chain pointer, so these wrappers must outlive self.ptr.
    cdef object _backend_samplers
    cdef object _ctx_other
    cdef object _dependents  # WeakSet of live contexts whose ctx_other is this one
    # Reused by decode()/encode() for LlamaBatch input; freed before the context.
    cdef llama.llama_batch_ext * _batch_ext
    # Non-blocking guard for the GIL-released calls and close(); readonly so tests can hold it.
    # Shared with ctx_other: both allocate graphs in the same compute buffers.
    cdef readonly object _busy_lock
    cdef LlamaModel _pinned  # model pinned by the call holding _busy_lock
    # LlamaSampler binds to its context by weak reference
    cdef object __weakref__

    cdef int _check_open(self) except -1:
        # LlamaModel.close() closes its contexts too; name the cause
        if self.model is not None and self.model.ptr is NULL:
            raise RuntimeError("LlamaModel is closed")
        # closing ctx_other closes this context too; name the cause
        if self._ctx_other is not None and (<LlamaContext>self._ctx_other).ptr is NULL:
            raise RuntimeError("ctx_other (the source/target context) is closed")
        if self.ptr is NULL:
            raise RuntimeError("LlamaContext is closed")
        return 0

    cdef int _enter(self) except -1:
        # Take the busy lock and pin the model for a GIL-released call; pair with _release().
        if not self._busy_lock.acquire(False):
            raise RuntimeError(
                "LlamaContext is in use by a native call (another thread, or a callback "
                "inside one); llama contexts are not thread-safe, create one per thread")
        try:
            self._check_open()
        except BaseException:
            self._busy_lock.release()
            raise
        self._pinned = self.model
        if self._pinned is not None:
            self._pinned._n_inflight += 1
        return 0

    cdef void _release(self):
        if self._pinned is not None:
            self._pinned._n_inflight -= 1
            self._pinned = None
        self._busy_lock.release()

    cdef int _check_idle(self) except -1:
        # For calls that drop an object a GIL-released call reads, or touch state
        # (KV cache, logits, embeddings, session state) that a running decode writes.
        if self._busy_lock.locked():
            raise RuntimeError("LlamaContext is in use by a native call; retry after it returns")
        return 0

    def __cinit__(self):
        self.ptr = NULL
        self.owner = True
        self.n_tokens = 0
        self._busy_lock = threading.Lock()
        self._backend_samplers = {}
        self._dependents = weakref.WeakSet()
        self._cancel_flag = 0
        self._abort_callback = None
        self._threadpool = None
        self._threadpool_batch = None

    def __init__(self, model: LlamaModel, params: Optional[LlamaContextParams] = None, verbose: bool = True,
                 samplers=None):
        """Create a context for ``model``.

        Args:
            model: The loaded model.
            params: Context parameters.
            verbose: Stored on the context.
            samplers: Optional mapping of seq_id to :class:`LlamaSampler`
                chain for backend sampling [EXPERIMENTAL]. Equivalent to
                :meth:`set_sampler` per entry, but avoids a graph re-reserve.
        """
        if model is None:
            raise ValueError("model cannot be None")
        if not isinstance(model, LlamaModel):
            raise TypeError(f"model must be LlamaModel, got {type(model).__name__}")
        if model.ptr is NULL:
            raise ValueError("model has been freed or is invalid (NULL pointer)")

        self.model = model
        self.params = params if params else LlamaContextParams()
        self.verbose = verbose
        # the C context keeps cparams.ctx_other; hold it even if params changes later
        self._ctx_other = self.params._ctx_other

        # KV cache memory pre-check. llama.cpp's allocator does not always
        # return NULL on OOM -- on some platforms it segfaults inside the
        # backend buffer allocator. We refuse absurd context sizes here so
        # the failure is a clean Python exception, not a process crash.
        #
        # Over-estimate KV cache size using n_embd as an upper bound for
        # n_embd_k_gqa + n_embd_v_gqa, with 2 bytes/element (f16):
        #     2 (k+v) * n_layer * n_ctx * n_embd * 2 bytes  ==  4 * n_layer * n_ctx * n_embd
        # Anything above MAX_KV_BYTES is rejected. The cap is generous --
        # well above any realistic single-host workload but well below the
        # absurd values (TB-PB range) that crash the allocator.
        #
        # Done in Python ints (not cdef) so the multiplication is arbitrary
        # precision and we don't risk silent overflow at the int32/int64
        # boundary -- which is exactly where pathological test inputs land.
        n_ctx_eff = self.params.n_ctx if self.params.n_ctx > 0 else self.model.n_ctx_train
        if n_ctx_eff > 0:
            estimated_kv_bytes = 4 * int(self.model.n_layer) * int(n_ctx_eff) * int(self.model.n_embd)
            MAX_KV_BYTES = 100 * (1 << 40)  # 100 TiB
            if estimated_kv_bytes > MAX_KV_BYTES:
                raise RuntimeError(
                    f"Refusing to create llama_context: requested n_ctx={n_ctx_eff} "
                    f"would need an estimated ~{estimated_kv_bytes >> 30} GiB of KV cache "
                    f"(model n_layer={self.model.n_layer}, n_embd={self.model.n_embd}), "
                    f"which exceeds the {MAX_KV_BYTES >> 40} TiB sanity cap. "
                    "Lower n_ctx or use a smaller model. "
                    "(This check exists because llama.cpp's allocator can segfault "
                    "rather than return NULL on extreme OOM.)"
                )

        cdef llama.llama_context_params cparams = self.params.p
        # params stored ctx_other's pointer when it was set; it may have been closed since
        if self._ctx_other is not None:
            if (<LlamaContext>self._ctx_other).ptr is NULL:
                raise ValueError("params.ctx_other has been closed")
            cparams.ctx_other = (<LlamaContext>self._ctx_other).ptr
        cdef llama.llama_sampler_seq_config * configs = NULL
        cdef LlamaSampler smpl
        cdef Py_ssize_t k
        entries = []
        if samplers:
            entries = [(seq_id, self._check_backend_sampler(seq_id, sampler))
                       for seq_id, sampler in dict(samplers).items()]
            if len({id(e[1]) for e in entries}) != len(entries):
                raise ValueError("the same sampler was given for more than one seq_id")
            configs = <llama.llama_sampler_seq_config *>malloc(
                len(entries) * sizeof(llama.llama_sampler_seq_config))
            if configs is NULL:
                raise MemoryError("Failed to allocate backend sampler configs")
            for k in range(len(entries)):
                smpl = entries[k][1]
                configs[k].seq_id = entries[k][0]
                configs[k].sampler = smpl.ptr
                # bind before the call: the constructor may initialise the
                # chain and still fail later
                if len(smpl) > 0:
                    smpl._bound_ctx = weakref.ref(self)
            cparams.samplers = configs
            cparams.n_samplers = len(entries)

        cdef llama.llama_model * c_model = self.model.ptr
        cdef llama.llama_context * created = NULL
        if self._ctx_other is not None:
            self._busy_lock = (<LlamaContext>self._ctx_other)._busy_lock
            # reserving this context's graphs can grow ctx_other's compute buffers
            if not self._busy_lock.acquire(False):
                free(configs)
                raise RuntimeError("params.ctx_other is in use by a native call; retry after it returns")
        self.model._n_inflight += 1  # model.close() raises until llama_init_from_model returns
        try:
            with nogil:  # allocates the KV cache and reserves compute graphs
                created = llama.llama_init_from_model(c_model, cparams)
            self.ptr = created
        finally:
            self.model._n_inflight -= 1
            free(configs)
            if self._ctx_other is not None:
                self._busy_lock.release()

        if self.ptr is not NULL:
            for seq_id, smpl in entries:
                # llama.cpp does not attach an empty chain
                if len(smpl) > 0:
                    smpl._attached = True
                    self._backend_samplers[seq_id] = smpl

        if self.ptr is NULL:
            raise RuntimeError(
                f"Failed to create llama_context "
                f"(model={self.model.path_model!r}, requested n_ctx={self.params.n_ctx}, "
                f"model n_ctx_train={self.model.n_ctx_train}). "
                "Common causes: requested context size too large for available memory (OOM), "
                "n_ctx exceeds what the model supports, or invalid context parameters. "
                "Try lowering n_ctx or n_batch."
            )
        self.model._contexts.add(self)
        if self._ctx_other is not None:
            (<LlamaContext>self._ctx_other)._dependents.add(self)

    def __dealloc__(self):
        self._free_batch_ext()
        if self.ptr is not NULL and self.owner is True:
            llama.llama_free(self.ptr)
            self.ptr = NULL
            self._release_backend_samplers()

    @staticmethod
    cdef LlamaContext from_ptr(llama.llama_context *ptr, bint owner=False):
        cdef LlamaContext wrapper = LlamaContext.__new__(LlamaContext)
        wrapper.ptr = ptr
        wrapper.owner = owner
        return wrapper

    def close(self):
        """Release the underlying context immediately. Idempotent.

        Contexts created with this one as ``ctx_other`` are closed first:
        llama.cpp aborts if a context is freed before its dependents.

        Raises:
            RuntimeError: a GIL-released call (decode, encode, process, mtmd eval) is in flight.
        """
        if self.ptr is not NULL and self.owner is True:
            self._check_idle()
            for ctx in list(self._dependents):
                (<LlamaContext>ctx).close()
            self._free_batch_ext()
            llama.llama_free(self.ptr)
            self.ptr = NULL
            self._release_backend_samplers()

    cdef void _free_batch_ext(self) noexcept:
        if self._batch_ext is not NULL:
            llama.llama_batch_ext_free(self._batch_ext)
            self._batch_ext = NULL

    cdef void _release_backend_samplers(self):
        # the dict may already be cleared if the GC broke a cycle through self
        if not self._backend_samplers:
            return
        for smpl in self._backend_samplers.values():
            (<LlamaSampler>smpl)._attached = False
        self._backend_samplers.clear()

    cdef LlamaSampler _check_backend_sampler(self, seq_id, sampler):
        if not isinstance(sampler, LlamaSampler):
            raise TypeError(f"backend sampler must be a LlamaSampler, got {type(sampler).__name__}")
        cdef LlamaSampler smpl = <LlamaSampler>sampler
        if smpl.ptr is NULL:
            raise ValueError("backend sampler has been closed")
        if llama.llama_sampler_chain_get(smpl.ptr, -1) is NULL:
            raise TypeError("backend sampler must be a chain (LlamaSampler()), not a chain link")
        if not 0 <= seq_id < self.params.n_seq_max:
            raise ValueError(f"seq_id {seq_id} is outside [0, n_seq_max={self.params.n_seq_max})")
        if smpl._bound_ctx is not None:
            raise ValueError(
                "this chain was already attached for backend sampling, which binds it "
                "to that context for life; attach sampler.clone() instead")
        return smpl

    def set_sampler(self, int seq_id, sampler) -> bool:
        """Attach a sampler chain to ``seq_id`` for backend sampling [EXPERIMENTAL].

        Sampling then runs inside the decode graph on the output device.
        :meth:`LlamaSampler.sample` returns the backend result, or finishes
        on the CPU from the first link that cannot be offloaded.

        Attaching binds the chain to this context for life: llama.cpp never
        resets its backend state. The chain cannot be attached again, used
        with another context, modified, or closed while attached. Use
        ``sampler.clone()`` for a fresh chain with the same configuration.

        Args:
            seq_id: Sequence to sample for.
            sampler: A :class:`LlamaSampler` chain, or ``None`` to detach.

        Returns:
            bool: False if llama.cpp could not offload the chain (empty
            chain, or tensor split mode). The chain is then not attached.

        Raises:
            TypeError: ``sampler`` is not a chain.
            ValueError: the chain is closed or already bound, or ``seq_id``
                is out of range.
        """
        self._check_open()
        self._check_idle()
        cdef LlamaSampler smpl = None
        if sampler is not None and self._backend_samplers.get(seq_id) is sampler:
            return True
        if sampler is not None:
            smpl = self._check_backend_sampler(seq_id, sampler)
            if len(smpl) > 0:
                smpl._bound_ctx = weakref.ref(self)
            ok = llama.llama_set_sampler(self.ptr, seq_id, smpl.ptr)
        else:
            ok = llama.llama_set_sampler(self.ptr, seq_id, NULL)

        # llama.cpp replaces or drops the previous chain for seq_id either way
        old = self._backend_samplers.pop(seq_id, None)
        if old is not None:
            (<LlamaSampler>old)._attached = False
        if smpl is not None and ok:
            smpl._attached = True
            self._backend_samplers[seq_id] = smpl
        return ok

    @property
    def backend_samplers(self) -> dict:
        """Chains attached for backend sampling, keyed by seq_id."""
        return dict(self._backend_samplers)

    def sampled_token_ith(self, int i) -> Optional[int]:
        """Backend-sampled token for output ``i``, or None if none was sampled."""
        self._check_open()
        self._check_idle()
        cdef llama.llama_token tok = llama.llama_get_sampled_token_ith(self.ptr, i)
        return None if tok == llama.LLAMA_TOKEN_NULL else tok

    def sampled_probs_ith(self, int i) -> Optional[list[float]]:
        """Backend probabilities for output ``i``, aligned with :meth:`sampled_candidates_ith`."""
        self._check_open()
        self._check_idle()
        cdef float * data = llama.llama_get_sampled_probs_ith(self.ptr, i)
        cdef uint32_t n = llama.llama_get_sampled_probs_count_ith(self.ptr, i)
        if data is NULL or n == 0:
            return None
        return [data[k] for k in range(n)]

    def sampled_logits_ith(self, int i) -> Optional[list[float]]:
        """Backend logits for output ``i``, aligned with :meth:`sampled_candidates_ith`."""
        self._check_open()
        self._check_idle()
        cdef float * data = llama.llama_get_sampled_logits_ith(self.ptr, i)
        cdef uint32_t n = llama.llama_get_sampled_logits_count_ith(self.ptr, i)
        if data is NULL or n == 0:
            return None
        return [data[k] for k in range(n)]

    def sampled_candidates_ith(self, int i) -> Optional[list[int]]:
        """Vocab token ids indexing :meth:`sampled_probs_ith` / :meth:`sampled_logits_ith`."""
        self._check_open()
        self._check_idle()
        cdef llama.llama_token * data = llama.llama_get_sampled_candidates_ith(self.ptr, i)
        cdef uint32_t n = llama.llama_get_sampled_candidates_count_ith(self.ptr, i)
        if data is NULL or n == 0:
            return None
        return [data[k] for k in range(n)]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @property
    def n_ctx(self) -> int:
        self._check_open()
        return llama.llama_n_ctx(self.ptr)

    @property
    def n_ctx_seq(self) -> int:
        self._check_open()
        return llama.llama_n_ctx_seq(self.ptr)

    @property
    def n_batch(self) -> int:
        self._check_open()
        return llama.llama_n_batch(self.ptr)

    @property
    def n_ubatch(self) -> int:
        self._check_open()
        return llama.llama_n_ubatch(self.ptr)

    @property
    def n_seq_max(self) -> int:
        self._check_open()
        return llama.llama_n_seq_max(self.ptr)

    @property
    def pooling_type(self) -> int:
        self._check_open()
        return <llama.llama_pooling_type>llama.llama_get_pooling_type(self.ptr)

    # Manage Threadpools
    # -------------------------------------------------------------------------

    def attach_threadpool(self, GgmlThreadPool threadpool not None, GgmlThreadPool threadpool_batch not None):
        self._check_open()
        self._check_idle()
        threadpool._check_open()
        threadpool_batch._check_open()
        # Retain Python references so the underlying ggml_threadpool*
        # pointers passed to the C side stay valid for the life of the
        # context (or until detach_threadpool replaces them).
        self._threadpool = threadpool
        self._threadpool_batch = threadpool_batch
        llama.llama_attach_threadpool(self.ptr, threadpool.ptr, threadpool_batch.ptr)

    def detach_threadpool(self):
        self._check_open()
        self._check_idle()
        llama.llama_detach_threadpool(self.ptr)
        self._threadpool = None
        self._threadpool_batch = None

    # State / sessions
    # -------------------------------------------------------------------------

    def get_state_size(self) -> int:
        """Returns the *actual* size in bytes of the state

        (logits, embedding and kv_cache)
        Only use when saving the state, not when restoring it, otherwise the size may be too small.
        """
        self._check_open()
        self._check_idle()
        return llama.llama_state_get_size(self.ptr)

    def get_state_data(self) -> bytes:
        """Copy the full context state into a freshly allocated buffer.

        Returns the serialized state as a ``bytes`` object whose length
        equals the number of bytes the C library copied. The previous
        ``list[int]`` shape was both slow (Python-loop push into a
        vector, then auto-conversion back to a list of ints) and
        memory-heavy (each ``int`` is a full PyObject); returning
        ``bytes`` is one allocation and round-trips cleanly through
        ``set_state_data``.

        Raises ``MemoryError`` if the temporary buffer cannot be
        allocated.
        """
        self._check_open()
        self._check_idle()
        cdef size_t required_size = llama.llama_state_get_size(self.ptr)
        cdef uint8_t * dst = NULL
        cdef size_t copied = 0

        if required_size == 0:
            return b""

        dst = <uint8_t *>malloc(required_size)
        if dst is NULL:
            raise MemoryError("Failed to allocate buffer for state data")

        try:
            copied = llama.llama_state_get_data(self.ptr, dst, required_size)
            return (<char *>dst)[:copied]
        finally:
            free(dst)

    def set_state_data(self, data) -> int:
        """Set the state reading from the specified buffer.

        ``data`` must be a ``bytes`` object (or any object supporting
        the buffer protocol that decays to ``const uint8_t *``).
        Returns the number of bytes read by the C library.
        """
        self._check_open()
        self._check_idle()
        cdef const uint8_t * src
        cdef Py_ssize_t n
        cdef bytes data_bytes
        if isinstance(data, (bytes, bytearray)):
            data_bytes = bytes(data)
        else:
            # Backwards-compat: accept Sequence[int] (the legacy shape)
            # but coerce up front so the C call sees a flat byte buffer.
            data_bytes = bytes(data)
        n = len(data_bytes)
        src = <const uint8_t *><const char *>data_bytes
        return llama.llama_state_set_data(self.ptr, src, n)

    def load_state_file(self, path_session: str, max_n_tokens: int = 256) -> list[int]:
        """Load session file.

        Args:
            path_session: Path to the session state file.
            max_n_tokens: Maximum number of tokens to load.

        Returns:
            List of tokens from the session file.

        Raises:
            FileNotFoundError: If the session file does not exist.
        """
        self._check_open()
        self._check_idle()
        if not os.path.exists(path_session):
            raise FileNotFoundError(f"Session state file not found: {path_session}")

        if max_n_tokens <= 0:
            raise ValueError(f"max_n_tokens must be > 0, got {max_n_tokens}")

        cdef llama.llama_token * tokens_out = NULL
        cdef size_t n_token_count_out = 0
        cdef std_vector[int] result
        cdef bint loaded

        tokens_out = <llama.llama_token *>malloc(
            max_n_tokens * sizeof(llama.llama_token))
        if tokens_out is NULL:
            raise MemoryError("Failed to allocate token buffer for session load")

        try:
            loaded = llama.llama_state_load_file(
                self.ptr,
                path_session.encode(),
                tokens_out,
                max_n_tokens,
                &n_token_count_out)
            if not loaded:
                raise RuntimeError(
                    f"llama_state_load_file failed for {path_session!r}")
            for i in range(n_token_count_out):
                result.push_back(tokens_out[i])
            return result
        finally:
            free(tokens_out)

    def save_state_file(self, path_session: str, tokens: list[int]) -> bool:
        """Save session file.

        Args:
            path_session: Path where the session state file will be saved.
            tokens: List of tokens to save.

        Returns:
            True if save was successful.

        Raises:
            FileNotFoundError: If the parent directory does not exist.
        """
        self._check_open()
        self._check_idle()
        parent_dir = os.path.dirname(path_session)
        if parent_dir and not os.path.exists(parent_dir):
            raise FileNotFoundError(f"Parent directory does not exist: {parent_dir}")

        cdef std_vector[llama.llama_token] vec_tokens
        for token in tokens:
            vec_tokens.push_back(<llama.llama_token>token)
        return llama.llama_state_save_file(
            self.ptr,
            path_session.encode(),
            vec_tokens.data(),
            vec_tokens.size())

    def get_state_seq_size(self, int seq_id) -> int:
        """Get the exact size needed to copy the KV cache of a single sequence"""
        self._check_open()
        self._check_idle()
        return llama.llama_state_seq_get_size(self.ptr, seq_id)

    def get_state_seq_data(self, int seq_id) -> bytes:
        """Copy the KV cache of a single sequence into a freshly allocated buffer.

        Returns the sequence state as ``bytes`` (single allocation,
        round-trips cleanly through ``set_state_seq_data``).
        """
        self._check_open()
        self._check_idle()
        cdef size_t required_size = llama.llama_state_seq_get_size(self.ptr, seq_id)
        cdef uint8_t * dst = NULL
        cdef size_t copied = 0

        if required_size == 0:
            return b""

        dst = <uint8_t *>malloc(required_size)
        if dst is NULL:
            raise MemoryError("Failed to allocate buffer for state sequence data")

        try:
            copied = llama.llama_state_seq_get_data(
                self.ptr, dst, required_size, seq_id)
            return (<char *>dst)[:copied]
        finally:
            free(dst)

    def set_state_seq_data(self, src, dest_seq_id: int):
        """Copy the sequence data (originally produced by ``get_state_seq_data``)
        into the specified sequence.

        ``src`` must be a ``bytes`` object (or any object that ``bytes(src)``
        accepts).

        Raises ``ValueError`` if the C library returns 0 (per its
        documented contract: "Zero: Failed to load").
        """
        self._check_open()
        self._check_idle()
        cdef bytes data_bytes = bytes(src)
        cdef size_t n = len(data_bytes)
        cdef const uint8_t * src_ptr = <const uint8_t *><const char *>data_bytes
        cdef size_t res = llama.llama_state_seq_set_data(
            self.ptr, src_ptr, n, dest_seq_id)
        if res == 0:
            raise ValueError("Failed to load sequence data")

    def save_state_seq_file(self, filepath: str, seq_id: int, tokens: list[int]):
        """Save state sequence data to a file.

        Args:
            filepath: Path where the sequence state file will be saved.
            seq_id: Sequence ID to save.
            tokens: List of tokens to save.

        Raises:
            FileNotFoundError: If the parent directory does not exist.
            ValueError: If saving fails.
        """
        self._check_open()
        self._check_idle()
        parent_dir = os.path.dirname(filepath)
        if parent_dir and not os.path.exists(parent_dir):
            raise FileNotFoundError(f"Parent directory does not exist: {parent_dir}")

        cdef std_vector[llama.llama_token] vec
        cdef size_t res = 0
        for i in tokens:
            vec.push_back(<llama.llama_token>i)
        res = llama.llama_state_seq_save_file(
            self.ptr,
            filepath.encode(),
            seq_id,
            vec.data(),
            vec.size())
        if res == 0:
            raise ValueError(f"Failed to save seq data {filepath}")

    def load_state_seq_file(self, filepath: str, dest_seq_id: int, max_n_tokens: int = 256):
        """Load state sequence data from a file.

        Args:
            filepath: Path to the sequence state file.
            dest_seq_id: Destination sequence ID.
            max_n_tokens: Maximum number of tokens to load.

        Returns:
            List of tokens from the sequence file.

        Raises:
            FileNotFoundError: If the sequence state file does not exist.
        """
        self._check_open()
        self._check_idle()
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Sequence state file not found: {filepath}")

        if max_n_tokens <= 0:
            raise ValueError(f"max_n_tokens must be > 0, got {max_n_tokens}")

        cdef llama.llama_token * tokens_out = NULL
        cdef size_t n_token_count_out = 0
        cdef std_vector[int] result
        cdef size_t loaded

        tokens_out = <llama.llama_token *>malloc(
            max_n_tokens * sizeof(llama.llama_token))
        if tokens_out is NULL:
            raise MemoryError("Failed to allocate token buffer for sequence load")

        try:
            loaded = llama.llama_state_seq_load_file(
                self.ptr,
                filepath.encode(),
                dest_seq_id,
                tokens_out,
                max_n_tokens,
                &n_token_count_out)
            if loaded == 0:
                raise RuntimeError(
                    f"llama_state_seq_load_file failed for {filepath!r}")
            for i in range(n_token_count_out):
                result.push_back(tokens_out[i])
            return result
        finally:
            free(tokens_out)

    def get_state_seq_size_with_flags(self, int seq_id, int flags) -> int:
        """get state sequence size from seq_id and flags"""
        self._check_open()
        self._check_idle()
        return llama.llama_state_seq_get_size_ext(self.ptr, seq_id, flags)

    def get_state_seq_data_with_flags(self, int seq_id, int flags) -> bytes:
        """Get state sequence data for ``seq_id`` and ``flags``.

        Returns the sequence state as ``bytes`` (single allocation,
        round-trips cleanly through ``set_state_seq_data_with_flags``).
        """
        self._check_open()
        self._check_idle()
        cdef size_t required_size = llama.llama_state_seq_get_size_ext(self.ptr, seq_id, flags)
        cdef uint8_t * dst = NULL
        cdef size_t size = 0

        if required_size == 0:
            return b""

        dst = <uint8_t *>malloc(required_size)
        if dst is NULL:
            raise MemoryError("Failed to allocate buffer for state sequence data")

        try:
            size = llama.llama_state_seq_get_data_ext(self.ptr, dst, required_size, seq_id, flags)
            return (<char *>dst)[:size]
        finally:
            free(dst)

    def set_state_seq_data_with_flags(self, src, dest_seq_id: int, flags: int):
        """Set state sequence data with flags.

        ``src`` must be a ``bytes`` object (or anything ``bytes(src)``
        accepts).
        """
        self._check_open()
        self._check_idle()
        cdef bytes data_bytes = bytes(src)
        cdef size_t n = len(data_bytes)
        cdef const uint8_t * src_ptr = <const uint8_t *><const char *>data_bytes
        cdef size_t res = llama.llama_state_seq_set_data_ext(
            self.ptr, src_ptr, n, dest_seq_id, flags)
        if res == 0:
            raise ValueError("Failed to set sequence data")


    # LoRA adapters
    # -------------------------------------------------------------------------

    def set_adapters_lora(self, adapters=()) -> None:
        """Replace the set of LoRA adapters applied to this context.

        This is set-semantics, not add-semantics: the call replaces whatever
        was there, so passing an empty iterable clears all adapters. Model
        weights are not modified.

        Args:
            adapters: iterable of ``(LlamaAdapterLora, scale)`` pairs, or a
                mapping of adapter to scale. A scale of 0.0 drops the
                adapter, matching llama.cpp.

        Raises:
            TypeError: an entry is not a ``(LlamaAdapterLora, float)`` pair.
            ValueError: an adapter has already been released, or the same
                adapter appears twice.
            RuntimeError: llama.cpp rejected the set.
        """
        self._check_open()
        self._check_idle()
        cdef list pairs
        cdef Py_ssize_t n
        cdef Py_ssize_t i
        cdef llama.llama_adapter_lora ** ptrs = NULL
        cdef float * scale_buf = NULL
        cdef LlamaAdapterLora adapter
        cdef int32_t res

        if isinstance(adapters, dict):
            pairs = list(adapters.items())
        else:
            pairs = list(adapters)

        for i in range(len(pairs)):
            try:
                entry, scale = pairs[i]
            except (TypeError, ValueError):
                raise TypeError(
                    f"adapters[{i}] must be a (LlamaAdapterLora, scale) pair, "
                    f"got {pairs[i]!r}"
                )
            if not isinstance(entry, LlamaAdapterLora):
                raise TypeError(
                    f"adapters[{i}][0] must be a LlamaAdapterLora, "
                    f"got {type(entry).__name__}"
                )
            adapter = <LlamaAdapterLora>entry
            if adapter.ptr is NULL:
                raise ValueError(f"adapters[{i}][0] has already been released")
            pairs[i] = (entry, float(scale))

        # llama.cpp stores adapters in a map keyed by pointer, so a repeat
        # would silently drop one of the two scales.
        if len({id(entry) for entry, _ in pairs}) != len(pairs):
            raise ValueError("the same adapter was passed more than once")

        n = len(pairs)
        if n == 0:
            # NULL is only legal when n_adapters is 0; llama.cpp asserts otherwise.
            res = llama.llama_set_adapters_lora(self.ptr, NULL, 0, NULL)
        else:
            ptrs = <llama.llama_adapter_lora **>malloc(
                n * sizeof(llama.llama_adapter_lora *))
            scale_buf = <float *>malloc(n * sizeof(float))
            if ptrs is NULL or scale_buf is NULL:
                free(ptrs)
                free(scale_buf)
                raise MemoryError("Failed to allocate LoRA adapter arrays")
            try:
                for i in range(n):
                    adapter = <LlamaAdapterLora>(pairs[i][0])
                    ptrs[i] = adapter.ptr
                    scale_buf[i] = pairs[i][1]
                res = llama.llama_set_adapters_lora(
                    self.ptr, ptrs, <size_t>n, scale_buf)
            finally:
                free(ptrs)
                free(scale_buf)

        if res != 0:
            raise RuntimeError(f"failed to set LoRA adapters (rc={res})")

        # Retain only after the call succeeds, so a rejected set does not
        # change what this context claims to hold.
        self._lora_adapters = [entry for entry, _ in pairs]

    @property
    def lora_adapters(self) -> list:
        """Adapters currently set on this context, in the order given."""
        return list(self._lora_adapters or ())

    # Decoding
    # -------------------------------------------------------------------------

    cdef int _check_batch_size(self, LlamaBatch batch, bint encoder) except -1:
        if batch._closed:
            raise RuntimeError("LlamaBatch is closed")
        return self._check_n_tokens(batch._count, encoder)

    cdef int32_t _process_batch(self, LlamaBatch batch, llama.llama_process_type c_type) except? -100:
        """Copy ``batch`` into the context's reused llama_batch_ext and run llama_process."""
        cdef llama.llama_context * ctx_ptr = self.ptr
        cdef llama.llama_batch_ext * ext
        cdef int32_t rc, res
        self._enter()
        try:
            if self._batch_ext is NULL:
                self._batch_ext = llama.llama_batch_ext_init(ctx_ptr)
                if self._batch_ext is NULL:
                    raise MemoryError("llama_batch_ext_init returned NULL")
            ext = self._batch_ext
            rc = batch._fill_ext(ext)
            if rc == -1:
                raise ValueError(f"batch of {batch._count} tokens exceeds the context's n_batch")
            if rc == -2:
                raise ValueError("batch holds an invalid token id")
            if rc == -3:
                raise ValueError(f"batch holds a seq_id outside [0, {llama.llama_n_seq_max(ctx_ptr)})")
            if rc == -4:
                raise ValueError("batch holds a token with no seq_id")
            with nogil:
                res = llama.llama_process(ctx_ptr, c_type, ext)
        finally:
            self._release()
        return res

    cdef int _check_n_tokens(self, int n, bint encoder) except -1:
        # llama_encode / llama_decode GGML_ASSERT these limits, which aborts the process.
        cdef uint32_t n_batch = llama.llama_n_batch(self.ptr)
        cdef uint32_t n_ubatch = llama.llama_n_ubatch(self.ptr)
        # a context without memory (e.g. BERT) runs decode as encode, in one ubatch
        if llama.llama_get_memory(self.ptr) is NULL:
            encoder = True
        if n < 0:
            raise ValueError(f"batch has a negative token count ({n})")
        if not encoder and <uint32_t>n > n_batch:
            raise ValueError(
                f"batch of {n} tokens exceeds the context's n_batch={n_batch}; "
                "split it, or create the context with a larger n_batch"
            )
        if (encoder or not llama.llama_get_causal_attn(self.ptr)) and <uint32_t>n > n_ubatch:
            raise ValueError(
                f"batch of {n} tokens exceeds the context's n_ubatch={n_ubatch}; "
                "encoding and non-causal attention process a batch in one ubatch"
            )
        return 0

    def encode(self, LlamaBatch batch not None):
        """Processes a batch of tokens with the encoder part of the encoder-decoder model.

        Stores the encoder output internally for later use by the decoder cross-attention layers.

        Raises:
            ValueError: the batch holds more tokens than n_ubatch, or an invalid token id or seq_id.
            InterruptedError: aborted by abort_callback (return code 2).
            RuntimeError: any other non-zero return code.
        """
        self._check_open()
        self._check_batch_size(batch, True)
        cdef int32_t res = self._process_batch(batch, llama.LLAMA_PROCESS_TYPE_ENCODE)
        # A positive code is a failure too: 2 means the compute was aborted, and
        # the output buffer then holds whatever it held before.
        if res == 2:
            raise InterruptedError("encode aborted by abort_callback")
        if res != 0:
            raise RuntimeError(f"encode failed with code {res}")

    def decode(self, LlamaBatch batch not None) -> int:
        """Decode a batch through ``llama_process``.

        Raises ValueError, before decoding, if the batch holds more tokens than
        n_batch (or than n_ubatch when attention is non-causal), an invalid
        token id, or a seq_id outside [0, n_seq_max).

        Return codes mirror the upstream contract (see llama.h):
          0 - success
          1 - could not find a KV slot for the batch -- raised as ValueError
          2 - aborted by abort_callback / cancel flag -- raised as InterruptedError
         -1 - invalid input batch -- raised as ValueError
        < -1 - fatal error -- raised as RuntimeError

        Positive non-zero returns leave processed ubatches in the
        context's memory state; the caller can probe them via
        ``llama_memory_seq_pos_min/max`` if needed.
        """
        self._check_open()
        self._check_batch_size(batch, False)
        cdef int32_t res = self._process_batch(batch, llama.LLAMA_PROCESS_TYPE_DECODE)

        self.n_tokens = batch.n_tokens

        if res == 1:
            raise ValueError(
                "could not find a KV slot for the batch "
                "(try reducing the size of the batch or increase the context)"
            )
        if res == 2:
            raise InterruptedError("decode aborted by abort_callback")
        if res == -1:
            raise ValueError("decode rejected invalid input batch")
        if res < 0:
            raise RuntimeError(f"decode failed with code {res}")

        return res

    def process(self, LlamaBatchExt batch not None, int process_type=LLAMA_PROCESS_TYPE_DECODE) -> int:
        """Run llama_process on an extended batch built for this context.

        Return codes and exceptions match :meth:`decode`.
        """
        self._check_open()
        if batch.ctx is not self:
            raise ValueError("batch was created for a different context")
        batch._check_usable()
        if process_type not in (LLAMA_PROCESS_TYPE_ENCODE, LLAMA_PROCESS_TYPE_DECODE):
            raise ValueError(f"invalid process_type {process_type}")
        # the batch holds at most n_batch entries; encode and non-causal decode assert n_ubatch
        self._check_n_tokens(len(batch), process_type == LLAMA_PROCESS_TYPE_ENCODE)
        cdef llama.llama_context * ctx_ptr = self.ptr
        cdef llama.llama_batch_ext * c_batch = batch.ptr
        cdef llama.llama_process_type c_type = <llama.llama_process_type>process_type
        cdef int32_t res
        self._enter()
        try:
            with nogil:
                res = llama.llama_process(ctx_ptr, c_type, c_batch)
        finally:
            self._release()

        self.n_tokens = len(batch)

        if res == 1:
            raise ValueError(
                "could not find a KV slot for the batch "
                "(try reducing the size of the batch or increase the context)"
            )
        if res == 2:
            raise InterruptedError("llama_process aborted by abort_callback")
        if res == -1:
            raise ValueError("llama_process rejected invalid input batch")
        if res < 0:
            raise RuntimeError(f"llama_process failed with code {res}")
        return res

    def set_n_threads(self, n_threads: int, n_threads_batch: int):
        """Set the number of threads used for decoding

        n_threads is the number of threads used for generation (single token)
        n_threads_batch is the number of threads used for prompt and batch processing (multiple tokens)
        """
        self._check_open()
        self._check_idle()
        llama.llama_set_n_threads(self.ptr, n_threads, n_threads_batch)

    def n_threads(self):
        """Get the number of threads used for generation of a single token."""
        self._check_open()
        return llama.llama_n_threads(self.ptr)

    def n_threads_batch(self):
        """Get the number of threads used for prompt and batch processing (multiple token)."""
        self._check_open()
        return llama.llama_n_threads_batch(self.ptr)

    def set_embeddings_mode(self, embeddings: bool):
        """Set whether the model is in embeddings mode or not

        If true, embeddings will be returned but logits will not
        """
        self._check_open()
        self._check_idle()
        llama.llama_set_embeddings(self.ptr, embeddings)

    def set_causal_attn(self, causal_attn: bool):
        """Set whether to use causal attention or not

        If set to true, the model will only attend to the past tokens
        """
        self._check_open()
        self._check_idle()
        llama.llama_set_causal_attn(self.ptr, causal_attn)

    def get_causal_attn(self) -> bool:
        """Return whether the context is currently using causal attention."""
        self._check_open()
        return llama.llama_get_causal_attn(self.ptr)

    def set_abort_callback(self, object py_abort_callback):
        """Set abort callback.

        The C side stores a raw ``void*`` to ``py_abort_callback``; we
        retain a Python reference here so the callable cannot be
        collected while the context still polls it.
        """
        self._check_open()
        self._check_idle()
        if py_abort_callback is None:
            # Clear it; installing the trampoline with None printed a TypeError on every poll.
            self._abort_callback = None
            llama.llama_set_abort_callback(self.ptr, NULL, NULL)
            return
        self._abort_callback = py_abort_callback
        llama.llama_set_abort_callback(self.ptr,
            <ggml.ggml_abort_callback>&abort_callback, <void*>py_abort_callback)

    def install_cancel_callback(self):
        """Install a nogil C-level abort callback driven by ``_cancel_flag``.

        After this is called, setting ``cancel = True`` on the context
        causes the next ggml op poll (typically inside ``llama_decode``)
        to abort the current batch. This complements between-token
        cancellation in higher-level loops by also covering long
        prompt-prefill decodes.

        Calling this overrides any prior ``set_abort_callback()``. If you
        need to combine user logic with cancellation, write a Python
        callback that consults whatever state you want and pass it to
        ``set_abort_callback()`` instead.
        """
        self._check_open()
        self._check_idle()
        # Drop any prior user-supplied abort callback ref since the C
        # side no longer references it.
        self._abort_callback = None
        llama.llama_set_abort_callback(self.ptr,
            <ggml.ggml_abort_callback>&_cancel_flag_callback,
            <void*>&self._cancel_flag)

    @property
    def cancel(self) -> bool:
        """Whether mid-decode cancellation has been requested."""
        return bool(self._cancel_flag)

    @cancel.setter
    def cancel(self, value: bool) -> None:
        self._cancel_flag = 1 if value else 0

    def synchronize(self):
        """Wait until all computations are finished

        This is automatically done when using one of the functions below to obtain the computation results
        and is not necessary to call it explicitly in most cases
        """
        self._check_open()
        self._check_idle()
        llama.llama_synchronize(self.ptr)

    # Memory / KV Cache Management
    # -------------------------------------------------------------------------

    cdef int _check_seq(self, int seq_id, bint allow_all=False) except -1:
        # llama.cpp checks seq_id with GGML_ASSERT, which aborts the process
        self._check_open()
        if allow_all and seq_id == -1:
            return 0
        cdef uint32_t n = llama.llama_n_seq_max(self.ptr)
        if seq_id < 0 or <uint32_t>seq_id >= n:
            raise IndexError(f"seq_id {seq_id} is outside [0, n_seq_max={n})")
        return 0

    cdef int _check_shiftable(self) except -1:
        # llama.cpp asserts that seq_add / seq_div positions are one-dimensional
        rt = llama.llama_get_model_rope_type(llama.llama_get_model(self.ptr))
        if rt in (llama.LLAMA_ROPE_TYPE_MROPE, llama.LLAMA_ROPE_TYPE_IMROPE, llama.LLAMA_ROPE_TYPE_VISION):
            raise ValueError("position shifting is not supported for multi-dimensional (M-RoPE) positions")
        return 0

    def kv_cache_clear(self, bint clear_data=True):
        """Clear the KV cache.

        This removes all cached key-value pairs from the context's memory,
        allowing the context to be reused for new generations without
        recreating it.

        Args:
            clear_data: If True (default), also clear the data buffers.
                       If False, only clear metadata.

        Note:
            This is useful for reusing a context across multiple independent
            generations without the overhead of context recreation.
        """
        self._check_open()
        self._check_idle()
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is not NULL:
            llama.llama_memory_clear(mem, clear_data)

    def memory_seq_rm(self, int seq_id, int p0, int p1) -> bool:
        """Remove tokens from sequence in [p0, p1). Returns False if partial removal unsupported.

        seq_id -1: match any sequence. p0 < 0: from start. p1 < 0: to end.
        """
        self._check_open()
        self._check_idle()
        self._check_seq(seq_id, True)
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is NULL:
            return False
        return llama.llama_memory_seq_rm(mem, <llama.llama_seq_id>seq_id, <llama.llama_pos>p0, <llama.llama_pos>p1)

    def memory_seq_cp(self, int seq_id_src, int seq_id_dst, int p0, int p1):
        """Copy tokens from one sequence to another in [p0, p1)."""
        self._check_open()
        self._check_idle()
        self._check_seq(seq_id_src)
        self._check_seq(seq_id_dst)
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is not NULL:
            llama.llama_memory_seq_cp(mem, <llama.llama_seq_id>seq_id_src, <llama.llama_seq_id>seq_id_dst, <llama.llama_pos>p0, <llama.llama_pos>p1)

    def memory_seq_keep(self, int seq_id):
        """Remove all tokens except those belonging to the specified sequence."""
        self._check_open()
        self._check_idle()
        self._check_seq(seq_id)
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is not NULL:
            llama.llama_memory_seq_keep(mem, <llama.llama_seq_id>seq_id)

    def memory_seq_add(self, int seq_id, int p0, int p1, int delta):
        """Add relative position delta to tokens in [p0, p1) of the given sequence."""
        self._check_open()
        self._check_idle()
        self._check_seq(seq_id)
        self._check_shiftable()
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is not NULL:
            llama.llama_memory_seq_add(mem, <llama.llama_seq_id>seq_id, <llama.llama_pos>p0, <llama.llama_pos>p1, <llama.llama_pos>delta)

    def memory_seq_pos_min(self, int seq_id) -> int:
        """Returns smallest position in memory for the sequence, or -1 if empty."""
        self._check_open()
        self._check_idle()
        self._check_seq(seq_id)
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is NULL:
            return -1
        return llama.llama_memory_seq_pos_min(mem, <llama.llama_seq_id>seq_id)

    def memory_seq_pos_max(self, int seq_id) -> int:
        """Returns largest position in memory for the sequence, or -1 if empty."""
        self._check_open()
        self._check_idle()
        self._check_seq(seq_id)
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is NULL:
            return -1
        return llama.llama_memory_seq_pos_max(mem, <llama.llama_seq_id>seq_id)

    def memory_seq_div(self, int seq_id, int p0, int p1, int d):
        """Integer-divide the positions of ``[p0, p1)`` in ``seq_id`` by ``d``.

        The compaction half of context shifting: used to fold a long span
        down into fewer positions. ``p0 < 0`` means from the start,
        ``p1 < 0`` means to the end.
        """
        self._check_open()
        self._check_idle()
        if d <= 0:
            raise ValueError(f"divisor must be > 0, got {d}")
        self._check_seq(seq_id)
        self._check_shiftable()
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is NULL:
            return
        llama.llama_memory_seq_div(
            mem, <llama.llama_seq_id>seq_id, <llama.llama_pos>p0,
            <llama.llama_pos>p1, d)

    def memory_can_shift(self) -> bool:
        """Whether this context's memory supports position shifting.

        Check before calling :meth:`memory_seq_add` / :meth:`memory_seq_div`
        for context-shift style eviction: recurrent and some hybrid models
        have no shiftable KV cache, and shifting them silently corrupts state.
        """
        self._check_open()
        self._check_idle()
        cdef llama.llama_memory_t mem = llama.llama_get_memory(self.ptr)
        if mem is NULL:
            return False
        return llama.llama_memory_can_shift(mem)

    # def n_outputs(self) -> int:
    #     return llama.llama_n_outputs(self.ptr)

    def get_logits(self) -> Optional[list[float]]:
        """Token logits obtained from the last call to llama_decode().

        Returns ``None`` only when llama.cpp has no logits buffer. The values
        are meaningful only after a decode that requested logits; otherwise
        the buffer may hold zeros or stale values.

        On success returns the first ``n_vocab`` floats from the
        underlying buffer (row 0 of the ``[n_outputs, n_vocab]``
        matrix). For multi-output batches use ``get_logits_ith``.
        """
        self._check_open()
        self._check_idle()
        cdef int n_vocab = llama.llama_vocab_n_tokens(
            llama.llama_model_get_vocab(self.model.ptr))
        cdef float * logits = llama.llama_get_logits(self.ptr)
        if logits is NULL:
            return None
        cdef std_vector[float] vec
        for i in range(n_vocab):
            vec.push_back(logits[i])
        return vec

    def get_logits_ith(self, int i):
        """Logits for the ith token. For positive indices,

        Equivalent to:
        llama_get_logits(ctx) + ctx->output_ids[i]*n_vocab
        Negative indicies can be used to access logits in reverse order, -1 is the last logit.
        returns NULL for invalid ids.
        """
        self._check_open()
        self._check_idle()
        cdef int n_vocab = llama.llama_vocab_n_tokens(
            llama.llama_model_get_vocab(self.model.ptr))
        cdef float * logits = llama.llama_get_logits_ith(self.ptr, i)
        cdef std_vector[float] vec
        if logits is NULL:
            raise ValueError(f"{i} is an invalid id")
        for i in range(n_vocab):
            vec.push_back(logits[i])
        return vec

    def get_embeddings(self) -> Optional[list[float]]:
        """Embedding of the first output row, ``n_embd_out`` floats.

        llama.cpp stores ``[n_outputs, n_embd_out]`` floats but does not
        expose ``n_outputs``, so only the first row can be read safely. Use
        :meth:`get_embeddings_ith` for the others. Returns ``None`` when no
        embeddings are available (no decode requested outputs, or the
        pooling configuration produced none).
        """
        self._check_open()
        self._check_idle()
        cdef int n_embd = self.model.n_embd_out
        cdef float * embds = llama.llama_get_embeddings(self.ptr)
        if embds is NULL:
            return None
        cdef std_vector[float] vec
        for i in range(n_embd):
            vec.push_back(embds[i])
        return vec

    def get_embeddings_ith(self, int i):
        """Get the embeddings for the ith token. For positive indices, Equivalent to:

        llama_get_embeddings(ctx) + ctx->output_ids[i]*n_embd
        Negative indicies can be used to access embeddings in reverse order, -1 is the last embedding.
        returns NULL for invalid ids.
        """
        self._check_open()
        self._check_idle()
        cdef int n_embd = self.model.n_embd_out
        cdef float * embds = llama.llama_get_embeddings_ith(self.ptr, i)
        cdef std_vector[float] vec
        if embds is NULL:
            raise ValueError(f"{i} is an invalid id")
        for i in range(n_embd):
            vec.push_back(embds[i])
        return vec

    def _pool_embeddings(self, int n_rows, int mode, int start=0) -> list:
        """Pool output rows ``start..start+n_rows-1`` in C: mode 0 = mean, 1 = first row, 2 = last row.

        For ``Embedder``, which pools itself (pooling_type NONE). Copying every
        row to Python and pooling there cost more than the pooling.
        """
        self._check_open()
        self._check_idle()
        if n_rows <= 0 or start < 0:
            raise ValueError(f"n_rows must be > 0 and start >= 0, got {n_rows}, {start}")
        if mode not in (0, 1, 2):
            raise ValueError(f"mode must be 0 (mean), 1 (first) or 2 (last), got {mode}")
        cdef int n_embd = self.model.n_embd_out
        cdef float * row
        cdef int r, j
        if mode != 0:
            row = llama.llama_get_embeddings_ith(self.ptr, start if mode == 1 else start + n_rows - 1)
            if row is NULL:
                raise ValueError("no embedding output for the requested row")
            return [row[j] for j in range(n_embd)]
        cdef double * acc = <double *>calloc(n_embd, sizeof(double))
        if acc is NULL:
            raise MemoryError("Failed to allocate pooling buffer")
        try:
            for r in range(start, start + n_rows):
                row = llama.llama_get_embeddings_ith(self.ptr, r)
                if row is NULL:
                    raise ValueError(f"no embedding output for row {r}")
                for j in range(n_embd):
                    acc[j] += row[j]
            return [acc[j] / n_rows for j in range(n_embd)]
        finally:
            free(acc)

    def get_embeddings_seq(self, int seq_id) -> Optional[list[float]]:
        """Pooled embeddings for a sequence id.

        Requires the context to have been created with ``embeddings = True``
        and a ``pooling_type`` other than ``LLAMA_POOLING_TYPE_NONE``;
        otherwise llama.cpp has nothing pooled to hand back and this
        returns ``None``.

        The result length depends on the pooling mode:

        * ``LLAMA_POOLING_TYPE_RANK`` -- ``n_cls_out`` floats, the
          classification/reranking score(s) for the sequence. This is the
          only way to read a reranker model's relevance score.
        * any other pooling mode -- ``n_embd_out`` floats.
        """
        self._check_open()
        self._check_idle()
        cdef int n_out
        cdef float * embds = llama.llama_get_embeddings_seq(self.ptr, seq_id)
        if embds is NULL:
            return None
        # The effective pooling type, not self.params.pooling_type -- the
        # latter is often LLAMA_POOLING_TYPE_UNSPECIFIED (-1), meaning
        # "use the model's own default", which is what RANK models rely on.
        if llama.llama_get_pooling_type(self.ptr) == llama.LLAMA_POOLING_TYPE_RANK:
            n_out = llama.llama_model_n_cls_out(self.model.ptr)
        else:
            n_out = llama.llama_model_n_embd_out(self.model.ptr)
        cdef std_vector[float] vec
        for i in range(n_out):
            vec.push_back(embds[i])
        return vec

    # Utility functions
    @staticmethod
    def default_params():
        """Get the default llama_context_params."""
        return LlamaContextParams()

    #
    # Performance utils
    #
    # NOTE: Used by llama.cpp examples, avoid using in third-party apps. Instead, do your own performance measurements.
    #

    def get_perf_data(self):
        """Get performance data as a dictionary.

        Returns a dict with keys: t_start_ms, t_load_ms, t_p_eval_ms,
        t_eval_ms, n_p_eval, n_eval, n_reused, n_reallocs_same, n_reallocs_diff.
        """
        self._check_open()
        cdef llama.llama_perf_context_data data = llama.llama_perf_context(self.ptr)
        return {
            "t_start_ms": data.t_start_ms,
            "t_load_ms": data.t_load_ms,
            "t_p_eval_ms": data.t_p_eval_ms,
            "t_eval_ms": data.t_eval_ms,
            "n_p_eval": data.n_p_eval,
            "n_eval": data.n_eval,
            "n_reused": data.n_reused,
            "n_reallocs_same": data.n_reallocs_same,
            "n_reallocs_diff": data.n_reallocs_diff,
        }

    def print_perf_data(self):
        """print performance data"""
        self._check_open()
        llama.llama_perf_context_print(self.ptr)

    def reset_perf_data(self):
        """reset performance data"""
        self._check_open()
        llama.llama_perf_context_reset(self.ptr)


cdef enum:
    _SAMPLE_NO_LOGITS = 1
    _SAMPLE_NONE_SELECTED = 2


cdef int _sampler_sample(llama.llama_sampler * smpl, llama.llama_context * ctx, int32_t idx,
                         int32_t n_vocab, std_vector[llama.llama_token_data] * cur,
                         llama.llama_token * out) except -1 nogil:
    # Mirrors llama_sampler_sample() in llama-sampler.cpp, but returns an
    # error code at each of its GGML_ASSERTs instead of aborting the process.
    # A grammar that rejects the token raises RuntimeError (accept is except +).
    cdef llama.llama_token token = llama.llama_get_sampled_token_ith(ctx, idx)
    if token != llama.LLAMA_TOKEN_NULL:
        llama.llama_sampler_accept(smpl, token)
        out[0] = token
        return 0

    cdef float * probs = llama.llama_get_sampled_probs_ith(ctx, idx)
    cdef float * logits = llama.llama_get_sampled_logits_ith(ctx, idx)
    cdef llama.llama_token * ids = llama.llama_get_sampled_candidates_ith(ctx, idx)
    cdef uint32_t n
    cdef uint32_t i
    cdef llama.llama_token_data * d

    if probs != NULL and logits != NULL and ids != NULL:
        n = llama.llama_get_sampled_probs_count_ith(ctx, idx)
        cur.resize(n)
        d = cur.data()
        for i in range(n):
            d[i].id = ids[i]
            d[i].logit = logits[i]
            d[i].p = probs[i]
    elif logits != NULL and ids != NULL:
        n = llama.llama_get_sampled_logits_count_ith(ctx, idx)
        cur.resize(n)
        d = cur.data()
        for i in range(n):
            d[i].id = ids[i]
            d[i].logit = logits[i]
            d[i].p = 0.0
    else:
        logits = llama.llama_get_logits_ith(ctx, idx)
        if logits == NULL:
            return _SAMPLE_NO_LOGITS
        n = <uint32_t>n_vocab
        cur.resize(n)
        d = cur.data()
        for i in range(n):
            d[i].id = <llama.llama_token>i
            d[i].logit = logits[i]
            d[i].p = 0.0

    cdef llama.llama_token_data_array cur_p
    cur_p.data = cur.data()
    cur_p.size = cur.size()
    cur_p.selected = -1
    cur_p.sorted = False

    llama.llama_sampler_apply(smpl, &cur_p)

    # cur_p.data may now point at a sampler-owned buffer
    if cur_p.selected < 0 or cur_p.selected >= <int64_t>cur_p.size:
        return _SAMPLE_NONE_SELECTED

    token = cur_p.data[cur_p.selected].id
    llama.llama_sampler_accept(smpl, token)
    out[0] = token
    return 0


cdef bint _same_sampler_shape(llama.llama_sampler * a, llama.llama_sampler * b):
    cdef int32_t i, n
    if a.iface != b.iface:
        return False
    if strcmp(llama.llama_sampler_name(a), b"chain") == 0:
        n = llama.llama_sampler_chain_n(a)
        if n != llama.llama_sampler_chain_n(b):
            return False
        for i in range(n):
            if not _same_sampler_shape(llama.llama_sampler_chain_get(a, i), llama.llama_sampler_chain_get(b, i)):
                return False
    return True


cdef class LlamaSampler:
    """cython wrapper for llama.llama_sampler."""
    cdef llama.llama_sampler * ptr
    cdef LlamaSamplerChainParams params
    cdef bint owner
    # Weak reference to the LlamaContext this chain was attached to for
    # backend sampling. llama.cpp initialises the chain for that context's
    # graph and never resets it, so the binding lasts for the chain's life.
    cdef object _bound_ctx
    # True while a context holds this chain's pointer
    cdef bint _attached
    # candidate buffer reused across sample() calls
    cdef std_vector[llama.llama_token_data] _cur
    # vocabs whose raw pointer a link holds (grammar, dry, infill)
    cdef list _keepalive
    # the chain a chain_get() view borrows its link from
    cdef object _parent
    # 1 while a GIL-released call runs on this chain; close() and a second call raise
    cdef public int _n_busy  # public so tests can simulate an in-flight call

    cdef int _check_open(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("LlamaSampler is closed")
        # a chain_get() view borrows its link from the chain
        if self._parent is not None and (<LlamaSampler>self._parent).ptr is NULL:
            raise RuntimeError("the sampler chain this link belongs to is closed")
        return 0

    def __cinit__(self):
        self.ptr = NULL
        self.owner = True
        self._bound_ctx = None
        self._attached = False
        self._keepalive = []
        self._parent = None
        self._n_busy = 0

    def __init__(self, params: Optional[LlamaSamplerChainParams] = None):
        cdef LlamaSamplerChainParams _params
        if not params:
            _params = LlamaSamplerChainParams()
        else:
            _params = params
        self.params = _params
        self.ptr = llama.llama_sampler_chain_init(_params.p)

        if self.ptr is NULL:
            raise ValueError("Failed to init Sampler")

    def __dealloc__(self):
        if self.ptr is not NULL and self.owner is True:
            llama.llama_sampler_free(self.ptr)
            self.ptr = NULL

    def close(self):
        """Release the underlying sampler immediately. Idempotent."""
        if self._attached:
            raise RuntimeError(
                "sampler is attached to a context for backend sampling; "
                "detach it with ctx.set_sampler(seq_id, None) or close the context first")
        if self._n_busy:
            raise RuntimeError("LlamaSampler is in use by a native call; close it after that call returns")
        if self.ptr is not NULL and self.owner is True:
            llama.llama_sampler_free(self.ptr)
            self.ptr = NULL

    cdef int _enter_busy(self) except -1:
        # The chain and its candidate buffer are not thread-safe; pair with _n_busy -= 1.
        if self._n_busy:
            raise RuntimeError("LlamaSampler is in use by a native call on another thread")
        self._n_busy += 1
        return 0

    cdef int _check_unbound(self) except -1:
        if self._bound_ctx is not None:
            raise RuntimeError(
                "chain is bound to a context for backend sampling and cannot be "
                "modified; build a new chain instead")
        return 0

    cdef bint _is_chain(self):
        # llama_sampler_chain_* cast ctx to a chain without checking the type
        return self.ptr is not NULL and llama.llama_sampler_chain_get(self.ptr, -1) is not NULL

    cdef int _check_chain(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("Sampler is closed")
        if not self._is_chain():
            raise ValueError("sampler is not a chain; build links on a LlamaSampler()")
        return 0

    cdef int _chain_add(self, llama.llama_sampler * link, str what=None) except -1:
        # takes ownership of link, freeing it if the chain cannot accept it
        if self._bound_ctx is not None or not self._is_chain():
            if link is not NULL:
                llama.llama_sampler_free(link)
            self._check_chain()
            self._check_unbound()
        # A NULL link (e.g. a grammar that failed to parse) crashes the next sample().
        if link is NULL:
            raise ValueError(what or "llama.cpp rejected the sampler parameters")
        llama.llama_sampler_chain_add(self.ptr, link)
        return 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def name(self) -> str:
        """Get sampler name"""
        self._check_open()
        return llama.llama_sampler_name(self.ptr).decode()

    def __len__(self) -> int:
        """Number of chain links added so far."""
        if not self._is_chain():
            return 0
        return llama.llama_sampler_chain_n(self.ptr)

    def chain_get(self, int i) -> LlamaSampler:
        """Return chain link ``i`` as a non-owning view.

        The returned sampler is borrowed: it stays owned by this chain and
        must not outlive it. Useful for reading ``name()`` back to confirm
        the chain was assembled as intended.
        """
        self._check_open()
        self._check_chain()
        cdef int n = llama.llama_sampler_chain_n(self.ptr)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"chain index {i} out of range (chain has {n} links)")

        cdef llama.llama_sampler * link = llama.llama_sampler_chain_get(self.ptr, i)
        if link is NULL:
            raise RuntimeError(f"Failed to get chain link {i}")

        cdef LlamaSampler view = LlamaSampler.__new__(LlamaSampler)
        view.ptr = link
        view.owner = False  # the chain frees it, not us
        view.params = self.params
        view._keepalive = list(self._keepalive)
        view._parent = self
        return view

    def chain_remove(self, int i) -> LlamaSampler:
        """Detach chain link ``i`` and return it, transferring ownership.

        The chain no longer frees the link; the returned object does.
        """
        self._check_open()
        self._check_chain()
        cdef int n = llama.llama_sampler_chain_n(self.ptr)
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"chain index {i} out of range (chain has {n} links)")

        self._check_unbound()
        cdef llama.llama_sampler * link = llama.llama_sampler_chain_remove(self.ptr, i)
        if link is NULL:
            raise RuntimeError(f"Failed to remove chain link {i}")

        cdef LlamaSampler detached = LlamaSampler.__new__(LlamaSampler)
        detached.ptr = link
        detached.owner = True  # ownership transferred out of the chain
        detached.params = self.params
        detached._keepalive = list(self._keepalive)
        return detached

    def accept(self, llama.llama_token token):
        """Accept llama token"""
        self._check_open()
        cdef llama.llama_sampler * smpl_ptr = self.ptr
        cdef llama.llama_token tok = token
        self._enter_busy()
        try:
            with nogil:
                llama.llama_sampler_accept(smpl_ptr, tok)
        finally:
            self._n_busy -= 1

    # cdef void llama_sampler_apply (llama_sampler * smpl, llama_token_data_array * cur_p)

    def reset(self):
        """Reset sampler"""
        self._check_open()
        llama.llama_sampler_reset(self.ptr)

    def clone(self) -> LlamaSampler:
        """clone sampler"""
        self._check_open()
        cdef llama.llama_sampler * smplr = llama.llama_sampler_clone(self.ptr)
        if smplr is NULL:
            raise RuntimeError("llama_sampler_clone returned NULL")
        cdef LlamaSampler wrapper = LlamaSampler.__new__(LlamaSampler)
        wrapper.ptr = smplr
        wrapper.owner = True
        wrapper._keepalive = list(self._keepalive)
        return wrapper

    def copy_to(self, LlamaSampler dst not None):
        """Copy this sampler's mutable state (RNG, history) into ``dst``.

        ``dst`` must be the same sampler type with the same configuration.
        """
        self._check_open()
        dst._check_open()
        # llama_sampler_copy aborts the process on a type or chain-shape mismatch
        if not _same_sampler_shape(self.ptr, dst.ptr):
            raise TypeError("cannot copy state between samplers of different types or chain layouts")
        llama.llama_sampler_copy(self.ptr, dst.ptr)

    def get_seed(self) -> int:
        """Returns the seed used by the sampler if applicable, LLAMA_DEFAULT_SEED otherwise"""
        self._check_open()
        return llama.llama_sampler_get_seed(self.ptr)

    def add_greedy(self):
        """Add greedy sampling chain link

        This should be at the end of the chain.
        """
        self._chain_add(llama.llama_sampler_init_greedy())

    def add_dist(self, uint32_t seed):
        """Add dist sampling chain link

        This should be at the end of the chain.
        """
        self._check_open()
        self._chain_add(llama.llama_sampler_init_dist(seed))

    # DEPRECATED
    # def add_softmax(self):
    #     """Sorts candidate tokens by their logits in descending order and calculate probabilities based on logits."""
    #     llama.llama_sampler_chain_add(
    #         self.ptr, llama.llama_sampler_init_softmax())

    def add_top_k(self, int32_t k):
        """Add Top-K sampling chain link.

        Described in academic paper "The Curious Case of Neural Text Degeneration" https:#arxiv.org/abs/1904.09751"""
        self._chain_add(llama.llama_sampler_init_top_k(k))

    def add_top_p(self, float p, size_t min_keep):
        """Add Nucleus sampling chain link.

        Described in academic paper "The Curious Case of Neural Text Degeneration" https:#arxiv.org/abs/1904.09751"""
        self._chain_add(llama.llama_sampler_init_top_p(p, min_keep))

    def add_min_p(self, float p, size_t min_keep):
        """Add Minimum P sampling.

        Described in https:#github.com/ggerganov/llama.cpp/pull/3841"""
        self._chain_add(llama.llama_sampler_init_min_p(p, min_keep))

    def add_typical(self, float p, size_t min_keep):
        """Add Locally Typical Sampling implementation.

        Described in the paper https:#arxiv.org/abs/2202.00666."""
        self._chain_add(llama.llama_sampler_init_typical(p, min_keep))

    def add_temp(self, float t):
        """Add temperature sampling chain link.

        Updates the logits `l_i = l_i/t`. When `t <= 0.0f`,
        the maximum logit is kept at its original value, the rest are set to -inf."""
        self._chain_add(llama.llama_sampler_init_temp(t))

    def add_temp_ext(self, float t, float delta, float exponent):
        """Add Dynamic temperature implementation sampling chain link

        Described in the paper https:#arxiv.org/abs/2309.02772."""
        self._chain_add(llama.llama_sampler_init_temp_ext(t, delta, exponent))

    def add_xtc(self, float p, float t, size_t min_keep, uint32_t seed):
        """Add XTC sampler chain link

        Described in https://github.com/oobabooga/text-generation-webui/pull/6335"""
        self._chain_add(llama.llama_sampler_init_xtc(p, t, min_keep, seed))

    def add_mirostat(self, int n_vocab, uint32_t seed, float tau, float eta, int m):
        """Mirostat 1.0 algorithm described in the paper https://arxiv.org/abs/2007.14966.

        Uses tokens instead of words.

        Args:
            n_vocab: Size of the vocabulary.
            seed: Random seed for sampling.
            tau: The target cross-entropy (or surprise) value. A higher value
                corresponds to more surprising or less predictable text.
            eta: The learning rate used to update `mu` based on the error between
                the target and observed surprisal. Larger values update faster.
            m: The number of tokens considered in the estimation of `s_hat`.
                The paper uses m=100, but other values can be experimented with.
        """
        self._chain_add(llama.llama_sampler_init_mirostat(n_vocab, seed, tau, eta, m))

    def add_mirostat_v2(self, uint32_t seed, float tau, float eta):
        """Mirostat 2.0 algorithm described in the paper https://arxiv.org/abs/2007.14966.

        Uses tokens instead of words. This is a simplified version of Mirostat
        that doesn't require the vocabulary size or m parameter.

        Args:
            seed: Random seed for sampling.
            tau: The target cross-entropy (or surprise) value. A higher value
                corresponds to more surprising or less predictable text.
            eta: The learning rate used to update `mu` based on the error between
                the target and observed surprisal. Larger values update faster.
        """
        self._chain_add(llama.llama_sampler_init_mirostat_v2(seed, tau, eta))

    def add_top_n_sigma(self, float n):
        """Top-n-sigma sampling (https://arxiv.org/pdf/2411.07641).

        Keeps only tokens whose logit is within ``n`` standard deviations of
        the maximum logit. Unlike top-k/top-p this threshold adapts to the
        shape of the distribution, so it stays stable across temperatures.

        Args:
            n: Number of standard deviations. <= 0.0 disables the sampler.
        """
        self._chain_add(llama.llama_sampler_init_top_n_sigma(n))

    def add_adaptive_p(self, float target, float decay, uint32_t seed):
        """Adaptive-p sampling (https://github.com/ggml-org/llama.cpp/pull/17927).

        Tracks the sampled tokens' probabilities over time and steers the
        truncation threshold towards ``target``, so the effective nucleus
        widens on uncertain steps and narrows on confident ones.

        Args:
            target: Target probability to converge on.
            decay: Smoothing factor for the running estimate; smaller values
                adapt more slowly.
            seed: Random seed for sampling.
        """
        self._chain_add(llama.llama_sampler_init_adaptive_p(target, decay, seed))

    def add_dry(self, LlamaVocab vocab not None, float dry_multiplier,
                float dry_base, int32_t dry_allowed_length, int32_t dry_penalty_last_n,
                seq_breakers: Optional[Sequence[str]] = None):
        """DRY (Don't Repeat Yourself) repetition sampler.

        Designed by p-e-w; penalises tokens that would extend a sequence
        already seen in the context, with the penalty growing exponentially
        in the length of the repeated run. Unlike the penalties sampler it
        targets repeated *phrases* rather than repeated individual tokens.

        Args:
            vocab: Model vocabulary.
            dry_multiplier: Penalty scale. 0.0 disables the sampler.
            dry_base: Exponential base for the penalty growth.
            dry_allowed_length: Repetitions up to this length are not penalised.
            dry_penalty_last_n: How many recent tokens to scan. 0 disables the
                sampler, and since llama.cpp v0.3.0 so does any negative value:
                the "whole context" sentinel is gone, so resolve that intent to
                a concrete window before calling.
            seq_breakers: Strings that reset the repetition tracking, e.g.
                ``["\\n", ":", "\\"", "*"]``. Defaults to no breakers.
        """
        cdef list breakers = [s.encode("utf-8") for s in (seq_breakers or [])]
        cdef size_t num_breakers = len(breakers)
        cdef const char ** breaker_array = NULL

        if num_breakers > 0:
            breaker_array = <const char **>malloc(num_breakers * sizeof(char *))
            if breaker_array == NULL:
                raise MemoryError("Failed to allocate DRY sequence breaker array")

        try:
            # `breakers` holds the bytes objects alive for the duration of the
            # call; llama.cpp copies them into the sampler's own storage.
            for i in range(num_breakers):
                breaker_array[i] = <const char *>(<bytes>breakers[i])
            vocab._check_open()
            self._keepalive.append(vocab)
            self._chain_add(llama.llama_sampler_init_dry(
                    vocab.ptr,
                    dry_multiplier,
                    dry_base,
                    dry_allowed_length,
                    dry_penalty_last_n,
                    breaker_array,
                    num_breakers,
                ))
        finally:
            if breaker_array != NULL:
                free(breaker_array)

    def add_grammar(self, LlamaVocab vocab not None, str grammar_str, str grammar_root):
        """Add grammer chain link"""
        vocab._check_open()
        self._keepalive.append(vocab)
        self._chain_add(llama.llama_sampler_init_grammar(
                vocab.ptr, grammar_str.encode(), grammar_root.encode()),
            f"invalid grammar, or no rule named {grammar_root!r}")

    def add_grammar_lazy_patterns(self, LlamaVocab vocab not None, str grammar_str,
                                  str grammar_root,
                                  trigger_patterns: Optional[Sequence[str]] = None,
                                  trigger_tokens: Optional[Sequence[int]] = None):
        """Lazy grammar chain link, activated by a trigger pattern or token.

        Unlike :meth:`add_grammar`, the grammar stays dormant until the
        generated text matches one of ``trigger_patterns`` or one of
        ``trigger_tokens`` is sampled. This is how llama.cpp implements
        constrained tool calling: the model writes free prose, then the
        grammar clamps down once it starts emitting a tool call.

        Args:
            vocab: Model vocabulary.
            grammar_str: GBNF grammar text.
            grammar_root: Name of the grammar's root rule.
            trigger_patterns: Full-match regex patterns; each must match the
                entire trigger prefix, so anchor them accordingly (e.g.
                ``".*?(<tool_call>)[\\\\s\\\\S]*"``).
            trigger_tokens: Token ids that activate the grammar directly.
        """
        cdef list patterns = [p.encode("utf-8") for p in (trigger_patterns or [])]
        cdef size_t num_patterns = len(patterns)
        cdef list tokens = list(trigger_tokens or [])
        cdef size_t num_tokens = len(tokens)
        cdef const char ** pattern_array = NULL
        cdef llama.llama_token * token_array = NULL

        if num_patterns > 0:
            pattern_array = <const char **>malloc(num_patterns * sizeof(char *))
            if pattern_array == NULL:
                raise MemoryError("Failed to allocate trigger pattern array")
        if num_tokens > 0:
            token_array = <llama.llama_token *>malloc(
                num_tokens * sizeof(llama.llama_token))
            if token_array == NULL:
                free(pattern_array)
                raise MemoryError("Failed to allocate trigger token array")

        try:
            for i in range(num_patterns):
                pattern_array[i] = <const char *>(<bytes>patterns[i])
            for i in range(num_tokens):
                token_array[i] = tokens[i]
            vocab._check_open()
            self._keepalive.append(vocab)
            self._chain_add(llama.llama_sampler_init_grammar_lazy_patterns(
                    vocab.ptr,
                    grammar_str.encode(),
                    grammar_root.encode(),
                    pattern_array,
                    num_patterns,
                    token_array,
                    num_tokens,
                ), f"invalid grammar, or no rule named {grammar_root!r}")
        finally:
            if pattern_array != NULL:
                free(pattern_array)
            if token_array != NULL:
                free(token_array)

    def add_penalties(self,
         int n_vocab,          # vocabulary size (only used by the backend sampling path)
         int penalty_last_n,   # last n tokens to penalize (0 = disable penalty, -1 = context size)
       float penalty_repeat,   # must be > 0.0, 1.0 = disabled
       float penalty_freq,     # must be finite, 0.0 = disabled
       float penalty_present): # must be finite, 0.0 = disabled
        """Add penalties chain link"""
        self._chain_add(llama.llama_sampler_init_penalties(
                n_vocab,
                penalty_last_n,
                penalty_repeat,
                penalty_freq,
                penalty_present,
            ))

    def add_logit_bias(self, int n_vocab, logit_biases: list):
        """Add logit bias sampler to modify token probabilities.

        Applies additive biases to specific token logits before sampling.
        Positive bias increases probability, negative decreases it.

        Args:
            n_vocab: Size of the vocabulary.
            logit_biases: List of (token_id, bias) tuples. Each tuple contains
                a token ID (int) and a bias value (float) to add to that token's logit.

        Example:
            # Increase probability of token 123, decrease token 456
            sampler.add_logit_bias(vocab_size, [(123, 5.0), (456, -5.0)])
        """
        cdef int n_logit_bias = len(logit_biases)
        cdef llama.llama_logit_bias* bias_array = NULL

        # Backend sampling GGML_ASSERTs on an out-of-vocab token (aborts the process).
        for token, _ in logit_biases:
            if not 0 <= token < n_vocab:
                raise ValueError(f"logit bias token {token} out of range [0, {n_vocab})")

        if n_logit_bias > 0:
            bias_array = <llama.llama_logit_bias*>malloc(
                n_logit_bias * sizeof(llama.llama_logit_bias))
            if bias_array == NULL:
                raise MemoryError("Failed to allocate logit bias array")

            try:
                for i, (token, bias) in enumerate(logit_biases):
                    bias_array[i].token = token
                    bias_array[i].bias = bias

                self._chain_add(llama.llama_sampler_init_logit_bias(
                        n_vocab, n_logit_bias, bias_array))
            finally:
                free(bias_array)
        else:
            self._chain_add(llama.llama_sampler_init_logit_bias(n_vocab, 0, NULL))

    def add_suppress_tokens(self, LlamaVocab vocab not None) -> None:
        """Bias the model's suppress tokens to -inf, as upstream ``common_sampler`` does.

        Adds no link when the model declares none (``tokenizer.ggml.suppress_tokens``).
        """
        cdef int32_t n = 0
        vocab._check_open()
        cdef const llama.llama_token * toks = llama.llama_vocab_get_suppress_tokens(vocab.ptr, &n)
        if toks is NULL or n <= 0:
            return
        cdef llama.llama_logit_bias * bias = <llama.llama_logit_bias *>malloc(n * sizeof(llama.llama_logit_bias))
        if bias is NULL:
            raise MemoryError("Failed to allocate suppress-token bias array")
        cdef int32_t i
        try:
            for i in range(n):
                bias[i].token = toks[i]
                bias[i].bias = -INFINITY
            self._chain_add(llama.llama_sampler_init_logit_bias(vocab.n_vocab, n, bias))
        finally:
            free(bias)

    def add_infill(self, LlamaVocab vocab not None):
        """This sampler is meant to be used for fill-in-the-middle infilling

        it's supposed to be used after top_k + top_p sampling

        1. if the sum of the EOG probs times the number of candidates is higher than the sum of the other probs -> pick EOG
        2. combine probs of tokens that have the same prefix

        example:

        - before:
          "hel":   0.5
          "hell":  0.2
          "hello": 0.1
          "dummy": 0.1

        - after:
          "hel":   0.8
          "dummy": 0.1

        3. discard non-EOG tokens with low prob
        4. if no tokens are left -> pick EOT
        """
        vocab._check_open()
        self._keepalive.append(vocab)
        self._chain_add(llama.llama_sampler_init_infill(vocab.ptr)
        )


    def sample(self, LlamaContext ctx not None, int idx) -> int:
        """Sample and accept a token from the idx-th output of the last evaluation.

        Equivalent to ``llama_sampler_sample``, which aborts the process
        where this raises.

        Raises:
            ValueError: ``idx`` has no logits, or the chain selected no token
                (it has no selecting link, or a later link changed the
                candidates).
            RuntimeError: the sampler or context is closed.
        """
        # a bound chain skips its backend links on the CPU, so it would
        # silently sample wrong on any other context
        if self._bound_ctx is not None and self._bound_ctx() is not ctx:
            raise ValueError(
                "chain is bound to another context for backend sampling; "
                "use sampler.clone() with this context")
        if self.ptr is NULL:
            raise RuntimeError("Sampler is closed")
        ctx._check_open()
        # grammar, DRY and infill links read their vocab; it is freed with its model
        for obj in self._keepalive:
            if isinstance(obj, LlamaVocab):
                (<LlamaVocab>obj)._check_open()
        cdef llama.llama_sampler * smpl_ptr = self.ptr
        cdef llama.llama_context * ctx_ptr = ctx.ptr
        cdef int32_t idx_c = idx
        cdef int32_t n_vocab = llama.llama_vocab_n_tokens(
            llama.llama_model_get_vocab(llama.llama_get_model(ctx_ptr)))
        cdef llama.llama_token result = llama.LLAMA_TOKEN_NULL
        cdef int rc
        self._enter_busy()
        try:
            ctx._enter()  # reads the context's logits and backend sampling state
        except BaseException:
            self._n_busy -= 1
            raise
        try:
            with nogil:
                rc = _sampler_sample(smpl_ptr, ctx_ptr, idx_c, n_vocab, &self._cur, &result)
        finally:
            self._n_busy -= 1
            ctx._release()
        if rc == _SAMPLE_NO_LOGITS:
            raise ValueError(f"no logits for output {idx}: index out of range, or its batch.logits flag was not set")
        if rc == _SAMPLE_NONE_SELECTED:
            raise ValueError(
                "sampler chain selected no token: end it with a selecting sampler "
                "(greedy, dist, mirostat, mirostat_v2 or adaptive_p) and add no "
                "filters after it")
        return result

    def _sample_upstream(self, LlamaContext ctx, int idx) -> int:
        """``llama_sampler_sample`` itself: the reference :meth:`sample` must
        match. Test use only; aborts the process where :meth:`sample` raises."""
        self._check_open()
        cdef llama.llama_token result
        with nogil:
            result = llama.llama_sampler_sample(self.ptr, ctx.ptr, idx)
        return result


    #
    # Performance utils
    #
    # NOTE: Used by llama.cpp examples, avoid using in third-party apps. Instead, do your own performance measurements.
    #


    def get_perf_data(self):
        """Get sampler performance data as a dictionary.

        NOTE: only works with samplers constructed via llama_sampler_chain_init.

        Returns a dict with keys: t_sample_ms, n_sample.
        """
        self._check_open()
        cdef llama.llama_perf_sampler_data data = llama.llama_perf_sampler(self.ptr)
        return {
            "t_sample_ms": data.t_sample_ms,
            "n_sample": data.n_sample,
        }

    def print_perf_data(self):
        """
        # NOTE: the following work only with samplers constructed via llama_sampler_chain_init
        """
        self._check_open()
        llama.llama_perf_sampler_print(self.ptr)

    def reset_perf_data(self):
        """
        # NOTE: the following work only with samplers constructed via llama_sampler_chain_init
        """
        self._check_open()
        llama.llama_perf_sampler_reset(self.ptr)




cdef class LlamaAdapterLora:
    """A LoRA adapter loaded against a :class:`LlamaModel`.

    The adapter is owned by the model that loaded it: ``~llama_model``
    deletes every adapter registered to it, so the pointer here dangles the
    moment that model is freed. ``_model`` keeps the parent alive for as
    long as any adapter borrowed from it, which makes the natural one-liner
    ``LlamaModel(path).lora_adapter_init(lora)`` safe -- without it the
    temporary model is collected on the same line and every accessor below
    dereferences freed memory.
    """
    cdef llama.llama_adapter_lora * ptr
    cdef bint owner
    # Strong reference to the owning LlamaModel. Never None for adapters
    # produced by LlamaModel.lora_adapter_init().
    cdef readonly object model

    cdef int _check_open(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("LlamaAdapterLora is closed")
        # llama_model_free deletes every adapter registered to the model
        if self.model is not None and (<LlamaModel>self.model).ptr is NULL:
            raise RuntimeError("LlamaModel is closed")
        return 0

    def __cinit__(self):
        self.ptr = NULL
        self.owner = False
        self.model = None

    def __dealloc__(self):
        # De-allocate if not null and flag is set
        if self.ptr is not NULL and self.owner is True:
            llama.llama_adapter_lora_free(self.ptr)
            self.ptr = NULL

    def close(self):
        """Release the underlying adapter immediately. Idempotent. No-op for
        non-owning instances (which are freed by the owning model).

        Adapters from :meth:`LlamaModel.lora_adapter_init` are model-owned,
        so this is a no-op for them; drop the model to release the memory.
        """
        if self.ptr is not NULL and self.owner is True:
            llama.llama_adapter_lora_free(self.ptr)
            self.ptr = NULL

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __init__(self):
        # Prevent accidental instantiation from normal Python code
        # since we cannot pass a struct pointer into a Python constructor.
        raise TypeError("This class cannot be instantiated directly.")

    @staticmethod
    cdef LlamaAdapterLora from_ptr(llama.llama_adapter_lora *ptr, bint owner=False,
                                   object model=None):
        # Fast call to __new__() that bypasses the __init__() constructor.
        cdef LlamaAdapterLora wrapper = LlamaAdapterLora.__new__(LlamaAdapterLora)
        wrapper.ptr = ptr
        wrapper.owner = owner
        wrapper.model = model
        return wrapper

    # Functions to access the adapter's GGUF metadata scalar values
    # - The functions return the length of the string on success, or -1 on failure
    # - The output string is always null-terminated and cleared on failure
    # - When retrieving a string, an extra byte must be allocated to account for the null terminator
    # - GGUF array values are not supported by these functions

    def meta_val_str(self, str key) -> str:
        """Get metadata value as a string by key name"""
        self._check_open()
        assert key != "", "key must not be an empty string"
        cdef char buf[512]
        cdef int32_t str_len = llama.llama_adapter_meta_val_str(self.ptr, key.encode(), buf, 512)
        if str_len == -1:
            raise ValueError("failed to retrieve metadata value")
            # TODO: log.debug str_len 
        return buf.decode()

    def meta_count(self) -> int:
        """Get the number of metadata key/value pairs"""
        self._check_open()
        return llama.llama_adapter_meta_count(self.ptr)

    def meta_key_by_index(self, int idx = 0) -> str:
        """Get metadata key name by index"""
        self._check_open()
        cdef char buf[512]
        cdef int32_t str_len = llama.llama_adapter_meta_key_by_index(self.ptr, idx, buf, 512)
        if str_len == -1:
            raise ValueError("failed to retrieve metadata key")
        return buf.decode()

    def meta_val_str_by_index(self, int idx = 0) -> str:
        """Get metadata value as a string by index"""
        self._check_open()
        cdef char buf[512]
        cdef int32_t str_len = llama.llama_adapter_meta_val_str_by_index(self.ptr, idx, buf, 512)
        if str_len == -1:
            raise ValueError("failed to retrieve metadata value")
        return buf.decode()

    # aLoRA (activated LoRA) invocation sequence

    @property
    def n_alora_invocation_tokens(self) -> int:
        """Length of the aLoRA invocation sequence; 0 for a plain LoRA."""
        self._check_open()
        return llama.llama_adapter_get_alora_n_invocation_tokens(self.ptr)

    @property
    def alora_invocation_tokens(self) -> list[int]:
        """Token sequence that activates this adapter, empty for a plain LoRA.

        An aLoRA only takes effect once these tokens appear in the prompt.
        """
        self._check_open()
        cdef uint64_t n = llama.llama_adapter_get_alora_n_invocation_tokens(self.ptr)
        cdef const llama.llama_token * toks
        if n == 0:
            return []
        toks = llama.llama_adapter_get_alora_invocation_tokens(self.ptr)
        if toks is NULL:
            return []
        return [toks[i] for i in range(n)]

# -------------------------------------------------------------------------
# functions

cdef void no_log_cb(ggml.ggml_log_level l, const char * x, void * d) noexcept:
    pass

def disable_logging():
    llama.llama_log_set(no_log_cb, NULL)

def chat_builtin_templates() -> list[str]:
    """Get list of built-in chat templates"""
    cdef std_vector[const char *] supported_tmpl
    cdef int32_t res = llama.llama_chat_builtin_templates(NULL, 0)
    assert res > 0
    supported_tmpl.resize(res)
    res = llama.llama_chat_builtin_templates(supported_tmpl.data(), supported_tmpl.size())
    return [name.decode() for name in supported_tmpl]

def ftype_name(ftype: int) -> str:
    """Return the string name of a llama_ftype value, e.g. 'Q8_0'.

    Accepts any ``llama_ftype`` enum value (such as the ``ftype`` field of a
    ``LlamaModelQuantizeParams`` or ``LlamaModel.ftype``). Returns an empty
    string if the type is unknown.
    """
    cdef const char* name = llama.llama_ftype_name(<llama.llama_ftype>ftype)
    if name is NULL:
        return ""
    return name.decode("utf-8")

def ggml_version() -> str:
    return ggml.ggml_version().decode()

def ggml_commit() -> str:
    return ggml.ggml_commit().decode()

def ggml_backend_load_all():
    import os
    from .._internal.backend_dl import libs_to_load
    # ggml's default search paths (executable dir, cwd) won't find backend
    # libs bundled alongside this extension. Always search our package dir.
    # In static builds this harmlessly finds nothing; in dynamic builds it
    # discovers the libggml-cpu-*.so / .dylib variants.
    _dir = os.path.dirname(os.path.abspath(__file__))
    ggml.ggml_backend_load_all_from_path(_dir.encode())
    # Wheel repair tools (auditwheel/delvewheel) place backend libs in a
    # cyllama_<variant>.libs/ directory and rename them with content hashes.
    # ggml's built-in discovery breaks on renamed files, so we load each
    # candidate individually — ggml_backend_load() silently skips files
    # that are not valid backends.
    _site = os.path.dirname(os.path.dirname(_dir))  # site-packages/
    for _path in libs_to_load(_site):
        ggml.ggml_backend_load(_path)

def ggml_backend_unload(str name not None):
    """Unload a dynamically-loaded backend by name and unregister it.

    Only backends that were loaded via ggml_backend_load_all() (i.e.
    GGML_BACKEND_DL builds) can be unloaded.  The *name* must match the
    registry name exactly (e.g. "Vulkan", "CUDA").
    """
    cdef size_t n = ggml.ggml_backend_reg_count()
    cdef bytes bname = name.encode()
    for i in range(n):
        reg = ggml.ggml_backend_reg_get(i)
        if ggml.ggml_backend_reg_name(reg) == bname:
            ggml.ggml_backend_unload(reg)
            return
    raise ValueError(f"backend '{name}' not found in registry")

def ggml_backend_reg_count() -> int:
    """Return the number of registered backend registries."""
    return ggml.ggml_backend_reg_count()

def ggml_backend_reg_names() -> list:
    """Return the names of all registered backend registries."""
    cdef size_t n = ggml.ggml_backend_reg_count()
    names = []
    for i in range(n):
        reg = ggml.ggml_backend_reg_get(i)
        names.append(ggml.ggml_backend_reg_name(reg).decode())
    return names

def ggml_backend_dev_count() -> int:
    """Return the number of available backend devices."""
    return ggml.ggml_backend_dev_count()

def ggml_backend_dev_info() -> list:
    """Return info for all available backend devices.

    Returns a list of dicts with keys: name, description, type,
    memory_free, memory_total (bytes, as the backend reports them).
    Type is one of: 'CPU', 'GPU', 'iGPU', 'ACCEL', 'META'.
    """
    cdef size_t n = ggml.ggml_backend_dev_count()
    cdef size_t free_mem, total_mem
    type_names = {
        ggml.GGML_BACKEND_DEVICE_TYPE_CPU: "CPU",
        ggml.GGML_BACKEND_DEVICE_TYPE_GPU: "GPU",
        ggml.GGML_BACKEND_DEVICE_TYPE_IGPU: "iGPU",
        ggml.GGML_BACKEND_DEVICE_TYPE_ACCEL: "ACCEL",
        ggml.GGML_BACKEND_DEVICE_TYPE_META: "META",
    }
    devices = []
    for i in range(n):
        dev = ggml.ggml_backend_dev_get(i)
        dev_type = ggml.ggml_get_backend_dev_type(dev)
        ggml.ggml_backend_dev_memory(dev, &free_mem, &total_mem)
        devices.append({
            "name": ggml.ggml_backend_dev_name(dev).decode(),
            "description": ggml.ggml_backend_dev_description(dev).decode(),
            "type": type_names.get(dev_type, "unknown"),
            "memory_free": free_mem,
            "memory_total": total_mem,
        })
    return devices

def ggml_time_us() -> int:
    return ggml.ggml_time_us()

def llama_backend_init():
    """Initialize the llama + ggml backend

    If numa is true, use NUMA optimizations
    Call once at the start of the program
    """
    llama.llama_backend_init()

def llama_numa_init(ggml.ggml_numa_strategy numa):
    llama.llama_numa_init(numa)

def llama_time_us() -> int:
    return llama.llama_time_us()

def llama_max_devices() -> int:
    return llama.llama_max_devices()

def llama_supports_mmap() -> bool:
    return llama.llama_supports_mmap()

def llama_supports_mlock() -> bool:
    return llama.llama_supports_mlock()

def llama_supports_gpu_offload() -> bool:
    return llama.llama_supports_gpu_offload()

def llama_supports_rpc() -> bool:
    return llama.llama_supports_rpc()


def llama_version() -> str:
    """llama.cpp version compiled into the loaded library, e.g. ``"0.5.0-dev"``."""
    return llama.llama_version().decode("utf-8")


def llama_print_system_info() -> str:
    """Backend/CPU feature summary from llama.cpp.

    Reports which SIMD extensions and backends the loaded build actually
    uses; the single most useful line to include in a bug report.
    """
    cdef const char * info = llama.llama_print_system_info()
    if info is NULL:
        return ""
    return info.decode("utf-8")


def llama_split_path(str path_prefix, int split_no, int split_count) -> str:
    """Build the filename of one shard of a split GGUF model.

    ``split_no`` is **0-based**; the number written into the name is
    ``split_no + 1``. So ``llama_split_path("/models/ggml-model-q4_0", 1, 4)``
    yields ``"/models/ggml-model-q4_0-00002-of-00004.gguf"``. (The example
    in llama.h is stale and disagrees with its own implementation.)

    Note that loading a split model does not require this: passing the
    first shard to :class:`LlamaModel` makes llama.cpp discover the rest
    from the ``split.count`` metadata key. This is for naming shards
    yourself.
    """
    if split_count < 1:
        raise ValueError(f"split_count must be >= 1, got {split_count}")
    if not 0 <= split_no < split_count:
        raise ValueError(
            f"split_no must be in [0, {split_count}), got {split_no}")

    cdef bytes prefix_bytes = path_prefix.encode("utf-8")
    cdef size_t maxlen = len(prefix_bytes) + 64
    cdef char * buf = <char *>malloc(maxlen)
    if buf == NULL:
        raise MemoryError("Failed to allocate split path buffer")
    try:
        n = llama.llama_split_path(
            buf, maxlen, <const char *>prefix_bytes, split_no, split_count)
        if n <= 0:
            raise RuntimeError("Failed to build split path")
        return buf[:n].decode("utf-8")
    finally:
        free(buf)


def llama_split_prefix(str split_path, int split_no, int split_count) -> Optional[str]:
    """Recover the prefix of a split GGUF shard filename.

    The inverse of :func:`llama_split_path`, and ``split_no`` is 0-based
    the same way:
    ``llama_split_prefix("/models/ggml-model-q4_0-00002-of-00004.gguf", 1, 4)``
    yields ``"/models/ggml-model-q4_0"``.

    Returns ``None`` when ``split_path`` does not match the expected
    ``-%05d-of-%05d.gguf`` form for the given shard numbers.
    """
    cdef bytes path_bytes = split_path.encode("utf-8")
    cdef size_t maxlen = len(path_bytes) + 1
    cdef char * buf = <char *>malloc(maxlen)
    if buf == NULL:
        raise MemoryError("Failed to allocate split prefix buffer")
    try:
        n = llama.llama_split_prefix(
            buf, maxlen, <const char *>path_bytes, split_no, split_count)
        if n <= 0:
            return None
        return buf[:n].decode("utf-8")
    finally:
        free(buf)


def model_save_to_file(LlamaModel model, path: str) -> None:
    """Save a loaded ``LlamaModel`` back to a GGUF file at ``path``.

    Wraps :c:func:`llama_model_save_to_file`. Useful after applying LoRA
    adapters or other in-memory transformations that should be
    persisted. The model is not modified.

    Releases the GIL during the write.
    """
    if model is None or model.ptr is NULL:
        raise ValueError("model has been freed or is NULL")
    cdef bytes path_bytes = path.encode("utf-8")
    cdef const char * path_c = path_bytes
    cdef const llama.llama_model * model_ptr = model.ptr
    model._n_inflight += 1  # model.close() raises until the write returns
    try:
        with nogil:
            llama.llama_model_save_to_file(model_ptr, path_c)
    finally:
        model._n_inflight -= 1


def model_quantize(fname_inp: str, fname_out: str,
                   params: Optional[LlamaModelQuantizeParams] = None) -> None:
    """Quantize a GGUF model file in-place to a smaller ftype.

    Wraps :c:func:`llama_model_quantize`. ``fname_inp`` and ``fname_out``
    are filesystem paths to the input GGUF and the destination file
    respectively; ``params`` controls the target ftype, threading, and
    tensor-type overrides (defaults to
    :c:func:`llama_model_quantize_default_params`).

    Raises ``InterruptedError`` if ``params.abort_callback`` returned True,
    and ``RuntimeError`` if the underlying call otherwise returns non-zero
    (the upstream symbol returns 0 on success and a non-zero error code
    otherwise; the specific code is included in the message).
    """
    cdef LlamaModelQuantizeParams _params = params if params is not None else LlamaModelQuantizeParams()
    cdef bytes inp_bytes = fname_inp.encode("utf-8")
    cdef bytes out_bytes = fname_out.encode("utf-8")
    cdef const char * inp_c = inp_bytes
    cdef const char * out_c = out_bytes
    cdef llama.llama_model_quantize_params c_params = _params.p
    cdef uint32_t rc
    user_abort = _params._abort_callback
    aborted = []

    def poll():
        if user_abort():
            aborted.append(True)
            return True
        return False

    if user_abort is not None:
        # `poll` stays referenced by this frame for the whole call
        c_params.abort_callback = <ggml.ggml_abort_callback>&abort_callback
        c_params.abort_callback_data = <void *>poll
    with nogil:
        rc = llama.llama_model_quantize(inp_c, out_c, &c_params)
    if aborted:
        raise InterruptedError(f"llama_model_quantize aborted by abort_callback (output={fname_out!r})")
    if rc != 0:
        raise RuntimeError(
            f"llama_model_quantize failed with code {rc} "
            f"(input={fname_inp!r}, output={fname_out!r})"
        )

def llama_attach_threadpool(LlamaContext ctx not None, GgmlThreadPool threadpool, GgmlThreadPool threadpool_batch):
    """Same as :meth:`LlamaContext.attach_threadpool`, which keeps the pools alive."""
    ctx.attach_threadpool(threadpool, threadpool_batch)

def llama_detach_threadpool(LlamaContext ctx not None):
    ctx.detach_threadpool()

def llama_batch_get_one(list[int] tokens, int n_past = 0) -> LlamaBatch:
    """Pooled batch of ``tokens`` on seq 0 at positions ``n_past...``; only the last token outputs logits."""
    cdef LlamaBatch batch = _global_batch_pool.get_batch(len(tokens), 0, 1)
    batch.set_batch(tokens, n_past, False)
    return batch

def llama_backend_free():
    """Call once at the end of the program - currently only used for MPI"""
    llama.llama_backend_free()

def llama_flash_attn_type_name(llama.llama_flash_attn_type flash_attn_type) -> str:
    return llama.llama_flash_attn_type_name(flash_attn_type).decode()


#------------------------------------------------------------------------------
# GGUF File Format API
#------------------------------------------------------------------------------

_GGUF_ARR_FORMATS = {
    GGUF_TYPE_UINT8: "B", GGUF_TYPE_INT8: "b", GGUF_TYPE_UINT16: "H", GGUF_TYPE_INT16: "h",
    GGUF_TYPE_UINT32: "I", GGUF_TYPE_INT32: "i", GGUF_TYPE_FLOAT32: "f", GGUF_TYPE_BOOL: "?",
    GGUF_TYPE_UINT64: "Q", GGUF_TYPE_INT64: "q", GGUF_TYPE_FLOAT64: "d",
}


cdef class GGUFContext:
    """
    Wrapper for GGUF file format context.

    GGUF (GGML Universal File Format) is the binary file format used by ggml
    for storing models. It contains:
    - Key-value metadata
    - Tensor information (names, shapes, types, offsets)
    - Tensor data

    Example usage:
        # Read GGUF file
        ctx = GGUFContext.from_file("model.gguf")
        print(f"Version: {ctx.version}")
        print(f"Tensors: {ctx.n_tensors}")
        print(f"Metadata: {ctx.get_all_metadata()}")

        # Create new GGUF
        ctx = GGUFContext.empty()
        ctx.set_val_str("model.name", "MyModel")
        ctx.set_val_u32("model.version", 1)
        ctx.write_to_file("output.gguf")
    """
    cdef gguf.gguf_context * ptr
    cdef bint owner

    def __cinit__(self):
        self.ptr = NULL
        self.owner = False

    def __dealloc__(self):
        if self.ptr != NULL and self.owner:
            gguf.gguf_free(self.ptr)
            self.ptr = NULL

    cdef int _check_open(self) except -1:
        if self.ptr is NULL:
            raise RuntimeError("GGUFContext is closed or was not created with empty()/from_file()")
        return 0

    cdef int _check_key(self, int64_t key_id) except -1:
        # gguf asserts key_id < n_kv, which aborts the process
        cdef int64_t n = gguf.gguf_get_n_kv(self.ptr)
        if key_id < 0 or key_id >= n:
            raise IndexError(f"key id {key_id} is outside [0, {n})")
        return 0

    cdef int _check_tensor(self, int64_t tensor_id) except -1:
        cdef int64_t n = gguf.gguf_get_n_tensors(self.ptr)
        if tensor_id < 0 or tensor_id >= n:
            raise IndexError(f"tensor id {tensor_id} is outside [0, {n})")
        return 0

    def close(self):
        """Release the underlying GGUF context immediately. Idempotent."""
        if self.ptr != NULL and self.owner:
            gguf.gguf_free(self.ptr)
            self.ptr = NULL

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    @staticmethod
    def empty():
        """Create an empty GGUF context."""
        cdef GGUFContext ctx = GGUFContext.__new__(GGUFContext)
        ctx.ptr = gguf.gguf_init_empty()
        if ctx.ptr == NULL:
            raise MemoryError("Failed to create empty GGUF context")
        ctx.owner = True
        return ctx

    @staticmethod
    def from_file(str filename, bint no_alloc=True):
        """
        Load GGUF context from file.

        Args:
            filename: Path to GGUF file
            no_alloc: If True, don't allocate tensor data in memory

        Returns:
            GGUFContext object
        """
        cdef GGUFContext ctx = GGUFContext.__new__(GGUFContext)
        cdef gguf.gguf_init_params params
        params.no_alloc = no_alloc
        params.ctx = NULL

        filename_bytes = filename.encode('utf-8')
        ctx.ptr = gguf.gguf_init_from_file(filename_bytes, params)
        if ctx.ptr == NULL:
            raise IOError(f"Failed to load GGUF file: {filename}")
        ctx.owner = True
        return ctx

    @staticmethod
    def from_fileobj(fileobj, offset=None, bint no_alloc=True):
        """
        Load GGUF context from an open binary file or int fd.

        The GGUF may be embedded in a larger file; ``data_offset`` is then
        relative to the start of that file. The caller's file position is
        unchanged on return.

        Args:
            fileobj: Binary file object with ``fileno()``, or an int fd
            offset: Byte offset of the GGUF. Defaults to the current position.
            no_alloc: If True, don't allocate tensor data in memory

        Returns:
            GGUFContext object
        """
        cdef GGUFContext ctx = GGUFContext.__new__(GGUFContext)
        cdef gguf.gguf_init_params params
        params.no_alloc = no_alloc
        params.ctx = NULL

        # gguf's parser rejects malformed input itself, as for from_file()
        cdef _GgufFileHandle fh = _GgufFileHandle(fileobj, offset, "GGUF", check_header=False)
        try:
            ctx.ptr = gguf.gguf_init_from_file_ptr(fh.fp, params)
        finally:
            fh.close()
        if ctx.ptr == NULL:
            raise IOError("Failed to load GGUF from file object")
        ctx.owner = True
        return ctx

    @staticmethod
    def from_buffer(const unsigned char[::1] data, bint no_alloc=True):
        """
        Load GGUF context from an in-memory buffer.

        Args:
            data: Bytes-like object containing the GGUF file contents
            no_alloc: If True, don't allocate tensor data in memory

        Returns:
            GGUFContext object
        """
        cdef GGUFContext ctx = GGUFContext.__new__(GGUFContext)
        cdef gguf.gguf_init_params params
        params.no_alloc = no_alloc
        params.ctx = NULL

        cdef size_t size = data.shape[0]
        if size == 0:
            raise ValueError("Cannot load GGUF from empty buffer")
        ctx.ptr = gguf.gguf_init_from_buffer(<const void*>&data[0], size, params)
        if ctx.ptr == NULL:
            raise IOError("Failed to load GGUF from buffer")
        ctx.owner = True
        return ctx

    @property
    def version(self) -> int:
        """Get GGUF file version."""
        self._check_open()
        return gguf.gguf_get_version(self.ptr)

    @property
    def alignment(self) -> int:
        """Get tensor data alignment."""
        self._check_open()
        return gguf.gguf_get_alignment(self.ptr)

    @property
    def data_offset(self) -> int:
        """Get offset to tensor data in file."""
        self._check_open()
        return gguf.gguf_get_data_offset(self.ptr)

    @property
    def n_kv(self) -> int:
        """Get number of key-value pairs."""
        self._check_open()
        return gguf.gguf_get_n_kv(self.ptr)

    @property
    def n_tensors(self) -> int:
        """Get number of tensors."""
        self._check_open()
        return gguf.gguf_get_n_tensors(self.ptr)

    def find_key(self, str key) -> int:
        """
        Find key by name.

        Args:
            key: Key name to search for

        Returns:
            Key ID (>= 0) if found, -1 if not found
        """
        self._check_open()
        key_bytes = key.encode('utf-8')
        return gguf.gguf_find_key(self.ptr, key_bytes)

    def get_key(self, int key_id) -> str:
        """Get key name by ID."""
        self._check_open()
        self._check_key(key_id)
        cdef const char * key_c = gguf.gguf_get_key(self.ptr, key_id)
        if key_c == NULL:
            raise ValueError(f"Invalid key ID: {key_id}")
        return key_c.decode('utf-8')

    def get_kv_type(self, int key_id) -> int:
        """Get value type for key."""
        self._check_open()
        self._check_key(key_id)
        return gguf.gguf_get_kv_type(self.ptr, key_id)

    def get_value(self, str key):
        """
        Get value by key name (auto-detects type).

        Args:
            key: Key name

        Returns:
            Value (type depends on GGUF type)
        """
        cdef int64_t key_id = self.find_key(key)
        if key_id < 0:
            raise KeyError(f"Key not found: {key}")

        cdef int vtype = self.get_kv_type(key_id)
        cdef const char * s

        if vtype == gguf.GGUF_TYPE_UINT8:
            return gguf.gguf_get_val_u8(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_INT8:
            return gguf.gguf_get_val_i8(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_UINT16:
            return gguf.gguf_get_val_u16(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_INT16:
            return gguf.gguf_get_val_i16(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_UINT32:
            return gguf.gguf_get_val_u32(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_INT32:
            return gguf.gguf_get_val_i32(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_FLOAT32:
            return gguf.gguf_get_val_f32(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_UINT64:
            return gguf.gguf_get_val_u64(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_INT64:
            return gguf.gguf_get_val_i64(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_FLOAT64:
            return gguf.gguf_get_val_f64(self.ptr, key_id)
        elif vtype == gguf.GGUF_TYPE_BOOL:
            return bool(gguf.gguf_get_val_bool(self.ptr, key_id))
        elif vtype == gguf.GGUF_TYPE_STRING:
            s = gguf.gguf_get_val_str(self.ptr, key_id)
            return s.decode('utf-8') if s != NULL else None
        elif vtype == gguf.GGUF_TYPE_ARRAY:
            return self._get_array_value(key_id)
        else:
            raise ValueError(f"Unknown GGUF type: {vtype}")

    def _get_array_value(self, int64_t key_id):
        """Get array value by key ID."""
        self._check_open()
        self._check_key(key_id)
        cdef int arr_type = gguf.gguf_get_arr_type(self.ptr, key_id)
        cdef size_t n = gguf.gguf_get_arr_n(self.ptr, key_id)
        cdef const char * s
        cdef size_t i

        if arr_type == gguf.GGUF_TYPE_STRING:
            result = []
            for i in range(n):
                s = gguf.gguf_get_arr_str(self.ptr, key_id, i)
                result.append(s.decode('utf-8') if s != NULL else None)
            return result
        else:
            # For numeric arrays, return raw pointer info
            # User would need to use get_arr_data_raw for direct access
            return {"type": arr_type, "length": n}

    def get_all_metadata(self) -> dict:
        """
        Get all key-value metadata as a dictionary.

        Returns:
            Dictionary of all metadata
        """
        result = {}
        cdef int64_t n = self.n_kv
        for i in range(n):
            key = self.get_key(i)
            try:
                result[key] = self.get_value(key)
            except Exception as e:
                # Skip keys that can't be read
                result[key] = f"<error: {e}>"
        return result

    def set_val_str(self, str key, str value):
        """Set string value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        value_bytes = value.encode('utf-8')
        gguf.gguf_set_val_str(self.ptr, key_bytes, value_bytes)

    def set_arr_str(self, str key, list values):
        """Set a string array value."""
        self._check_open()
        encoded = [v.encode('utf-8') for v in values]
        cdef const char ** ptrs = <const char **>malloc(max(len(encoded), 1) * sizeof(char *))
        if ptrs is NULL:
            raise MemoryError()
        cdef Py_ssize_t i
        try:
            for i in range(len(encoded)):
                ptrs[i] = encoded[i]
            gguf.gguf_set_arr_str(self.ptr, key.encode('utf-8'), ptrs, len(encoded))
        finally:
            free(ptrs)

    def set_arr_data(self, str key, int gguf_type, values):
        """Set a numeric or bool array value; ``gguf_type`` is a ``GGUF_TYPE_*`` constant."""
        self._check_open()
        fmt = _GGUF_ARR_FORMATS.get(gguf_type)
        if fmt is None:
            raise ValueError(f"gguf_type {gguf_type} is not a numeric or bool type")
        values = list(values)
        cdef bytes packed = struct.pack(f"<{len(values)}{fmt}", *values)
        cdef const char * data = packed
        gguf.gguf_set_arr_data(self.ptr, key.encode('utf-8'), <gguf.gguf_type>gguf_type, data, len(values))

    def set_val_bool(self, str key, bint value):
        """Set boolean value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_bool(self.ptr, key_bytes, value)

    def set_val_u8(self, str key, int value):
        """Set uint8 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_u8(self.ptr, key_bytes, value)

    def set_val_i8(self, str key, int value):
        """Set int8 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_i8(self.ptr, key_bytes, value)

    def set_val_u16(self, str key, int value):
        """Set uint16 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_u16(self.ptr, key_bytes, value)

    def set_val_i16(self, str key, int value):
        """Set int16 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_i16(self.ptr, key_bytes, value)

    def set_val_u32(self, str key, int value):
        """Set uint32 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_u32(self.ptr, key_bytes, value)

    def set_val_i32(self, str key, int value):
        """Set int32 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_i32(self.ptr, key_bytes, value)

    def set_val_f32(self, str key, float value):
        """Set float32 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_f32(self.ptr, key_bytes, value)

    def set_val_u64(self, str key, int value):
        """Set uint64 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_u64(self.ptr, key_bytes, value)

    def set_val_i64(self, str key, int value):
        """Set int64 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_i64(self.ptr, key_bytes, value)

    def set_val_f64(self, str key, float value):
        """Set float64 value."""
        self._check_open()
        key_bytes = key.encode('utf-8')
        gguf.gguf_set_val_f64(self.ptr, key_bytes, value)

    def remove_key(self, str key) -> int:
        """
        Remove key if it exists.

        Args:
            key: Key name to remove

        Returns:
            Key ID that was removed, or -1 if key didn't exist
        """
        self._check_open()
        key_bytes = key.encode('utf-8')
        return gguf.gguf_remove_key(self.ptr, key_bytes)

    def find_tensor(self, str name) -> int:
        """
        Find tensor by name.

        Args:
            name: Tensor name

        Returns:
            Tensor ID (>= 0) if found, -1 if not found
        """
        self._check_open()
        name_bytes = name.encode('utf-8')
        return gguf.gguf_find_tensor(self.ptr, name_bytes)

    def get_tensor_name(self, int tensor_id) -> str:
        """Get tensor name by ID."""
        self._check_open()
        self._check_tensor(tensor_id)
        cdef const char * name = gguf.gguf_get_tensor_name(self.ptr, tensor_id)
        if name == NULL:
            raise ValueError(f"Invalid tensor ID: {tensor_id}")
        return name.decode('utf-8')

    def get_tensor_type(self, int tensor_id) -> int:
        """Get tensor type (ggml_type enum)."""
        self._check_open()
        self._check_tensor(tensor_id)
        return gguf.gguf_get_tensor_type(self.ptr, tensor_id)

    def get_tensor_offset(self, int tensor_id) -> int:
        """Get tensor data offset in file."""
        self._check_open()
        self._check_tensor(tensor_id)
        return gguf.gguf_get_tensor_offset(self.ptr, tensor_id)

    def get_tensor_size(self, int tensor_id) -> int:
        """Get tensor size in bytes."""
        self._check_open()
        self._check_tensor(tensor_id)
        return gguf.gguf_get_tensor_size(self.ptr, tensor_id)

    def get_all_tensor_info(self) -> list:
        """
        Get information about all tensors.

        Returns:
            List of dicts with tensor info
        """
        result = []
        cdef int64_t n = self.n_tensors
        for i in range(n):
            result.append({
                "id": i,
                "name": self.get_tensor_name(i),
                "type": self.get_tensor_type(i),
                "offset": self.get_tensor_offset(i),
                "size": self.get_tensor_size(i),
            })
        return result

    def write_to_file(self, str filename, bint only_meta=False) -> bool:
        """
        Write GGUF context to file.

        Args:
            filename: Output file path
            only_meta: If True, write only metadata (no tensor data)

        Returns:
            True if successful
        """
        self._check_open()
        filename_bytes = filename.encode('utf-8')
        return gguf.gguf_write_to_file(self.ptr, filename_bytes, only_meta)

    def get_meta_size(self) -> int:
        """Get size of metadata in bytes."""
        self._check_open()
        return gguf.gguf_get_meta_size(self.ptr)

    def __repr__(self):
        if self.ptr is NULL:
            return "<GGUFContext: closed>"
        return f"<GGUFContext: version={self.version}, tensors={self.n_tensors}, kv_pairs={self.n_kv}>"


#------------------------------------------------------------------------------
# JSON Schema to Grammar API
#------------------------------------------------------------------------------

# Re-export from pure Python implementation (no C++ dependency)
from cyllama.utils.json_schema_to_grammar import json_schema_to_grammar


# =============================================================================
# Download API (pure Python implementation)
# =============================================================================

def _get_cache_dir():
    """Get the llama.cpp cache directory."""
    import os
    cache_dir = os.path.expanduser("~/.cache/llama.cpp")
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _split_repo_tag(hf_repo_with_tag):
    """Split 'user/repo:tag' into ('user/repo', 'tag'). Defaults tag to 'latest'.

    Both become URL and cache-file name parts, so they are restricted to safe characters.
    """
    import re
    if ':' in hf_repo_with_tag:
        idx = hf_repo_with_tag.rfind(':')
        repo, tag = hf_repo_with_tag[:idx], hf_repo_with_tag[idx+1:]
    else:
        repo, tag = hf_repo_with_tag, 'latest'
    if not re.fullmatch(r"[\w.-]+(/[\w.-]+)*", repo) or ".." in repo.split("/"):
        raise ValueError(f"invalid repository name: {repo!r}")
    if not re.fullmatch(r"[\w.-]+", tag) or tag in (".", ".."):
        raise ValueError(f"invalid tag: {tag!r}")
    return repo, tag


def _safe_cache_path(cache_dir, name):
    """``cache_dir/name``, refusing a name (from a remote manifest) that would land outside cache_dir."""
    import os
    if not name or os.path.isabs(name) or "\\" in name or ".." in name.replace("\\", "/").split("/"):
        raise ValueError(f"unsafe file name from manifest: {name!r}")
    root = os.path.realpath(cache_dir)
    path = os.path.realpath(os.path.join(root, name))
    if os.path.commonpath([root, path]) != root:
        raise ValueError(f"unsafe file name from manifest: {name!r}")
    return path


def _get_model_endpoint():
    """Get the model endpoint URL (supports LLAMA_CACHE_MODEL_ENDPOINT env var)."""
    import os
    import warnings
    from urllib.parse import urlsplit
    endpoint = os.environ.get('LLAMA_CACHE_MODEL_ENDPOINT', 'https://huggingface.co').rstrip('/')
    parts = urlsplit(endpoint)
    if parts.scheme not in ('http', 'https') or not parts.hostname:
        raise ValueError(f"LLAMA_CACHE_MODEL_ENDPOINT must be an http(s) URL, got {endpoint!r}")
    if parts.scheme == 'http' and parts.hostname not in ('localhost', '127.0.0.1', '::1'):
        warnings.warn(f"model endpoint {endpoint} is plain http: tokens and files travel unencrypted")
    return endpoint


def _opener():
    """urllib opener that drops Authorization when a redirect leaves the original host.

    Hugging Face resolve/ URLs redirect to a CDN; urllib forwards every header.
    """
    from urllib.parse import urlsplit
    from urllib.request import HTTPRedirectHandler, build_opener

    class _StripAuthOnHostChange(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new is not None and urlsplit(newurl).hostname != urlsplit(req.full_url).hostname:
                new.remove_header('Authorization')
            return new

    return build_opener(_StripAuthOnHostChange)


def _url_request(url, headers=None, method='GET', timeout=30):
    """Make an HTTP request using urllib. Returns (status_code, response_headers, body_bytes)."""
    from urllib.request import Request
    from urllib.error import HTTPError, URLError

    req = Request(url, method=method)
    if headers:
        for k, v in headers.items():
            req.add_header(k, v)

    try:
        resp = _opener().open(req, timeout=timeout)
        return resp.status, dict(resp.headers), resp.read()
    except HTTPError as e:
        return e.code, dict(e.headers), e.read() if hasattr(e, 'read') else b''
    except (URLError, OSError):
        return -1, {}, b''


def get_hf_file(hf_repo_with_tag, bearer_token="", offline=False):
    """Get HF file information from HuggingFace repo with optional tag.

    Supports Ollama-style tags:
    - bartowski/Llama-3.2-3B-Instruct-GGUF:q4
    - bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M

    Tag is optional, defaults to "latest".

    Args:
        hf_repo_with_tag: HuggingFace repo with optional :tag suffix
        bearer_token: HuggingFace API token (optional)
        offline: If True, only check local cache

    Returns:
        dict with keys: repo, gguf_file, mmproj_file

    Raises:
        RuntimeError: If manifest fetch fails
    """
    import json
    import os

    repo, tag = _split_repo_tag(hf_repo_with_tag)
    endpoint = _get_model_endpoint()
    cache_dir = _get_cache_dir()

    safe_name = repo.replace('/', '=')
    manifest_path = os.path.join(cache_dir, f"manifest={safe_name}={tag}.json")

    manifest = None

    if not offline:
        url = f"{endpoint}/v2/{repo}/manifests/{tag}"
        headers = {
            'Accept': 'application/json',
            'User-Agent': 'llama-cpp',
        }
        if bearer_token:
            headers['Authorization'] = f'Bearer {bearer_token}'

        try:
            status, _, body = _url_request(url, headers=headers)
            if 200 <= status < 400:
                manifest = json.loads(body)
                with open(manifest_path, 'w') as f:
                    json.dump(manifest, f)
        except Exception:
            pass

    if manifest is None and os.path.exists(manifest_path):
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)

    if manifest is None:
        raise RuntimeError(
            f"Failed to get manifest for {repo}:{tag}"
            + (" (offline mode)" if offline else ""))

    gguf_file = ''
    mmproj_file = ''

    if 'ggufFile' in manifest and manifest['ggufFile']:
        gguf_file = manifest['ggufFile'].get('rfilename', '')
    if 'mmprojFile' in manifest and manifest['mmprojFile']:
        mmproj_file = manifest['mmprojFile'].get('rfilename', '')

    return {
        'repo': repo,
        'gguf_file': gguf_file,
        'mmproj_file': mmproj_file,
    }


def _download_file(url, dest_path, headers=None, max_retries=3):
    """Download a file with ETag caching, resume support, and retry logic.

    Args:
        url: URL to download from
        dest_path: Local destination path
        headers: HTTP headers dict (optional)
        max_retries: Maximum retry attempts

    Returns:
        True if download succeeded or file was already cached
    """
    import os
    import time
    from urllib.request import Request
    from urllib.error import HTTPError, URLError

    if headers is None:
        headers = {}

    etag_path = dest_path + '.etag'
    tmp_path = dest_path + '.downloadInProgress'

    # HEAD request for ETag and Accept-Ranges
    head_status, head_headers, _ = _url_request(url, headers=headers, method='HEAD')
    if head_status < 200 or head_status >= 400:
        return False

    raw_etag = head_headers.get('ETag', '')
    remote_etag = raw_etag.strip('"')
    accepts_ranges = head_headers.get('Accept-Ranges', '').lower() == 'bytes'
    # Resuming needs a strong ETag for If-Range: without one, a file changed
    # upstream would be appended to the old partial download.
    can_resume = accepts_ranges and bool(raw_etag) and not raw_etag.startswith('W/')

    # Check if cached file is still valid via ETag
    if os.path.exists(dest_path) and os.path.exists(etag_path):
        with open(etag_path, 'r') as f:
            cached_etag = f.read().strip()
        if cached_etag == remote_etag and remote_etag:
            return True

    # Download with retry
    for attempt in range(max_retries):
        try:
            resume_from = 0
            if os.path.exists(tmp_path):
                resume_from = os.path.getsize(tmp_path)

            req = Request(url)
            for k, v in headers.items():
                req.add_header(k, v)
            if resume_from > 0 and can_resume:
                req.add_header('Range', f'bytes={resume_from}-')
                req.add_header('If-Range', raw_etag)  # a changed file comes back whole, as 200

            resp = _opener().open(req, timeout=300)
            status = resp.status

            if status not in (200, 206):
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return False

            mode = 'ab' if status == 206 else 'wb'
            with open(tmp_path, mode) as f:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)

            os.replace(tmp_path, dest_path)

            if remote_etag:
                with open(etag_path, 'w') as f:
                    f.write(remote_etag)

            return True

        except (HTTPError, URLError, OSError):
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                return False

    return False


def download_model(model_path=None, url=None, hf_repo=None, hf_file=None,
                   docker_repo=None, bearer_token="", offline=False):
    """Download a model from various sources.

    Args:
        model_path: Local path to save model, OR HuggingFace repo shorthand
        url: Direct URL to download from (optional)
        hf_repo: HuggingFace repo name (optional, can include :tag)
        hf_file: Specific file in HF repo (optional, auto-resolved)
        docker_repo: Docker registry repo (optional)
        bearer_token: HuggingFace API token (optional)
        offline: If True, only use local cache

    Returns:
        True if download succeeded, False otherwise
    """
    import os

    # Auto-detect HuggingFace repo format in model_path
    if model_path and hf_repo is None and url is None:
        path_str = str(model_path)
        is_hf = ('/' in path_str and
            path_str.count('/') == 1 and
            not path_str.startswith(('http://', 'https://', 'file://', '/')) and
            '\\' not in path_str and
            not os.path.exists(path_str))
        if is_hf:
            hf_repo = model_path
            model_path = None

    # Handle Docker repo
    if docker_repo:
        try:
            resolved = resolve_docker_model(docker_repo)
            return bool(resolved)
        except RuntimeError:
            return False

    # Handle HuggingFace repo
    if hf_repo:
        hf_info = get_hf_file(hf_repo, bearer_token, offline)
        repo = hf_info['repo']
        gguf_file = hf_file or hf_info['gguf_file']

        if not gguf_file:
            raise ValueError(f"Could not determine GGUF file for repo: {hf_repo}")

        endpoint = _get_model_endpoint()
        url = f"{endpoint}/{repo}/resolve/main/{gguf_file}"

        if not model_path:
            model_path = _safe_cache_path(_get_cache_dir(), gguf_file)

    if not url:
        return False

    if offline:
        # In offline mode, only check if file exists
        return model_path is not None and os.path.exists(model_path)

    if not model_path:
        return False

    headers = {}
    if bearer_token:
        headers['Authorization'] = f'Bearer {bearer_token}'

    os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)
    return _download_file(url, model_path, headers=headers)


def list_cached_models():
    """List all models in the local cache.

    Returns:
        List of dicts with keys: manifest_path, user, model, tag, size
    """
    import os
    import glob as glob_mod

    cache_dir = _get_cache_dir()
    result = []

    for manifest_path in glob_mod.glob(os.path.join(cache_dir, 'manifest=*.json')):
        basename = os.path.basename(manifest_path)
        # Parse: manifest={user}={model}={tag}.json
        name = basename[len('manifest='):-len('.json')]
        parts = name.split('=')
        if len(parts) >= 3:
            user = parts[0]
            model = parts[1]
            tag = parts[2]
        elif len(parts) == 2:
            user = parts[0]
            model = parts[1]
            tag = 'latest'
        else:
            continue

        result.append({
            'manifest_path': manifest_path,
            'user': user,
            'model': model,
            'tag': tag,
            'size': 0,  # size not tracked in manifest files
        })

    return result


def resolve_docker_model(docker_repo):
    """Resolve and download model from Docker registry.

    Args:
        docker_repo: Docker registry repository (e.g., "registry.example.com/model:tag")

    Returns:
        Local path to downloaded model file

    Raises:
        RuntimeError: If Docker resolution/download fails
    """
    import json
    import os
    import re

    # Parse repo:tag
    if ':' in docker_repo:
        idx = docker_repo.rfind(':')
        repo = docker_repo[:idx]
        tag = docker_repo[idx+1:]
    else:
        repo = docker_repo
        tag = 'latest'

    # Add default prefix if needed
    if '/' not in repo:
        repo = f'ai/{repo}'

    # Authenticate with Docker Hub
    auth_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    status, _, body = _url_request(auth_url)
    if status < 200 or status >= 400:
        raise RuntimeError(f"Docker auth failed for {repo}: HTTP {status}")
    try:
        docker_token = json.loads(body)['token']
    except (json.JSONDecodeError, KeyError) as e:
        raise RuntimeError(f"Docker auth failed for {repo}: {e}")

    headers = {
        'Authorization': f'Bearer {docker_token}',
        'Accept': 'application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json',
    }

    # Fetch manifest
    manifest_url = f"https://registry-1.docker.io/v2/{repo}/manifests/{tag}"
    status, _, body = _url_request(manifest_url, headers=headers)
    if status < 200 or status >= 400:
        raise RuntimeError(f"Docker manifest fetch failed for {repo}:{tag}: HTTP {status}")
    try:
        manifest = json.loads(body)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Docker manifest parse failed for {repo}:{tag}: {e}")

    # Find GGUF layer
    digest = None
    for layer in manifest.get('layers', []):
        media_type = layer.get('mediaType', '')
        if 'gguf' in media_type or 'gguf' in layer.get('annotations', {}).get('org.opencontainers.image.title', ''):
            digest = layer.get('digest', '')
            break

    if not digest:
        raise RuntimeError(f"No GGUF layer found in Docker manifest for {repo}:{tag}")

    if not re.match(r'^sha256:[0-9a-fA-F]{64}$', digest):
        raise RuntimeError(f"Invalid digest format: {digest}")

    # Download blob
    cache_dir = _get_cache_dir()
    safe_name = repo.replace('/', '_')
    dest_path = _safe_cache_path(cache_dir, f"{safe_name}_{tag}.gguf")

    if os.path.exists(dest_path):
        return dest_path

    blob_url = f"https://registry-1.docker.io/v2/{repo}/blobs/{digest}"
    dl_headers = {'Authorization': f'Bearer {docker_token}'}

    if not _download_file(blob_url, dest_path, headers=dl_headers):
        raise RuntimeError(f"Failed to download Docker blob for {repo}:{tag}")

    # The blob is content-addressed: check it is the one the manifest names.
    import hashlib
    h = hashlib.sha256()
    with open(dest_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != digest.split(':', 1)[1].lower():
        os.remove(dest_path)
        raise RuntimeError(f"Docker blob for {repo}:{tag} does not match digest {digest}")

    return dest_path


# N-gram cache: pure Python, re-exported here for existing imports
from cyllama.llama.ngram_cache import NgramCache  # noqa: E402,F401
