"""Load ``llama-imatrix`` output for importance-matrix quantization.

Port of upstream ``common_imatrix_load`` (``common/imatrix-loader.cpp``, GGUF
and legacy binary formats) and of the per-tensor normalization in
``load_imatrix`` (``tools/quantize/quantize.cpp``). cyllama binds nothing from
libcommon, so the file is read here through :class:`GGUFContext`.

Use :meth:`LlamaModelQuantizeParams.load_imatrix` to load a file into quantize
parameters, or :func:`load_imatrix` to inspect or filter the data first.
"""

from __future__ import annotations

import os
import struct
import sys
from array import array
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from .llama_cpp import GGUFContext

_GGML_TYPE_F32 = 0

_KV_DATASETS = "imatrix.datasets"
_KV_CHUNK_COUNT = "imatrix.chunk_count"
_KV_CHUNK_SIZE = "imatrix.chunk_size"
_KV_STATS_SCHEMA = "imatrix.stats_schema"

# upstream's order when the file has no imatrix.stats_schema
_DEFAULT_STATS_SCHEMA = [
    "sum_sq",
    "mean",
    "elements",
    "std_deviation",
    "skewness",
    "kurtosis",
    "gain",
    "h_norm",
    "l2_dist",
    "cossim",
    "pearson",
    "covariance",
]

_SUFFIXES = (".in_sum2", ".in_sum", ".counts", ".stats")  # .in_sum2 before .in_sum


@dataclass
class Imatrix:
    """Normalized importance-matrix data, ready for :class:`LlamaModelQuantizeParams`.

    ``values`` maps a tensor name to its importance values (squared-activation
    sums divided by their counts). ``activations`` and ``statistics`` are
    present only when the file holds them. ``chunk_count`` is 0 if unknown.
    """

    values: Dict[str, array[float]] = field(default_factory=dict)
    activations: Dict[str, array[float]] = field(default_factory=dict)
    statistics: Dict[str, array[float]] = field(default_factory=dict)
    stats_schema: List[str] = field(default_factory=list)
    datasets: List[str] = field(default_factory=list)
    chunk_count: int = 0
    is_legacy: bool = False


@dataclass
class _Entry:
    sums: array[float]
    counts: List[int]
    activations: Optional[array[float]] = None
    stats: Optional[array[float]] = None


def _f32(data: bytes) -> array[float]:
    a = array("f")
    a.frombytes(data)
    if sys.byteorder == "big":  # GGUF and the legacy format are little-endian
        a.byteswap()
    return a


def _read_gguf(path: str, ctx: GGUFContext) -> Tuple[Dict[str, _Entry], Imatrix]:
    if ctx.n_tensors < 1:
        raise ValueError(f"no data in imatrix file {path}")
    out = Imatrix()

    def key(name: str) -> Any:
        return ctx.get_value(name) if ctx.find_key(name) >= 0 else None

    datasets = key(_KV_DATASETS)
    if isinstance(datasets, list):
        out.datasets = [d for d in datasets if d is not None]
    chunk_count = key(_KV_CHUNK_COUNT)
    has_metadata = datasets is not None and chunk_count is not None and key(_KV_CHUNK_SIZE) is not None
    if not has_metadata:
        # quantize.cpp refuses a GGUF imatrix without these keys
        raise ValueError(f"missing imatrix metadata in {path}")
    out.chunk_count = int(chunk_count)
    schema = key(_KV_STATS_SCHEMA)
    out.stats_schema = list(schema) if isinstance(schema, list) else list(_DEFAULT_STATS_SCHEMA)

    parts: Dict[str, Dict[str, int]] = {}
    for i in range(ctx.n_tensors):
        name = ctx.get_tensor_name(i)
        for suffix in _SUFFIXES:
            if name.endswith(suffix) and len(name) > len(suffix):
                parts.setdefault(name[: -len(suffix)], {})[suffix] = i
                break

    entries: Dict[str, _Entry] = {}
    with open(path, "rb") as f:

        def read(tensor_id: int) -> array[float]:
            f.seek(ctx.data_offset + ctx.get_tensor_offset(tensor_id))
            size = ctx.get_tensor_size(tensor_id)
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"truncated tensor data in {path}")
            return _f32(data)

        for name in sorted(parts):
            p = parts[name]
            sum2, counts, in_sum, stats = (p.get(s) for s in (".in_sum2", ".counts", ".in_sum", ".stats"))
            if sum2 is None or counts is None:
                raise ValueError(f"mismatched sums and counts for {name} in {path}")
            if ctx.get_tensor_type(sum2) != _GGML_TYPE_F32 or ctx.get_tensor_type(counts) != _GGML_TYPE_F32:
                raise ValueError(f"sums and counts for {name} must be F32 in {path}")
            if in_sum is not None and ctx.get_tensor_size(in_sum) != ctx.get_tensor_size(sum2):
                raise ValueError(f"mismatched sums and counts for {name} in {path}")
            e = _Entry(sums=read(sum2), counts=[round(c) for c in read(counts)])
            if in_sum is not None:
                e.activations = read(in_sum)
            if stats is not None and ctx.get_tensor_type(stats) == _GGML_TYPE_F32:
                e.stats = read(stats)
            entries[name] = e
    return entries, out


def _read_legacy(path: str) -> Tuple[Dict[str, _Entry], Imatrix]:
    with open(path, "rb") as f:
        data = f.read()
    pos = 0

    def take(n: int) -> bytes:
        nonlocal pos
        if pos + n > len(data):
            raise ValueError(f"truncated legacy imatrix file {path}")
        chunk = data[pos : pos + n]
        pos += n
        return chunk

    def i32() -> int:
        return int(struct.unpack("<i", take(4))[0])

    n_entries = i32() if len(data) >= 4 else 0
    if n_entries < 1:
        raise ValueError(f"no data in imatrix file {path}")
    entries: Dict[str, _Entry] = {}
    for _ in range(n_entries):
        name_len = i32()
        if name_len < 0:
            raise ValueError(f"invalid entry name length in {path}")
        name = take(name_len).split(b"\0", 1)[0].decode("utf-8", errors="replace")
        ncall = i32()
        nval = i32()
        if nval < 1:
            raise ValueError(f"invalid number of values for {name} in {path}")
        entries[name] = _Entry(sums=_f32(take(4 * nval)), counts=[ncall])

    out = Imatrix(is_legacy=True)
    # trailing chunk count + dataset name are optional
    if pos + 4 <= len(data):
        out.chunk_count = i32()
        if pos + 4 <= len(data):
            n = i32()
            if n > 0 and pos + n <= len(data):
                out.datasets.append(take(n).split(b"\0", 1)[0].decode("utf-8", errors="replace"))
    return entries, out


def _normalize(entries: Dict[str, _Entry], out: Imatrix) -> None:
    """quantize.cpp load_imatrix: divide sums (and activations) by their counts."""
    for name, e in entries.items():
        ncounts, nsums = len(e.counts), len(e.sums)
        if ncounts == 0 or nsums == 0:
            continue
        values = array("f", bytes(4 * nsums))
        acts = array("f", bytes(4 * len(e.activations))) if e.activations else None
        if not out.is_legacy:
            ne0 = nsums // ncounts
            for j, count in enumerate(e.counts):
                lo, hi = j * ne0, (j + 1) * ne0
                for i in range(lo, hi):
                    values[i] = e.sums[i] / count if count > 0 else 1.0
                if acts is not None and e.activations is not None:
                    for i in range(lo, hi):
                        acts[i] = e.activations[i] / count if count > 0 else 0.0
        else:
            ncall = e.counts[0]
            for i in range(nsums):
                values[i] = e.sums[i] / ncall if ncall > 0 else e.sums[i]
        out.values[name] = values
        if acts is not None:
            out.activations[name] = acts
        if e.stats:
            out.statistics[name] = e.stats


def load_imatrix(path: Union[str, "os.PathLike[str]"]) -> Imatrix:
    """Load an importance matrix written by ``llama-imatrix`` (GGUF or legacy ``.dat``).

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: the file is malformed, or a GGUF imatrix lacks its metadata.
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    try:
        ctx = GGUFContext.from_file(path)
    except IOError:
        entries, out = _read_legacy(path)
    else:
        with ctx:
            entries, out = _read_gguf(path, ctx)
    _normalize(entries, out)
    return out
