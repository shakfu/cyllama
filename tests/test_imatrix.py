"""cyllama.llama.imatrix: the port of upstream's imatrix loader and normalization."""

import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

import cyllama.llama.llama_cpp as cy
from cyllama.llama.imatrix import load_imatrix

from conftest import ROOT

_F32, _U32, _STRING, _ARRAY = 0, 4, 8, 9  # GGML_TYPE_F32; GGUF_TYPE_*


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path: Path, tensors: dict, kv: dict) -> None:
    """Minimal GGUF v3 writer: F32 1-D tensors; u32, string-array metadata."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, value in kv.items():
        if isinstance(value, int):
            out += _s(key) + struct.pack("<II", _U32, value)
        else:
            out += _s(key) + struct.pack("<IIQ", _ARRAY, _STRING, len(value)) + b"".join(_s(v) for v in value)
    data, offset = b"", 0
    for name, values in tensors.items():
        out += _s(name) + struct.pack("<IQIQ", 1, len(values), _F32, offset)
        blob = struct.pack(f"<{len(values)}f", *values)
        blob += b"\0" * (-len(blob) % 32)
        data += blob
        offset += len(blob)
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + data)


_META = {"imatrix.datasets": ["calib.txt"], "imatrix.chunk_count": 7, "imatrix.chunk_size": 512}


class TestGGUF:
    def test_normalizes_by_counts(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(
            f,
            {
                # two count rows of two columns (e.g. two experts); the second has no samples
                "w.in_sum2": [2.0, 4.0, 6.0, 8.0],
                "w.counts": [2.0, 0.0],
                "w.in_sum": [1.0, 3.0, 5.0, 7.0],
                "w.stats": [0.5, 0.25],
            },
            _META,
        )
        im = load_imatrix(f)
        assert list(im.values["w"]) == [1.0, 2.0, 1.0, 1.0]  # count 0 -> 1
        assert list(im.activations["w"]) == [0.5, 1.5, 0.0, 0.0]  # count 0 -> 0
        assert list(im.statistics["w"]) == [0.5, 0.25]
        assert im.datasets == ["calib.txt"] and im.chunk_count == 7 and not im.is_legacy
        assert im.stats_schema[0] == "sum_sq"  # upstream default order

    def test_stats_schema_from_file(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(f, {"w.in_sum2": [1.0], "w.counts": [1.0]}, {**_META, "imatrix.stats_schema": ["mean"]})
        assert load_imatrix(f).stats_schema == ["mean"]

    def test_missing_metadata_rejected(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(f, {"w.in_sum2": [1.0], "w.counts": [1.0]}, {"imatrix.chunk_count": 1})
        with pytest.raises(ValueError, match="metadata"):
            load_imatrix(f)

    def test_missing_counts_rejected(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(f, {"w.in_sum2": [1.0]}, _META)
        with pytest.raises(ValueError, match="mismatched sums and counts"):
            load_imatrix(f)


class TestLegacy:
    def _write(self, path, ncall, sums, trailer=True):
        name = b"blk.0.attn_q.weight"
        out = struct.pack("<ii", 1, len(name)) + name + struct.pack("<ii", ncall, len(sums))
        out += struct.pack(f"<{len(sums)}f", *sums)
        if trailer:
            out += struct.pack("<ii", 5, 9) + b"calib.txt"
        path.write_bytes(out)

    def test_divides_by_ncall(self, tmp_path):
        f = tmp_path / "im.dat"
        self._write(f, 4, [4.0, 8.0])
        im = load_imatrix(f)
        assert list(im.values["blk.0.attn_q.weight"]) == [1.0, 2.0]
        assert im.is_legacy and im.chunk_count == 5 and im.datasets == ["calib.txt"]
        assert im.activations == {} and im.statistics == {}

    def test_zero_ncall_keeps_sums(self, tmp_path):
        f = tmp_path / "im.dat"
        self._write(f, 0, [4.0, 8.0], trailer=False)
        assert list(load_imatrix(f).values["blk.0.attn_q.weight"]) == [4.0, 8.0]

    def test_truncated_rejected(self, tmp_path):
        f = tmp_path / "im.dat"
        f.write_bytes(struct.pack("<ii", 3, 100) + b"short")
        with pytest.raises(ValueError, match="truncated"):
            load_imatrix(f)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_imatrix(tmp_path / "nope.gguf")


class TestQuantizeParams:
    def test_load_imatrix_sets_fields(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(f, {"w.in_sum2": [2.0], "w.counts": [2.0], "w.in_sum": [4.0], "w.stats": [0.5]}, _META)
        p = cy.LlamaModelQuantizeParams()
        im = p.load_imatrix(f)
        assert p.imatrix == {"w": [1.0]} and p.activations == {"w": [2.0]}
        assert p.statistics == {"w": [0.5]} and p.stats_schema == im.stats_schema

    def test_load_imatrix_clears_absent_fields(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(f, {"w.in_sum2": [2.0], "w.counts": [2.0]}, _META)
        p = cy.LlamaModelQuantizeParams()
        p.activations = {"x": [1.0]}
        p.statistics = {"x": [1.0]}
        p.stats_schema = ["mean"]
        p.load_imatrix(f)
        assert p.activations is None and p.statistics is None and p.stats_schema is None

    def test_load_imatrix_records_metadata(self, tmp_path):
        f = tmp_path / "im.gguf"
        _write_gguf(f, {"w.in_sum2": [2.0], "w.counts": [2.0]}, {**_META, "imatrix.datasets": ["/data/calib.txt"]})
        p = cy.LlamaModelQuantizeParams()
        p.kv_overrides = {"general.name": "mine", "quantize.imatrix.stale": 1}
        p.load_imatrix(f)
        # llama-quantize's keys, basenames only; a previous load's keys are dropped
        assert p.kv_overrides == {
            "general.name": "mine",
            "quantize.imatrix.file": "im.gguf",
            "quantize.imatrix.dataset": "calib.txt",
            "quantize.imatrix.entries_count": 1,
            "quantize.imatrix.chunks_count": 7,
        }

    def test_setters(self):
        p = cy.LlamaModelQuantizeParams()
        assert p.activations is None and p.statistics is None and p.stats_schema is None
        p.activations = {"w": [1.0, 2.0]}
        p.statistics = {"w": [3.0]}
        p.stats_schema = ["mean", "gain"]
        assert p.activations == {"w": [1.0, 2.0]} and p.statistics == {"w": [3.0]}
        assert p.stats_schema == ["mean", "gain"]
        with pytest.raises(TypeError, match="activations"):
            p.activations = [1.0]


def _upstream(tool: str) -> str | None:
    env = os.environ.get("CYLLAMA_UPSTREAM_BIN")
    return shutil.which(tool, path=env) if env else shutil.which(tool)


_IMATRIX, _QUANTIZE = _upstream("llama-imatrix"), _upstream("llama-quantize")


@pytest.mark.slow
@pytest.mark.skipif(
    not (_IMATRIX and _QUANTIZE),
    reason="llama-imatrix and llama-quantize not found: run `make llama-quantize`, "
    "set CYLLAMA_UPSTREAM_BIN, or add them to PATH",
)
def test_matches_llama_quantize(model_path, tmp_path):
    """cyllama and llama-quantize write the same file from the same imatrix."""
    assert _IMATRIX and _QUANTIZE
    calib = tmp_path / "calib.txt"
    calib.write_text((ROOT / "README.md").read_text()[:20000])
    imatrix = tmp_path / "im.gguf"
    run = dict(check=True, capture_output=True, timeout=600)
    subprocess.run(
        [
            _IMATRIX,
            "-m",
            model_path,
            "-f",
            str(calib),
            "-o",
            str(imatrix),
            "-c",
            "128",
            "--chunks",
            "2",
        ],
        **run,
    )
    upstream, ours = tmp_path / "up.gguf", tmp_path / "cy.gguf"
    subprocess.run(
        [
            _QUANTIZE,
            "--allow-requantize",
            "--imatrix",
            str(imatrix),
            model_path,
            str(upstream),
            "Q4_K_M",
        ],
        **run,
    )

    p = cy.LlamaModelQuantizeParams()
    p.ftype = 15  # LLAMA_FTYPE_MOSTLY_Q4_K_M
    p.allow_requantize = True
    p.load_imatrix(imatrix)
    cy.model_quantize(model_path, str(ours), p)

    # metadata included: load_imatrix records the same quantize.imatrix.* keys
    assert upstream.read_bytes() == ours.read_bytes()
