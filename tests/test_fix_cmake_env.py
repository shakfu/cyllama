"""CMakeLists.txt parses boolean env vars as scripts/manage.py getenv() does."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CASES = {
    "1": "ON",
    "0": "OFF",
    "ON": "ON",
    "on": "ON",
    "TRUE": "ON",
    "yes": "ON",
    "OFF": "OFF",
    "false": "OFF",
    "no": "OFF",
    "2": "ON",
}

pytestmark = pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake not installed")


def _function_source():
    text = (ROOT / "CMakeLists.txt").read_text()
    start = text.index("function(cyllama_env_bool")
    end = text.index("endfunction()", start) + len("endfunction()")
    return text[start:end]


def test_env_bool_matches_manage_py(tmp_path, monkeypatch):
    # GGML_CUDA=ON built CUDA deps (manage.py accepts ON) but CMake honoured only "1"/"0"
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from manage import getenv
    finally:
        sys.path.pop(0)
    script = tmp_path / "t.cmake"
    script.write_text(_function_source() + '\ncyllama_env_bool(T r)\nmessage("[${r}]")\n')
    for value, expected in CASES.items():
        env = dict(os.environ, T=value)
        out = subprocess.run(["cmake", "-P", str(script)], env=env, capture_output=True, text=True).stderr
        assert f"[{expected}]" in out, (value, out)
        monkeypatch.setenv("T", value)
        assert getenv("T") is (expected == "ON"), value


def test_env_bool_rejects_unknown(tmp_path):
    script = tmp_path / "t.cmake"
    script.write_text(_function_source() + '\ncyllama_env_bool(T r)\nmessage("[${r}]")\n')
    out = subprocess.run(
        ["cmake", "-P", str(script)], env=dict(os.environ, T="maybe"), capture_output=True, text=True
    ).stderr
    assert "[]" in out and "Ignoring T='maybe'" in out
