"""Tri-state GGML_* env flags in `scripts/manage.py`: unset, 0/1, and invalid values."""

import importlib.util
import logging
import sys
from pathlib import Path

import pytest

MANAGE_PY = Path(__file__).resolve().parent.parent / "scripts" / "manage.py"


def _load_manage():
    if "cyllama_manage" in sys.modules:
        return sys.modules["cyllama_manage"]
    spec = importlib.util.spec_from_file_location("cyllama_manage", MANAGE_PY)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["cyllama_manage"] = module
    spec.loader.exec_module(module)
    return module


manage = _load_manage()


@pytest.fixture
def options(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("GGML_NATIVE", "GGML_OPENMP"):
        monkeypatch.delenv(var, raising=False)

    def run(**env):
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        return manage.LlamaCppBuilder().get_backend_cmake_options()

    return run


@pytest.mark.parametrize("var", ["GGML_NATIVE", "GGML_OPENMP"])
def test_unset_leaves_upstream_default(options, var):
    assert var not in options()


@pytest.mark.parametrize("var", ["GGML_NATIVE", "GGML_OPENMP"])
@pytest.mark.parametrize("value, expected", [("1", "ON"), ("0", "OFF")])
def test_zero_one(options, var, value, expected):
    assert options(**{var: value})[var] == expected


@pytest.mark.parametrize("var", ["GGML_NATIVE", "GGML_OPENMP"])
@pytest.mark.parametrize("value, expected", [("ON", "ON"), ("off", "OFF"), ("TRUE", "ON"), ("no", "OFF")])
def test_cmake_style_booleans(options, var, value, expected):
    # the GPU workflows set GGML_NATIVE=OFF
    assert options(**{var: value})[var] == expected


@pytest.mark.parametrize("var", ["GGML_NATIVE", "GGML_OPENMP"])
def test_invalid_value_warns(options, var, caplog):
    with caplog.at_level(logging.WARNING):
        assert options(**{var: "maybe"})[var] == "OFF"
    assert f"Invalid boolean value for {var}" in caplog.text


@pytest.mark.parametrize("builder", ["WhisperCppBuilder", "StableDiffusionCppBuilder"])
def test_native_forwarded_to_every_ggml_builder(tmp_path, monkeypatch, builder):
    # upstream defaults GGML_NATIVE to ON, so a builder that drops it builds -march=native
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GGML_NATIVE", "OFF")
    assert getattr(manage, builder)().get_backend_cmake_options()["GGML_NATIVE"] == "OFF"


GGML_BUILDERS = ["LlamaCppBuilder", "WhisperCppBuilder", "StableDiffusionCppBuilder"]


@pytest.mark.parametrize("builder", GGML_BUILDERS)
@pytest.mark.parametrize("value, expected", [("0", "OFF"), ("1", "ON")])
def test_metal_set_for_every_ggml_builder(tmp_path, monkeypatch, builder, value, expected):
    """ggml defaults GGML_METAL to ON on macOS, so a non-Metal build must say OFF."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(manage, "PLATFORM", "Darwin")
    monkeypatch.setenv("GGML_METAL", value)
    assert getattr(manage, builder)().get_backend_cmake_options()["GGML_METAL"] == expected


@pytest.mark.parametrize("builder", GGML_BUILDERS)
@pytest.mark.parametrize(
    "platform, blas, expected",
    [
        ("Linux", None, "OFF"),
        ("Linux", "0", "OFF"),
        ("Linux", "1", "ON"),
        ("Darwin", None, "ON"),
        ("Darwin", "0", "ON"),
    ],
)
def test_blas_is_always_explicit(tmp_path, monkeypatch, builder, platform, blas, expected):
    """An unset option keeps the CMake cache's old value, which the link step would not match."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(manage, "PLATFORM", platform)
    monkeypatch.delenv("GGML_BLAS", raising=False)
    monkeypatch.setenv("GGML_BLAS_VENDOR", "OpenBLAS")
    if blas is not None:
        monkeypatch.setenv("GGML_BLAS", blas)
    options = getattr(manage, builder)().get_backend_cmake_options()
    assert options["GGML_BLAS"] == expected
    assert options.get("GGML_BLAS_VENDOR") == ("OpenBLAS" if expected == "ON" else None)


@pytest.mark.parametrize(
    "platform, env, expected",
    [
        ("Darwin", {}, ["ggml-blas"]),
        ("Darwin", {"GGML_METAL": "1"}, ["ggml-blas", "ggml-metal"]),
        ("Linux", {}, []),
        ("Linux", {"GGML_BLAS": "1"}, ["ggml-blas"]),
        ("Linux", {"GGML_BLAS": "1", "GGML_CUDA": "1"}, ["ggml-blas", "ggml-cuda"]),
    ],
)
def test_blas_lib_copied_when_enabled(tmp_path, monkeypatch, platform, env, expected):
    """libggml.a references the BLAS backend in every build that enables it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(manage, "PLATFORM", platform)
    for name in [*manage.LlamaCppBuilder.BACKEND_SHORT_NAMES, "GGML_BLAS"]:
        monkeypatch.setenv(name, env.get(name, "0"))
    copied = []
    builder = manage.LlamaCppBuilder()
    monkeypatch.setattr(builder, "copy_lib", lambda build_dir, subdir, name, dest: copied.append(name))
    builder.copy_backend_libs()
    assert copied == expected
