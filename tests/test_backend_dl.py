"""Backend library discovery for repaired wheels."""

import os

from cyllama._internal import backend_dl


def _as_linux(monkeypatch):
    # the filename conventions are fixed at import, so faking the platform alone is not enough
    monkeypatch.setattr(backend_dl.sys, "platform", "linux")
    monkeypatch.setattr(backend_dl, "_PREFIX", "libggml-")
    monkeypatch.setattr(backend_dl, "_EXT", ".so")


def test_windows_path_excludes_cwd_from_dll_search(tmp_path, monkeypatch):
    # the legacy search order checks the cwd before PATH, where the CUDA runtime is found
    calls = []
    (tmp_path / "cyllama.libs").mkdir()
    monkeypatch.setattr(backend_dl, "_libs_loaded", False)
    monkeypatch.setattr(backend_dl.sys, "platform", "win32")
    monkeypatch.setattr(backend_dl, "_exclude_cwd_from_dll_search", lambda: calls.append(1))
    monkeypatch.setenv("PATH", "")
    backend_dl.libs_to_load(str(tmp_path))
    assert calls == [1]
    assert os.environ["PATH"].split(os.pathsep)[0] == str(tmp_path / "cyllama.libs")


def test_libs_to_load_runs_once(tmp_path, monkeypatch):
    monkeypatch.setattr(backend_dl, "_libs_loaded", False)
    backend_dl.libs_to_load(str(tmp_path))
    assert backend_dl.libs_to_load(str(tmp_path)) == []


def test_loaded_ggml_dir_reads_maps(tmp_path):
    maps = tmp_path / "maps"
    maps.write_text(
        "7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/libc.so.6\n"
        "7f02-7f03 rw-p 00000000 00:00 0 \n"
        "7f04-7f05 r-xp 00000000 08:01 2 /opt/thirdparty/llama.cpp/dynamic/libggml-base.so.1.2.0\n"
    )
    assert backend_dl._loaded_ggml_dir(str(maps)) == "/opt/thirdparty/llama.cpp/dynamic"
    maps.write_text("7f00-7f01 r-xp 00000000 08:01 1 /usr/lib/libc.so.6\n")
    assert backend_dl._loaded_ggml_dir(str(maps)) is None
    assert backend_dl._loaded_ggml_dir(str(tmp_path / "missing")) is None


def test_dynamic_build_loads_backends_beside_ggml(tmp_path, monkeypatch):
    # an editable dynamic build links ggml from thirdparty/, which no wheel dir covers
    ggml_dir = tmp_path / "dynamic"
    ggml_dir.mkdir()
    for name in ("libggml.so", "libggml-base.so", "libggml-base.so.1", "libggml-cpu.so", "libggml-cuda.so"):
        (ggml_dir / name).touch()
    monkeypatch.setattr(backend_dl, "_libs_loaded", False)
    _as_linux(monkeypatch)
    monkeypatch.setattr(backend_dl, "_loaded_ggml_dir", lambda: str(ggml_dir))
    found = sorted(os.path.basename(p.decode()) for p in backend_dl.libs_to_load(str(tmp_path / "site")))
    assert found == ["libggml-cpu.so", "libggml-cuda.so"]


def test_wheel_libs_dir_is_not_scanned_twice(tmp_path, monkeypatch):
    libs = tmp_path / "cyllama.libs"
    libs.mkdir()
    (libs / "libggml-cuda-0f16bcb5.so").touch()
    monkeypatch.setattr(backend_dl, "_libs_loaded", False)
    _as_linux(monkeypatch)
    monkeypatch.setattr(backend_dl, "_loaded_ggml_dir", lambda: str(libs))
    assert len(backend_dl.libs_to_load(str(tmp_path))) == 1


def test_dev_info_reports_memory():
    import cyllama.llama.llama_cpp as cy

    devices = cy.ggml_backend_dev_info()
    assert devices
    for dev in devices:
        assert 0 <= dev["memory_free"] <= dev["memory_total"]
