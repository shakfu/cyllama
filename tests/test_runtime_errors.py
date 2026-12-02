"""`cyllama._internal.runtime_errors` turns a missing unvendored runtime into an actionable ImportError."""

import pytest

from cyllama._internal import runtime_errors
from test_manage_env_flags import manage


def _hosts(name):
    return [so for so in manage._EXCLUDES_LINUX[name] if so not in manage._HOST_SYSTEM_SONAMES]


@pytest.fixture
def enable(monkeypatch):
    """Enable one backend, with the host_runtimes manage.py would write for it."""

    def _enable(name):
        monkeypatch.setattr(runtime_errors._bc, "backend_enabled", lambda n: n == name)
        monkeypatch.setattr(runtime_errors._bc, "host_runtimes", lambda n: _hosts(n) if n == name else [])

    return _enable


@pytest.mark.parametrize("name", sorted(runtime_errors._REMEDIATION))
def test_every_remediated_backend_has_host_runtimes(name):
    assert _hosts(name), f"_EXCLUDES_LINUX[{name!r}] yields no host runtimes"


def test_rocm6_host_gets_rocm_message(enable):
    enable("hip")
    exc = OSError("libamdhip64.so.7: cannot open shared object file: No such file or directory")
    with pytest.raises(ImportError, match="ROCm 7.2 or later") as info:
        runtime_errors.translate(exc)
    assert info.value.__cause__ is exc
    assert "libamdhip64.so.7" in str(info.value)


def test_missing_roctracer_gets_rocm_message(enable):
    enable("hip")
    with pytest.raises(ImportError, match="ROCm 7.2 or later"):
        runtime_errors.translate(OSError("libroctx64.so.4: cannot open shared object file"))


def test_sycl_message(enable):
    enable("sycl")
    with pytest.raises(ImportError, match="oneAPI"):
        runtime_errors.translate(OSError("libsycl.so.8: cannot open shared object file"))


def test_unrelated_error_passes_through(enable):
    enable("hip")
    assert runtime_errors.translate(OSError("libfoo.so.1: cannot open shared object file")) is None


def test_system_soname_is_not_blamed_on_rocm(enable):
    enable("hip")
    assert runtime_errors.translate(OSError("libgomp.so.1: cannot open shared object file")) is None


def test_disabled_backend_is_ignored(monkeypatch):
    monkeypatch.setattr(runtime_errors._bc, "backend_enabled", lambda n: False)
    assert runtime_errors.translate(OSError("libamdhip64.so.7: cannot open shared object file")) is None
