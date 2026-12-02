"""Translate opaque native-library load failures into actionable errors.

Some wheels deliberately do not vendor a backend's userspace runtime. The SYCL
wheel omits the Intel oneAPI runtimes (docs/installation.md); the ROCm wheel
omits the ROCm runtime (docs/build_backends.md). When the omitted runtime is
absent from the loader path, importing cyllama fails with a bare error such as
``libsycl.so.8: cannot open shared object file``, which doesn't tell the user
what to install.

This module rewrites such failures using the per-backend host-runtime soname
lists recorded in ``build_config.json`` (emitted by ``manage.py`` from the
wheel-repair exclude lists -- the single source of truth, so there is no second
copy of the soname list to keep in sync). Only the human-facing remediation
prose lives here; the detection data is build-generated.
"""

from __future__ import annotations

from . import build_config as _bc

# Per-backend remediation text, keyed by backend name. A backend appears here
# only if its wheel intentionally ships without its runtime. The detection data
# (which sonames signal the missing runtime) is read from build_config, not
# duplicated here.
_REMEDIATION: dict[str, str] = {
    "sycl": (
        "cyllama-sycl could not load a required Intel oneAPI runtime "
        "library:\n    {msg}\n\n"
        "The SYCL wheel does not vendor the oneAPI userspace runtimes "
        "(libsycl, MKL, oneDNN, TBB, libiomp5, the Intel compiler runtimes). "
        "Install them and put them on the loader path before importing "
        "cyllama. On Debian/Ubuntu, after adding the Intel oneAPI APT "
        "repo:\n\n"
        "    sudo apt install \\\n"
        "        intel-oneapi-compiler-dpcpp-cpp-runtime-2025.3 \\\n"
        "        intel-oneapi-openmp-2025.3 \\\n"
        "        intel-oneapi-mkl-core-2025.3 \\\n"
        "        intel-oneapi-mkl-sycl-blas-2025.3 \\\n"
        "        intel-oneapi-dnnl-2025.3\n"
        "    source /opt/intel/oneapi/setvars.sh\n\n"
        "See docs/installation.md#cyllama-sycl-host-prerequisites for "
        "RPM-based distros, the separate GPU/CPU device-driver "
        "requirement, and links to Intel's install guides."
    ),
    "hip": (
        "cyllama-rocm could not load a required ROCm runtime library:\n"
        "    {msg}\n\n"
        "The ROCm wheel does not vendor the ROCm runtime. It needs ROCm 7.2 "
        "or later on the loader path. ROCm 6.x ships older sonames (for "
        "example libamdhip64.so.6), so it cannot satisfy this wheel. Install "
        "ROCm 7.2+ (https://rocm.docs.amd.com/), or pin an older "
        "cyllama-rocm built for your ROCm version.\n\n"
        "See docs/build_backends.md#hiprocm-amd-gpus."
    ),
}


def _soname_in_message(soname: str, msg: str) -> bool:
    """Tolerant substring test of a (possibly glob) soname against *msg*.

    ``build_config`` stores the wheel-repair patterns verbatim, a few of which
    are globs (e.g. ``libmkl_*.so*``). Reduce each to the literal stem before
    the first glob character and test that against the loader's message.
    """
    stem = soname.split("*", 1)[0]
    return bool(stem) and stem in msg


def translate(exc: BaseException) -> None:
    """Raise an actionable ``ImportError`` if *exc* is a missing host runtime.

    Returns normally -- so the caller re-raises the original exception -- when
    the failure isn't a recognised unvendored-runtime case.
    """
    msg = str(exc)
    for name, remediation in _REMEDIATION.items():
        if not _bc.backend_enabled(name):
            continue
        if any(_soname_in_message(so, msg) for so in _bc.host_runtimes(name)):
            raise ImportError(remediation.format(msg=msg)) from exc
