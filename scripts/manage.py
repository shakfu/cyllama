#!/usr/bin/env python3

"""manage.py: cross-platform cyllama build manager.

It only uses python stdlib modules to do the following:

- Dependency download, build, install
- Module compilation
- Wheel building
- Alternative frontend to Makefile
- Downloads/build a local version python for testing
- Multi-backend GPU support (Metal, CUDA, Vulkan, SYCL, HIP/ROCm, OpenCL)
- General Shell ops

models:
    CustomFormatter(logging.Formatter)
    MetaCommander(type)
    WheelFilename(dataclass)
    ShellCmd
        Project
        AbstractBuilder
            Builder
                GgmlBuilder            # shared ggml-backend helpers
                    LlamaCppBuilder
                    WhisperCppBuilder
                    StableDiffusionCppBuilder
                SqliteVectorBuilder
        WheelBuilder
        Application(meta=MetaCommander)


It has an argparse-based cli api:

usage: manage.py [-h] [-v]  ...

cyllama build manager

    build        build application (with backend options)
    setup        setup prerequisites
    test         test modules
    wheel        build wheels
    clean        clean detritus
    info         show version info for dependencies
    download     download models (llama, whisper)
    bins         build llama.cpp CLI binaries
    bench        run performance benchmark (prefill/decode speed)
    profile      profile cyllama operations using cProfile

Backend support (via build command flags or environment variables):
    --metal, -m       Enable Metal backend (macOS)
    --cuda, -c        Enable CUDA backend (NVIDIA GPUs)
    --vulkan, -V      Enable Vulkan backend (cross-platform)
    --sycl, -y        Enable SYCL backend (Intel GPUs)
    --hip, -H         Enable HIP/ROCm backend (AMD GPUs)
    --opencl, -o      Enable OpenCL backend
    --cpu-only, -C    Disable all GPU backends
    --cpu-all-variants Build CPU backend variants for all x86 ISAs (requires --dynamic)

Environment variables:
    GGML_METAL=1      Enable Metal backend (default ON on macOS, all components)
    GGML_CUDA=1       Enable CUDA backend
    GGML_VULKAN=1     Enable Vulkan backend
    GGML_SYCL=1       Enable SYCL backend
    GGML_HIP=1        Enable HIP/ROCm backend
    GGML_OPENCL=1     Enable OpenCL backend
    GGML_CPU_ALL_VARIANTS=1  Build CPU variants for all x86 ISAs (AVX, AVX2, AVX512, etc.)
"""

import argparse
import cProfile
import logging
import os
import platform
import re
import shutil
import sysconfig
import tempfile
import tomllib
import stat
import subprocess
import sys
import tarfile
import zipfile
from fnmatch import fnmatch
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, TypeVar, Union, Callable, NoReturn
from urllib.request import urlretrieve

# ----------------------------------------------------------------------------
# type aliases

Pathlike = Union[str, Path]
MatchFn = Callable[[Path], bool]
ActionFn = Callable[[Path], None]

# ----------------------------------------------------------------------------
# env helpers


_TRUE = frozenset(("ON", "TRUE", "YES", "Y"))
_FALSE = frozenset(("OFF", "FALSE", "NO", "N"))


def getenv(key: str, default: bool = False) -> bool:
    """Read a boolean env var: an integer (0 is false), or a CMake-style ON/OFF/TRUE/FALSE/YES/NO.

    Args:
        key: Environment variable name
        default: Default value if not set

    Returns:
        Boolean value from environment variable; `default`, with a warning, if it is not one of those
    """
    value = os.getenv(key)
    if value is None:
        return default
    word = value.strip().upper()
    if word in _TRUE:
        return True
    if word in _FALSE:
        return False
    try:
        return bool(int(word))
    except ValueError:
        logging.getLogger(__name__).warning(f"Invalid boolean value for {key}: {value}, using default {default}")
        return default


_VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?")


def project_version() -> str:
    """The version in pyproject.toml, the single source of truth."""
    text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else "unknown"


def next_version(
    current: str, major: bool = False, minor: bool = False, pre: bool = False, release: bool = False
) -> str:
    """The version after ``current`` (``X.Y.Z`` with an optional PEP 440 ``aN``/``bN``/``rcN``).

    Default: patch increment, refused on a pre-release, where ``pre`` or ``release`` says which is meant.
    """
    m = _VERSION_RE.fullmatch(current)
    if not m:
        raise ValueError(f"Invalid version: {current!r} (expected X.Y.Z or X.Y.Z(a|b|rc)N)")
    x, y, z = (int(g) for g in m.group(1, 2, 3))
    tag, n = m.group(4), m.group(5)
    if sum(map(bool, (major, minor, pre, release))) > 1:
        raise ValueError("choose one of --major, --minor, --pre, --release")
    if pre:
        if tag is None:
            raise ValueError(f"{current} is not a pre-release; nothing to --pre")
        return f"{x}.{y}.{z}{tag}{int(n) + 1}"
    if release:
        if tag is None:
            raise ValueError(f"{current} is already a release")
        return f"{x}.{y}.{z}"
    if major:
        return f"{x + 1}.0.0"
    if minor:
        return f"{x}.{y + 1}.0"
    if tag is not None:
        raise ValueError(f"{current} is a pre-release: pass --pre or --release")
    return f"{x}.{y}.{z + 1}"


def setenv(key: str, default: str) -> str:
    """get environ variable if it is exists else set default"""
    if key in os.environ:
        return os.getenv(key, default)
    else:
        os.environ[key] = default
        return default


# ----------------------------------------------------------------------------
# constants

PYTHON = sys.executable
PLATFORM = platform.system()
ARCH = platform.machine()
PY_VER_MINOR = sys.version_info.minor

with open(Path(__file__).resolve().parent / "versions.toml", "rb") as _f:
    _VERSIONS = tomllib.load(_f)
LLAMACPP_VERSION: str = _VERSIONS["llama_cpp"]
WHISPERCPP_VERSION: str = _VERSIONS["whisper_cpp"]
SDCPP_VERSION: str = _VERSIONS["stable_diffusion_cpp"]
SQLITEVECTOR_VERSION: str = _VERSIONS["sqlite_vector"]
# Wheel-repair tools, pinned: they rewrite the shipped binaries. Bump deliberately.
REPAIR_TOOLS: dict[str, str] = {
    "auditwheel": "auditwheel==6.8.2",
    "delocate": "delocate==0.13.0",
    "delvewheel": "delvewheel==1.13.2",
    "wheel": "wheel==0.48.0",
}

# Commit each pinned tag must resolve to; see versions.toml.
PINNED_COMMITS: dict[str, str] = _VERSIONS.get("commits", {})


def pinned_commit(key: str, version: Optional[str]) -> Optional[str]:
    """Expected commit for `version` of versions.toml entry `key`, or None if `version` is not the pin."""
    if version is None or version != _VERSIONS.get(key):
        return None
    return PINNED_COMMITS.get(key)


def verify_commit(src_dir: Path, key: str, version: Optional[str]) -> None:
    """Raise if the checkout at `src_dir` is not the commit `version` is pinned to."""
    expected = pinned_commit(key, version)
    if expected is None:
        return
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(src_dir), encoding="utf8").strip()
    if head != expected:
        raise RuntimeError(
            f"{src_dir}: tag {version} resolved to {head}, but scripts/versions.toml pins {expected}. "
            "The upstream tag may have moved; inspect it before updating the pin."
        )


# The one macOS deployment target: CI (pyproject.toml, workflows) and the Makefile use it too.
MACOSX_DEPLOYMENT_TARGET_DEFAULT = "11.0"
if PLATFORM == "Darwin":
    MACOSX_DEPLOYMENT_TARGET = setenv("MACOSX_DEPLOYMENT_TARGET", MACOSX_DEPLOYMENT_TARGET_DEFAULT)
DEBUG = getenv("DEBUG", default=True)
COLOR = getenv("COLOR", default=True)

# Shared-lib file extensions for the host platform. Used when dropping
# pre-built release archives into `dynamic/`.
SHARED_LIB_EXTS: tuple[str, ...] = (
    (".dylib",) if PLATFORM == "Darwin" else (".dll", ".lib") if PLATFORM == "Windows" else (".so",)
)

# rglob patterns for locating built shared libs in a cmake build tree.
# Darwin picks up MODULE libs (.so from GGML_BACKEND_DL=ON plugins) too;
# Linux needs versioned sonames (".so.*") alongside the unversioned file.
SHARED_LIB_GLOBS: tuple[str, ...] = (
    ("**/*.dylib", "**/*.so")
    if PLATFORM == "Darwin"
    else ("**/*.dll", "**/*.lib")
    if PLATFORM == "Windows"
    else ("**/*.so", "**/*.so.*")
)

# ----------------------------------------------------------------------------
# logging config


class CustomFormatter(logging.Formatter):
    """custom logging formatting class"""

    white = "\x1b[97;20m"
    grey = "\x1b[38;20m"
    green = "\x1b[32;20m"
    cyan = "\x1b[36;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    fmt = "%(asctime)s - {}%(levelname)s{} - %(name)s.%(funcName)s - %(message)s"

    FORMATS = {
        logging.DEBUG: fmt.format(grey, reset),
        logging.INFO: fmt.format(green, reset),
        logging.WARNING: fmt.format(yellow, reset),
        logging.ERROR: fmt.format(red, reset),
        logging.CRITICAL: fmt.format(bold_red, reset),
    }

    def format(self, record: logging.LogRecord) -> str:
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt, datefmt="%H:%M:%S")
        return formatter.format(record)


handler = logging.StreamHandler()
handler.setFormatter(CustomFormatter())
logging.basicConfig(level=logging.DEBUG if DEBUG else logging.INFO, handlers=[handler])

# ----------------------------------------------------------------------------
# utility classes


class ShellCmd:
    """Provides platform agnostic file/folder handling."""

    log: logging.Logger

    def cmd(self, shellcmd: str, cwd: Pathlike = ".") -> None:
        """Run shell command within working directory

        WARNING: Uses shell=True for convenience. Only call with trusted input.

        Args:
            shellcmd: Shell command to execute (must be trusted input)
            cwd: Working directory for command execution

        Raises:
            SystemExit: If command fails
        """
        # Resolve and validate cwd path
        cwd_path = Path(cwd).resolve()

        self.log.info(shellcmd)
        try:
            subprocess.check_call(shellcmd, shell=True, cwd=str(cwd_path))
        except subprocess.CalledProcessError:
            self.log.critical("", exc_info=True)
            sys.exit(1)

    def download(
        self,
        url: str,
        tofolder: Optional[Pathlike] = None,
        max_size: int = 1024 * 1024 * 100,
    ) -> Pathlike:
        """Download a file from a url to an optional folder

        Args:
            url: URL to download from (must be http:// or https://)
            tofolder: Optional destination folder
            max_size: Maximum file size in bytes (default: 100MB)

        Returns:
            Path to downloaded file

        Raises:
            ValueError: If URL scheme is invalid, filename is unsafe, or file exceeds size limit
        """
        # Validate URL scheme
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported URL scheme: {url}")

        # Sanitize basename to prevent path traversal
        basename = os.path.basename(url)
        if ".." in basename or basename.startswith("/"):
            raise ValueError(f"Invalid filename in URL: {url}")

        _path = Path(basename)
        if tofolder:
            _path = Path(tofolder).resolve().joinpath(_path)
            if _path.exists():
                return _path

        self.log.info(f"Downloading {url} to {_path}")
        filename, _ = urlretrieve(url, filename=_path)

        # Check file size
        if _path.stat().st_size > max_size:
            _path.unlink()
            raise ValueError(f"Downloaded file exceeds size limit: {_path.stat().st_size} > {max_size}")

        return Path(filename)

    def extract(self, archive: Pathlike, tofolder: Pathlike = ".") -> None:
        """Extract archive with path traversal protection

        Args:
            archive: Path to archive file
            tofolder: Destination folder for extraction

        Raises:
            ValueError: If archive contains files with path traversal attempts
            TypeError: If archive format is not supported
        """
        tofolder_resolved = Path(tofolder).resolve()

        def inside(path: Path) -> bool:
            # is_relative_to, not a string prefix: "dest_evil/" starts with "dest".
            return path == tofolder_resolved or path.is_relative_to(tofolder_resolved)

        if tarfile.is_tarfile(archive):
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    if not inside((tofolder_resolved / member.name).resolve()):
                        raise ValueError(f"Attempted path traversal in tar: {member.name}")
                # filter="data" also refuses absolute and escaping links, device
                # files and setuid bits, which the name check above does not cover.
                tar.extractall(tofolder_resolved, filter="data")
        elif zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as zip_file:
                # Validate all zip members before extraction
                for info in zip_file.infolist():
                    if not inside((tofolder_resolved / info.filename).resolve()):
                        raise ValueError(f"Attempted path traversal in zip: {info.filename}")
                zip_file.extractall(tofolder_resolved)
        else:
            raise TypeError("cannot extract from this file.")

    def fail(self, msg: str, *args: object) -> NoReturn:
        """exits the program with an error msg."""
        self.log.critical(msg, *args)
        sys.exit(1)

    def git_clone(
        self,
        url: str,
        branch: Optional[str] = None,
        directory: Optional[Pathlike] = None,
        recurse: bool = False,
        cwd: Pathlike = ".",
    ) -> None:
        """git clone a repository source tree from a url"""
        _cmds = ["git clone --depth 1"]
        if branch:
            _cmds.append(f"--branch {branch}")
        if recurse:
            _cmds.append("--recurse-submodules --shallow-submodules")
        _cmds.append(url)
        if directory:
            _cmds.append(str(directory))
        self.cmd(" ".join(_cmds), cwd=cwd)

    def getenv(self, key: str, default: bool = False) -> bool:
        """convert '0','1' env values to bool {True, False}"""
        self.log.info("checking env variable: %s", key)
        return bool(int(os.getenv(key, default)))

    def chdir(self, path: Pathlike) -> None:
        """Change current workding directory to path"""
        self.log.info("changing working dir to: %s", path)
        os.chdir(path)

    def chmod(self, path: Pathlike, perm: int = 0o777) -> None:
        """Change permission of file"""
        self.log.info("change permission of %s to %s", path, perm)
        os.chmod(path, perm)

    def get(self, shellcmd: Union[str, list[str]], cwd: Pathlike = ".", shell: bool = False) -> str:
        """get output of shellcmd"""
        cmd_list: Union[str, list[str]]
        if not shell:
            if isinstance(shellcmd, str):
                cmd_list = shellcmd.split()
            else:
                cmd_list = shellcmd
        else:
            cmd_list = shellcmd
        return subprocess.check_output(cmd_list, encoding="utf8", shell=shell, cwd=str(cwd)).strip()

    def makedirs(self, path: Pathlike, mode: int = 511, exist_ok: bool = True) -> None:
        """Recursive directory creation function"""
        self.log.info("making directory: %s", path)
        os.makedirs(path, mode, exist_ok)

    def move(self, src: Pathlike, dst: Pathlike) -> None:
        """Move from src path to dst path."""
        self.log.info("move path %s to %s", src, dst)
        shutil.move(src, dst)

    def copy(self, src: Pathlike, dst: Pathlike) -> None:
        """copy file or folders -- tries to be behave like `cp -rf`"""
        self.log.info("copy %s to %s", src, dst)
        src, dst = Path(src), Path(dst)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)

    def remove(self, path: Pathlike, silent: bool = False) -> None:
        """Remove file or folder."""

        # handle windows error on read-only files
        def remove_readonly(func: Any, path: Any, exc_info: Any) -> None:
            "Clear the readonly bit and reattempt the removal"
            if PY_VER_MINOR < 11:
                if func not in (os.unlink, os.rmdir) or exc_info[1].winerror != 5:
                    raise exc_info[1]
            else:
                if func not in (os.unlink, os.rmdir) or exc_info.winerror != 5:
                    raise exc_info
            os.chmod(path, stat.S_IWRITE)
            func(path)

        path = Path(path)
        if path.is_dir():
            if not silent:
                self.log.info("remove folder: %s", path)
            if PY_VER_MINOR < 11:
                shutil.rmtree(path, ignore_errors=not DEBUG, onerror=remove_readonly)
            else:
                shutil.rmtree(path, ignore_errors=not DEBUG, onexc=remove_readonly)
        else:
            if not silent:
                self.log.info("remove file: %s", path)
            try:
                path.unlink()
            except FileNotFoundError:
                if not silent:
                    self.log.warning("file not found: %s", path)

    def walk(
        self,
        root: Pathlike,
        match_func: MatchFn,
        action_func: ActionFn,
        skip_patterns: list[str],
    ) -> None:
        """general recursive walk from root path with match and action functions"""
        for root_, dirs, filenames in os.walk(root):
            _root = Path(root_)
            if skip_patterns:
                for skip_pat in skip_patterns:
                    if skip_pat in dirs:
                        dirs.remove(skip_pat)
            for _dir in dirs:
                current = _root / _dir
                if match_func(current):
                    action_func(current)

            for _file in filenames:
                current = _root / _file
                if match_func(current):
                    action_func(current)

    def glob_copy(
        self,
        src: Pathlike,
        dest: Pathlike,
        patterns: list[str],
    ) -> None:
        """copy glob patterns from src dir to destination dir"""

        src = Path(src)
        dest = Path(dest)

        if not src.exists():
            raise IOError(f"src dir '{src}' not found")

        if not dest.exists():
            dest.mkdir()

        for p in patterns:
            for f in src.glob(p):
                self.copy(f, dest)

    def glob_remove(self, root: Pathlike, patterns: list[str], skip_dirs: list[str]) -> None:
        """applies recursive glob remove using a list of patterns"""

        def _match(entry: Path) -> bool:
            # return any(fnmatch(entry, p) for p in patterns)
            return any(fnmatch(entry.name, p) for p in patterns)

        def remove(entry: Path) -> None:
            self.remove(entry)

        self.walk(root, match_func=_match, action_func=remove, skip_patterns=skip_dirs)

    def pip_install(
        self,
        *pkgs: str,
        reqs: Optional[str] = None,
        upgrade: bool = False,
        pip: Optional[str] = None,
    ) -> None:
        """Install python packages using pip"""
        _cmds = []
        if pip:
            _cmds.append(pip)
        else:
            _cmds.append("pip3")
        _cmds.append("install")
        if reqs:
            _cmds.append(f"-r {reqs}")
        else:
            if upgrade:
                _cmds.append("--upgrade")
            _cmds.extend(pkgs)
        self.cmd(" ".join(_cmds))

    def apt_install(self, *pkgs: str, update: bool = False) -> None:
        """install debian packages using apt"""
        _cmds = []
        _cmds.append("sudo apt install")
        if update:
            _cmds.append("--upgrade")
        _cmds.extend(pkgs)
        self.cmd(" ".join(_cmds))

    def brew_install(self, *pkgs: str, update: bool = False) -> None:
        """install using homebrew"""
        _pkgs = " ".join(pkgs)
        if update:
            self.cmd("brew update")
        self.cmd(f"brew install {_pkgs}")

    def cmake_config(
        self,
        src_dir: Pathlike,
        build_dir: Pathlike,
        *scripts: str,
        **options: Union[str, bool, int],
    ) -> None:
        """activate cmake configuration / generation stage"""
        src_dir = Path(src_dir)
        build_dir = Path(build_dir)
        if not src_dir.exists():
            raise FileNotFoundError(f"CMake source directory not found: {src_dir}")
        build_dir.mkdir(parents=True, exist_ok=True)
        _cmds = [f"cmake -S {src_dir} -B {build_dir}"]
        if scripts:
            _cmds.append(" ".join(f"-C {path}" for path in scripts))
        if options:
            # Convert Python bools to CMake ON/OFF
            def cmake_value(v: Union[str, bool, int]) -> Union[str, int]:
                if isinstance(v, bool):
                    return "ON" if v else "OFF"
                return v

            def cmake_flag(k: str, v: Union[str, bool, int]) -> str:
                val = cmake_value(v)
                # Quote values containing semicolons (e.g. architecture lists)
                if isinstance(val, str) and ";" in val:
                    return f'-D{k}="{val}"'
                return f"-D{k}={val}"

            _cmds.append(" ".join(cmake_flag(k, v) for k, v in options.items()))
        self.cmd(" ".join(_cmds))

    def cmake_build(self, build_dir: Pathlike, release: bool = False) -> None:
        """activate cmake build stage"""
        _cmd = f"cmake --build {build_dir}"
        if release:
            _cmd += " --config Release"
        _cmd += f" --parallel {os.cpu_count() or 4}"
        self.cmd(_cmd)

    def cmake_build_targets(self, build_dir: Pathlike, targets: list[str], release: bool = False) -> None:
        """build specific cmake targets"""
        _cmd = f"cmake --build {build_dir}"
        if release:
            _cmd += " --config Release"
        for target in targets:
            _cmd += f" --target {target}"
        _cmd += f" --parallel {os.cpu_count() or 4}"
        self.cmd(_cmd)

    def cmake_install(self, build_dir: Pathlike, prefix: Optional[Pathlike] = None) -> None:
        """activate cmake install stage"""
        _cmds = ["cmake --install", str(build_dir)]
        if prefix:
            _cmds.append(f"--prefix {str(prefix)}")
        self.cmd(" ".join(_cmds))


# ----------------------------------------------------------------------------
# main classes


class Project(ShellCmd):
    """Utility class to hold project directory structure"""

    cwd: Path
    build: Path
    src: Path
    thirdparty: Path
    install: Path
    dist: Path
    scripts: Path
    tests: Path
    wheels: Path
    lib: Path

    def __init__(self) -> None:
        self.cwd = Path.cwd()
        self.build = self.cwd / "build"
        # self.src = self.build / "repos"
        self.src = self.build
        self.thirdparty = self.cwd / "thirdparty"
        self.install = self.thirdparty
        self.dist = self.cwd / "dist"
        self.scripts = self.cwd / "scripts"
        self.tests = self.cwd / "tests"
        self.wheels = self.cwd / "wheels"
        self.lib = self.thirdparty / "llama.cpp" / "lib"

    def setup(self) -> None:
        """create main project directories"""
        # self.bin.mkdir(exist_ok=True)
        self.build.mkdir(exist_ok=True)
        self.src.mkdir(exist_ok=True)
        self.install.mkdir(exist_ok=True)

    def clean(self) -> None:
        """prepare project for a partial rebuild"""
        self.remove(self.build)
        self.remove(self.dist)

    def reset(self) -> None:
        """prepare project for a full rebuild"""
        self.clean()
        self.remove(self.install)


class AbstractBuilder(ShellCmd):
    """Abstract builder class with additional methods common to subclasses."""

    name: str
    version: str
    # versions.toml key holding `version` and its pinned commit
    pin_key: str = ""
    repo_url: str
    download_url_template: str
    libs: list[str]
    # Libs that exist only in the static form (upstream builds them as STATIC
    # regardless of BUILD_SHARED_LIBS, and links them *into* the shared libs).
    # Kept out of `libs` so the dynamic-build bookkeeping does not go looking
    # for a dylib that is never produced.
    static_only_libs: list[str] = []
    # Whether this builder produces a static/dynamic form at all. Most
    # builders do both; sqlite-vector, for example, is dynamic-only.
    produces_static: bool = True
    produces_dynamic: bool = True
    depends_on: list[type["Builder"]]
    # Notices for code linked into the wheel: {staged file name: path under src_dir}.
    license_files: dict[str, str] = {}

    def __init__(self, version: Optional[str] = None, project: Optional[Project] = None):
        self.version = version or self.version
        self.project = project or Project()
        self.log = logging.getLogger(self.__class__.__name__)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} '{self.name}-{self.version}'>"

    # def __iter__(self):
    #     for dependency in self.depends_on:
    #         yield dependency
    #         yield from iter(dependency)

    @property
    def ver(self) -> str:
        """short python version: 3.11"""
        return ".".join(self.version.split(".")[:2])

    @property
    def ver_major(self) -> str:
        """major compoent of semantic version: 3 in 3.11.7"""
        return self.version.split(".")[0]

    @property
    def ver_minor(self) -> str:
        """minor compoent of semantic version: 11 in 3.11.7"""
        return self.version.split(".")[1]

    @property
    def ver_patch(self) -> str:
        """patch compoent of semantic version: 7 in 3.11.7"""
        return self.version.split(".")[2]

    @property
    def ver_nodot(self) -> str:
        """concat major and minor version components: 311 in 3.11.7"""
        return self.ver.replace(".", "")

    @property
    def name_version(self) -> str:
        """return name-<fullversion>: e.g. Python-3.11.7"""
        return f"{self.name}-{self.version}"

    @property
    def name_ver(self) -> str:
        """return name.lower-<ver>: e.g. python3.11"""
        return f"{self.name.lower()}{self.ver}"

    @property
    def download_url(self) -> str:
        """return download url with version interpolated"""
        return self.download_url_template.format(ver=self.version)

    @property
    def repo_branch(self) -> str:
        """return repo branch"""
        return self.name.lower()

    @property
    def src_dir(self) -> Path:
        """return extracted source folder of build target"""
        return self.project.src / self.name

    @property
    def build_dir(self) -> Path:
        """return 'build' folder src dir of build target"""
        return self.src_dir / "build"

    @property
    def prefix(self) -> Path:
        """builder prefix path"""
        return self.project.install / self.name.lower()

    @property
    def bin(self) -> Path:
        """builder bin path"""
        return self.prefix / "bin"

    @property
    def include(self) -> Path:
        """builder include path"""
        return self.prefix / "include"

    @property
    def lib(self) -> Path:
        """builder lib path"""
        return self.prefix / "lib"

    @property
    def executable_name(self) -> str:
        """executable name of buld target"""
        name = self.name.lower()
        if PLATFORM == "Windows":
            name = f"{self.name}.exe"
        return name

    @property
    def executable(self) -> Path:
        """executable path of buld target"""
        return self.bin / self.executable_name

    @property
    def libname(self) -> str:
        """library name prefix"""
        return f"lib{self.name}"

    @property
    def staticlib_name(self) -> str:
        """static libname"""
        suffix = ".a"
        if PLATFORM == "Windows":
            suffix = ".lib"
        return f"{self.libname}{suffix}"

    @property
    def dylib_name(self) -> str:
        """dynamic link libname"""
        if PLATFORM == "Darwin":
            return f"{self.libname}.dylib"
        if PLATFORM == "Linux":
            return f"{self.libname}.so"
        if PLATFORM == "Windows":
            return f"{self.libname}.dll"
        return self.fail("platform not supported")

    @property
    def dylib_linkname(self) -> str:
        """symlink to dylib"""
        if PLATFORM == "Darwin":
            return f"{self.libname}.dylib"
        if PLATFORM == "Linux":
            return f"{self.libname}.so"
        return self.fail("platform not supported")

    @property
    def dylib(self) -> Path:
        """dylib path"""
        return self.lib / self.dylib_name

    @property
    def dylib_link(self) -> Path:
        """dylib link path"""
        return self.lib / self.dylib_linkname

    @property
    def staticlib(self) -> Path:
        """staticlib path"""
        return self.lib / self.staticlib_name

    def get_lib_path(self, build_dir: Path, subdir: str, name: str) -> Path:
        """Get platform-specific library path from build directory.

        On Windows, CMake puts libraries in Release/ subdirectory and uses
        name.lib format. On Unix, it's libname.a directly in the directory.

        Args:
            build_dir: The CMake build directory
            subdir: Subdirectory within build_dir (e.g., "common", "src")
            name: Library name without prefix/extension (e.g., "common", "llama")

        Returns:
            Path to the library file
        """
        base = build_dir / subdir

        if PLATFORM == "Windows":
            # Try Release/ subdirectory first (multi-config generators)
            release_path = base / "Release" / f"{name}.lib"
            if release_path.exists():
                return release_path
            # Fall back to direct path (single-config generators)
            direct_path = base / f"{name}.lib"
            if direct_path.exists():
                return direct_path
            # Try other common configurations
            for config in ("RelWithDebInfo", "MinSizeRel", "Debug"):
                config_path = base / config / f"{name}.lib"
                if config_path.exists():
                    self.log.warning(f"Library {name}.lib not found in Release/ or root, using {config}/ build")
                    return config_path
            # Return expected Release path for error messages
            self.log.warning(
                f"Library {name}.lib not found in any configuration under {base}. "
                f"Searched: Release/, direct, RelWithDebInfo/, MinSizeRel/, Debug/"
            )
            return release_path
        else:
            # Unix: libname.a directly in directory
            return base / f"lib{name}.a"

    def copy_lib(
        self,
        build_dir: Path,
        subdir: str,
        name: str,
        dest: Path,
        required: bool = True,
    ) -> bool:
        """Copy a library from build directory to destination.

        Args:
            build_dir: The CMake build directory
            subdir: Subdirectory within build_dir
            name: Library name without prefix/extension
            dest: Destination directory
            required: If True, raise on missing library; if False, warn and skip

        Returns:
            True if copied successfully, False otherwise

        Raises:
            FileNotFoundError: If required=True and library not found
        """
        lib_path = self.get_lib_path(build_dir, subdir, name)
        if lib_path.exists():
            self.copy(lib_path, dest)
            self.log.info(f"Copied {lib_path.name} to {dest}")
            return True
        else:
            if required:
                raise FileNotFoundError(f"Required library not found: {lib_path}")
            self.log.warning(f"Optional library not found: {lib_path}")
            return False

    @property
    def dynamic_lib(self) -> Path:
        """Directory holding the dynamic-build (shared) lib variants."""
        return self.prefix / "dynamic"

    @staticmethod
    def _static_lib_filename(name: str) -> str:
        """Translate a bare lib name (e.g. 'ggml-base') to the host-platform static filename."""
        return f"{name}.lib" if PLATFORM == "Windows" else f"lib{name}.a"

    @staticmethod
    def _dynamic_lib_filename(name: str) -> str:
        """Translate a bare lib name to the host-platform shared-lib filename."""
        if PLATFORM == "Windows":
            return f"{name}.dll"
        if PLATFORM == "Darwin":
            return f"lib{name}.dylib"
        return f"lib{name}.so"

    def static_lib_path(self, name: str) -> Path:
        """Path to one static lib by bare name."""
        return self.lib / self._static_lib_filename(name)

    def dynamic_lib_path(self, name: str) -> Path:
        """Path to one dynamic lib by bare name."""
        return self.dynamic_lib / self._dynamic_lib_filename(name)

    @property
    def static_libs(self) -> list[Path]:
        """Platform-resolved paths to the static-lib forms of `self.libs`."""
        if not self.produces_static:
            return []
        return [self.static_lib_path(n) for n in self.libs + list(self.static_only_libs)]

    @property
    def dynamic_libs(self) -> list[Path]:
        """Platform-resolved paths to the dynamic-lib forms of `self.libs`."""
        if not self.produces_dynamic:
            return []
        return [self.dynamic_lib_path(n) for n in self.libs]

    def static_libs_exist(self) -> bool:
        """Return True iff every static lib for this builder is on disk."""
        return all(p.exists() for p in self.static_libs)

    def dynamic_libs_exist(self) -> bool:
        """Return True iff every dynamic lib for this builder is on disk."""
        return all(p.exists() for p in self.dynamic_libs)

    def missing_static_libs(self) -> list[Path]:
        """Static lib paths that are absent from `self.lib`."""
        return [p for p in self.static_libs if not p.exists()]

    def missing_dynamic_libs(self) -> list[Path]:
        """Dynamic lib paths that are absent from `self.dynamic_lib`."""
        return [p for p in self.dynamic_libs if not p.exists()]

    @property
    def version_stamp(self) -> Path:
        """Path of the file recording which pinned version `src_dir` holds."""
        return self.src_dir / ".cyllama-version"

    def checked_out_version(self) -> Optional[str]:
        """Return the pinned version the existing `src_dir` was fetched at.

        Prefers the stamp written by `ensure_source`, which is exact and works
        for any provenance. Falls back to `git describe --tags` for checkouts
        made before stamping existed -- for every project pinned here that
        returns the pin string verbatim (`b10107`, `v1.9.1`,
        `master-795-87a0177`, `1.0.0`). Returns None when neither is available,
        which `ensure_source` treats as unknown-and-therefore-stale.
        """
        if self.version_stamp.exists():
            return self.version_stamp.read_text().strip() or None
        if not (self.src_dir / ".git").exists():
            return None
        try:
            return self.get("git describe --tags", cwd=self.src_dir).strip() or None
        except Exception:
            return None

    def ensure_source(self) -> None:
        """Guarantee `src_dir` holds the *pinned* source, re-fetching if not.

        Build entry points used to do `if not self.src_dir.exists(): setup()`,
        which reuses whatever revision a previous build left behind. When a
        version pin moves, that stale tree is not just built -- `_copy_headers`
        installs its older headers over the git-tracked `thirdparty/*/include/`
        trees, silently reverting them and breaking compilation of bindings
        written against the new pin. The failure surfaces far from its cause
        (a link error, or `no member named ...` deep in generated C++), and the
        build still exits 0.

        Comparing the checked-out version against the pin makes that
        impossible: a mismatch removes the tree and re-clones at the pin.
        """
        if not self.src_dir.exists():
            self.setup()
            self._verify_commit()
            self._write_version_stamp()
            return

        if not self.version:
            return  # unpinned ("track latest"); nothing to compare against

        current = self.checked_out_version()
        if current == self.version:
            self._verify_commit()
            return

        self.log.warning(
            "%s source in %s is at %s but the pin is %s -- re-cloning "
            "(a stale checkout would install its older headers over "
            "thirdparty/%s/include/)",
            self.name,
            self.src_dir,
            current or "an unknown revision",
            self.version,
            self.name,
        )
        self.remove(self.src_dir)
        self.setup()
        self._verify_commit()
        self._write_version_stamp()

    def _verify_commit(self) -> None:
        """Remove `src_dir` and raise if it is not the pinned commit; a git-less tree is not checked."""
        if not self.pin_key or not (self.src_dir / ".git").exists():
            return
        try:
            verify_commit(self.src_dir, self.pin_key, self.version)
        except RuntimeError:
            self.remove(self.src_dir)  # do not leave an unverified tree for the next build
            raise

    def copy_licenses(self) -> None:
        """Stage `license_files` into thirdparty/<name>/licenses/, which the wheel ships."""
        dest = self.prefix / "licenses"
        dest.mkdir(parents=True, exist_ok=True)
        for name, rel in self.license_files.items():
            shutil.copyfile(self.src_dir / rel, dest / name)

    def _write_version_stamp(self) -> None:
        """Record the pin `src_dir` was fetched at, for `checked_out_version`."""
        if self.version and self.src_dir.exists():
            self.version_stamp.write_text(f"{self.version}\n")

    def pre_process(self) -> None:
        """override by subclass if needed"""

    def setup(self) -> None:
        """setup build environment"""

    def configure(self) -> None:
        """configure build"""

    def build(self, shared: bool = False) -> None:
        """build target"""

    def install(self) -> None:
        """install target"""

    def clean(self) -> None:
        """clean build"""

    def post_process(self) -> None:
        """override by subclass if needed"""

    def process(self) -> None:
        """main builder process"""
        self.pre_process()
        self.setup()
        self.configure()
        self.build()
        self.install()
        self.clean()
        self.post_process()


class Builder(AbstractBuilder):
    """concrete builder class"""

    def setup(self) -> None:
        """setup build environment"""
        self.log.info(f"update from {self.name} main repo")
        self.project.setup()
        if self.version:
            self.git_clone(self.repo_url, branch=self.version, recurse=True, cwd=self.project.src)
        else:
            self.git_clone(self.repo_url, recurse=True, cwd=self.project.src)

    def takes_ggml_patches(self) -> bool:
        """True when ggml-*.patch apply to this tree; they target upstream ggml's layout."""
        return False

    def _apply_source_patches(self) -> None:
        """Apply local fixes to the vendored source before building.

        Two sets of ``scripts/patches/*.patch`` files are applied (with
        ``-p1``, a/ b/ prefixes) to the cloned source tree: ``ggml-*.patch``,
        which fix the ggml copy that every ggml-backed project vendors, and
        ``<project>-*.patch`` (e.g. ``llama.cpp-*.patch``), which are specific
        to one upstream. The tree is wiped and re-fetched by ``make
        reset``/``remake`` -- so these must run on every build. An
        already-applied patch is skipped; one that no longer applies fails the
        build (see `_apply_patch`). The ``.patch`` files are the single source
        of truth and double as the upstream PR payload; see
        scripts/patches/README.md for the rationale and upstream refs.
        """
        patch_dir = Path(__file__).resolve().parent / "patches"
        ggml_patches = sorted(patch_dir.glob("ggml-*.patch")) if self.takes_ggml_patches() else []
        patches = ggml_patches + sorted(patch_dir.glob(f"{self.name}-*.patch"))
        for patch in patches:
            self._apply_patch(patch)

    def _apply_patch(self, patch: Path) -> None:
        """Apply a single unified diff to ``self.src_dir`` if it isn't already.

        Uses ``git apply`` (which works with or without a git repo) and its
        ``--check`` / ``--reverse --check`` dry-runs to decide between apply,
        already-applied, and no-longer-applies.

        A patch that no longer applies is fatal. Skipping it ships the build
        without the fix, which is how the Metal MSL pin was lost when llama.cpp
        v0.4.0 moved the code it patched.
        """

        def _git_apply(*flags: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                ["git", "apply", *flags, str(patch)],
                cwd=str(self.src_dir),
                capture_output=True,
                text=True,
            )

        check = _git_apply("--check")
        if check.returncode == 0:
            subprocess.run(["git", "apply", str(patch)], cwd=str(self.src_dir), check=True)
            self.log.info(f"applied patch: {patch.name}")
        elif _git_apply("--reverse", "--check").returncode == 0:
            self.log.debug(f"patch already applied, skipping: {patch.name}")
        else:
            self.fail(
                f"{patch.name} no longer applies to {self.name} {self.version} ({self.src_dir}):\n"
                f"{check.stderr.strip()}\n"
                f"Rebase it onto this tree, or delete it if upstream fixed the defect, "
                f"and record which in scripts/patches/README.md."
            )


class GgmlBuilder(Builder):
    """Builder base for ggml-backed projects (llama.cpp / whisper.cpp / sd.cpp).

    Provides shared helpers for mapping GGML_* env flags onto CMake options
    and forwarding the usual tuning variables. Concrete subclasses must
    implement `get_backend_cmake_options`.
    """

    # Bare lib names that always ship in a ggml-backed build (either linked
    # into the Cython extension for static builds, or bundled into the
    # wheel for dynamic builds). Subclasses extend via `extra_libs`.
    # Backend plugin libs (`ggml-metal`, `ggml-cuda`, ...) are NOT tracked
    # here: they are conditional on the build-time env, and whether they
    # end up in the wheel depends on what was actually linked. Inspect the
    # install dir directly if you need to audit per-backend artifacts.
    base_libs: list[str] = ["ggml"]
    extra_libs: list[str] = []

    @property
    def libs(self) -> list[str]:  # type: ignore[override]
        """Bare names of core libs shipped/linked by a successful build."""
        return list(self.base_libs) + list(self.extra_libs)

    def _drop_build_dir_on_ggml_change(self, ggml_options: dict[str, Any]) -> None:
        """Drop the cmake tree when its ggml options differ from the last configure.

        Every ggml source tree compiles into the same `ggml/` binary dir, and
        make compares only mtimes, so objects from the previous tree survive
        whenever they are newer than the incoming sources.
        """
        stamp = self.build_dir / ".cyllama-ggml-options"
        wanted = repr(sorted(ggml_options.items()))
        if self.build_dir.exists() and not (stamp.exists() and stamp.read_text() == wanted):
            self.remove(self.build_dir)
            self.log.info("Dropped %s: it was configured against a different ggml", self.build_dir)
        self.build_dir.mkdir(parents=True, exist_ok=True)
        stamp.write_text(wanted)

    def get_backend_cmake_options(self) -> dict[str, Any]:
        """Each subclass defines its own backend CMake options."""
        raise NotImplementedError

    CUDA_TUNING_ENV_FLAGS: tuple[str, ...] = (
        "GGML_CUDA_FORCE_MMQ",
        "GGML_CUDA_FORCE_CUBLAS",
        "GGML_CUDA_PEER_MAX_BATCH_SIZE",
        "GGML_CUDA_FA_ALL_QUANTS",
    )

    # GGML_* env flag -> short backend name (matches the ggml subdir and
    # cmake target suffix: ggml/src/ggml-<short>, target ggml-<short>).
    BACKEND_SHORT_NAMES: dict[str, str] = {
        "GGML_METAL": "metal",
        "GGML_CUDA": "cuda",
        "GGML_VULKAN": "vulkan",
        "GGML_SYCL": "sycl",
        "GGML_HIP": "hip",
        "GGML_OPENCL": "opencl",
    }

    def enabled_backends_from_env(self) -> list[str]:
        """Short names of GGML_* backends enabled via env vars."""
        result = []
        for env_name, short in self.BACKEND_SHORT_NAMES.items():
            default = env_name == "GGML_METAL" and PLATFORM == "Darwin"
            if getenv(env_name, default=default):
                result.append(short)
        return result

    def enabled_backends_from_options(self, options: dict[str, Any]) -> list[str]:
        """Short names of GGML_* backends set to ON in an options dict.

        Reads GGML_* keys; use only with options dicts from builders that
        keep the GGML_* prefix (Llama, Whisper). SD's dict names its
        backends SD_*, except for GGML_METAL and GGML_BLAS.
        """
        return [short for env_name, short in self.BACKEND_SHORT_NAMES.items() if options.get(env_name) == "ON"]

    def _forward_env_flags(self, options: dict[str, Any], names: Iterable[str]) -> None:
        """Copy any listed env vars (if set) verbatim into options."""
        for name in names:
            val = os.environ.get(name)
            if val is not None:
                options[name] = val
                self.log.info(f"  {name}={val}")

    def _set_backend(
        self,
        options: dict[str, Any],
        cmake_name: str,
        enabled: bool,
        label: str,
        suffix: str = "",
    ) -> None:
        """Set a backend ON/OFF and log when enabled."""
        options[cmake_name] = "ON" if enabled else "OFF"
        if enabled:
            self.log.info(f"Enabling {label} backend{suffix}")

    @staticmethod
    def _blas_enabled() -> bool:
        """Whether ggml is built with BLAS; always so on macOS, where it uses Accelerate."""
        return PLATFORM == "Darwin" or getenv("GGML_BLAS", default=False)

    def _apply_blas(self, options: dict[str, Any], suffix: str = "") -> None:
        """Set GGML_BLAS explicitly, so a cached ON does not outlive the env var."""
        self._set_backend(options, "GGML_BLAS", self._blas_enabled(), "BLAS", suffix)
        vendor = os.environ.get("GGML_BLAS_VENDOR")
        if vendor and self._blas_enabled():
            options["GGML_BLAS_VENDOR"] = vendor
            self.log.info(f"  BLAS vendor: {vendor}")

    def _apply_cuda_extras(self, options: dict[str, Any]) -> None:
        """Forward CUDA architectures, compiler, and tuning flags."""
        cuda_archs = os.environ.get("CMAKE_CUDA_ARCHITECTURES")
        if cuda_archs:
            options["CMAKE_CUDA_ARCHITECTURES"] = cuda_archs
            self.log.info(f"  CUDA architectures: {cuda_archs}")
        cuda_compiler = os.environ.get("CMAKE_CUDA_COMPILER")
        if cuda_compiler:
            options["CMAKE_CUDA_COMPILER"] = cuda_compiler
            self.log.info(f"  CUDA compiler: {cuda_compiler}")
        self._forward_env_flags(options, self.CUDA_TUNING_ENV_FLAGS)

    def _apply_hip_archs(self, options: dict[str, Any]) -> None:
        """Forward HIP architectures."""
        hip_archs = os.environ.get("CMAKE_HIP_ARCHITECTURES")
        if hip_archs:
            options["CMAKE_HIP_ARCHITECTURES"] = hip_archs
            self.log.info(f"  HIP architectures: {hip_archs}")

    def _apply_openmp(self, options: dict[str, Any]) -> None:
        """Honour GGML_OPENMP override (upstream default is ON)."""
        openmp = os.environ.get("GGML_OPENMP")
        if openmp is not None:
            options["GGML_OPENMP"] = "ON" if getenv("GGML_OPENMP") else "OFF"
            self.log.info(f"  GGML_OPENMP={options['GGML_OPENMP']}")

    def _apply_cpu_options(self, options: dict[str, Any]) -> None:
        """GGML_OPENMP, GGML_NATIVE and GGML_CPU_ALL_VARIANTS, for every ggml this project builds.

        Upstream defaults GGML_NATIVE to ON unless cross-compiling, so any
        builder that compiles ggml-cpu without it targets the build machine.
        """
        self._apply_openmp(options)

        # GGML_NATIVE: optimize for the build machine's CPU. Must be OFF
        # for portable/CI wheels and when GGML_CPU_ALL_VARIANTS is used.
        if os.environ.get("GGML_NATIVE") is not None:
            options["GGML_NATIVE"] = "ON" if getenv("GGML_NATIVE") else "OFF"
            self.log.info(f"  GGML_NATIVE={options['GGML_NATIVE']}")

        # CPU all-variants: build ggml-cpu for multiple x86 ISAs (AVX, AVX2,
        # AVX512, etc.) so the optimal one is selected at runtime. Requires
        # GGML_BACKEND_DL (set automatically by build_shared).
        if getenv("GGML_CPU_ALL_VARIANTS", default=False):
            options["GGML_CPU_ALL_VARIANTS"] = "ON"
            options["GGML_NATIVE"] = "OFF"
            self.log.info("Enabling CPU all-variants (multi-ISA)")

    def takes_ggml_patches(self) -> bool:
        """True when ggml-*.patch apply to this tree; they target upstream ggml's layout."""
        return True


class LlamaCppBuilder(GgmlBuilder):
    """build llama.cpp"""

    name: str = "llama.cpp"
    version: str = LLAMACPP_VERSION
    pin_key: str = "llama_cpp"
    repo_url: str = "https://github.com/ggml-org/llama.cpp.git"
    license_files: dict[str, str] = {
        "llama.cpp.txt": "LICENSE",
        "cpp-httplib.txt": "vendor/cpp-httplib/LICENSE",
        "xxhash.txt": "vendor/hash/xxhash/LICENSE",
        "rotate-bits.txt": "vendor/hash/rotate-bits/LICENSE.md",
        "nlohmann-json.txt": "licenses/LICENSE-jsonhpp",
        "wuffs.txt": "vendor/wuffs/LICENSE",
    }
    # llama.cpp installs ggml as a split build: the unified `ggml` plus
    # the `ggml-base` / `ggml-cpu` partials.
    base_libs: list[str] = ["ggml", "ggml-base", "ggml-cpu"]
    # `llama-common` is deliberately absent: nothing in cyllama links it. See
    # the note above the target list in `build()`.
    extra_libs: list[str] = ["llama", "mtmd"]
    # `vendor-hash` (vendor/hash: sha256/sha1/xxhash) is new in llama.cpp
    # v0.3.0, where mtmd-helper.cpp started calling `hash_sha256_hex()`.
    # Upstream links it PRIVATE into mtmd, so a static libmtmd.a leaves the
    # symbol undefined and the Cython extension fails to load with
    # `undefined symbol: _Z15hash_sha256_hex...`. Static-only: upstream always
    # builds it STATIC, and the shared libmtmd already absorbs it.
    # `vendor-wuffs` (image decoding, replaced stb in b13368) is the same case.
    static_only_libs: list[str] = ["vendor-hash", "vendor-wuffs"]

    def get_backend_cmake_options(self) -> dict[str, Any]:
        """CMake options for llama.cpp (GGML_* flag names)."""
        options: dict[str, Any] = {}

        metal = getenv("GGML_METAL", default=(PLATFORM == "Darwin"))
        cuda = getenv("GGML_CUDA", default=False)
        vulkan = getenv("GGML_VULKAN", default=False)
        sycl = getenv("GGML_SYCL", default=False)
        hip = getenv("GGML_HIP", default=False)
        opencl = getenv("GGML_OPENCL", default=False)

        self._set_backend(options, "GGML_METAL", metal, "Metal")
        self._set_backend(options, "GGML_CUDA", cuda, "CUDA")
        if cuda:
            self._apply_cuda_extras(options)
        self._set_backend(options, "GGML_VULKAN", vulkan, "Vulkan")
        self._set_backend(options, "GGML_SYCL", sycl, "SYCL")
        self._set_backend(options, "GGML_HIP", hip, "HIP/ROCm")
        if hip:
            self._apply_hip_archs(options)
            if getenv("GGML_HIP_ROCWMMA_FATTN", default=False):
                options["GGML_HIP_ROCWMMA_FATTN"] = "ON"
                self.log.info("  rocWMMA flash attention enabled")
        self._set_backend(options, "GGML_OPENCL", opencl, "OpenCL")

        self._apply_blas(options)
        self._apply_cpu_options(options)
        return options

    def copy_backend_libs(self) -> None:
        """Copy backend-specific libraries based on enabled backends."""
        enabled = self.enabled_backends_from_env()
        if self._blas_enabled():
            self.copy_lib(self.build_dir, "ggml/src/ggml-blas", "ggml-blas", self.lib)
        for short in enabled:
            self.copy_lib(self.build_dir, f"ggml/src/ggml-{short}", f"ggml-{short}", self.lib)
        if "vulkan" in enabled:
            # ggml-vulkan links Shaderc PRIVATE, so libggml-vulkan.a leaves its symbols undefined.
            # get_lib_path() adds Release/ itself on Windows.
            subdir = "vk-shaderc/lib" if PLATFORM == "Windows" else "vk-shaderc/lib/Release"
            self.copy_lib(self.build_dir, subdir, "shaderc_combined", self.lib)
            self.copy_shaderc_licenses()

    # Compiled into the Vulkan backend. CMake downloads them during the build,
    # so `license_files` (paths in src_dir) cannot name them.
    shaderc_license_files: dict[str, str] = {
        "shaderc.txt": "shaderc-src/LICENSE",
        "glslang.txt": "glslang-src/LICENSE.txt",
        "spirv-tools.txt": "spirv-tools-src/LICENSE",
        "spirv-headers.txt": "spirv-headers-src/LICENSE",
    }

    def copy_shaderc_licenses(self) -> None:
        """Stage the licenses of Shaderc and its dependencies after a Vulkan build."""
        for name, rel in self.shaderc_license_files.items():
            shutil.copyfile(self.build_dir / "vk-shaderc" / "_deps" / rel, self.prefix / "licenses" / name)

    def _copy_headers(self, src: Optional[Path] = None, dest: Optional[Path] = None) -> None:
        """Copy llama.cpp public headers from `src` (default src_dir) into `dest` (default include)."""
        src = src or self.src_dir
        dest = dest or self.include
        self.glob_copy(src / "common", dest, patterns=["*.h", "*.hpp"])
        self.glob_copy(src / "ggml" / "include", dest, patterns=["*.h"])
        # Main llama.h header.
        self.glob_copy(src / "include", dest, patterns=["*.h"])
        # jinja headers (required by chat.h).
        jinja_include = dest / "jinja"
        jinja_include.mkdir(exist_ok=True)
        self.glob_copy(src / "common" / "jinja", jinja_include, patterns=["*.h", "*.hpp"])
        # nlohmann JSON headers (required by json-partial.h).
        nlohmann_include = dest / "nlohmann"
        nlohmann_include.mkdir(exist_ok=True)
        self.glob_copy(src / "vendor" / "nlohmann", nlohmann_include, patterns=["*.hpp"])
        # mtmd (multimodal) headers.
        self.glob_copy(src / "tools" / "mtmd", dest, patterns=["*.h"])
        # cpp-httplib sources, compiled into the embedded server extension.
        httplib_include = dest / "cpp-httplib"
        httplib_include.mkdir(exist_ok=True)
        self.glob_copy(src / "vendor" / "cpp-httplib", httplib_include, patterns=["httplib.h", "httplib.cpp"])

    def build(self, shared: bool = False) -> None:
        """main build function"""
        self.ensure_source()
        self.log.info(f"building {self.name}")
        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self._copy_headers()
        self.copy_licenses()
        self._apply_source_patches()

        # Get backend-specific CMake options
        backend_options = self.get_backend_cmake_options()

        # When SD shares llama.cpp's ggml dylibs, the ggml_tensor struct
        # layout must match.  Propagate SD's GGML_MAX_NAME to the llama.cpp
        # build so both sides agree.
        extra = {}
        if StableDiffusionCppBuilder.uses_shared_ggml():
            extra.update(StableDiffusionCppBuilder.ggml_max_name_flags(backend_options))

        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=shared,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            CMAKE_CXX_VISIBILITY_PRESET="hidden",
            CMAKE_C_VISIBILITY_PRESET="hidden",
            CMAKE_VISIBILITY_INLINES_HIDDEN=True,
            LLAMA_CURL=False,
            LLAMA_OPENSSL=False,  # the embedded server compiles cpp-httplib without SSL
            LLAMA_BUILD_SERVER=False,  # Server requires httplib
            LLAMA_BUILD_TESTS=False,  # Tests require httplib
            LLAMA_BUILD_EXAMPLES=False,  # Don't need examples
            **extra,
            **backend_options,
        )
        # Build specific targets to avoid httplib-dependent tools like llama-run
        # We need: llama, ggml, mtmd (ggml comes along as a dependency).
        #
        # `llama-common` (upstream renamed the `common` target in b8833) is
        # deliberately not built. No cyllama extension references it — the
        # link lists in CMakeLists.txt name only llama/mtmd/ggml, and mtmd
        # links just ggml+llama (upstream even errors if mtmd picks up
        # llama-common). It is the single most expensive target in the tree
        # (chat.cpp, the jinja and PEG parsers, arg.cpp, download.cpp) and
        # produced an 8 MB .a that was only ever copied, never linked.
        self.cmake_build_targets(build_dir=self.build_dir, targets=["llama", "mtmd"], release=True)

        # Manually copy required libraries instead of cmake install (which tries to install all components)
        self.lib.mkdir(parents=True, exist_ok=True)

        # Copy core libraries from build directory (platform-aware)
        # libcpp-httplib is not copied: _copy_headers stages its sources instead.
        self.copy_lib(self.build_dir, "src", "llama", self.lib)
        self.copy_lib(self.build_dir, "ggml/src", "ggml", self.lib)
        self.copy_lib(self.build_dir, "ggml/src", "ggml-base", self.lib)
        self.copy_lib(self.build_dir, "ggml/src", "ggml-cpu", self.lib)
        self.copy_lib(self.build_dir, "tools/mtmd", "mtmd", self.lib)
        # Static-only dependencies of mtmd; see `static_only_libs` above.
        self.copy_lib(self.build_dir, "vendor/hash", "vendor-hash", self.lib, required=False)
        self.copy_lib(self.build_dir, "vendor/wuffs", "vendor-wuffs", self.lib, required=False)

        # Copy backend-specific libraries
        self.copy_backend_libs()

    @staticmethod
    def _use_backend_dl() -> bool:
        """Whether ggml backends may be built as dlopen-able plugins.

        Under `GGML_BACKEND_DL=ON` they are CMake MODULE libraries, which Apple
        emits as MH_BUNDLE; `ld` takes only MH_OBJECT and MH_DYLIB as input, and
        cyllama's CMakeLists links the backend dylibs directly rather than
        loading them at runtime. Darwin therefore has to build them SHARED,
        which rules out BACKEND_DL there whatever the arch or backend.
        """
        return PLATFORM != "Darwin"

    def build_shared(self) -> None:
        """Build from source with BUILD_SHARED_LIBS=ON and copy to dynamic/.

        Unlike build() which copies individual .a files via copy_lib(),
        this collects .so/.dylib files directly from the cmake build tree
        since BUILD_SHARED_LIBS=ON produces shared libs, not static ones.
        """
        # Run the cmake configure + build steps (headers + cmake config + cmake build)
        # but skip the copy_lib steps which look for .a files.
        self.ensure_source()
        self.log.info(f"building {self.name} (shared)")
        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self._copy_headers()
        self.copy_licenses()
        self._apply_source_patches()

        backend_options = self.get_backend_cmake_options()
        # GGML_NATIVE is incompatible with GGML_BACKEND_DL; disable it
        # unless GGML_CPU_ALL_VARIANTS already handled it.
        if "GGML_NATIVE" not in backend_options:
            backend_options["GGML_NATIVE"] = "OFF"

        # Match SD's GGML_MAX_NAME so ggml_tensor struct layout is identical
        extra = {}
        if StableDiffusionCppBuilder.uses_shared_ggml():
            extra.update(StableDiffusionCppBuilder.ggml_max_name_flags(backend_options))

        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=True,
            GGML_BACKEND_DL=self._use_backend_dl(),
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            LLAMA_CURL=False,
            LLAMA_OPENSSL=False,  # the embedded server compiles cpp-httplib without SSL
            LLAMA_BUILD_SERVER=False,
            LLAMA_BUILD_TESTS=False,
            LLAMA_BUILD_EXAMPLES=False,
            **extra,
            **backend_options,
        )
        # With GGML_BACKEND_DL=True, backends are separate plugin targets
        # that are not transitive dependencies of llama.  Build them explicitly.
        # ggml-cpu is always needed; GPU backends are conditional.
        targets = ["llama", "mtmd", "ggml-cpu"]  # no llama-common; see build()
        targets.extend(f"ggml-{short}" for short in self.enabled_backends_from_options(backend_options))
        self.cmake_build_targets(build_dir=self.build_dir, targets=targets, release=True)

        # Collect all shared libs from the build tree into dynamic/.
        # Darwin's "**/*.so" glob and the .dylib rename below only matter for a
        # tree built with GGML_BACKEND_DL=ON; `_use_backend_dl()` never asks for
        # one there. Kept so the collection step stays correct if that changes.
        self.dynamic_lib.mkdir(parents=True, exist_ok=True)
        patterns = SHARED_LIB_GLOBS

        # On Windows, MSVC places each shared lib's DLL (RUNTIME) in
        # build/bin/Release/ and its import .lib (ARCHIVE) in a sibling
        # <target>/Release/ directory — different parents, so a same-dir
        # sibling check doesn't work. Build the set of DLL stems first and
        # accept only .lib files whose stem matches a shared lib (skipping
        # static-lib intermediates such as ggml-cpu-feats.lib).
        dll_stems: set[str] = set()
        if PLATFORM == "Windows":
            for _dll in self.build_dir.glob("**/*.dll"):
                dll_stems.add(_dll.stem)

        copied = 0
        seen = set()
        for pattern in patterns:
            for item in self.build_dir.glob(pattern):
                if PLATFORM == "Windows" and item.suffix == ".lib":
                    if item.stem not in dll_stems:
                        continue
                dest_name = item.name
                if PLATFORM == "Darwin" and item.suffix == ".so":
                    dest_name = item.stem + ".dylib"
                if dest_name in seen:
                    continue
                seen.add(dest_name)
                dest = self.dynamic_lib / dest_name
                if dest.exists() or dest.is_symlink():
                    dest.unlink()
                # Preserve symlinks (e.g. libllama.dylib -> libllama.0.dylib)
                # to match upstream's layout and avoid duplicate real files
                # with inherited install names. scikit-build-core preserves
                # symlinks when installing into the wheel tree; pip/wheel
                # may flatten them inside the .whl zip, but the downside is
                # bounded (two copies of identical bytes, same LC_ID) and
                # not a correctness regression under the rpath-injection
                # scheme above.
                if item.is_symlink():
                    target = item.readlink()
                    real = item.resolve()
                    if not real.exists():
                        self.log.warning(f"Broken symlink skipped: {item} -> {target} (target does not exist)")
                        continue
                    os.symlink(target, dest)
                else:
                    shutil.copy2(str(item), str(dest))
                copied += 1
                self.log.info(f"  {item.name} -> dynamic/{dest_name}")
        self.log.info(f"Installed {copied} shared libs to {self.dynamic_lib}")
        if "vulkan" in self.enabled_backends_from_options(backend_options):
            self.copy_shaderc_licenses()

        if PLATFORM == "Darwin":
            self._sanitize_macos_dylib_rpaths()

    def _sanitize_macos_dylib_rpaths(self) -> None:
        """Remove upstream build-tree LC_RPATH entries from copied dylibs
        and add @loader_path.

        Upstream llama.cpp's CMake bakes its absolute build-tree path
        (e.g. /Users/runner/work/.../build/llama.cpp/build/bin) into
        LC_RPATH on every built dylib. After we copy them into
        thirdparty/llama.cpp/dynamic/, that upstream rpath still points
        at the build tree. During wheel repair, delocate resolves each
        dylib's @rpath/libX.0.dylib sibling references using the
        *dylib's own* rpath — so it finds libggml.0.9.11.dylib at the
        upstream build path. Meanwhile the extensions' rpath (which
        scikit-build-core applies at install time from CMakeLists) points
        at thirdparty/llama.cpp/dynamic/, where the same basename also
        lives. delocate's dedup rejects the collision with "Already
        planning to copy library with same basename".

        Fix: strip all existing rpaths from each real dylib and add
        @loader_path. Then dylib-to-dylib resolution happens inside
        dynamic/, matching the extensions' resolution; delocate sees one
        candidate per basename. After delocate runs, the wheel has no
        rpath at all on these files anyway (delocate sanitises + rewrites
        load commands), so this is purely a repair-time concern."""
        import subprocess

        for dylib in sorted(self.dynamic_lib.glob("*.dylib")):
            if dylib.is_symlink():
                continue
            otool = subprocess.run(
                ["otool", "-l", str(dylib)],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            existing: list[str] = []
            lines = otool.splitlines()
            for i, line in enumerate(lines):
                if "cmd LC_RPATH" not in line:
                    continue
                # Subsequent lines: "cmdsize N", "path <value> (offset M)"
                for j in range(i + 1, min(i + 4, len(lines))):
                    if "path " in lines[j]:
                        segment = lines[j].split("path ", 1)[1]
                        path = segment.split(" (offset", 1)[0].strip()
                        existing.append(path)
                        break
            for path in existing:
                subprocess.run(
                    ["install_name_tool", "-delete_rpath", path, str(dylib)],
                    check=False,
                    capture_output=True,
                )
            subprocess.run(
                ["install_name_tool", "-add_rpath", "@loader_path", str(dylib)],
                check=True,
            )
            self.log.info(f"  {dylib.name}: rpaths {existing} -> [@loader_path]")

    # -----------------------------------------------------------------
    # Dynamic linking: download pre-built release
    # -----------------------------------------------------------------

    def _release_asset_name(self) -> str | None:
        """Get the expected release asset filename for the current platform."""
        version = self.version
        system = PLATFORM.lower()
        arch = ARCH.lower()

        if system == "darwin":
            # Pre-built macOS releases only include Metal backend.
            # For non-default backends (Vulkan, etc.), build from source.
            if getenv("GGML_VULKAN", default=False):
                return None
            os_tag = "macos"
            arch_tag = "arm64" if arch in ("arm64", "aarch64") else "x64"
            return f"llama-{version}-bin-{os_tag}-{arch_tag}.tar.gz"
        elif system == "linux":
            arch_tag = "x64" if arch in ("x86_64", "amd64") else arch
            # Check for GPU backends
            if getenv("GGML_CUDA", default=False):
                return None  # No pre-built CUDA release for Linux
            elif getenv("GGML_SYCL", default=False):
                return None  # No pre-built SYCL release for Linux
            elif getenv("GGML_VULKAN", default=False):
                return f"llama-{version}-bin-ubuntu-vulkan-{arch_tag}.tar.gz"
            elif getenv("GGML_HIP", default=False):
                return None  # Build from source to match installed ROCm version
            else:
                return f"llama-{version}-bin-ubuntu-{arch_tag}.tar.gz"
        elif system == "windows":
            arch_tag = "arm64" if arch in ("arm64", "aarch64") else "x64"
            if getenv("GGML_CUDA", default=False):
                cuda_ver = os.environ.get("LLAMACPP_CUDA_RELEASE", "12.4")
                return f"llama-{version}-bin-win-cuda-{cuda_ver}-{arch_tag}.zip"
            elif getenv("GGML_VULKAN", default=False):
                return f"llama-{version}-bin-win-vulkan-{arch_tag}.zip"
            else:
                return f"llama-{version}-bin-win-cpu-{arch_tag}.zip"
        else:
            raise RuntimeError(f"Unsupported platform: {system}/{arch}")

    def _release_url(self) -> str | None:
        """Get the download URL for the pre-built release, or None if unavailable."""
        asset = self._release_asset_name()
        if asset is None:
            return None
        return f"https://github.com/ggml-org/llama.cpp/releases/download/{self.version}/{asset}"

    def download_release(self) -> None:
        """Download pre-built release and extract shared libraries.

        Downloads the release tarball for the current platform, extracts
        shared libraries (.dylib/.so/.dll) to thirdparty/llama.cpp/dynamic/.
        Headers are still obtained from the source checkout (call build() or
        setup() first to populate thirdparty/llama.cpp/include/).
        """
        # Ensure headers exist (source checkout + header copy)
        if not self.include.exists() or not any(self.include.iterdir()):
            self.log.info("Headers not found, running source setup for headers...")
            self.ensure_source()
            # Copy headers only (same as build() header section)
            self.prefix.mkdir(exist_ok=True)
            self.include.mkdir(exist_ok=True)
            self._copy_headers()
        if self.src_dir.exists():
            self.copy_licenses()

        url = self._release_url()
        if url is None:
            raise RuntimeError(
                f"No pre-built release available for {PLATFORM}/{ARCH} with the "
                f"current backend configuration. Build from source instead."
            )
        # Copy shared libraries to dynamic/ directory
        # Dereference symlinks so all files are concrete (wheels can't store symlinks)
        # On Windows, SHARED_LIB_EXTS includes ".lib" import libraries so
        # CMake find_library can resolve them on MSVC (the .dll is the
        # runtime; the .lib is the linker stub).
        self.dynamic_lib.mkdir(parents=True, exist_ok=True)
        lib_exts = SHARED_LIB_EXTS

        def _fetch_and_install(download_url: str) -> int:
            self.log.info(f"Downloading pre-built release: {download_url}")
            tmp_dir = Path(tempfile.mkdtemp())
            try:
                archive_path = self.download(download_url, tofolder=tmp_dir, max_size=1024 * 1024 * 500)
                extract_dir = tmp_dir / "extracted"
                extract_dir.mkdir()
                self.extract(archive_path, tofolder=extract_dir)
                # Find the extracted directory (tarball extracts to a subdirectory)
                extracted_dirs = [d for d in extract_dir.iterdir() if d.is_dir()]
                if extracted_dirs:
                    release_dir = extracted_dirs[0]
                else:
                    release_dir = extract_dir
                n = 0
                for item in release_dir.iterdir():
                    if not any(ext in item.name for ext in lib_exts):
                        continue
                    dest = self.dynamic_lib / item.name
                    if dest.exists() or dest.is_symlink():
                        dest.unlink()
                    shutil.copy2(str(item), str(dest))
                    n += 1
                    suffix = ""
                    if item.is_symlink():
                        suffix = f" (from symlink -> {os.readlink(str(item))})"
                    self.log.info(f"  {item.name}{suffix}")
                self.log.info(f"Installed {n} files to {self.dynamic_lib}")
                return n
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        _fetch_and_install(url)

        # Windows CUDA: also fetch the CUDA runtime DLLs (cudart, cublas, ...)
        # shipped in a companion archive on the llama.cpp release page. The
        # cudart archive is not versioned by llama.cpp release -- only by CUDA
        # version and arch.
        if PLATFORM == "Windows" and getenv("GGML_CUDA", default=False):
            arch = ARCH.lower()
            arch_tag = "arm64" if arch in ("arm64", "aarch64") else "x64"
            cuda_ver = os.environ.get("LLAMACPP_CUDA_RELEASE", "12.4")
            cudart_asset = f"cudart-llama-bin-win-cuda-{cuda_ver}-{arch_tag}.zip"
            cudart_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{self.version}/{cudart_asset}"
            _fetch_and_install(cudart_url)

        # Windows: upstream llama.cpp release zips ship .dll files only, no
        # .lib import libraries. MSVC's find_library / link step requires
        # .lib, so we synthesize them from each DLL's export table via the
        # standard dumpbin + lib /def pipeline (both tools live in the MSVC
        # dev env that cibuildwheel activates).
        if PLATFORM == "Windows":
            self._generate_import_libs()

    def _generate_import_libs(self) -> None:
        """Generate .lib import libraries from .dll files in dynamic_lib/.

        Uses MSVC's dumpbin to read each DLL's export table and lib /def to
        emit the matching import lib. Skips DLLs that already have a .lib
        sibling (e.g. if a future upstream release starts shipping them).

        MSVC tools are located via vswhere rather than PATH because
        cibuildwheel's MSVC environment is activated only for the main
        build step -- this method runs under CIBW_BEFORE_BUILD where PATH
        does not include the VS tool directories.
        """
        arch = ARCH.lower()
        machine = "ARM64" if arch in ("arm64", "aarch64") else "X64"
        host_arch = "Hostarm64" if arch in ("arm64", "aarch64") else "Hostx64"
        target_arch = "arm64" if arch in ("arm64", "aarch64") else "x64"
        export_re = re.compile(r"^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)")

        # Locate MSVC tools via vswhere (ships with VS Installer at a fixed path)
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        vswhere = Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
        if not vswhere.exists():
            raise RuntimeError(f"vswhere not found at {vswhere}")
        vs_install = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if not vs_install:
            raise RuntimeError("vswhere did not locate a Visual Studio installation")
        msvc_root = Path(vs_install) / "VC" / "Tools" / "MSVC"
        if not msvc_root.exists():
            raise RuntimeError(f"MSVC toolset directory missing: {msvc_root}")
        msvc_versions = sorted(
            [d for d in msvc_root.iterdir() if d.is_dir()],
            key=lambda p: p.name,
        )
        if not msvc_versions:
            raise RuntimeError(f"No MSVC toolset versions found under {msvc_root}")
        tool_dir = msvc_versions[-1] / "bin" / host_arch / target_arch
        dumpbin_exe = tool_dir / "dumpbin.exe"
        lib_exe = tool_dir / "lib.exe"
        if not dumpbin_exe.exists() or not lib_exe.exists():
            raise RuntimeError(f"dumpbin.exe or lib.exe missing under {tool_dir}")
        self.log.info(f"Using MSVC tools from {tool_dir}")

        self.log.info(f"Generating MSVC import libs in {self.dynamic_lib}")
        generated = 0
        for dll in sorted(self.dynamic_lib.glob("*.dll")):
            lib_path = dll.with_suffix(".lib")
            if lib_path.exists():
                continue
            dump = subprocess.run(
                [str(dumpbin_exe), "/exports", str(dll)],
                capture_output=True,
                text=True,
                check=True,
            )
            names: list[str] = []
            in_table = False
            for line in dump.stdout.splitlines():
                if "ordinal" in line and "name" in line and "RVA" in line:
                    in_table = True
                    continue
                if not in_table:
                    continue
                if line.strip().startswith("Summary"):
                    break
                m = export_re.match(line)
                if m:
                    names.append(m.group(1))
            if not names:
                self.log.info(f"  {dll.name}: no exports, skipping")
                continue
            def_path = dll.with_suffix(".def")
            def_path.write_text(f"LIBRARY {dll.name}\nEXPORTS\n" + "\n".join(names) + "\n")
            try:
                subprocess.run(
                    [
                        str(lib_exe),
                        f"/def:{def_path}",
                        f"/out:{lib_path}",
                        f"/machine:{machine}",
                        "/nologo",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                generated += 1
                self.log.info(f"  {lib_path.name} ({len(names)} exports)")
            finally:
                def_path.unlink(missing_ok=True)
                dll.with_suffix(".exp").unlink(missing_ok=True)
        self.log.info(f"Generated {generated} import libs")


class WhisperCppBuilder(GgmlBuilder):
    """build whisper.cpp"""

    name: str = "whisper.cpp"
    license_files: dict[str, str] = {"whisper.cpp.txt": "LICENSE"}
    version: str = WHISPERCPP_VERSION
    pin_key: str = "whisper_cpp"
    repo_url: str = "https://github.com/ggml-org/whisper.cpp"
    # whisper.cpp ships a single combined `ggml` lib (no split partials).
    base_libs: list[str] = ["ggml"]
    extra_libs: list[str] = ["whisper", "common"]

    def get_backend_cmake_options(self) -> dict[str, Any]:
        """CMake options for whisper.cpp (GGML_* flag names, Darwin-gated Metal)."""
        options: dict[str, Any] = {}
        sfx = " for whisper.cpp"

        metal = getenv("GGML_METAL", default=(PLATFORM == "Darwin")) and PLATFORM == "Darwin"
        cuda = getenv("GGML_CUDA", default=False)
        vulkan = getenv("GGML_VULKAN", default=False)
        sycl = getenv("GGML_SYCL", default=False)
        hip = getenv("GGML_HIP", default=False)
        opencl = getenv("GGML_OPENCL", default=False)

        self._set_backend(options, "GGML_METAL", metal, "Metal", sfx)
        self._set_backend(options, "GGML_CUDA", cuda, "CUDA", sfx)
        if cuda:
            self._apply_cuda_extras(options)
        self._set_backend(options, "GGML_VULKAN", vulkan, "Vulkan", sfx)
        self._set_backend(options, "GGML_SYCL", sycl, "SYCL", sfx)
        self._set_backend(options, "GGML_HIP", hip, "HIP/ROCm", sfx)
        if hip:
            self._apply_hip_archs(options)
            if getenv("GGML_HIP_ROCWMMA_FATTN", default=False):
                options["GGML_HIP_ROCWMMA_FATTN"] = "ON"
        self._set_backend(options, "GGML_OPENCL", opencl, "OpenCL", sfx)

        self._apply_blas(options, sfx)
        self._apply_cpu_options(options)
        return options

    INJECT_GGML = Path(__file__).resolve().parent / "cmake" / "whisper-use-llama-ggml.cmake"

    def _ggml_options(self) -> dict[str, Any]:
        """CMake options compiling whisper against llama.cpp's ggml source tree.

        Whisper links llama.cpp's ggml, so its bundled headers can disagree on
        enum values (`GGML_TYPE_COUNT` was 43 vs 44 at v1.9.5 / b12359).
        Injecting the `ggml` target keeps the PUBLIC `GGML_USE_<backend>`
        defines, which `WHISPER_USE_SYSTEM_GGML` drops; whisper uses them for
        KV-cache padding. Both values are passed even when empty, because
        they are CMake cache variables and would otherwise persist.
        """
        llama_ggml = self.project.src / "llama.cpp" / "ggml"
        if not (llama_ggml / "CMakeLists.txt").exists():
            self.log.warning(
                "%s missing: whisper.cpp compiles its bundled ggml, whose enums may not match the linked one",
                llama_ggml,
            )
            return {"CMAKE_PROJECT_whisper.cpp_INCLUDE": "", "CYLLAMA_GGML_SOURCE_DIR": ""}
        return {
            "CMAKE_PROJECT_whisper.cpp_INCLUDE": self.INJECT_GGML.as_posix(),
            "CYLLAMA_GGML_SOURCE_DIR": llama_ggml.as_posix(),
        }

    def build(self, shared: bool = False) -> None:
        """whisper.cpp main build function"""
        self.ensure_source()
        self.copy_licenses()
        self.log.info(f"building {self.name}")
        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self.glob_copy(self.src_dir / "examples", self.include, patterns=["*.h", "*.hpp"])
        self._apply_source_patches()

        # Get backend options
        backend_options = self.get_backend_cmake_options()

        # cyllama's CMakeLists takes every ggml lib from ${LLAMACPP_LIB}, so
        # `libwhisper.a` and `libcommon.a` call llama.cpp's ggml and must agree
        # with it on GGML_MAX_NAME (see StableDiffusionCppBuilder.GGML_MAX_NAME)
        # and on enum values (see _ggml_options).
        extra = self._ggml_options()
        self._drop_build_dir_on_ggml_change(extra)
        if StableDiffusionCppBuilder.uses_shared_ggml():
            extra.update(StableDiffusionCppBuilder.ggml_max_name_flags(backend_options))

        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=shared,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            CMAKE_CXX_VISIBILITY_PRESET="hidden",
            CMAKE_C_VISIBILITY_PRESET="hidden",
            CMAKE_VISIBILITY_INLINES_HIDDEN=True,
            CMAKE_INSTALL_LIBDIR="lib",  # Prevent lib64 on 64-bit Linux
            **extra,
            **backend_options,
        )
        self.cmake_build(build_dir=self.build_dir, release=True)
        self.cmake_install(build_dir=self.build_dir, prefix=self.prefix)
        self.copy_lib(self.build_dir, "examples", "common", self.lib)
        # self.glob_copy(self.build_dir / "bin", self.bin, patterns=["*"])


class StableDiffusionCppBuilder(GgmlBuilder):
    """build stable-diffusion.cpp"""

    name: str = "stable-diffusion.cpp"
    license_files: dict[str, str] = {
        "stable-diffusion.cpp.txt": "LICENSE",
        "darts-clone.txt": "thirdparty/LICENSE.darts_clone.txt",
        "oniguruma.txt": "thirdparty/oniguruma/COPYING",
        "utf8proc.txt": "thirdparty/utf8proc/LICENSE.md",
    }
    version: str = SDCPP_VERSION
    pin_key: str = "stable_diffusion_cpp"
    repo_url: str = "https://github.com/leejet/stable-diffusion.cpp.git"
    # SD installs only its own lib; ggml comes from llama.cpp by default,
    # or from SD's vendored copy when SD_USE_VENDORED_GGML is set to 1.
    base_libs: list[str] = ["stable-diffusion"]
    extra_libs: list[str] = []

    # stable-diffusion.cpp raises GGML_MAX_NAME (`add_definitions()` near the top
    # of its CMakeLists.txt) because its tensor names are long. llama.cpp
    # defaults to 64. When SD shares llama.cpp's ggml -- the default, and what
    # ships -- both sides must be compiled with the *same* value: `name` is an
    # inline `char[GGML_MAX_NAME]` in `struct ggml_tensor`, so a mismatch moves
    # every field after it. `extra` is the field right after `name`, and it is
    # the last one, so SD writing `tensor->extra` lands past the end of the real
    # struct -- on top of the following `ggml_object` header in the context
    # arena. The graph-cut segmented path writes it on every segment boundary
    # (`reset_segment_runtime_tensors`), which truncates the compute context's
    # object list mid-run; with the params backend on the CPU it corrupts the
    # malloc arena instead and glibc aborts with "corrupted double-linked list".
    # Nothing warns: the headers are identical, only the -D differs.
    #
    # `_verify_ggml_max_name()` re-reads the value out of the cloned tree on
    # every build, because this pin silently went stale once already: it sat at
    # 128 while upstream had moved to 160.
    GGML_MAX_NAME: int = 160

    @classmethod
    def ggml_max_name_flags(cls, backend_options: dict[str, Any]) -> dict[str, str]:
        """CMake options that compile every ggml language with `GGML_MAX_NAME`.

        Sets `CMAKE_<LANG>_FLAGS_INIT`, to which CMake appends its platform
        defaults. A `-DCMAKE_<LANG>_FLAGS` replaces them, which dropped MSVC's
        `/EHsc /GR`. CUDA and HIP have their own flag sets, so `.cu` files got
        the default 64; they are added only when that backend is on, to avoid
        CMake's unused-variable warning.
        """
        define = f"-DGGML_MAX_NAME={cls.GGML_MAX_NAME}"
        langs = ["C", "CXX"]
        langs += [
            lang for lang, opt in (("CUDA", "GGML_CUDA"), ("HIP", "GGML_HIP")) if backend_options.get(opt) == "ON"
        ]
        return {f"CMAKE_{lang}_FLAGS_INIT": define for lang in langs}

    def _verify_ggml_max_name(self) -> None:
        """Abort the build if upstream's GGML_MAX_NAME no longer matches the pin.

        llama.cpp's ggml is configured with `GGML_MAX_NAME` *before* SD is even
        cloned, so the value cannot simply be read from the source at that
        point -- it has to be pinned. This check closes the loop from the other
        side: once SD's tree is on disk, confirm the pin still describes it.
        The failure mode it guards against is silent memory corruption, not a
        compile error, so it fails the build rather than warning.
        """
        if not self.uses_shared_ggml():
            return
        cmakelists = self.src_dir / "CMakeLists.txt"
        if not cmakelists.exists():
            return
        match = re.search(r"add_definitions\(\s*-DGGML_MAX_NAME=(\d+)\s*\)", cmakelists.read_text())
        if match is None:
            self.log.warning(
                "%s: no GGML_MAX_NAME definition found in CMakeLists.txt; "
                "assuming the pinned %d still matches llama.cpp's ggml",
                self.name,
                self.GGML_MAX_NAME,
            )
            return
        upstream = int(match.group(1))
        if upstream != self.GGML_MAX_NAME:
            raise RuntimeError(
                f"{self.name} {self.version} sets GGML_MAX_NAME={upstream}, but llama.cpp's ggml "
                f"was built with {self.GGML_MAX_NAME}. Sharing one ggml across both requires the "
                f"same value: it sizes `name` inside `struct ggml_tensor`, so a mismatch shifts "
                f"`extra` and SD's writes to it land on the next ggml_object header (silent heap "
                f"corruption, not a link error). Set "
                f"StableDiffusionCppBuilder.GGML_MAX_NAME = {upstream} in scripts/manage.py and "
                f"the matching add_definitions() in cyllama's own CMakeLists.txt, then rebuild "
                f"llama.cpp so its ggml picks up the new value."
            )

    @staticmethod
    def uses_shared_ggml() -> bool:
        """Return True when SD is configured to share llama.cpp's ggml.

        ``SD_USE_VENDORED_GGML`` is the only switch for SD's ggml. Upstream's
        ``SD_USE_UPSTREAM_GGML`` and ``SD_GGML_SOURCE_DIR`` are derived from it
        in `_ggml_options` and are never set directly; see
        docs/build_backends.md.

        Sharing is the default. Mirrors the resolution order in CMakeLists.txt:
        ``SD_USE_VENDORED_GGML`` defaults to OFF, and the env var overrides it
        only when set -- ``0`` keeps sharing, any other value opts back into
        SD's vendored copy.
        """
        return os.environ.get("SD_USE_VENDORED_GGML", "0") == "0"

    def takes_ggml_patches(self) -> bool:
        # Shared mode compiles llama.cpp's already-patched tree. Vendored mode
        # compiles leejet's fork, which upstream-ggml patches do not match.
        return False

    def get_backend_cmake_options(self) -> dict[str, Any]:
        """CMake options for stable-diffusion.cpp (SD_* flag names plus GGML_METAL and GGML_BLAS)."""
        options: dict[str, Any] = {}
        sfx = " for stable-diffusion.cpp"

        metal = getenv("GGML_METAL", default=(PLATFORM == "Darwin")) and PLATFORM == "Darwin"
        cuda = getenv("GGML_CUDA", default=False)
        vulkan = getenv("GGML_VULKAN", default=False)
        sycl = getenv("GGML_SYCL", default=False)
        hip = getenv("GGML_HIP", default=False)
        opencl = getenv("GGML_OPENCL", default=False)

        self._set_backend(options, "SD_METAL", metal, "Metal", sfx)
        # SD_METAL=OFF leaves ggml's own default, which is ON for macOS.
        options["GGML_METAL"] = options["SD_METAL"]
        self._set_backend(options, "SD_CUDA", cuda, "CUDA", sfx)
        if cuda:
            self._apply_cuda_extras(options)
        self._set_backend(options, "SD_VULKAN", vulkan, "Vulkan", sfx)
        self._set_backend(options, "SD_SYCL", sycl, "SYCL", sfx)
        self._set_backend(options, "SD_HIPBLAS", hip, "HIP/ROCm", sfx)
        if hip:
            self._apply_hip_archs(options)
        self._set_backend(options, "SD_OPENCL", opencl, "OpenCL", sfx)
        self._apply_blas(options, sfx)
        self._apply_cpu_options(options)
        return options

    def _ggml_options(self) -> dict[str, Any]:
        """CMake options selecting the ggml tree SD compiles against.

        Shared mode: the extension links llama.cpp's ggml libs, so SD must
        compile against the same headers or `ggml_op`/`ggml_type` enum values
        diverge and SD builds graphs with wrong op ids. `SD_GGML_SOURCE_DIR`
        selects that tree; `SD_USE_UPSTREAM_GGML` compiles out the calls into
        leejet's ggml fork (INT8 ConvRot, native FP8, SageAttention), which
        upstream ggml lacks.

        Both are CMake cache variables, so vendored mode passes them too:
        omitting them keeps whatever an earlier shared configure cached.
        """
        if not self.uses_shared_ggml():
            return {"SD_USE_UPSTREAM_GGML": False, "SD_GGML_SOURCE_DIR": str(self.src_dir / "ggml")}

        # Both options arrived in master-883 (#1999). An older pin ignores them
        # and silently compiles the fork ggml, so fail instead.
        if not (self.src_dir / "cmake" / "ggml.cmake").exists():
            raise RuntimeError(
                f"{self.name} {self.version} predates SD_GGML_SOURCE_DIR (master-883); "
                f"it cannot be built against llama.cpp's ggml. Pin master-883 or later."
            )
        # The extension links llama.cpp's ggml either way, so building SD's fork
        # instead would leave fork-only symbols undefined and op ids mismatched.
        llama_ggml = self.project.src / "llama.cpp" / "ggml"
        if not llama_ggml.exists():
            raise RuntimeError(
                f"Cannot share ggml: {llama_ggml} is missing. Build llama.cpp first, or pass --sd-vendored-ggml."
            )
        return {"SD_USE_UPSTREAM_GGML": True, "SD_GGML_SOURCE_DIR": str(llama_ggml)}

    def build(self, shared: bool = False, examples: bool = True) -> None:
        """stable-diffusion.cpp main build function"""
        self.ensure_source()
        self.copy_licenses()
        self.log.info(f"building {self.name}")

        # Default path; --sd-vendored-ggml compiles and links SD's own ggml.
        self._verify_ggml_max_name()  # no-op in vendored mode
        ggml_options = self._ggml_options()
        self._drop_build_dir_on_ggml_change(ggml_options)

        self._apply_source_patches()

        self.prefix.mkdir(exist_ok=True)
        self.include.mkdir(exist_ok=True)
        self.glob_copy(self.src_dir, self.include, patterns=["*.h", "*.hpp"])
        # Copy stb headers for zero-dependency image I/O
        stb_src = self.src_dir / "thirdparty"
        if stb_src.exists():
            for stb_file in ["stb_image.h", "stb_image_write.h", "stb_image_resize.h"]:
                stb_path = stb_src / stb_file
                if stb_path.exists():
                    self.copy(stb_path, self.include)
                    self.log.info(f"Copied {stb_file} to include directory")

        # Get backend options
        backend_options = self.get_backend_cmake_options()

        self.cmake_config(
            src_dir=self.src_dir,
            build_dir=self.build_dir,
            BUILD_SHARED_LIBS=shared,
            CMAKE_POSITION_INDEPENDENT_CODE=True,
            CMAKE_CXX_VISIBILITY_PRESET="hidden",
            CMAKE_C_VISIBILITY_PRESET="hidden",
            CMAKE_VISIBILITY_INLINES_HIDDEN=True,
            CMAKE_INSTALL_LIBDIR="lib",  # Prevent lib64 on 64-bit Linux
            SD_BUILD_EXAMPLES=examples,
            **ggml_options,
            **backend_options,
        )
        self.cmake_build(build_dir=self.build_dir, release=True)
        self.cmake_install(build_dir=self.build_dir, prefix=self.prefix)
        self.copy_lib(self.build_dir, ".", "stable-diffusion", self.lib)


def check_sqlite_vector_vendor(vendored: Path, upstream: Path, patches: list[Path]) -> list[str]:
    """Compare `thirdparty/sqlite-vector/` with an upstream checkout plus `patches`.

    Applies `patches` to `upstream` in place, then requires every vendored file to
    match its counterpart under `src/`, `libs/` or the root byte for byte. Upstream
    `src/` and `libs/fp16/` files missing from `vendored` are reported, because
    CMakeLists.txt lists sources explicitly.
    """
    problems: list[str] = []
    for patch in patches:
        # autocrlf=true (Windows default) makes git apply write CRLF, breaking the byte compare.
        r = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "apply", str(patch.resolve())],
            cwd=str(upstream),
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            problems.append(f"{patch.name}: does not apply: {r.stderr.strip()}")
    if problems:
        return problems
    for committed in sorted(vendored.rglob("*")):
        if not committed.is_file():
            continue
        rel = committed.relative_to(vendored)
        candidates = [c for r in ("src", "libs", ".") if (c := upstream / r / rel).is_file()]
        if not candidates:
            problems.append(f"{rel.as_posix()}: no counterpart in sqlite-vector checkout")
        elif candidates[0].read_bytes() != committed.read_bytes():
            problems.append(f"{rel.as_posix()}: differs from upstream plus patches")
    for sub, base in (("src", "src"), ("libs/fp16", "libs")):
        for f in sorted((upstream / sub).glob("*")):
            if f.is_file() and not (vendored / f.relative_to(upstream / base)).exists():
                problems.append(f"{f.relative_to(upstream).as_posix()}: not vendored")
    return problems


class SqliteVectorBuilder(Builder):
    """build sqlite-vector extension"""

    name: str = "sqlite-vector"
    version: str = SQLITEVECTOR_VERSION
    pin_key: str = "sqlite_vector"
    repo_url: str = "https://github.com/sqliteai/sqlite-vector.git"
    libs: list[str] = ["vector"]
    # SQLite loadable extensions have no static form.
    produces_static: bool = False

    @staticmethod
    def _dynamic_lib_filename(name: str) -> str:
        """SQLite extensions use a bare `<name>.<ext>` filename (no `lib` prefix)."""
        if PLATFORM == "Darwin":
            return f"{name}.dylib"
        if PLATFORM == "Windows":
            return f"{name}.dll"
        return f"{name}.so"

    @property
    def dynamic_lib(self) -> Path:
        """The extension is installed directly into the package's rag/ subdir."""
        return self.package_dest

    @property
    def extension_name(self) -> str:
        """Get platform-specific extension name"""
        return self._dynamic_lib_filename("vector")

    @property
    def package_dest(self) -> Path:
        """Destination directory in the package for runtime extension"""
        return self.project.cwd / "src" / "cyllama" / "rag"

    def build(self, shared: bool = True) -> None:
        """sqlite-vector main build function using make"""
        self.ensure_source()
        self.log.info(f"building {self.name}")

        # Ensure destination directory exists
        self.package_dest.mkdir(parents=True, exist_ok=True)

        # Clean any previous build
        self.cmd("make clean", cwd=self.src_dir)

        self._apply_source_patches()
        self.cmd("make extension", cwd=self.src_dir)

        # Copy the extension to package directory (for runtime use)
        dist_dir = self.src_dir / "dist"
        ext_path = dist_dir / self.extension_name
        if ext_path.exists():
            self.copy(ext_path, self.package_dest)
            self.log.info(f"Copied {self.extension_name} to {self.package_dest}")
        else:
            self.log.warning(f"Extension not found: {ext_path}")


# ----------------------------------------------------------------------------
# wheel_repair (module-level so both the CLI `do_wheel_repair` and the
# legacy WheelBuilder.build_*_wheel methods can call into it without
# duplicating the exclude lists)

# Per-backend excludes -- the canonical list. Mirrors what was previously
# inlined into .github/workflows/build-gpu-wheels*.yml as
# CIBW_REPAIR_WHEEL_COMMAND_* --exclude flags. Edit this dict to add or
# remove a backend exclude; CI and the local Makefile both pick it up.
# Sonames that are present on essentially every Linux host (system/toolchain
# runtimes, not SDK-specific). They appear in the wheel-repair exclude lists
# because we don't bundle them, but their absence is never the user's problem,
# so they are filtered out of the build_config "host_runtimes" detection list.
_HOST_SYSTEM_SONAMES: set[str] = {"libgomp.so.1"}

_EXCLUDES_LINUX: dict[str, list[str]] = {
    "": [],
    "cpu": [],
    "cuda": [
        "libcuda.so.1",
        "libcudart.so.12",
        "libcublas.so.12",
        "libcublasLt.so.12",
        "libgomp.so.1",
    ],
    "vulkan": ["libvulkan.so.1", "libgomp.so.1"],
    "hip": [
        "libamdhip64.so.7",
        "libhipblas.so.3",
        "librocblas.so.5",
        "libhsa-runtime64.so.1",
        "librocsolver.so.0",
        "libhipblaslt.so.1",
        "libamd_comgr.so.3",
        "librocprofiler-register.so.0",
        # Not linked by the wheel; listed so host_runtimes covers hipBLASLt's
        # roctracer and rocRoller dependencies.
        "libroctx64.so.4",
        "librocroller.so.1",
        "libgomp.so.1",
    ],
    "sycl": [
        "libsycl.so.8",
        "libOpenCL.so.1",
        "libsvml.so",
        "libimf.so",
        "libintlc.so.5",
        "libtbb.so.12",
        "libgomp.so.1",
        # Intel MKL (oneMKL): llama.cpp's SYCL backend links against MKL
        # for GEMM. Glob form covers the many split shared objects
        # (libmkl_core, libmkl_sycl_blas, etc.) which are version-coupled
        # to the user's oneAPI install and must not be bundled.
        "libmkl_*.so*",
        # Intel LLVM-OpenMP runtime, pulled in by MKL. Cannot coexist with
        # libgomp in one process without KMP_DUPLICATE_LIB_OK; keep it as
        # a runtime dep.
        "libiomp5.so",
        # Intel DPC++ compiler random-number runtime, typically pulled in
        # transitively alongside libsvml/libimf. Defensive: a no-op if it
        # isn't in the closure.
        "libirng.so",
        # oneDNN, linked by ggml-sycl for flash attention and GEMM.
        "libdnnl.so.3",
    ],
    "opencl": ["libOpenCL.so.1", "libgomp.so.1"],
    "metal": [],
}
_DARWIN_BASE_EXCLUDES = ["libssl", "libcrypto"]
_EXCLUDES_DARWIN: dict[str, list[str]] = {
    "": _DARWIN_BASE_EXCLUDES,
    "cpu": _DARWIN_BASE_EXCLUDES,
    "metal": _DARWIN_BASE_EXCLUDES,
    "vulkan": _DARWIN_BASE_EXCLUDES + ["libvulkan", "libMoltenVK"],
    "cuda": _DARWIN_BASE_EXCLUDES,
    "hip": _DARWIN_BASE_EXCLUDES,
    "sycl": _DARWIN_BASE_EXCLUDES,
    "opencl": _DARWIN_BASE_EXCLUDES,
}
# Windows: --include forces a backend DLL into the wheel; --no-dll excludes
# vendor/driver runtimes the user's GPU driver provides.
_WIN_INCLUDES: dict[str, list[str]] = {
    "cuda": ["ggml-cuda.dll"],
    "vulkan": ["ggml-vulkan.dll"],
}
_WIN_EXCLUDES: dict[str, list[str]] = {
    "cuda": ["nvcuda.dll", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"],
}
# delvewheel mangles bundled non-system DLLs to hash-suffixed names and rewrites
# the import tables of everything in the dependency graph to match. Backend
# plugins arrive via --include and are NOT in that graph -- nothing in the wheel
# imports them, that is why --include is needed -- so their own import tables are
# never rewritten and they keep importing the pre-mangling names. Pin the project
# libs to their real names so an --include'd plugin can resolve them.
#
# Applied unconditionally, not per-backend: the CPU wheel static-links ggml into
# the extensions and bundles none of these, so the flag is a no-op there, while
# one shared list means a future --include'd plugin cannot reintroduce the bug.
# Confirmed broken in the published 0.4.2 cuda12 and vulkan Windows wheels; see
# windows-dll-mangling.md.
#
# msvcp140.dll is here for the same reason: the plugins import it by its real
# name, and the mangled copy is invisible to them, so on a machine without the
# VC++ redistributable they would not load. Keeping the real name gives up
# delvewheel's isolation -- if another package has already loaded an older
# msvcp140.dll into the process, the loader reuses that one instead.
_WIN_NO_MANGLE: list[str] = [
    "ggml.dll",
    "ggml-base.dll",
    "ggml-cpu.dll",
    "llama.dll",
    "mtmd.dll",
    "msvcp140.dll",
]

# GPU backends share a manylinux platform override -- their SDK libs
# (CUDA/Vulkan/ROCm/oneAPI) reference glibc symbols newer than
# manylinux_2_28's floor, so we widen to manylinux_2_35.
_GPU_BACKENDS = frozenset({"cuda", "vulkan", "hip", "sycl", "opencl"})


def _infer_backend_from_env() -> str:
    """Pick the active backend short-name from current GGML_* env.

    GPU backends are checked first so that on macOS the Metal default
    doesn't shadow an explicit GGML_VULKAN=1 etc. Returns 'cpu' when no
    backend is enabled (a true CPU-only build with everything off).
    """
    for env, short in (
        ("GGML_CUDA", "cuda"),
        ("GGML_VULKAN", "vulkan"),
        ("GGML_SYCL", "sycl"),
        ("GGML_HIP", "hip"),
        ("GGML_OPENCL", "opencl"),
    ):
        if getenv(env, default=False):
            return short
    if PLATFORM == "Darwin" and getenv("GGML_METAL", default=True):
        return "metal"
    return "cpu"


def _fix_macos_vulkan_wheel_impl(wheel_target: Path, log: logging.Logger) -> None:
    """Core of do_fix_macos_vulkan_wheel that takes a Path directly.

    Extracted so do_wheel_repair can invoke it without building an
    argparse.Namespace. do_fix_macos_vulkan_wheel is a thin CLI wrapper
    around this.
    """
    OLD = "/usr/local/opt/vulkan-loader/lib/libvulkan.1.dylib"
    NEW = "@rpath/libvulkan.1.dylib"
    RPATHS = ["/opt/homebrew/lib", "/usr/local/lib"]

    if wheel_target.is_dir():
        candidates = sorted(
            wheel_target.glob("*.whl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            log.error(f"no *.whl found in {wheel_target}")
            sys.exit(1)
        wheel_path = candidates[0]
    elif wheel_target.is_file():
        wheel_path = wheel_target
    else:
        log.error(f"wheel not found: {wheel_target}")
        sys.exit(1)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        with zipfile.ZipFile(wheel_path) as z:
            z.extractall(tmp)

        patched = 0
        for f in tmp.rglob("*"):
            if f.is_symlink() or not f.is_file():
                continue
            if f.suffix not in (".so", ".dylib"):
                continue
            otool = subprocess.run(
                ["otool", "-L", str(f)],
                capture_output=True,
                text=True,
                check=False,
            )
            if OLD not in otool.stdout:
                continue
            subprocess.run(["install_name_tool", "-change", OLD, NEW, str(f)], check=True)
            rpaths_out = subprocess.run(["otool", "-l", str(f)], capture_output=True, text=True, check=True).stdout
            existing_rpaths: set[str] = set()
            lines = rpaths_out.splitlines()
            for i, line in enumerate(lines):
                if "cmd LC_RPATH" not in line:
                    continue
                for j in range(i + 1, min(i + 4, len(lines))):
                    if "path " in lines[j]:
                        seg = lines[j].split("path ", 1)[1]
                        existing_rpaths.add(seg.split(" (offset", 1)[0].strip())
                        break
            for rp in RPATHS:
                if rp not in existing_rpaths:
                    subprocess.run(["install_name_tool", "-add_rpath", rp, str(f)], check=True)
            subprocess.run(
                ["codesign", "--force", "--sign", "-", str(f)],
                check=True,
                capture_output=True,
            )
            patched += 1
            log.info(f"patched {f.relative_to(tmp)}")

        if patched == 0:
            log.info(f"no files referenced {OLD}; wheel untouched")
            return

        # Regenerate RECORD and repack. `wheel pack` does both.
        dist_info_dirs = list(tmp.glob("*.dist-info"))
        if len(dist_info_dirs) != 1:
            log.error(f"expected exactly one *.dist-info dir, got {dist_info_dirs}")
            sys.exit(1)
        out_dir = wheel_path.parent
        subprocess.run(
            [sys.executable, "-m", "wheel", "pack", str(tmp), "--dest-dir", str(out_dir)],
            check=True,
        )
        log.info(f"patched {patched} files, repacked wheel in {out_dir}")


def _run_wheel_repair(
    *,
    backend: str,
    wheel_target: Path,
    dest_dir: Path,
    project: "Project",
    log: logging.Logger,
    archs: Optional[str] = None,
) -> None:
    """Repair built wheel(s), bundling shared-library deps.

    Module-level so both the CLI command (do_wheel_repair) and the legacy
    WheelBuilder.build_*_wheel methods can call it. Auto-invokes the
    macOS Vulkan post-process for backend=='vulkan' on Darwin.

    Args:
        backend: short backend name. Drives the per-platform exclude /
            include / no-dll lists. '' or 'cpu' = no excludes (still does
            manylinux tag normalization on Linux).
        wheel_target: a wheel file, OR a directory to glob for wheels.
            On Linux, dir glob matches only '*-linux_*.whl' to avoid
            re-processing an already-repaired manylinux wheel.
        dest_dir: where repaired wheels are written.
        project: cwd-anchored Project (for thirdparty/<x>/dynamic paths).
        log: logger to use for command tracing and error messages.
        archs: comma-separated arch list passed through to `delocate-wheel
            --require-archs` on macOS (typically the cibuildwheel
            {delocate_archs} substitution). Ignored on Linux/Windows.
    """
    explicit_wheel = wheel_target.is_file()
    if wheel_target.is_dir():
        pattern = "*-linux_*.whl" if PLATFORM == "Linux" else "*.whl"
        wheels = sorted(wheel_target.glob(pattern))
    elif explicit_wheel:
        wheels = [wheel_target]
    else:
        log.error(f"wheel path not found: {wheel_target}")
        sys.exit(1)
    if not wheels:
        log.info(f"wheel_repair: no wheel to repair in {wheel_target}")
        return

    dest_dir.mkdir(parents=True, exist_ok=True)
    dynlib = [
        project.thirdparty / "llama.cpp" / "dynamic",
        project.thirdparty / "stable-diffusion.cpp" / "dynamic",
        project.thirdparty / "whisper.cpp" / "dynamic",
    ]
    # Whichever thirdparty/<x>/dynamic dirs exist are added to the loader path
    # below so the repair tool can find the shared deps to bundle. A dynamic GPU
    # build produces llama.cpp/dynamic (whisper/sd are static-linked into the
    # extension); if a dep is genuinely missing the repair tool errors on its
    # own, so no separate precheck is needed here.
    existing = [str(d) for d in dynlib if d.is_dir()]

    # Resolve each repair tool's entry-point script next to sys.executable
    # so we don't depend on PATH or uvx being preinstalled. cibuildwheel
    # passes its per-build interpreter as sys.executable when invoked via
    # CIBW_REPAIR_WHEEL_COMMAND_*.
    scripts_dir = Path(sysconfig.get_path("scripts"))

    def _install(*pkgs: str) -> None:
        # Pinned (REPAIR_TOOLS): these tools rewrite the shipped binaries.
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", *(REPAIR_TOOLS[p] for p in pkgs)])

    def _script(name: str) -> str:
        exe = scripts_dir / (f"{name}.exe" if PLATFORM == "Windows" else name)
        if not exe.exists():
            log.error(f"entry-point script not found: {exe}")
            sys.exit(1)
        return str(exe)

    if PLATFORM == "Linux":
        _install("auditwheel")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join(existing + [env.get("LD_LIBRARY_PATH", "")])
        for whl in wheels:
            cmd = [_script("auditwheel"), "repair", "-w", str(dest_dir)]
            if backend in _GPU_BACKENDS:
                cmd += ["--plat", "manylinux_2_35_x86_64"]
            for exc in _EXCLUDES_LINUX.get(backend, []):
                cmd += ["--exclude", exc]
            cmd.append(str(whl))
            log.info(" ".join(cmd))
            subprocess.check_call(cmd, env=env)
            if not explicit_wheel:
                whl.unlink()
    elif PLATFORM == "Darwin":
        # `wheel` is needed by _fix_macos_vulkan_wheel_impl (python -m wheel
        # pack) for the vulkan repack step; cibw's venv doesn't ship it.
        if backend == "vulkan":
            _install("delocate", "wheel")
        else:
            _install("delocate")
        env = os.environ.copy()
        env["DYLD_LIBRARY_PATH"] = os.pathsep.join(existing + [env.get("DYLD_LIBRARY_PATH", "")])
        for whl in wheels:
            cmd = [_script("delocate-wheel"), "-v", "-w", str(dest_dir)]
            if archs:
                cmd += ["--require-archs", archs]
            for exc in _EXCLUDES_DARWIN.get(backend, _DARWIN_BASE_EXCLUDES):
                cmd += ["--exclude", exc]
            cmd.append(str(whl))
            log.info(" ".join(cmd))
            subprocess.check_call(cmd, env=env)
        if backend == "vulkan":
            # delocate's --exclude libvulkan leaves the hardcoded Homebrew
            # libvulkan path intact; rewrite it to @rpath so the wheel
            # loads on Apple Silicon and Intel Homebrew alike.
            _fix_macos_vulkan_wheel_impl(dest_dir, log)
    elif PLATFORM == "Windows":
        _install("delvewheel")
        for whl in wheels:
            cmd = [_script("delvewheel"), "repair", "-w", str(dest_dir)]
            if existing:
                cmd += ["--add-path", ";".join(existing)]
            for inc in _WIN_INCLUDES.get(backend, []):
                cmd += ["--include", inc]
            for exc in _WIN_EXCLUDES.get(backend, []):
                cmd += ["--no-dll", exc]
            if _WIN_NO_MANGLE:
                cmd += ["--no-mangle", ";".join(_WIN_NO_MANGLE)]
            cmd.append(str(whl))
            log.info(" ".join(cmd))
            subprocess.check_call(cmd)
    else:
        log.error(f"unsupported platform: {PLATFORM}")
        sys.exit(1)


# ----------------------------------------------------------------------------
# wheel_builder


@dataclass
class WheelFilename:
    """Wheel filename dataclass with parser.

    credits:
        wheel parsing code is derived from
        from https://github.com/wheelodex/wheel-filename
        Copyright (c) 2020-2022 John Thorvald Wodder II

    This version uses dataclasses instead of NamedTuples in the original
    and packages the parsing function and the regex patterns in the
    class itself.
    """

    PYTHON_TAG_RGX = r"[\w\d]+"
    ABI_TAG_RGX = r"[\w\d]+"
    PLATFORM_TAG_RGX = r"[\w\d]+"

    WHEEL_FILENAME_PATTERN = re.compile(
        r"(?P<project>[A-Za-z0-9](?:[A-Za-z0-9._]*[A-Za-z0-9])?)"
        r"-(?P<version>[A-Za-z0-9_.!+]+)"
        r"(?:-(?P<build>[0-9][\w\d.]*))?"
        r"-(?P<python_tags>{0}(?:\.{0})*)"
        r"-(?P<abi_tags>{1}(?:\.{1})*)"
        r"-(?P<platform_tags>{2}(?:\.{2})*)"
        r"\.[Ww][Hh][Ll]".format(PYTHON_TAG_RGX, ABI_TAG_RGX, PLATFORM_TAG_RGX)
    )

    project: str
    version: str
    build: Optional[str]
    python_tags: List[str]
    abi_tags: List[str]
    platform_tags: List[str]

    def __str__(self) -> str:
        if self.build:
            fmt = "{0.project}-{0.version}-{0.build}-{1}-{2}-{3}.whl"
        else:
            fmt = "{0.project}-{0.version}-{1}-{2}-{3}.whl"
        return fmt.format(
            self,
            ".".join(self.python_tags),
            ".".join(self.abi_tags),
            ".".join(self.platform_tags),
        )

    @classmethod
    def from_path(cls, path: Pathlike) -> "WheelFilename":
        """Parse a wheel filename into its components"""
        basename = Path(path).name
        m = cls.WHEEL_FILENAME_PATTERN.fullmatch(basename)
        if not m:
            raise TypeError("incorrect wheel name")
        return cls(
            project=m.group("project"),
            version=m.group("version"),
            build=m.group("build"),
            python_tags=m.group("python_tags").split("."),
            abi_tags=m.group("abi_tags").split("."),
            platform_tags=m.group("platform_tags").split("."),
        )


class WheelBuilder(ShellCmd):
    """cyllama wheel builder

    Automates wheel building and handle special cases
    when building cyllama locally and on github actions,
    especially whenc considering the number of different products given
    build-variants * platforms * architectures:
        {dynamic, static} * {macos, linux} * {x86_64, arm64|aarch64}
    """

    universal: bool
    project: Project

    def __init__(self, universal: bool = False) -> None:
        self.universal = universal
        self.project = Project()
        self.log = logging.getLogger(self.__class__.__name__)

    def get_min_osx_ver(self) -> str:
        """set MACOSX_DEPLOYMENT_TARGET

        credits: cibuildwheel
        ref: https://github.com/pypa/cibuildwheel/blob/main/cibuildwheel/macos.py
        thanks: @henryiii
        post: https://github.com/pypa/wheel/issues/573

        MACOSX_DEPLOYMENT_TARGET_DEFAULT on every architecture, as the CI
        wheels use; x86_64 used 10.9 here and 11.0 in CI.
        """
        min_osx_ver = MACOSX_DEPLOYMENT_TARGET_DEFAULT
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = min_osx_ver
        return min_osx_ver

    @property
    def is_static(self) -> bool:
        return self.getenv("STATIC")

    @property
    def is_macos_arm64(self) -> bool:
        return PLATFORM == "Darwin" and ARCH == "arm64"

    @property
    def is_macos_x86_64(self) -> bool:
        return PLATFORM == "Darwin" and ARCH == "x86_64"

    @property
    def is_linux_x86_64(self) -> bool:
        return PLATFORM == "Linux" and ARCH == "x86_64"

    @property
    def is_linux_aarch64(self) -> bool:
        return PLATFORM == "Linux" and ARCH == "aarch64"

    def clean(self) -> None:
        if self.project.build.exists():
            shutil.rmtree(self.project.build, ignore_errors=True)
        if self.project.dist.exists():
            shutil.rmtree(self.project.dist)

    def reset(self) -> None:
        self.clean()
        if self.project.wheels.exists():
            shutil.rmtree(self.project.wheels)

    def check(self) -> None:
        have_wheels = bool(self.project.wheels.glob("*.whl"))
        if not have_wheels:
            self.fail("no wheels created")

    def ensure_wheels_dir(self) -> None:
        """Ensure wheels directory exists"""
        if not self.project.wheels.exists():
            self.project.wheels.mkdir()

    def build_wheel(self, static: bool = False, override: bool = True) -> None:
        assert PY_VER_MINOR >= 8, "only supporting python >= 3.8"

        # Build wheel using scikit-build-core via uv
        _cmd = "uv build --wheel"

        if PLATFORM == "Darwin":
            ver = self.get_min_osx_ver()
            if self.universal:
                prefix = f"ARCHFLAGS='-arch arm64 -arch x86_64' _PYTHON_HOST_PLATFORM='macosx-{ver}-universal2' "
                _cmd = prefix + _cmd

        self.cmd(_cmd)

    def test_wheels(self) -> None:
        venv = self.project.wheels / "venv"
        if venv.exists():
            shutil.rmtree(venv)

        for wheel in self.project.wheels.glob("*.whl"):
            self.cmd("virtualenv venv", cwd=self.project.wheels)
            if PLATFORM in ["Linux", "Darwin"]:
                vpy = venv / "bin" / "python"
                vpip = venv / "bin" / "pip"
            elif PLATFORM == "Windows":
                vpy = venv / "Scripts" / "python"
                vpip = venv / "Scripts" / "pip"
            else:
                self.fail("platform not supported")

            self.cmd(f"{vpip} install {wheel}")
            if "static" in str(wheel):
                target = "static"
                imported = "cyllama"
                self.log.info("static variant test")
            else:
                target = "dynamic"
                imported = "interp"
                self.log.info("dynamic variant test")
            val = self.get(
                f'{vpy} -c "from cyllama import {imported};print(len(dir({imported})))"',
                shell=True,
                cwd=self.project.wheels,
            )
            self.log.info(f"cyllama.{imported} # objects: {val}")
            assert val, f"cyllama {target} wheel test: FAILED"
            self.log.info(f"cyllama {target} wheel test: OK")
            if venv.exists():
                shutil.rmtree(venv)

    def build_dynamic_wheel(self) -> None:
        """Build a dynamic-link wheel and bundle ggml/llama/sd/whisper libs.

        Delegates the bundling step to `_run_wheel_repair`, inferring the
        backend from the current GGML_* env (so `GGML_SYCL=1 manage.py
        wheel --dynamic` gets the SYCL exclude list, not a bare auditwheel
        that would vendor MKL etc.). Output lands in self.project.wheels
        for parity with the prior recipe.
        """
        self.log.info("building dynamic build wheel")
        self.clean()
        self.ensure_wheels_dir()
        self.build_wheel()
        _run_wheel_repair(
            backend=_infer_backend_from_env(),
            wheel_target=self.project.dist,
            dest_dir=self.project.wheels,
            project=self.project,
            log=self.log,
        )

    def build_static_wheel(self) -> None:
        """Build a static-link wheel.

        On Linux, runs `_run_wheel_repair(backend='cpu')` to normalise the
        platform tag from `linux_x86_64` (which pip refuses) to
        `manylinux_*`. Static wheels have no external .so deps to bundle,
        so the exclude list is empty and auditwheel just validates +
        re-tags. On macOS/Windows, `uv build` already emits the correct
        platform tag (macosx_*/win_amd64), so the repair step is skipped.
        """
        self.log.info("building static build wheel")
        self.clean()
        self.ensure_wheels_dir()
        self.build_wheel(static=True)
        if PLATFORM == "Linux":
            _run_wheel_repair(
                backend="cpu",
                wheel_target=self.project.dist,
                dest_dir=self.project.dist,
                project=self.project,
                log=self.log,
            )
        for wheel in self.project.dist.glob("*.whl"):
            w = WheelFilename.from_path(wheel)
            w.project = "cyllama-static"
            renamed_wheel = str(w)
            os.rename(wheel, renamed_wheel)
            shutil.move(renamed_wheel, self.project.wheels)

    def build(self) -> None:
        if self.is_static:
            self.build_static_wheel()
        else:
            self.build_dynamic_wheel()
        self.check()
        self.clean()

    def release(self) -> None:
        self.reset()
        self.build_dynamic_wheel()
        self.build_static_wheel()
        self.check()
        self.clean()


# ----------------------------------------------------------------------------
# argdeclare


# TypeVar representing "any callable", used to type the decorators below so
# they preserve the wrapped function's concrete signature. Returning
# `Callable[[_F], _F]` tells type-checkers "takes an F, returns the same F"
_F = TypeVar("_F", bound=Callable[..., Any])


# option decorator
def option(*args: Any, **kwds: Any) -> Callable[[_F], _F]:
    def _decorator(func: _F) -> _F:
        _option = (args, kwds)
        if hasattr(func, "options"):
            func.options.append(_option)
        else:
            func.options = [_option]  # type: ignore[attr-defined]
        return func

    return _decorator


# bool option decorator
def opt(long: str, short: str, desc: str, **kwargs: Any) -> Callable[[_F], _F]:
    return option(long, short, help=desc, action="store_true", **kwargs)


# arg decorator
arg = option


# combines option decorators
def option_group(*options: Callable[[_F], _F]) -> Callable[[_F], _F]:
    def _decorator(func: _F) -> _F:
        for option in options:
            func = option(func)
        return func

    return _decorator


class MetaCommander(type):
    def __new__(cls, classname: str, bases: tuple[type, ...], classdict: dict[str, Any]) -> "MetaCommander":
        classdict = dict(classdict)
        subcmds: dict[str, dict[str, Any]] = {}
        for name, func in list(classdict.items()):
            if name.startswith("do_"):
                name = name[3:]
                subcmd: dict[str, Any] = {"name": name, "func": func, "options": []}
                if hasattr(func, "options"):
                    subcmd["options"] = func.options
                subcmds[name] = subcmd
        classdict["_argparse_subcmds"] = subcmds
        return type.__new__(cls, classname, bases, classdict)


class Application(ShellCmd, metaclass=MetaCommander):
    """cyllama build manager"""

    version: str = ""  # set from pyproject.toml in __init__
    epilog: str = ""
    default_args: list[str] = ["--help"]
    project: Project
    parser: argparse.ArgumentParser
    options: argparse.Namespace
    _argparse_subcmds: dict[str, Any]  # Added by metaclass

    def __init__(self) -> None:
        self.project = Project()
        self.version = project_version()
        self.log = logging.getLogger(self.__class__.__name__)

    def parse_args(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            # prog = self.name,
            formatter_class=argparse.RawDescriptionHelpFormatter,
            description=self.__doc__,
            epilog=self.epilog,
        )
        return parser

    def cmdline(self) -> None:
        self.parser = self.parse_args()

        self.parser.add_argument("-v", "--version", action="version", version="%(prog)s " + self.version)

        subparsers = self.parser.add_subparsers(
            title="subcommands",
            description="valid subcommands",
            help="additional help",
            metavar="",
        )

        for name in sorted(self._argparse_subcmds.keys()):
            subcmd = self._argparse_subcmds[name]
            subparser = subparsers.add_parser(subcmd["name"], help=subcmd["func"].__doc__)
            for args, kwds in subcmd["options"]:
                subparser.add_argument(*args, **kwds)
            subparser.set_defaults(func=subcmd["func"])

        if len(sys.argv) <= 1:
            options = self.parser.parse_args(self.default_args)
        else:
            options = self.parser.parse_args()

        self.options = options
        options.func(self, options)

    # ------------------------------------------------------------------------
    # setup

    def do_setup(self, args: argparse.Namespace) -> None:
        """setup prerequisites"""
        # for Builder in [LlamaCppBuilder, WhisperCppBuilder, StableDiffusionCppBuilder]:
        for Builder in [LlamaCppBuilder]:
            builder = Builder()
            builder.setup()

    # ------------------------------------------------------------------------
    # build

    @opt("--metal", "-m", "enable Metal backend (macOS)")
    @opt("--cuda", "-c", "enable CUDA backend (NVIDIA GPUs)")
    @opt("--vulkan", "-V", "enable Vulkan backend (cross-platform)")
    @opt("--sycl", "-y", "enable SYCL backend (Intel GPUs)")
    @opt("--hip", "-H", "enable HIP/ROCm backend (AMD GPUs)")
    @opt("--opencl", "-o", "enable OpenCL backend")
    @option("--blas", help="enable BLAS backend (use GGML_BLAS_VENDOR env var for vendor)", action="store_true")
    @option("--no-openmp", help="disable OpenMP", action="store_true")
    @opt("--cpu-only", "-C", "disable all GPU backends (CPU only)")
    @option(
        "--cpu-all-variants",
        help="build CPU backend variants for all x86 ISAs (requires --dynamic)",
        action="store_true",
    )
    @opt("-w", "--whisper-cpp", "build whisper-cpp")
    @opt("-d", "--stable-diffusion", "build stable-diffusion")
    @opt("-l", "--llama-cpp", "build llama-cpp")
    @opt("-v", "--sqlite-vector", "build sqlite-vector")
    @opt("-s", "--shared", "build shared libraries")
    @opt("-a", "--all", "build all")
    @opt("-D", "--deps-only", "build dependencies only, skip editable install")
    @opt("--dynamic", "-Y", "dynamic linking; source build unless SD_USE_VENDORED_GGML=1")
    @option(
        "--no-sd-examples", help="skip building stable-diffusion.cpp examples (sd-cli, sd-server)", action="store_true"
    )
    @option(
        "--sd-shared-ggml",
        help="link stable-diffusion against llama.cpp's ggml (default; kept for explicitness)",
        action="store_true",
    )
    @option(
        "--sd-vendored-ggml",
        help="fallback: build and link stable-diffusion's own ggml fork instead of llama.cpp's "
        "(sets SD_USE_VENDORED_GGML=1)",
        action="store_true",
    )
    @option(
        "--llama-version",
        default=LLAMACPP_VERSION,
        help=f"llama.cpp version (default: {LLAMACPP_VERSION})",
    )
    @option(
        "--whisper-version",
        default=WHISPERCPP_VERSION,
        help=f"whisper.cpp version (default: {WHISPERCPP_VERSION})",
    )
    @option(
        "--sd-version",
        default=SDCPP_VERSION,
        help=f"stable-diffusion.cpp version (default: {SDCPP_VERSION})",
    )
    @option(
        "--vector-version",
        default=SQLITEVECTOR_VERSION,
        help=f"sqlite-vector version (default: {SQLITEVECTOR_VERSION})",
    )
    def do_build(self, args: argparse.Namespace) -> None:
        """build packages"""
        # Set backend environment variables based on command-line args
        if args.cpu_only:
            os.environ["GGML_METAL"] = "0"
            os.environ["GGML_CUDA"] = "0"
            os.environ["GGML_VULKAN"] = "0"
            os.environ["GGML_SYCL"] = "0"
            os.environ["GGML_HIP"] = "0"
            os.environ["GGML_OPENCL"] = "0"
        else:
            if args.metal:
                os.environ["GGML_METAL"] = "1"
            if args.cuda:
                os.environ["GGML_CUDA"] = "1"
            if args.vulkan:
                os.environ["GGML_VULKAN"] = "1"
            if args.sycl:
                os.environ["GGML_SYCL"] = "1"
            if args.hip:
                os.environ["GGML_HIP"] = "1"
            if args.opencl:
                os.environ["GGML_OPENCL"] = "1"
        if args.blas:
            os.environ["GGML_BLAS"] = "1"
        if args.no_openmp:
            os.environ["GGML_OPENMP"] = "0"
        if args.cpu_all_variants:
            os.environ["GGML_CPU_ALL_VARIANTS"] = "1"

        if args.sd_vendored_ggml:
            os.environ["SD_USE_VENDORED_GGML"] = "1"
        elif args.sd_shared_ggml:
            os.environ["SD_USE_VENDORED_GGML"] = "0"

        # Map builder classes to their version arguments
        builder_versions = {
            LlamaCppBuilder: args.llama_version,
            WhisperCppBuilder: args.whisper_version,
            StableDiffusionCppBuilder: args.sd_version,
            SqliteVectorBuilder: args.vector_version,
        }

        _builders = []

        if args.all:
            _builders = [
                LlamaCppBuilder,
                WhisperCppBuilder,
                StableDiffusionCppBuilder,
                SqliteVectorBuilder,
            ]
        else:
            if args.llama_cpp:
                _builders.append(LlamaCppBuilder)
            if args.whisper_cpp:
                _builders.append(WhisperCppBuilder)
            if args.stable_diffusion:
                _builders.append(StableDiffusionCppBuilder)
            if args.sqlite_vector:
                _builders.append(SqliteVectorBuilder)

        for BuilderClass in _builders:
            version = builder_versions.get(BuilderClass)
            builder = BuilderClass(version=version)
            if args.dynamic and BuilderClass == LlamaCppBuilder:
                assert isinstance(builder, LlamaCppBuilder)
                asset = builder._release_asset_name()
                # When SD shares llama.cpp's ggml, the shared libs must be
                # built with SD's GGML_MAX_NAME so ggml_tensor's layout matches
                # what SD was compiled with. Upstream pre-built releases use
                # the default GGML_MAX_NAME=64, so skip them and build from
                # source to propagate the define.
                if asset is None or StableDiffusionCppBuilder.uses_shared_ggml():
                    if asset is not None:
                        self.log.info(
                            "SD shares llama.cpp's ggml: building llama.cpp "
                            "from source to propagate GGML_MAX_NAME="
                            f"{StableDiffusionCppBuilder.GGML_MAX_NAME} "
                            "(skipping upstream pre-built release)"
                        )
                    else:
                        self.log.warning(
                            "No pre-built dynamic release available for this "
                            "platform/backend combo, building from source with "
                            "BUILD_SHARED_LIBS=ON"
                        )
                    builder.build_shared()
                else:
                    builder.download_release()
            else:
                kwargs = {}
                if isinstance(builder, StableDiffusionCppBuilder) and args.no_sd_examples:
                    kwargs["examples"] = False
                builder.build(**kwargs)

        # Write build config (combined backend + version info)
        self._write_build_config(builder_versions)

        # Build using scikit-build-core (editable install)
        if not args.deps_only:
            if args.dynamic:
                os.environ["WITH_DYLIB"] = "1"
            _cmd = "uv sync --reinstall-package cyllama"
            self.cmd(_cmd)

    def _write_build_config(self, builder_versions: dict[type["Builder"], str]) -> None:
        """Write build info to src/cyllama/_build_info.py."""
        import re

        build_dir = Path("build")
        info: dict[str, Any] = {}

        def _read_ggml_version(cmake_path: Path) -> str | None:
            if not cmake_path.exists():
                return None
            content = cmake_path.read_text()
            major = re.search(r"set\(GGML_VERSION_MAJOR\s+(\d+)\)", content)
            minor = re.search(r"set\(GGML_VERSION_MINOR\s+(\d+)\)", content)
            patch = re.search(r"set\(GGML_VERSION_PATCH\s+(\d+)\)", content)
            if major and minor and patch:
                return f"{major.group(1)}.{minor.group(1)}.{patch.group(1)}"
            return None

        # By default, all backends link against llama.cpp's ggml (both static
        # and dynamic builds). When SD_USE_VENDORED_GGML=1, stable-diffusion.cpp
        # uses its own vendored ggml instead, so we report that version.
        #
        # Read ggml versions from each builder's source tree.  Collect all
        # versions first so we can determine the canonical (llama.cpp) one.
        # Search multiple paths: the build source tree (always present after
        # build()), then the sd.cpp vendored copy (as a last-resort reference
        # for the ggml ABI version when llama.cpp sources were cleaned up).
        ggml_versions: dict[type, str | None] = {}
        for BuilderClass in builder_versions:
            ggml_versions[BuilderClass] = _read_ggml_version(build_dir / BuilderClass.name / "ggml" / "CMakeLists.txt")

        llama_ggml_version = ggml_versions.get(LlamaCppBuilder)
        # Fallback: if llama.cpp sources are unavailable (e.g. --dynamic
        # download_release skipped cloning), try whisper.cpp's ggml which
        # shares the same version as llama.cpp's.
        if not llama_ggml_version:
            llama_ggml_version = ggml_versions.get(WhisperCppBuilder)
        sd_uses_vendored_ggml = not StableDiffusionCppBuilder.uses_shared_ggml()

        for BuilderClass, version in builder_versions.items():
            name = BuilderClass.name.replace(".", "_").replace("-", "_")
            info[f"{name}_version"] = version

            ggml_ver = ggml_versions[BuilderClass]
            if ggml_ver is not None:
                use_vendored = sd_uses_vendored_ggml and BuilderClass == StableDiffusionCppBuilder
                if not use_vendored and llama_ggml_version:
                    info[f"{name}_ggml_version"] = llama_ggml_version
                else:
                    info[f"{name}_ggml_version"] = ggml_ver
                    if not use_vendored and not llama_ggml_version:
                        self.log.warning(
                            f"Could not determine llama.cpp ggml version; "
                            f"reporting {BuilderClass.name}'s vendored ggml {ggml_ver}"
                        )

        # Build backend config from environment
        def _opt(key: str) -> str | None:
            return os.environ.get(key) or None

        backend = {
            "cuda": {
                "enabled": getenv("GGML_CUDA", default=False),
                "architectures": _opt("CMAKE_CUDA_ARCHITECTURES"),
                "compiler": _opt("CMAKE_CUDA_COMPILER"),
                "fa_all_quants": _opt("GGML_CUDA_FA_ALL_QUANTS"),
                "force_cublas": _opt("GGML_CUDA_FORCE_CUBLAS"),
                "force_mmq": _opt("GGML_CUDA_FORCE_MMQ"),
                "peer_max_batch_size": _opt("GGML_CUDA_PEER_MAX_BATCH_SIZE"),
            },
            "hip": {
                "enabled": getenv("GGML_HIP", default=False),
                "architectures": _opt("CMAKE_HIP_ARCHITECTURES"),
                "rocwmma_fattn": getenv("GGML_HIP_ROCWMMA_FATTN", default=False),
                # The ROCm wheel uses the host's ROCm runtime; see the sycl entry.
                "host_runtimes": [so for so in _EXCLUDES_LINUX["hip"] if so not in _HOST_SYSTEM_SONAMES],
            },
            "metal": {
                "enabled": getenv("GGML_METAL", default=(PLATFORM == "Darwin")),
            },
            "vulkan": {
                "enabled": getenv("GGML_VULKAN", default=False),
            },
            "sycl": {
                "enabled": getenv("GGML_SYCL", default=False),
                # The SYCL wheel deliberately does not vendor the Intel oneAPI
                # userspace runtimes (see installation docs), so record the
                # sonames the host must provide. Derived from the SYCL
                # wheel-repair exclude list -- the single source of truth --
                # minus ubiquitous system libs. The package reads this to turn
                # an opaque dlopen failure into an actionable "install oneAPI"
                # message (src/cyllama/_internal/runtime_errors.py).
                "host_runtimes": [so for so in _EXCLUDES_LINUX["sycl"] if so not in _HOST_SYSTEM_SONAMES],
            },
            "opencl": {
                "enabled": getenv("GGML_OPENCL", default=False),
            },
            "blas": {
                "enabled": GgmlBuilder._blas_enabled(),
                "vendor": _opt("GGML_BLAS_VENDOR"),
            },
            "openmp": _opt("GGML_OPENMP"),
        }

        import json

        config = {
            "backend": backend,
            "versions": dict(sorted(info.items())),
        }
        out_path = Path("src/cyllama/build_config.json")
        with open(out_path, "w") as f:
            json.dump(config, f, indent=2)
            f.write("\n")
        self.log.info(f"Wrote build config to {out_path}")

    # ------------------------------------------------------------------------
    # write-build-config

    def do_write_build_config(self, args: argparse.Namespace) -> None:
        """write build_config.json from current GGML_* env vars"""
        self._write_build_config(
            {
                LlamaCppBuilder: LLAMACPP_VERSION,
                WhisperCppBuilder: WHISPERCPP_VERSION,
                StableDiffusionCppBuilder: SDCPP_VERSION,
                SqliteVectorBuilder: SQLITEVECTOR_VERSION,
            }
        )

    # ------------------------------------------------------------------------
    # fix_macos_vulkan_wheel

    @option("wheel", help="path to a repaired wheel, or a directory containing one")
    def do_fix_macos_vulkan_wheel(self, args: argparse.Namespace) -> None:
        """Rewrite hardcoded Homebrew libvulkan path in a macOS Vulkan wheel.

        Thin CLI wrapper around `_fix_macos_vulkan_wheel_impl`. Auto-invoked
        from `_run_wheel_repair` when backend=='vulkan' on Darwin; available
        as a standalone subcommand for post-processing an already-repaired
        wheel. See `_fix_macos_vulkan_wheel_impl` for the LC_LOAD_DYLIB /
        LC_RPATH rewrite rationale.
        """
        _fix_macos_vulkan_wheel_impl(Path(args.wheel).resolve(), self.log)

    # ------------------------------------------------------------------------
    # wheel_repair

    @option(
        "--backend",
        default="",
        help="GPU backend (cuda, vulkan, hip, sycl, opencl, cpu, metal); selects per-backend excludes",
    )
    @option(
        "--dest-dir",
        default=None,
        help="output directory for repaired wheels (default: project dist/)",
    )
    @option(
        "--archs",
        default=None,
        help="(macOS) comma-separated arch list passed to delocate-wheel --require-archs; "
        "use {delocate_archs} from cibuildwheel. No-op on Linux/Windows.",
    )
    @option(
        "wheel",
        nargs="?",
        default=None,
        help="wheel file or directory containing wheels (default: dist/)",
    )
    def do_wheel_repair(self, args: argparse.Namespace) -> None:
        """repair built wheel(s), bundling shared-library deps

        Thin CLI wrapper around `_run_wheel_repair`. CI workflows invoke
        this command via CIBW_REPAIR_WHEEL_COMMAND_*, and the Makefile
        per-backend wheel-*-dynamic targets chain into it after `uv build
        --wheel`. A local `manage.py wheel_repair --backend <b>` therefore
        produces a wheel equivalent to a CI-built one. The per-backend
        exclude lists are the module-level `_EXCLUDES_LINUX` etc.
        """
        wheel_target = Path(args.wheel).resolve() if args.wheel else self.project.dist
        dest_dir = Path(args.dest_dir).resolve() if args.dest_dir else self.project.dist
        _run_wheel_repair(
            backend=args.backend or "",
            wheel_target=wheel_target,
            dest_dir=dest_dir,
            project=self.project,
            log=self.log,
            archs=args.archs,
        )

    # ------------------------------------------------------------------------
    # wheel_build

    @opt("--abi3", "-3", "build cp312 stable-ABI wheel")
    @opt("--dynamic", "-d", "build dynamic variant (dlopen'd ggml backends; runs wheel_repair after)")
    @option(
        "--backend",
        required=True,
        choices=["cpu", "metal", "cuda", "vulkan", "sycl", "hip", "opencl"],
        help="GPU backend",
    )
    def do_wheel_build(self, args: argparse.Namespace) -> None:
        """build a per-backend wheel: deps + uv build [+ repair if --dynamic]

        Cross-platform replacement for the per-backend wheel-*-dynamic
        Makefile targets, so Windows users without `make` can build wheels
        directly. Sets the same GGML_*, WITH_DYLIB, SD_USE_VENDORED_GGML,
        CMAKE_CUDA_ARCHITECTURES env-var contract the Makefile recipes use.
        """
        # Per-backend GGML_* flags. cpu sets all backends to 0 explicitly so
        # that platform defaults (e.g. GGML_METAL=1 on macOS) don't leak in.
        backend_env: dict[str, dict[str, str]] = {
            "cpu": {
                "GGML_METAL": "0",
                "GGML_CUDA": "0",
                "GGML_VULKAN": "0",
                "GGML_HIP": "0",
                "GGML_SYCL": "0",
                "GGML_OPENCL": "0",
            },
            "metal": {"GGML_METAL": "1"},
            "cuda": {"GGML_CUDA": "1"},
            "vulkan": {"GGML_VULKAN": "1"},
            "sycl": {"GGML_SYCL": "1"},
            "hip": {"GGML_HIP": "1"},
            "opencl": {"GGML_OPENCL": "1"},
        }

        extra: dict[str, str] = dict(backend_env[args.backend])
        # Match Makefile's `$${CMAKE_CUDA_ARCHITECTURES:-native}` -- preserve
        # caller's value if set, else default to native.
        if args.backend == "cuda":
            extra["CMAKE_CUDA_ARCHITECTURES"] = os.environ.get("CMAKE_CUDA_ARCHITECTURES", "native")
        if args.dynamic:
            extra["WITH_DYLIB"] = "1"
            # cpu-dynamic Makefile target intentionally omits this; preserve
            # that asymmetry.
            if args.backend != "cpu":
                extra["SD_USE_VENDORED_GGML"] = "0"

        env = os.environ.copy()
        env.update(extra)
        env_str = " ".join(f"{k}={v}" for k, v in extra.items())

        # Step 1: build third-party deps with the right backend flags.
        deps_cmd = [PYTHON, "scripts/manage.py", "build", "--all", "--deps-only"]
        if args.dynamic:
            deps_cmd.append("--dynamic")
        self.log.info(f"{env_str} {' '.join(deps_cmd)}")
        subprocess.check_call(deps_cmd, env=env)

        # Step 2: build the wheel.
        uv_cmd = ["uv", "build", "--wheel"]
        if args.abi3:
            uv_cmd += [
                "--config-setting=cmake.define.CYLLAMA_ABI3=ON",
                "--config-setting=wheel.py-api=cp312",
            ]
        self.log.info(f"{env_str} {' '.join(uv_cmd)}")
        subprocess.check_call(uv_cmd, env=env)

        # Step 3: bundle shared-library deps into the wheel (dynamic only).
        if args.dynamic:
            # archs must be present: do_wheel_repair reads it unconditionally.
            # It is macOS-only (delocate --require-archs) and None means "don't
            # pass the flag", which is what a local build wants on any platform.
            self.do_wheel_repair(argparse.Namespace(backend=args.backend, wheel=None, dest_dir=None, archs=None))

    # ------------------------------------------------------------------------
    # wheel

    @opt("--release", "-r", "build and release all wheels")
    @opt("--build", "-b", "build single wheel based on STATIC env var")
    @opt("--dynamic", "-d", "build dynamic variant")
    @opt("--static", "-s", "build static variant")
    @opt("--universal", "-u", "build universal wheel")
    @opt("--test", "-t", "test built wheels")
    def do_wheel(self, args: argparse.Namespace) -> None:
        """build wheels"""

        if args.release:
            b = WheelBuilder(universal=args.universal)
            b.release()

        elif args.build:
            b = WheelBuilder(universal=args.universal)
            b.build()

        elif args.dynamic:
            b = WheelBuilder(universal=args.universal)
            b.build_dynamic_wheel()
            b.check()
            b.clean()

        elif args.static:
            b = WheelBuilder(universal=args.universal)
            b.build_static_wheel()
            b.check()
            b.clean()

        if args.test:
            b = WheelBuilder()
            b.test_wheels()

    # ------------------------------------------------------------------------
    # test

    # ------------------------------------------------------------------------
    # check_vendor

    # Source subdirectories searched, per project, when verifying that a
    # committed header still matches upstream. These mirror where each
    # builder's header-install step takes files from, and were chosen so that
    # every committed header resolves to exactly one candidate -- a bare
    # recursive search by filename is ambiguous (whisper.cpp has four
    # `common.h` files in its tree).
    _VENDOR_HEADER_ROOTS: dict[str, list[str]] = {
        "whisper.cpp": ["include", "ggml/include", "examples"],
        "stable-diffusion.cpp": ["include", "thirdparty", "ggml/include"],
    }

    _LLAMA_GGML_USERS = ("stable-diffusion.cpp", "whisper.cpp")

    def _check_vendor_by_name(
        self,
        builder: "AbstractBuilder",
        clones: dict[str, Path],
    ) -> list[str]:
        """Diff each committed header against its counterpart in a clone.

        llama.cpp gets an exact `diff -r` against a replayed header-copy
        (see `do_check_vendor`), which also catches *extra* committed files.
        whisper.cpp and stable-diffusion.cpp cannot use that form: part of
        their committed trees is installed by `cmake --install`, so replaying
        it would require a full build -- far too slow for a PR check. Every
        installed header is nonetheless copied verbatim from the source tree,
        so comparing by filename against a plain checkout is equivalent for
        content drift, which is the failure mode that matters.

        stable-diffusion.cpp and whisper.cpp are special-cased: their committed
        ggml/gguf headers come from llama.cpp, not from their own vendored
        copies, because both build against llama.cpp's ggml tree (SD via
        `_ggml_options`, whisper via `whisper-use-llama-ggml.cmake`).
        They are therefore checked against the llama.cpp clone. This reflects
        the default build; `SD_USE_VENDORED_GGML=1` is not what ships.
        """
        roots = self._VENDOR_HEADER_ROOTS[builder.name]
        own = clones[builder.name]
        problems: list[str] = []

        for committed in sorted(builder.include.rglob("*")):
            if not committed.is_file():
                continue
            src = own
            if builder.name in self._LLAMA_GGML_USERS and (
                committed.name.startswith("ggml") or committed.name == "gguf.h"
            ):
                src = clones["llama.cpp"]
            candidates = [c for r in roots if (c := src / r / committed.name).is_file()]
            if not candidates:
                problems.append(f"{committed.name}: no counterpart in {src.name} checkout")
            elif len({c.read_bytes() for c in candidates}) > 1:
                problems.append(f"{committed.name}: ambiguous, differing candidates in {roots}")
            elif candidates[0].read_bytes() != committed.read_bytes():
                problems.append(f"{committed.name}: differs from upstream")
        return problems

    def do_check_vendor(self, args: argparse.Namespace) -> None:
        """verify thirdparty/*/include/ and thirdparty/sqlite-vector/ match the pinned upstream versions"""
        import subprocess
        import tempfile

        builder = LlamaCppBuilder()
        others = [WhisperCppBuilder(), StableDiffusionCppBuilder()]

        # No auto maintenance/gc: git 2.56 on CI left a background writer in the last
        # clone, so the temp-dir cleanup failed with ENOTEMPTY after the checks passed.
        git_clone = ["git", "-c", "maintenance.auto=false", "-c", "gc.auto=0", "clone"]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            # Clone into a scratch dir so local build/ state is not disturbed.
            clone_cmd = [
                *git_clone,
                "--depth",
                "1",
                "--branch",
                builder.version,
                "--recurse-submodules",
                "--shallow-submodules",
                builder.repo_url,
                str(tmp_path / "llama.cpp"),
            ]
            subprocess.run(clone_cmd, check=True)
            src = tmp_path / "llama.cpp"
            verify_commit(src, builder.pin_key, builder.version)

            expected = tmp_path / "include"
            expected.mkdir()
            builder._copy_headers(src, expected)

            committed = builder.include
            result = subprocess.run(
                ["diff", "-r", "-q", str(committed), str(expected)],
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                print(
                    f"ERROR: thirdparty/llama.cpp/include/ differs from pinned llama.cpp@{builder.version}",
                    file=sys.stderr,
                )
                print(result.stdout, file=sys.stderr)
                print(result.stderr, file=sys.stderr)
                sys.exit(1)
            print(f"OK: vendored headers match llama.cpp@{builder.version}")

            # whisper.cpp / stable-diffusion.cpp: filename-based comparison
            # against a plain checkout (see _check_vendor_by_name for why the
            # llama.cpp form does not transfer).
            clones = {"llama.cpp": src}
            failed = False
            for other in others:
                dest = tmp_path / other.name
                subprocess.run(
                    [
                        *git_clone,
                        "--depth",
                        "1",
                        "--branch",
                        other.version,
                        "--recurse-submodules",
                        "--shallow-submodules",
                        other.repo_url,
                        str(dest),
                    ],
                    check=True,
                )
                verify_commit(dest, other.pin_key, other.version)
                clones[other.name] = dest

            for other in others:
                problems = self._check_vendor_by_name(other, clones)
                if problems:
                    failed = True
                    print(
                        f"ERROR: thirdparty/{other.name}/include/ differs from pinned {other.name}@{other.version}",
                        file=sys.stderr,
                    )
                    for p in problems:
                        print(f"  {p}", file=sys.stderr)
                else:
                    print(f"OK: vendored headers match {other.name}@{other.version}")

            sv = SqliteVectorBuilder()
            sv_clone = tmp_path / sv.name
            subprocess.run(
                [*git_clone, "--depth", "1", "--branch", sv.version, sv.repo_url, str(sv_clone)],
                check=True,
            )
            verify_commit(sv_clone, sv.pin_key, sv.version)
            sv_vendored = sv.project.cwd / "thirdparty" / sv.name
            sv_patches = sorted((Path(__file__).resolve().parent / "patches").glob(f"{sv.name}-*.patch"))
            problems = check_sqlite_vector_vendor(sv_vendored, sv_clone, sv_patches)
            if problems:
                failed = True
                print(f"ERROR: thirdparty/{sv.name}/ differs from pinned {sv.name}@{sv.version}", file=sys.stderr)
                for p in problems:
                    print(f"  {p}", file=sys.stderr)
            else:
                print(f"OK: vendored sources match {sv.name}@{sv.version}")
            if failed:
                sys.exit(1)

    # ------------------------------------------------------------------------
    # test

    @opt("--pytest", "-p", "run pytest")
    def do_test(self, args: argparse.Namespace) -> None:
        """test modules"""
        if args.pytest:
            self.cmd("pytest -vv tests")
        else:
            for t in self.project.tests.glob("test_*.py"):
                self.cmd(f'"{PYTHON}" {t}')

    # ------------------------------------------------------------------------
    # clean

    def _require_repo_cwd(self, command: str) -> None:
        """Exit unless the working directory is the repository holding this manage.py.

        Project paths follow the cwd, so `manage.py clean --reset` run from
        another directory deleted that directory's .venv, build/ and dist/.
        """
        if (self.project.cwd.resolve() / "scripts" / "manage.py") != Path(__file__).resolve():
            self.log.error(
                "`%s` acts on the current directory, which is not this repository (%s); run it from there",
                command,
                Path(__file__).resolve().parent.parent,
            )
            sys.exit(1)

    @opt("--reset", "-r", "reset project (removes build/ and thirdparty libs)")
    @opt("--verbose", "-v", "verbose cleaning ops")
    def do_clean(self, args: argparse.Namespace) -> None:
        """clean build artifacts"""
        self._require_repo_cwd("clean")
        cwd = self.project.cwd
        src = cwd / "src" / "cyllama"
        verbose = args.verbose

        # Directories to remove
        dir_targets = ["dist", ".coverage"]
        dir_pats = ["build/lib.*", "build/temp.*", "build/cp*"]

        # Glob patterns
        glob_pats = [".*_cache", "*.egg-info", "__pycache__", ".DS_Store"]

        # Generated Cython .cpp files
        cython_cpp_files = [
            src / "llama" / "llama_cpp.cpp",
            src / "llama" / "server" / "embedded.cpp",
            src / "whisper" / "whisper_cpp.cpp",
            src / "sd" / "stable_diffusion.cpp",
        ]

        # Clean directories
        for t in dir_targets:
            self.remove(cwd / t, silent=not verbose)

        # Clean directory patterns
        for pat in dir_pats:
            for m in cwd.glob(pat):
                self.remove(m, silent=not verbose)

        # Clean glob patterns recursively
        for p in glob_pats:
            for m in cwd.glob(p):
                self.remove(m, silent=not verbose)
            for m in cwd.glob("**/" + p):
                self.remove(m, silent=not verbose)

        # Clean .so files
        for so in src.glob("*.so"):
            self.remove(so, silent=not verbose)
        for so in src.glob("**/*.so"):
            self.remove(so, silent=not verbose)

        # Clean generated Cython .cpp files
        for cpp in cython_cpp_files:
            if cpp.exists():
                self.remove(cpp, silent=not verbose)

        # Clean dynamic/ from thirdparty deps
        thirdparty = cwd / "thirdparty"
        for dep in ["llama.cpp", "whisper.cpp", "stable-diffusion.cpp"]:
            self.remove(thirdparty / dep / "dynamic", silent=not verbose)

        # Reset: also remove build/, thirdparty libs, and .venv
        if args.reset:
            self.remove(cwd / "build", silent=not verbose)
            self.remove(cwd / ".venv", silent=not verbose)

            for dep in ["llama.cpp", "whisper.cpp", "stable-diffusion.cpp"]:
                dep_dir = thirdparty / dep
                for subdir in ["bin", "lib", "include"]:
                    self.remove(dep_dir / subdir, silent=not verbose)

        self.log.info("Clean complete")

    # ------------------------------------------------------------------------
    # info

    @opt("--snapshot", "-s", "commit and push with dependency versions")
    def do_info(self, args: argparse.Namespace) -> None:
        """show version info for dependencies"""
        build_dir = self.project.cwd / "build"
        deps = [
            ("llama.cpp", build_dir / "llama.cpp"),
            ("whisper.cpp", build_dir / "whisper.cpp"),
            ("sd.cpp", build_dir / "stable-diffusion.cpp"),
            ("sqlite-vector", build_dir / "sqlite-vector"),
        ]

        versions = []
        for name, src_dir in deps:
            if not src_dir.exists():
                if not args.snapshot:
                    self.log.info(f"{name}: not downloaded")
                continue

            # Get git info
            try:
                short = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"], cwd=src_dir, capture_output=True, text=True, check=True
                ).stdout.strip()

                tag_result = subprocess.run(
                    ["git", "tag", "--points-at", "HEAD"], cwd=src_dir, capture_output=True, text=True, check=True
                )
                tag = tag_result.stdout.strip().split("\n")[0] if tag_result.stdout.strip() else ""

                if tag:
                    versions.append(f"{name}:{tag}")
                    if not args.snapshot:
                        self.log.info(f"{name}: tag={tag} commit={short}")
                else:
                    versions.append(f"{name}:{short}")
                    if not args.snapshot:
                        self.log.info(f"{name}: commit={short}")
            except (subprocess.CalledProcessError, FileNotFoundError):
                self.log.warning(f"{name}: unable to get git info")

        # Handle --snapshot: commit and push with version info
        if args.snapshot:
            self._require_repo_cwd("info --snapshot")
            if not versions:
                self.log.error("No dependencies found, cannot create snapshot")
                return

            version_str = " ".join(versions)
            commit_msg = f"synced to {version_str}"

            self.log.info(f"Creating snapshot: {commit_msg}")

            try:
                # git add --all
                subprocess.run(["git", "add", "--all", "."], cwd=self.project.cwd, check=True)

                # git commit
                subprocess.run(["git", "commit", "-m", commit_msg], cwd=self.project.cwd, check=True)

                # git push
                subprocess.run(["git", "push"], cwd=self.project.cwd, check=True)

                self.log.info("Snapshot complete")
            except subprocess.CalledProcessError as e:
                self.log.error(f"Snapshot failed: {e}")

    # ------------------------------------------------------------------------
    # bump

    @opt("--major", "-M", "increment major version (X.0.0)")
    @opt("--minor", "-m", "increment minor version (0.X.0)")
    @opt("--pre", "-p", "increment the pre-release number (1.0.0a0 -> 1.0.0a1)")
    @opt("--release", "-r", "drop the pre-release suffix (1.0.0a1 -> 1.0.0)")
    @opt("--dry-run", "-n", "show what would be done without making changes")
    def do_bump(self, args: argparse.Namespace) -> None:
        """bump version and create git tag"""
        import re

        self._require_repo_cwd("bump")

        # Files containing version
        pyproject_path = self.project.cwd / "pyproject.toml"
        init_path = self.project.cwd / "src" / "cyllama" / "__init__.py"

        # Read current version from pyproject.toml
        pyproject_content = pyproject_path.read_text()
        version_match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_content, re.MULTILINE)
        if not version_match:
            self.log.error("Could not find version in pyproject.toml")
            return

        current_version = version_match.group(1)
        self.log.info(f"Current version: {current_version}")

        try:
            new_version = next_version(current_version, args.major, args.minor, args.pre, args.release)
        except ValueError as e:
            self.log.error(str(e))
            return
        self.log.info(f"New version: {new_version}")

        if args.dry_run:
            self.log.info("Dry run - no changes made")
            self.log.info(f"Would update: {pyproject_path}")
            self.log.info(f"Would update: {init_path}")
            self.log.info(f"Would create git tag: {new_version}")
            return

        # Update pyproject.toml
        new_pyproject = re.sub(
            r'^(version\s*=\s*)"[^"]+"', f'\\1"{new_version}"', pyproject_content, flags=re.MULTILINE
        )
        pyproject_path.write_text(new_pyproject)
        self.log.info(f"Updated {pyproject_path}")

        # Update __init__.py
        init_content = init_path.read_text()
        new_init = re.sub(r'^(__version__\s*=\s*)"[^"]+"', f'\\1"{new_version}"', init_content, flags=re.MULTILINE)
        init_path.write_text(new_init)
        self.log.info(f"Updated {init_path}")

        # Git operations
        try:
            # Stage version files
            subprocess.run(["git", "add", str(pyproject_path), str(init_path)], cwd=self.project.cwd, check=True)

            # Commit
            subprocess.run(["git", "commit", "-m", f"bump version to {new_version}"], cwd=self.project.cwd, check=True)

            # Create tag
            subprocess.run(["git", "tag", new_version], cwd=self.project.cwd, check=True)
            self.log.info(f"Created git tag: {new_version}")

            # Push commit and tag
            subprocess.run(["git", "push"], cwd=self.project.cwd, check=True)
            subprocess.run(["git", "push", "origin", "tag", new_version], cwd=self.project.cwd, check=True)
            self.log.info(f"Pushed tag {new_version} to origin")

        except subprocess.CalledProcessError as e:
            self.log.error(f"Git operation failed: {e}")
            return

        self.log.info(f"Version bump complete: {current_version} -> {new_version}")

    # ------------------------------------------------------------------------
    # status

    @opt("--no-color", "-n", "disable colored output")
    def do_status(self, args: argparse.Namespace) -> None:
        """report which dependency libs are built (static + dynamic forms)"""
        use_color = COLOR and sys.stdout.isatty() and not args.no_color

        def paint(text: str, code: str) -> str:
            return f"\033[{code}m{text}\033[0m" if use_color else text

        state_color = {"OK": "32", "PARTIAL": "33", "MISSING": "31", "N/A": "90"}

        builders = [
            LlamaCppBuilder(),
            WhisperCppBuilder(),
            StableDiffusionCppBuilder(),
            SqliteVectorBuilder(),
        ]
        for b in builders:
            if not b.libs:
                print(f"{b.name}: no libs declared")
                continue
            for kind, produces, expected_paths, missing_paths, root in [
                ("static", b.produces_static, b.static_libs, b.missing_static_libs(), b.lib),
                ("dynamic", b.produces_dynamic, b.dynamic_libs, b.missing_dynamic_libs(), b.dynamic_lib),
            ]:
                if not produces:
                    na = paint("N/A", state_color["N/A"])
                    print(f"{b.name} [{kind}]: {na}  ({kind} form not produced by this builder)")
                    continue
                present_count = len(expected_paths) - len(missing_paths)
                if not missing_paths:
                    state = "OK"
                elif present_count == 0:
                    state = "MISSING"
                else:
                    state = "PARTIAL"
                painted_state = paint(state, state_color[state])
                print(f"{b.name} [{kind}]: {painted_state}  ({present_count}/{len(expected_paths)} libs in {root})")
                for p in expected_paths:
                    if p in missing_paths:
                        line = paint(f"  X {p.name}", state_color["MISSING"])
                    else:
                        line = paint(f"    {p.name}", state_color["OK"])
                    print(line)

    # ------------------------------------------------------------------------
    # download

    @opt("--llama", "-l", "download default llama model")
    @opt("--whisper", "-w", "download whisper model")
    @option("--whisper-model", "-W", default="base.en", help="whisper model name (default: base.en)")
    @option("--models-dir", "-d", default="models", help="models directory (default: models)")
    def do_download(self, args: argparse.Namespace) -> None:
        """download models"""
        models_dir = Path(args.models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)

        if args.llama:
            # Download default llama model
            model_name = "Llama-3.2-1B-Instruct-Q8_0.gguf"
            model_path = models_dir / model_name
            if model_path.exists():
                self.log.info(f"Model already exists: {model_path}")
            else:
                url = f"https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/{model_name}"
                self.log.info(f"Downloading {model_name}...")
                urlretrieve(url, model_path)
                self.log.info(f"Downloaded to {model_path}")

        if args.whisper:
            # Download whisper model
            model_name = args.whisper_model
            valid_models = [
                "tiny",
                "tiny.en",
                "tiny-q5_1",
                "tiny.en-q5_1",
                "tiny-q8_0",
                "base",
                "base.en",
                "base-q5_1",
                "base.en-q5_1",
                "base-q8_0",
                "small",
                "small.en",
                "small.en-tdrz",
                "small-q5_1",
                "small.en-q5_1",
                "small-q8_0",
                "medium",
                "medium.en",
                "medium-q5_0",
                "medium.en-q5_0",
                "medium-q8_0",
                "large-v1",
                "large-v2",
                "large-v2-q5_0",
                "large-v2-q8_0",
                "large-v3",
                "large-v3-q5_0",
                "large-v3-turbo",
                "large-v3-turbo-q5_0",
                "large-v3-turbo-q8_0",
            ]
            if model_name not in valid_models:
                self.log.error(f"Invalid whisper model: {model_name}")
                self.log.info(f"Available models: {', '.join(valid_models)}")
                return

            model_file = f"ggml-{model_name}.bin"
            model_path = models_dir / model_file
            if model_path.exists():
                self.log.info(f"Model already exists: {model_path}")
            else:
                if "tdrz" in model_name:
                    src = "https://huggingface.co/akashmjn/tinydiarize-whisper.cpp"
                else:
                    src = "https://huggingface.co/ggerganov/whisper.cpp"
                url = f"{src}/resolve/main/ggml-{model_name}.bin"
                self.log.info(f"Downloading ggml-{model_name}.bin...")
                urlretrieve(url, model_path)
                self.log.info(f"Downloaded to {model_path}")

        if not args.llama and not args.whisper:
            self.log.info("Specify --llama or --whisper to download models")
            self.log.info("  --llama: Download Llama-3.2-1B-Instruct-Q8_0.gguf")
            self.log.info("  --whisper: Download whisper model (use --whisper-model to specify)")

    # ------------------------------------------------------------------------
    # bins

    @opt("--clean", "-c", "clean before building")
    def do_bins(self, args: argparse.Namespace) -> None:
        """build llama.cpp CLI binaries"""
        build_dir = self.project.cwd / "build" / "llama.cpp"
        prefix = self.project.cwd / "thirdparty" / "llama.cpp"
        bin_dir = prefix / "bin"

        if not build_dir.exists():
            self.log.error(f"llama.cpp source not found at {build_dir}")
            self.log.info("Run 'python manage.py build -l' first to download llama.cpp")
            return

        bins_build_dir = build_dir / "build-bins"

        if args.clean:
            self.log.info("Cleaning previous binary build...")
            self.remove(bins_build_dir)
            self.remove(bin_dir)

        bin_dir.mkdir(parents=True, exist_ok=True)

        # Get backend options
        builder = LlamaCppBuilder()
        backend_options = builder.get_backend_cmake_options()

        # Configure cmake for binaries
        cmake_options = {
            "BUILD_SHARED_LIBS": False,
            "CMAKE_POSITION_INDEPENDENT_CODE": True,
            "LLAMA_BUILD_EXAMPLES": True,
            "LLAMA_BUILD_SERVER": True,
            "LLAMA_BUILD_TESTS": False,
            "LLAMA_CURL": False,
            **backend_options,
        }

        self.log.info("Configuring llama.cpp binaries...")
        builder.cmake_config(
            src_dir=build_dir,
            build_dir=bins_build_dir,
            **cmake_options,
        )

        self.log.info("Building binaries...")
        self.cmd(f"cmake --build {bins_build_dir} --config Release -j", cwd=build_dir)

        # Copy binaries
        self.log.info(f"Installing binaries to {bin_dir}...")
        bin_src = bins_build_dir / "bin"
        if bin_src.exists():
            for binary in bin_src.glob("llama-*"):
                if binary.is_file():
                    shutil.copy2(binary, bin_dir)

        # Count installed binaries
        bin_count = len(list(bin_dir.glob("llama-*")))
        self.log.info(f"Installed {bin_count} binaries to {bin_dir}")
        self.log.info(f'Add to PATH: export PATH="{bin_dir}:$PATH"')

    # ------------------------------------------------------------------------
    # profile

    @option("-m", "--model", default="models/Llama-3.2-1B-Instruct-Q8_0.gguf", help="model path")
    @opt("--tokenization", "-t", "profile tokenization")
    @opt("--inference", "-i", "profile inference")
    @opt("--logits", "-l", "profile logits retrieval")
    @opt("--batch", "-b", "profile batch operations")
    @opt("--properties", "-p", "profile property access")
    @opt("--all", "-a", "profile all operations")
    @option("--iterations", "-n", type=int, default=100, help="iterations per test")
    @option("--output", "-o", default=None, help="output directory for profile data")
    def do_profile(self, args: argparse.Namespace) -> None:
        """profile cyllama operations using cProfile"""
        import time

        model_path = Path(args.model)
        if not model_path.exists():
            self.log.error(f"Model not found: {model_path}")
            return

        # Import cyllama
        try:
            sys.path.insert(0, str(self.project.cwd / "src"))
            from cyllama.llama.llama_cpp import (
                LlamaContext,
                LlamaContextParams,
                LlamaModel,
                LlamaModelParams,
                LlamaSampler,
                LlamaSamplerChainParams,
                llama_batch_get_one,
            )
        except ImportError as e:
            self.log.error(f"Failed to import cyllama: {e}")
            return

        profiles: dict[str, cProfile.Profile] = {}
        iterations = args.iterations

        # Determine what to profile
        profile_all = args.all or not any([args.tokenization, args.inference, args.logits, args.batch, args.properties])

        # Load model once for all tests
        self.log.info(f"Loading model: {model_path}")
        model_params = LlamaModelParams()
        model = LlamaModel(str(model_path), model_params)
        vocab = model.get_vocab()

        # Profile tokenization
        if profile_all or args.tokenization:
            print("\n=== Profiling Tokenization ===")
            test_texts = [
                "Hello world",
                "This is a longer sentence to tokenize.",
                "Machine learning and AI " * 5,
            ]

            def tokenize_benchmark() -> int:
                total = 0
                for text in test_texts:
                    for _ in range(iterations):
                        tokens = vocab.tokenize(text, add_special=True, parse_special=False)
                        total += len(tokens)
                return total

            pr = cProfile.Profile()
            pr.enable()
            t0 = time.perf_counter()
            total_tokens = tokenize_benchmark()
            elapsed = time.perf_counter() - t0
            pr.disable()

            print(f"Tokenized {total_tokens} tokens in {elapsed:.3f}s ({total_tokens / elapsed:.0f} tokens/s)")
            self._print_profile_stats(pr, 10)
            profiles["tokenization"] = pr

        # Profile inference
        if profile_all or args.inference:
            print("\n=== Profiling Inference ===")

            ctx_params = LlamaContextParams()
            ctx_params.n_ctx = 256
            ctx_params.n_batch = 512
            ctx = LlamaContext(model, ctx_params)

            sampler_params = LlamaSamplerChainParams()
            sampler = LlamaSampler(sampler_params)
            sampler.add_greedy()

            prompt_tokens = vocab.tokenize("The future of AI is", add_special=True, parse_special=False)

            def inference_benchmark() -> int:
                generated = 0
                for _ in range(min(iterations // 10, 10)):  # Fewer iterations, inference is slow
                    ctx.kv_cache_clear()
                    batch = llama_batch_get_one(prompt_tokens)
                    ctx.decode(batch)
                    for _ in range(20):  # Generate 20 tokens
                        token = sampler.sample(ctx, -1)
                        if model.token_is_eog(token):
                            break
                        sampler.accept(token)
                        batch = llama_batch_get_one([token])
                        ctx.decode(batch)
                        generated += 1
                return generated

            pr = cProfile.Profile()
            pr.enable()
            t0 = time.perf_counter()
            total_generated = inference_benchmark()
            elapsed = time.perf_counter() - t0
            pr.disable()

            print(f"Generated {total_generated} tokens in {elapsed:.3f}s ({total_generated / elapsed:.1f} tokens/s)")
            self._print_profile_stats(pr, 10)
            profiles["inference"] = pr

        # Profile logits retrieval
        if profile_all or args.logits:
            print("\n=== Profiling Logits Retrieval ===")

            ctx_params = LlamaContextParams()
            ctx_params.n_ctx = 128
            ctx = LlamaContext(model, ctx_params)

            tokens = vocab.tokenize("Test", add_special=True, parse_special=False)
            batch = llama_batch_get_one(tokens)
            ctx.decode(batch)

            def logits_benchmark() -> int:
                total = 0
                for _ in range(iterations):
                    logits = ctx.get_logits()
                    total += len(logits)
                return total

            pr = cProfile.Profile()
            pr.enable()
            t0 = time.perf_counter()
            total_logits = logits_benchmark()
            elapsed = time.perf_counter() - t0
            pr.disable()

            print(f"Retrieved {total_logits:,} logit values in {elapsed:.3f}s ({total_logits / elapsed:,.0f} values/s)")
            self._print_profile_stats(pr, 10)
            profiles["logits"] = pr

        # Profile batch operations
        if profile_all or args.batch:
            print("\n=== Profiling Batch Operations ===")

            test_tokens = list(range(100))

            def batch_benchmark() -> int:
                total = 0
                for _ in range(iterations * 10):
                    batch = llama_batch_get_one(test_tokens)
                    total += 1
                return total

            pr = cProfile.Profile()
            pr.enable()
            t0 = time.perf_counter()
            total_batches = batch_benchmark()
            elapsed = time.perf_counter() - t0
            pr.disable()

            print(f"Created {total_batches} batches in {elapsed:.3f}s ({total_batches / elapsed:.0f} batches/s)")
            self._print_profile_stats(pr, 10)
            profiles["batch"] = pr

        # Profile property access
        if profile_all or args.properties:
            print("\n=== Profiling Property Access ===")

            def properties_benchmark() -> int:
                total = 0
                for _ in range(iterations * 10):
                    total += model.n_embd
                    total += model.n_layer
                    total += model.n_vocab
                return total

            pr = cProfile.Profile()
            pr.enable()
            t0 = time.perf_counter()
            result = properties_benchmark()
            elapsed = time.perf_counter() - t0
            pr.disable()

            accesses = iterations * 10 * 3
            print(f"{accesses} property accesses in {elapsed:.3f}s ({accesses / elapsed:.0f} accesses/s)")
            self._print_profile_stats(pr, 10)
            profiles["properties"] = pr

        # Save profile data if output directory specified
        if args.output:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)
            for name, pr in profiles.items():
                pr.dump_stats(output_dir / f"{name}_profile.prof")
                self.log.info(f"Saved {name} profile to {output_dir / f'{name}_profile.prof'}")

        print("\n" + "=" * 50)
        print("Profiling Complete!")
        print("\nKey metrics:")
        print("- cumtime: Total time spent in function and its callees")
        print("- tottime: Time spent in function only (excluding callees)")
        print("- ncalls: Number of times the function was called")

    def _print_profile_stats(self, pr: cProfile.Profile, n: int = 10) -> None:
        """Print top N functions from profile."""
        import pstats
        import io

        s = io.StringIO()
        ps = pstats.Stats(pr, stream=s)
        ps.sort_stats("cumulative")
        ps.print_stats(n)
        for line in s.getvalue().split("\n")[: n + 10]:
            print(line)

    # ------------------------------------------------------------------------
    # bench

    @option("-m", "--model", default="models/Llama-3.2-1B-Instruct-Q8_0.gguf", help="model path")
    @option("-p", "--prompt", default="Explain the theory of relativity in simple terms.", help="prompt")
    @option("-n", "--n-tokens", type=int, default=100, help="tokens to generate")
    @option("-r", "--runs", type=int, default=3, help="number of runs")
    @opt("--no-warmup", "-W", "skip warmup run")
    def do_bench(self, args: argparse.Namespace) -> None:
        """run performance benchmark"""
        import statistics
        import time

        model_path = Path(args.model)
        if not model_path.exists():
            self.log.error(f"Model not found: {model_path}")
            self.log.info("Run 'python manage.py download --llama' to download default model")
            return

        # Import cyllama
        try:
            sys.path.insert(0, str(self.project.cwd / "src"))
            from cyllama.llama.llama_cpp import (
                LlamaModel,
                LlamaContext,
                LlamaModelParams,
                LlamaContextParams,
                LlamaSampler,
                LlamaSamplerChainParams,
                llama_batch_get_one,
            )
        except ImportError as e:
            self.log.error(f"Failed to import cyllama: {e}")
            self.log.info("Run 'python manage.py build -l' first")
            return

        self.log.info(f"Loading model: {model_path}")
        model_params = LlamaModelParams()
        model = LlamaModel(path_model=str(model_path), params=model_params)

        ctx_params = LlamaContextParams()
        ctx_params.n_ctx = 2048
        ctx_params.n_batch = 512
        ctx = LlamaContext(model=model, params=ctx_params)

        sampler_params = LlamaSamplerChainParams()
        sampler = LlamaSampler(sampler_params)
        sampler.add_greedy()

        prompt_tokens = model.tokenize(args.prompt.encode(), add_bos=True, special=True)
        n_prompt = len(prompt_tokens)

        results = []

        # Warmup
        if not args.no_warmup:
            self.log.info("Warmup run...")
            ctx.kv_cache_clear()
            batch = llama_batch_get_one(prompt_tokens)
            ctx.decode(batch)
            for _ in range(10):
                token = sampler.sample(ctx, -1)
                sampler.accept(token)
                batch = llama_batch_get_one([token])
                ctx.decode(batch)

        self.log.info(f"Running {args.runs} benchmark iterations...")

        for run in range(args.runs):
            ctx.kv_cache_clear()

            # Prefill
            t0 = time.perf_counter()
            batch = llama_batch_get_one(prompt_tokens)
            ctx.decode(batch)
            prefill_time = (time.perf_counter() - t0) * 1000

            # Decode
            t0 = time.perf_counter()
            generated = 0
            for _ in range(args.n_tokens):
                token = sampler.sample(ctx, -1)
                if model.token_is_eog(token):
                    break
                sampler.accept(token)
                batch = llama_batch_get_one([token])
                ctx.decode(batch)
                generated += 1
            decode_time = (time.perf_counter() - t0) * 1000

            prefill_speed = n_prompt / (prefill_time / 1000)
            decode_speed = generated / (decode_time / 1000) if decode_time > 0 else 0

            results.append(
                {
                    "prefill_ms": prefill_time,
                    "decode_ms": decode_time,
                    "prefill_tps": prefill_speed,
                    "decode_tps": decode_speed,
                    "generated": generated,
                }
            )

            self.log.info(f"  Run {run + 1}: prefill={prefill_speed:.1f} t/s, decode={decode_speed:.1f} t/s")

        # Summary
        avg_prefill = statistics.mean(r["prefill_tps"] for r in results)
        avg_decode = statistics.mean(r["decode_tps"] for r in results)
        std_prefill = statistics.stdev(r["prefill_tps"] for r in results) if len(results) > 1 else 0
        std_decode = statistics.stdev(r["decode_tps"] for r in results) if len(results) > 1 else 0

        print()
        print("=" * 50)
        print(f"Benchmark Results ({args.runs} runs)")
        print("=" * 50)
        print(f"Model: {model_path.name}")
        print(f"Prompt tokens: {n_prompt}")
        print(f"Generated tokens: {results[0]['generated']}")
        print()
        print(f"Prefill: {avg_prefill:.1f} +/- {std_prefill:.1f} tokens/sec")
        print(f"Decode:  {avg_decode:.1f} +/- {std_decode:.1f} tokens/sec")
        print("=" * 50)


if __name__ == "__main__":
    Application().cmdline()
