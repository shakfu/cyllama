# Installation

This guide covers installing cyllama on different platforms.

## Requirements

- Python 3.12 or later

  Wheels use the CPython stable ABI (abi3), so one wheel per platform covers 3.12 and later. On Python 3.10 or 3.11, install `cyllama<0.3.0`, the last release with per-version wheels.

- C++ compiler (clang or gcc)

- CMake 3.26+

- Git

### Platform-Specific Requirements

**macOS:**

```bash
xcode-select --install  # Xcode Command Line Tools
```

**Ubuntu/Debian:**

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake git python3-dev
```

**Fedora/RHEL:**

```bash
sudo dnf install -y gcc-c++ cmake git python3-devel
```

## Install from PyPI

```bash
pip install cyllama
```

### GPU-Accelerated Variants

GPU variants are available on PyPI as separate packages (dynamically linked). All four cover Linux x86_64; CUDA and Vulkan also ship Windows x86_64 wheels, and Vulkan also covers macOS Intel:

```bash
pip install cyllama-cuda12   # NVIDIA GPU (CUDA 12.4)
pip install cyllama-rocm     # AMD GPU (ROCm 7.2, requires glibc >= 2.35)
pip install cyllama-sycl     # Intel GPU (oneAPI SYCL 2025.3)
pip install cyllama-vulkan   # Cross-platform GPU (Vulkan)
```

Linux GPU wheels are tagged `manylinux_2_35` and require glibc >= 2.35.

All GPU variants install the same `cyllama` Python package -- only the compiled backend differs. Install one at a time (they replace each other). GPU variants require the corresponding driver/runtime installed on your system.

#### `cyllama-cuda12` host prerequisites

The wheel loads `libcudart.so.12`, `libcublas.so.12` and `libcublasLt.so.12` from the host, so install the CUDA 12 runtime and cuBLAS. Minimum NVIDIA driver:

| GPU | Driver | Why |
|-|-|-|
| Turing (RTX 20xx, T4) | 525.60.13+ (Windows 528.33+) | Precompiled sm_75 code; covered by [CUDA minor-version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/) |
| Ampere and newer (RTX 30xx-50xx, A100, H100) | 550.54.14+ (Windows 551.61+) | The driver JIT-compiles the wheel's CUDA 12.4 PTX, which needs a [12.4-capable driver](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) |

If ggml finds no CUDA device, it falls back to the CPU. Check with `nvidia-smi`. If it cannot reach the driver, the NVIDIA kernel module is not loaded. On Ubuntu this happens when a kernel update lands without the matching `linux-modules-nvidia-*` package.

#### `cyllama-sycl` host prerequisites

The SYCL wheel deliberately does not vendor the [Intel oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit.html) runtime (`libsycl`, MKL, oneDNN, TBB, `libiomp5`, the Intel compiler runtimes). The full vendored stack exceeds PyPI's 100 MB per-file cap, and the GPU-coupled pieces must match the host driver anyway. The host therefore has to supply two things, and they live in separate registers.

**1. oneAPI userspace runtimes (required for `import cyllama` to succeed).**

These provide the libraries the wheel's `DT_NEEDED` entries point at -- `libsycl.so.8`, `libmkl_*.so*`, `libdnnl.so.3`, `libtbb.so.12`, `libiomp5.so`, `libsvml.so`, `libimf.so`, `libintlc.so.5`, `libirng.so`. On Debian/Ubuntu after adding the [Intel oneAPI APT repo](https://www.intel.com/content/www/us/en/docs/oneapi/installation-guide-linux/current/apt-005.html):

```bash
sudo apt install \
  intel-oneapi-compiler-dpcpp-cpp-runtime-2025.3 \
  intel-oneapi-openmp-2025.3 \
  intel-oneapi-mkl-core-2025.3 \
  intel-oneapi-mkl-sycl-blas-2025.3 \
  intel-oneapi-dnnl-2025.3
source /opt/intel/oneapi/setvars.sh
python -c "import cyllama"   # should succeed
```

Keep the `-2025.3` suffix. The wheel is built against oneAPI 2025.3 and links `libsycl.so.8`. The unversioned `intel-oneapi-runtime-*` packages now install 2026.x, which ships `libsycl.so.9` only. The GPU wheel CI smoke test installs this same package set.

For RPM-based distros, use Intel's [DNF/Yum repo](https://www.intel.com/content/www/us/en/docs/oneapi/installation-guide-linux/current/yum-dnf-zypper.html) with the same package names. An existing [Intel oneAPI base toolkit](https://www.intel.com/content/www/us/en/developer/tools/oneapi/oneapi-toolkit.html) install works if it is 2025.x; `intel-oneapi-base-toolkit-2025.3` pins it. Source its `setvars.sh`. Without these libraries on the loader path, import fails with `libsycl.so.8: cannot open shared object file` (or a similar message naming one of the other runtimes).

**2. An Intel GPU visible to SYCL.**

ggml's SYCL backend requires a GPU device. It has no CPU fallback. Install the driver for one of:

- **Intel GPU via OpenCL**: install the Intel compute-runtime package providing `libOpenCL.so.1` and the Intel GPU ICD (`intel-opencl-icd` on recent Ubuntu, or the upstream `intel-compute-runtime` packages). Follow [Intel's GPU driver install guide](https://dgpu-docs.intel.com/driver/installation.html) for your distro and GPU family (Arc, Iris Xe, Data Center GPU Max/Flex).

- **Intel GPU via Level Zero**: install `level-zero` and `intel-level-zero-gpu`. Same install guide.

Package names and recommended install paths drift across distro versions and Intel releases, so we link to Intel's authoritative install pages rather than hard-coding an `apt install` line we can't keep current. Without a GPU, `import cyllama` succeeds, but registering backends aborts the process with `can not find preferred GPU platform`. `import cyllama.sd`, `cyllama info` and loading a model all register backends.

Known issue: stable-diffusion with `--offload-to-cpu` (`offload_params_to_cpu=True`) can segfault after the first sampling step. This was seen on an Arc 140T under WSL2 with oneAPI 2025.3; native Linux is untested. Each crash follows a failed allocation of about 1000 MiB of pinned host memory. Two workarounds held in every run:

- Disable pinned host memory before importing cyllama; ggml-sycl reads this once, at backend initialization:

  ```bash
  export GGML_SYCL_ENABLE_HOST_PINNED_MEM=0
  ```

  It applies to the whole process. In one test it slowed Qwen3-4B text generation by about 20% and image generation by about 5%, so set it only for offload runs.

- Add `--diffusion-fa` (`diffusion_flash_attn=True`). Flash attention needs less memory, and no run with it crashed.

You can verify which backend is active after installation:

```bash
cyllama info
```

## Build from Source

```bash
# Clone repository
git clone https://github.com/shakfu/cyllama.git
cd cyllama

# Build everything (downloads llama.cpp, whisper.cpp, stable-diffusion.cpp, builds cyllama)
make

# Download a test model
make download

# Verify installation
python -c "from cyllama import complete; print('OK')"
```

## Build Options

### Default Build

The default build enables GPU acceleration appropriate for your platform:

- **macOS**: Metal (Apple GPU)

- **Linux**: CPU-only (GPU backends optional)

```bash
make build
```

### GPU Backends

Build with specific GPU support (static or dynamic):

```bash
# Static builds (all libs compiled into the extension)
make build-cpu       # CPU only
make build-cuda      # NVIDIA CUDA
make build-vulkan    # Vulkan (cross-platform)

# Dynamic builds (shared libs installed alongside extension)
make build-cpu-dynamic
make build-cuda-dynamic
make build-vulkan-dynamic

# Multiple backends
GGML_CUDA=1 GGML_VULKAN=1 make build
```

See [Building with Different Backends](build_backends.md) for detailed GPU setup instructions.

### Optional Components

**Stable Diffusion support** (included by default):

```bash
make build  # SD is built automatically; WITH_STABLEDIFFUSION=0 opts out

# SD shares llama.cpp's ggml by default; opt into SD's vendored copy instead
SD_USE_VENDORED_GGML=1 make build
```

`SD_USE_VENDORED_GGML` is the only ggml switch for SD. See [Stable Diffusion ggml selection](build_backends.md#stable-diffusion-ggml-selection).

**Whisper support** (included by default):

```bash
make build  # Whisper is built automatically
```

## Build System

Cyllama uses **scikit-build-core** with CMake for building the Cython extensions. The build process:

1. **Dependencies**: `make` downloads and builds llama.cpp, whisper.cpp (and optionally stable-diffusion.cpp)

2. **Cython compilation**: CMake compiles `.pyx` files to C++ using Cython

3. **Extension linking**: C++ extensions are linked against the static libraries

4. **Installation**: Extensions are installed in editable mode

### Build Commands

| Command | Description |
|---------|-------------|
| `make` | Full build (dependencies + editable install) |
| `make build-<backend>` | Static build for a specific backend (e.g. `build-cuda`) |
| `make build-<backend>-dynamic` | Dynamic build for a specific backend (e.g. `build-cuda-dynamic`) |
| `make wheel` | Build a wheel for the current Python version |
| `make wheel-abi3` | Build an abi3 wheel (cp312+), the release format |
| `make wheel-<backend>` | Static wheel for a specific backend |
| `make wheel-<backend>-dynamic` | Dynamic wheel for a specific backend |
| `make clean` | Remove build artifacts and dynamic libs |
| `make reset` | Full reset including thirdparty and .venv |
| `make remake` | Clean rebuild with tests |
| `make leaks` | RSS-growth memory leak detection |

### Wheel Distribution

To build a distributable wheel:

```bash
make wheel-abi3
# Creates a cp312-abi3 wheel in dist/
```

The abi3 wheel installs on any CPython 3.12 or later on the same platform. Published releases use this format. `make wheel` builds a wheel tied to the current Python version.

## Installing Models

### LLM Models (GGUF format)

Download the default test model:

```bash
make download
# Downloads: models/Llama-3.2-1B-Instruct-Q8_0.gguf
```

Or download manually from [Hugging Face](https://huggingface.co/models?search=gguf):

```bash
# Example: Download a model
curl -L -o models/llama.gguf \
  "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q8_0.gguf"
```

### Whisper Models

Download from [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp):

```bash
curl -L -o models/ggml-base.en.bin \
  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
```

### Stable Diffusion Models

Download SDXL Turbo or other SD models in GGUF or safetensors format.

## Verification

### Test Installation

```bash
# Run test suite
make test

# Quick smoke test
python -c "
from cyllama import complete
print(complete('Hello', model_path='models/Llama-3.2-1B-Instruct-Q8_0.gguf', max_tokens=10))
"
```

### Check GPU Support

```python
from cyllama.llama.llama_cpp import ggml_backend_load_all, llama_supports_gpu_offload

# Load all available backends
ggml_backend_load_all()

# True if a loaded backend can offload layers to a GPU
print(llama_supports_gpu_offload())
```

## Troubleshooting

### "No module named 'cyllama'"

Make sure you're in the project directory or have installed cyllama:

```bash
cd cyllama
make  # or: uv pip install -e .
```

### Build Errors

Clean and rebuild:

```bash
make reset  # Full clean
make build
```

### Metal Not Working (macOS)

Ensure Xcode Command Line Tools are installed:

```bash
xcode-select --install
```

### CUDA Not Found (Linux)

Add CUDA to your PATH:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

## Development Install

For development with editable install:

```bash
git clone https://github.com/shakfu/cyllama.git
cd cyllama
make  # Builds dependencies and installs in editable mode
```

For manual editable install (after dependencies are built):

```bash
uv pip install -e .
```

## Next Steps

- [User Guide](user_guide.md) - Learn the API

- [Cookbook](cookbook.md) - Common patterns and recipes

- [Building with Different Backends](build_backends.md) - GPU setup details
