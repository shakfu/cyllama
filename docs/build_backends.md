# Building cyllama with Different Backends

cyllama supports multiple GPU acceleration backends through llama.cpp. This guide shows you how to build with different backends using either the Makefile or the Python build manager (`scripts/manage.py`).

## Quick Start

### Default Build (Metal on macOS, CPU-only on Linux)

**Using Makefile:**

```bash
make build
```

**Using manage.py:**

```bash
python3 scripts/manage.py build --all
```

### Build with Specific Backend

Each backend has both static and dynamic build targets. Static builds compile all libraries into the extension. Dynamic builds use shared libraries (`.so`/`.dylib`) installed alongside the extension.

**Using Makefile (static):**

```bash
make build-cpu       # CPU-only (no GPU)
make build-metal     # Metal (macOS)
make build-cuda      # CUDA (NVIDIA GPUs)
make build-vulkan    # Vulkan (cross-platform GPU)
make build-sycl      # SYCL (Intel GPUs)
make build-hip       # HIP/ROCm (AMD GPUs)
make build-opencl    # OpenCL
```

**Using Makefile (dynamic -- shared libs):**

```bash
make build-cpu-dynamic
make build-metal-dynamic
make build-cuda-dynamic
make build-vulkan-dynamic
make build-sycl-dynamic
make build-hip-dynamic
make build-opencl-dynamic
```

**Using manage.py:**

```bash
# CUDA (NVIDIA GPUs)
python3 scripts/manage.py build --llama-cpp --cuda

# Vulkan (Cross-platform GPU)
python3 scripts/manage.py build --llama-cpp --vulkan

# CPU-only (no GPU)
python3 scripts/manage.py build --llama-cpp --cpu-only

# SYCL (Intel GPUs)
python3 scripts/manage.py build --llama-cpp --sycl

# HIP/ROCm (AMD GPUs)
python3 scripts/manage.py build --llama-cpp --hip

# Multiple backends (CUDA + Vulkan)
python3 scripts/manage.py build --llama-cpp --cuda --vulkan

# Metal on macOS (default, or explicit)
python3 scripts/manage.py build --llama-cpp --metal
```

## Environment Variable Control

You can fine-tune backend selection using environment variables (works with both Makefile and manage.py):

**Using Makefile:**

`make build` builds the native libraries only when `thirdparty/llama.cpp/lib/libllama.a` is missing. Otherwise it only reinstalls the extension, so a changed `GGML_*` flag has no effect. Run `make reset` first, or use a `build-*` target.

```bash
# Enable specific backends
make reset
export GGML_CUDA=1
export GGML_VULKAN=1
make build

# Disable Metal on macOS
make reset
export GGML_METAL=0
make build

# Build with multiple backends
make reset
export GGML_CUDA=1 GGML_VULKAN=1
make build
```

**Using manage.py:**

```bash
# Environment variables work the same way
export GGML_CUDA=1
export GGML_VULKAN=1
python3 scripts/manage.py build --llama-cpp

# Or combine with command-line flags (flags add to env vars)
export GGML_METAL=1
python3 scripts/manage.py build --llama-cpp --cuda  # Enables both Metal and CUDA
```

### Available Backend Flags

These flags apply uniformly to all components (llama.cpp, whisper.cpp, stable-diffusion.cpp). The `GGML_*` backend flags take `1`/`0` or `ON`/`OFF` (also `TRUE`/`FALSE`, `YES`/`NO`).

| Variable | Default | Description |
|----------|---------|-------------|
| `GGML_METAL` | `1` on macOS, `0` elsewhere | Apple Metal (macOS GPU) |
| `GGML_CUDA` | `0` | NVIDIA CUDA |
| `GGML_VULKAN` | `0` | Vulkan (cross-platform GPU) |
| `GGML_SYCL` | `0` | Intel SYCL (oneAPI) |
| `GGML_HIP` | `0` | AMD ROCm/HIP |
| `GGML_OPENCL` | `0` | OpenCL (Adreno, mobile GPUs) |
| `SD_USE_VENDORED_GGML` | `0` | Which ggml stable-diffusion.cpp uses; see [Stable Diffusion ggml selection](#stable-diffusion-ggml-selection) |

### Stable Diffusion ggml selection

`SD_USE_VENDORED_GGML` is the only switch that selects stable-diffusion.cpp's ggml. `manage.py build --sd-vendored-ggml` sets it to `1`.

| `SD_USE_VENDORED_GGML` | ggml tree SD compiles | `SD_USE_UPSTREAM_GGML` | Use |
|------------------------|-----------------------|------------------------|-----|
| `0` (default) | llama.cpp's (`build/llama.cpp/ggml`) | `ON` | Normal builds and release wheels. llama.cpp and SD use one ggml. |
| `1` | SD's fork (`build/stable-diffusion.cpp/ggml`) | `OFF` | Fallback when llama.cpp's ggml does not work with SD. The static CI builds also use it. |

Do not set `SD_USE_UPSTREAM_GGML` or `SD_GGML_SOURCE_DIR` yourself. `scripts/manage.py` derives both from `SD_USE_VENDORED_GGML` and passes both on every build. Both are CMake cache variables, so passing them explicitly keeps an earlier build's cached values from overriding the switch. The SD build dir is dropped when the switch changes.

Mode `0` loses the features that need SD's ggml fork: INT8 ConvRot model files are rejected, FP8 safetensors load as F16, and SageAttention is unavailable. Mode `1` restores them.

`scripts/make_xcframework.py` supports only mode `0`, because the xcframeworks ship one `Ggml.framework`.

## Backend Requirements

### CUDA (NVIDIA GPUs)

**Requirements:**

- NVIDIA GPU with compute capability 6.0+ (7.5+ with CUDA 13, which drops older architectures)

- CUDA Toolkit 11.0+ installed

The `cyllama-cuda12` wheels are built with CUDA 12.4 for compute capability 7.5 and newer (`75-real;80-virtual`).

- `nvcc` compiler in PATH

**Install CUDA:**

```bash
# Ubuntu/Debian
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update
sudo apt-get install -y cuda-toolkit-12-6

# Verify installation
nvcc --version
```

**Build:**

```bash
make build-cuda
```

### Vulkan (Cross-platform GPU)

**Requirements:**

- Vulkan-capable GPU (NVIDIA, AMD, Intel, or Apple)

- Vulkan SDK installed

- Vulkan headers in system include path

**Install Vulkan SDK:**

```bash
# Ubuntu/Debian
sudo apt-get install -y libvulkan-dev vulkan-tools

# macOS
brew install vulkan-headers vulkan-loader molten-vk

# Verify installation
vulkaninfo --summary
```

**Build:**

```bash
make build-vulkan
```

### Metal (Apple Silicon/macOS)

**Requirements:**

- macOS 11.0+ (Big Sur or later)

- Apple Silicon (M1/M2/M3) or Intel Mac with AMD GPU

- Xcode Command Line Tools

**Build (enabled by default on macOS):**

```bash
make build
# or explicitly:
make build-metal
```

### SYCL (Intel GPUs)

**Requirements:**

- Intel GPU (Iris Xe, Arc, or Flex)

- Intel oneAPI Base Toolkit installed

**Install Intel oneAPI:**

```bash
# Ubuntu/Debian
wget https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
sudo apt-key add GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB
echo "deb https://apt.repos.intel.com/oneapi all main" | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt-get update
sudo apt-get install -y intel-basekit

# Setup environment
source /opt/intel/oneapi/setvars.sh
```

**Build:**

```bash
make build-sycl
```

### HIP/ROCm (AMD GPUs)

**Requirements:**

- AMD GPU with ROCm support (`cyllama-rocm` wheels target gfx90a, gfx942, gfx1100, gfx1200 and gfx1201; source builds can target others)

- ROCm 7.2+ installed (the `cyllama-rocm` wheels are built with ROCm 7.2)

**Install ROCm:**

```bash
# Ubuntu 22.04 (jammy) or 24.04 (noble)
sudo apt-get update
wget https://repo.radeon.com/amdgpu-install/7.2.4/ubuntu/$(. /etc/os-release; echo "$VERSION_CODENAME")/amdgpu-install_7.2.4.70204-1_all.deb
sudo apt-get install -y ./amdgpu-install_7.2.4.70204-1_all.deb
sudo amdgpu-install --usecase=rocm

# Verify installation
rocm-smi
```

**Build:**

```bash
make build-hip
```

## Multi-Backend Builds

You can build with multiple backends simultaneously:

```bash
# Remove existing native libs first
make reset

# CUDA + Vulkan + Metal (on macOS)
export GGML_METAL=1 GGML_CUDA=1 GGML_VULKAN=1
make build

# CUDA + Vulkan (on Linux); run make reset first
export GGML_CUDA=1 GGML_VULKAN=1
make build
```

At runtime, llama.cpp offloads layers to the available GPU devices. Select the primary device with `main_gpu` (see `GenerationConfig`).

## Checking Your Build

After building, you can verify which backends were compiled:

```bash
# Show the backends the installed extension was built with
cyllama info

# Show the GGML_* values the Makefile will pass to the next build
make show-backends

# Check compiled libraries
ls -lh thirdparty/llama.cpp/lib/
```

### Querying at Runtime

The build generates `src/cyllama/build_config.json` with the enabled backends and their configuration. `cyllama._internal.build_config` provides a cached accessor for it:

```python
from cyllama._internal import build_config

print(build_config.backend_enabled("cuda"))    # True if built with CUDA
print(build_config.backend_enabled("metal"))   # True if built with Metal
print(build_config.backend_enabled("vulkan"))  # True if built with Vulkan

# Each backend is a dict; backend-specific options are None if not set
cfg = build_config.backend()
print(cfg["cuda"]["architectures"])   # e.g. "89" or None
print(cfg["blas"]["vendor"])          # e.g. "OpenBLAS" or None

# Thirdparty revisions recorded at build time
print(build_config.versions())

# Pretty-print everything
build_config.dump()
```

This is also used internally for platform-specific setup such as Windows CUDA DLL discovery (see [Troubleshooting](troubleshooting.md#cuda-dlls-not-found-windows)).

Expected libraries for each backend:

| Backend | Library |
|---------|---------|
| CPU | `libggml-cpu.a` (always built) |
| Metal | `libggml-metal.a` + `libggml-blas.a` |
| CUDA | `libggml-cuda.a` |
| Vulkan | `libggml-vulkan.a` |
| SYCL | `libggml-sycl.a` |
| HIP/ROCm | `libggml-hip.a` |
| OpenCL | `libggml-opencl.a` |

## Troubleshooting

### "nvcc: command not found" (CUDA)

Make sure CUDA toolkit is installed and in your PATH:

```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### "vulkan/vulkan.h: No such file" (Vulkan)

Install Vulkan SDK:

```bash
# Ubuntu/Debian
sudo apt-get install -y libvulkan-dev

# macOS
brew install vulkan-headers molten-vk
```

### "cannot find -lcuda" (CUDA linking error)

Add CUDA library path:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### Metal not working on macOS

Ensure you have the latest Xcode Command Line Tools:

```bash
xcode-select --install
```

### Performance is slow with GPU backend

Make sure you're enabling GPU offloading in your model configuration:

```python
from cyllama import LLM

model = LLM(
    model_path="model.gguf",
    n_gpu_layers=-1,  # Offload all layers to GPU
)
```

## Clean Rebuild

If you encounter issues after changing backends:

```bash
# Clean build artifacts and dynamic libs (keeps thirdparty sources and .venv)
make clean

# Full reset including thirdparty libs and .venv
make reset

# Then rebuild with your desired backend
make build-cuda           # static
make build-cuda-dynamic   # dynamic
```

The `build-*` targets depend on `reset`, which deletes `build/`, `.venv`, and the `bin/`, `lib/` and `include/` directories under `thirdparty/`. Switching backends needs no manual cleanup.

## Recommended Backends by Platform

| Platform | Recommended Backend | Alternative |
|----------|-------------------|-------------|
| **Apple Silicon Mac** | Metal | Vulkan |
| **Linux + NVIDIA GPU** | CUDA | Vulkan |
| **Linux + AMD GPU** | HIP/ROCm | Vulkan |
| **Linux + Intel GPU** | SYCL | Vulkan |
| **Windows + NVIDIA GPU** | CUDA | Vulkan |
| **Windows + AMD GPU** | Vulkan | -- |

## Advanced: Custom CMake Flags

Cyllama has a two-stage build process:

1. **Dependency build** (`scripts/manage.py`): Builds llama.cpp, whisper.cpp, stable-diffusion.cpp as static libraries

2. **Extension build** (`CMakeLists.txt`): Builds Cython extensions with scikit-build-core, linking against the static libraries

### Customizing Dependency Build

Use `scripts/manage.py` with environment variables or flags:

```bash
# Example: Build llama.cpp with CUDA for specific architectures
CMAKE_CUDA_ARCHITECTURES="86-real;89-real" python3 scripts/manage.py build --llama-cpp --cuda
```

### Customizing Extension Build

For the Cython extension build, pass CMake args via scikit-build-core:

```bash
# Pass CMake args during wheel build
CMAKE_ARGS="-DGGML_METAL=ON" uv build --wheel
```

## References

- [llama.cpp Build Documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md)

- [llama.cpp GPU Acceleration Guide](https://www.ywian.com/blog/llama-cpp-gpu-acceleration-complete-guide)

- [CUDA Installation Guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)

- [Vulkan SDK](https://www.lunarg.com/vulkan-sdk/)

- [Intel oneAPI](https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html)

- [ROCm Documentation](https://rocm.docs.amd.com/)
