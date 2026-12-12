# cyllama Makefile
# The version lives in pyproject.toml (and src/cyllama/__init__.py); `manage.py bump` updates both.

# Same target as CI (pyproject.toml [tool.cibuildwheel.macos], manage.py
# MACOSX_DEPLOYMENT_TARGET_DEFAULT). A local 14.7 built wheels that do not install on older macOS.
export MACOSX_DEPLOYMENT_TARGET := 11.0

# Find system Python (python3 or python) - manage.py only uses stdlib
ifeq ($(OS),Windows_NT)
    SYSTEM_PYTHON := python
else
    SYSTEM_PYTHON := $(shell command -v python3 2>/dev/null || command -v python 2>/dev/null)
endif

# wheel_repair pip-installs its repair tool into the running interpreter: give it
# a throwaway env with pip, since system Pythons may lack pip or forbid installs (PEP 668).
REPAIR_PYTHON := uv run --no-project --with pip python

# Backend flags (can be overridden via environment variables)
# Default: Metal enabled on macOS only, all others disabled
ifeq ($(shell uname -s),Darwin)
    GGML_METAL ?= 1
    IS_MACOS := 1
else
    GGML_METAL ?= 0
    IS_MACOS := 0
endif
GGML_CUDA ?= 0
GGML_VULKAN ?= 0
GGML_SYCL ?= 0
GGML_HIP ?= 0
GGML_OPENCL ?= 0

# Export backend flags for manage.py and setup.py
export GGML_METAL GGML_CUDA GGML_VULKAN GGML_SYCL GGML_HIP GGML_OPENCL

# Paths
THIRDPARTY := $(PWD)/thirdparty
LLAMACPP := $(THIRDPARTY)/llama.cpp
WHISPERCPP := $(THIRDPARTY)/whisper.cpp

# Models
MODEL := models/Llama-3.2-1B-Instruct-Q8_0.gguf
MODEL_RAG := models/all-MiniLM-L6-v2-Q5_K_S.gguf
MODEL_LLAVA := models/llava-llama-3-8b-v1_1-int4.gguf

# Library detection
WITH_DYLIB ?= 0
ifeq ($(WITH_DYLIB),1)
    LIBLAMMA := $(LLAMACPP)/dynamic/libllama.dylib
else
    LIBLAMMA := $(LLAMACPP)/lib/libllama.a
endif

# =============================================================================
# Primary targets
# =============================================================================
.PHONY: all build build-dynamic xcframework setup sync dev dev-abi3 reset remake

all: build

$(LIBLAMMA):
	@$(SYSTEM_PYTHON) scripts/manage.py build --all --deps-only

setup: reset
	@$(SYSTEM_PYTHON) scripts/manage.py build --all --deps-only

sync: $(LIBLAMMA)
	@uv sync --only-dev

dev: sync
	@uv pip install -e .

dev-abi3: sync
	@uv pip install -e . \
		--config-settings=cmake.define.CYLLAMA_ABI3=ON \
		--config-settings=wheel.py-api=cp312

build: $(LIBLAMMA)
	@uv sync --reinstall-package cyllama

build-dynamic:
	@$(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

xcframework:
	@$(SYSTEM_PYTHON) scripts/make_xcframework.py

remake: reset build test

# =============================================================================
# Wheel and distribution
# =============================================================================
.PHONY: wheel wheel-abi3 wheel-check dist build-wheel publish publish-test check

wheel: $(LIBLAMMA)
	@uv build --wheel

wheel-abi3: $(LIBLAMMA)
	@uv build --wheel \
		--config-setting=cmake.define.CYLLAMA_ABI3=ON \
		--config-setting=wheel.py-api=cp312

wheel-dynamic: $(LLAMACPP)/dynamic/libllama.dylib
	@WITH_DYLIB=1 uv build --wheel

$(LLAMACPP)/dynamic/libllama.dylib:
	@$(SYSTEM_PYTHON) scripts/manage.py build --llama-cpp --dynamic --deps-only

dist: $(LIBLAMMA)
	@uv build

build-wheel: $(LIBLAMMA)
	@uv build --wheel
	@uv pip install dist/*.whl --force-reinstall

check:
	@uv run twine check dist/*.whl
	@for whl in dist/*.whl; do \
		case "$$whl" in \
			*-abi3-*) ;; \
			*) echo "ERROR: non-abi3 wheel in dist/: $$whl"; \
			   echo "Releases are abi3-only (cp312-abi3). Build with 'make wheel-abi3' or use the *-abi3 CI artifacts."; \
			   exit 1 ;; \
		esac; \
		case "$$whl" in \
			*-macosx_11_0_*|*-manylinux*|*-win_*) ;; \
			*) echo "ERROR: $$whl is not a repaired CI wheel (expected macosx_11_0, manylinux or win)"; \
			   echo "A local build targets this machine's macOS and is not delocated; publish the CI artifacts."; \
			   exit 1 ;; \
		esac; \
	done
	@echo "OK: all wheels in dist/ are abi3-tagged CI wheels"

publish: check
	@uv run twine upload dist/*.whl

publish-test: check
	@uv run twine upload --repository testpypi dist/*.whl

# =============================================================================
# Testing
# =============================================================================
.PHONY: test coverage memray leaks

test:
	@uv run pytest

coverage:
	@uv run pytest --cov=cyllama --cov-report html

memray:
	@uv run pytest --memray --native tests

leaks: $(MODEL)
	@uv run python scripts/leak_check.py --cycles 10 --threshold 20

# Upstream llama-server (CPU), built from the llama.cpp tree cyllama compiles,
# then used as the reference for the decision-model parity tests. Both run only
# when the binary is (re)built; the version file makes a llama.cpp upgrade rebuild it.
LLAMA_SERVER := build/llama-server/bin/llama-server
UPSTREAM_CONFIGURE := cmake -S build/llama.cpp -B build/llama-server -DCMAKE_BUILD_TYPE=Release \
	-DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF \
	-DLLAMA_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF

.PHONY: llama-server

llama-server: $(LLAMA_SERVER)

$(LLAMA_SERVER): $(LIBLAMMA) $(wildcard build/llama.cpp/.cyllama-version)
	@$(UPSTREAM_CONFIGURE)
	@cmake --build build/llama-server --target llama-server -j
	@CYLLAMA_UPSTREAM_SERVER=$@ uv run pytest tests/test_decision.py -k parity -v || { rm -f $@; exit 1; }
	@touch $@

# Upstream llama-imatrix and llama-quantize, from the same tree, as the reference
# for the imatrix quantization parity test.
LLAMA_QUANTIZE := build/llama-server/bin/llama-quantize

.PHONY: llama-quantize

llama-quantize: $(LLAMA_QUANTIZE)

$(LLAMA_QUANTIZE): $(LIBLAMMA) $(wildcard build/llama.cpp/.cyllama-version)
	@$(UPSTREAM_CONFIGURE)
	@cmake --build build/llama-server --target llama-imatrix llama-quantize -j
	@CYLLAMA_UPSTREAM_BIN=$(@D) uv run pytest tests/test_imatrix.py -k llama_quantize -v || { rm -f $@; exit 1; }
	@touch $@

# =============================================================================
# Code quality
# =============================================================================
.PHONY: lint format typecheck ty qa

lint:
	@uv run ruff check --fix src/ tests/ scripts/

format:
	@uv run ruff format src/ tests/ scripts/

typecheck:
	@uv run mypy src/ scripts/ --follow-imports=skip

ty:
	@uvx ty@1.0.0 check src/

qa: lint typecheck ty format

# =============================================================================
# Development tools (via manage.py)
# =============================================================================
.PHONY: info bench profile bump

info:
	@$(SYSTEM_PYTHON) scripts/manage.py info

bench:
	@uv run python scripts/manage.py bench -m $(MODEL)

profile:
	@uv run python scripts/manage.py profile -m $(MODEL)

bump:
	@uv run python scripts/manage.py bump

# =============================================================================
# Cleaning
# =============================================================================
.PHONY: clean reset

clean:
	@$(SYSTEM_PYTHON) scripts/manage.py clean

reset:
	@$(SYSTEM_PYTHON) scripts/manage.py clean --reset

# =============================================================================
# Model downloads
# =============================================================================
.PHONY: download download-all

$(MODEL):
	@mkdir -p models && cd models && \
		wget https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/067b946cf014b7c697f3654f621d577a3e3afd1c/Llama-3.2-1B-Instruct-Q8_0.gguf

$(MODEL_RAG):
	@mkdir -p models && cd models && \
		wget https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-Q5_K_S.gguf

$(MODEL_LLAVA):
	@mkdir -p models && cd models && \
		wget https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-gguf/resolve/main/llava-llama-3-8b-v1_1-int4.gguf && \
		wget https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-gguf/resolve/main/llava-llama-3-8b-v1_1-mmproj-f16.gguf

download: $(MODEL)
	@echo "Model downloaded: $(MODEL)"

download-all: $(MODEL) $(MODEL_RAG) $(MODEL_LLAVA)
	@echo "All models downloaded"

# =============================================================================
# Backend-specific builds
# =============================================================================
.PHONY: show-backends
.PHONY: build-cpu build-cpu-dynamic build-metal build-metal-dynamic
.PHONY: build-cuda build-cuda-dynamic build-vulkan build-vulkan-dynamic
.PHONY: build-sycl build-sycl-dynamic build-hip build-hip-dynamic
.PHONY: build-opencl build-opencl-dynamic
.PHONY: wheel-cpu wheel-metal wheel-cuda wheel-vulkan wheel-sycl wheel-hip wheel-opencl
.PHONY: wheel-cpu-dynamic wheel-metal-dynamic wheel-cuda-dynamic wheel-vulkan-dynamic
.PHONY: wheel-sycl-dynamic wheel-hip-dynamic wheel-opencl-dynamic

show-backends:
	@echo "Current backend configuration:"
	@echo "  GGML_METAL:   $(GGML_METAL)"
	@echo "  GGML_CUDA:    $(GGML_CUDA)"
	@echo "  GGML_VULKAN:  $(GGML_VULKAN)"
	@echo "  GGML_SYCL:    $(GGML_SYCL)"
	@echo "  GGML_HIP:     $(GGML_HIP)"
	@echo "  GGML_OPENCL:  $(GGML_OPENCL)"

# Env vars to disable all GPU backends
_CPU_ONLY := GGML_METAL=0 GGML_CUDA=0 GGML_VULKAN=0 GGML_HIP=0 GGML_SYCL=0 GGML_OPENCL=0

# Static backend builds (reset, build deps as static libs, install)
build-cpu: reset
	@$(_CPU_ONLY) $(SYSTEM_PYTHON) scripts/manage.py build --all

build-metal: reset
	@GGML_METAL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-cuda: reset
	@GGML_CUDA=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-vulkan: reset
	@GGML_VULKAN=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-sycl: reset
	@GGML_SYCL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-hip: reset
	@GGML_HIP=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

build-opencl: reset
	@GGML_OPENCL=1 $(SYSTEM_PYTHON) scripts/manage.py build --all

# Dynamic backend builds (reset, build deps as shared libs, install)
build-cpu-dynamic: reset
	@$(_CPU_ONLY) $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-metal-dynamic: reset
	@GGML_METAL=1 SD_USE_VENDORED_GGML=0 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-cuda-dynamic: reset
	@GGML_CUDA=1 SD_USE_VENDORED_GGML=0 CMAKE_CUDA_ARCHITECTURES=$${CMAKE_CUDA_ARCHITECTURES:-native} $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-vulkan-dynamic: reset
	@GGML_VULKAN=1 SD_USE_VENDORED_GGML=0 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-sycl-dynamic: reset
	@GGML_SYCL=1 SD_USE_VENDORED_GGML=0 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-hip-dynamic: reset
	@GGML_HIP=1 SD_USE_VENDORED_GGML=0 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

build-opencl-dynamic: reset
	@GGML_OPENCL=1 SD_USE_VENDORED_GGML=0 $(SYSTEM_PYTHON) scripts/manage.py build --all --dynamic

# Static wheel builds
wheel-cpu:
	@$(_CPU_ONLY) uv build --wheel

wheel-metal:
	@GGML_METAL=1 uv build --wheel

wheel-cuda:
	@GGML_CUDA=1 uv build --wheel

wheel-vulkan:
	@GGML_VULKAN=1 uv build --wheel

wheel-sycl:
	@GGML_SYCL=1 uv build --wheel

wheel-hip:
	@GGML_HIP=1 uv build --wheel

wheel-opencl:
	@GGML_OPENCL=1 uv build --wheel

# Dynamic wheel builds. Each target builds the wheel then runs
# `manage.py wheel_repair --backend <b>` to bundle ggml/llama/sd/whisper
# shared libs into it using the same per-backend exclude list CI uses, so
# `make wheel-<b>-dynamic` locally produces a wheel equivalent to the CI
# artifact (rather than the unrepaired `*-linux_*.whl` the prior recipes
# left behind).
wheel-cpu-dynamic:
	@$(_CPU_ONLY) WITH_DYLIB=1 uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend cpu

wheel-metal-dynamic:
	@GGML_METAL=1 WITH_DYLIB=1 SD_USE_VENDORED_GGML=0 uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend metal

wheel-cuda-dynamic:
	@GGML_CUDA=1 WITH_DYLIB=1 SD_USE_VENDORED_GGML=0 CMAKE_CUDA_ARCHITECTURES=$${CMAKE_CUDA_ARCHITECTURES:-native} uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend cuda

wheel-vulkan-dynamic:
	@GGML_VULKAN=1 WITH_DYLIB=1 SD_USE_VENDORED_GGML=0 uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend vulkan

wheel-sycl-dynamic:
	@GGML_SYCL=1 WITH_DYLIB=1 SD_USE_VENDORED_GGML=0 uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend sycl

wheel-hip-dynamic:
	@GGML_HIP=1 WITH_DYLIB=1 SD_USE_VENDORED_GGML=0 uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend hip

wheel-opencl-dynamic:
	@GGML_OPENCL=1 WITH_DYLIB=1 SD_USE_VENDORED_GGML=0 uv build --wheel
	@$(REPAIR_PYTHON) scripts/manage.py wheel_repair --backend opencl

# =============================================================================
# CLI and server tests
# =============================================================================
.PHONY: cli test-cli test-chat test-server test-tts test-whisper

cli:
	@$(LLAMACPP)/bin/llama-cli -n 32 -no-cnv -lv 0 \
		-m $(MODEL) \
		-p "When did the french revolution begin?" \
		--no-display-prompt 2> /dev/null

test-cli:
	@uv run python -m cyllama.cli -m $(MODEL) \
		--no-cnv -c 32 \
		-p "When did the French Revolution start?"

test-chat:
	@uv run python -m cyllama.chat -m $(MODEL) -c 32 -ngl 99

test-server:
	@uv run python -m cyllama.llama.server \
		-m $(MODEL)

test-tts:
	@uv run python -m cyllama.tts \
		-m models/tts.gguf \
		-mv models/WavTokenizer-Large-75-F16.gguf \
		-p "Hello World"

test-whisper:
	@$(WHISPERCPP)/bin/whisper-cli -m models/ggml-base.en.bin -f tests/samples/jfk.wav

# =============================================================================
# macOS-only targets
# =============================================================================
ifeq ($(IS_MACOS),1)

LLAMACPP_LIBS := \
	$(LLAMACPP)/lib/libllama-common.a \
	$(LLAMACPP)/lib/libllama.a \
	$(LLAMACPP)/lib/libggml-base.a \
	$(LLAMACPP)/lib/libggml.a \
	$(LLAMACPP)/lib/libggml-blas.a \
	$(LLAMACPP)/lib/libggml-cpu.a \
	$(LLAMACPP)/lib/libggml-metal.a \
	$(LLAMACPP)/lib/libmtmd.a

MACOS_FRAMEWORKS := -framework Foundation -framework Accelerate -framework Metal -framework MetalKit

.PHONY: test-llama-tts test-model test-llava test-lora

test-llama-tts:
	@$(LLAMACPP)/bin/llama-tts -m models/tts.gguf \
		-mv models/WavTokenizer-Large-75-F16.gguf \
		-p "Hello World"

test-model: $(MODEL)
	@$(LLAMACPP)/bin/llama-simple -m $(MODEL) -n 128 "Number of planets in our solar system"

test-llava: $(MODEL_LLAVA)
	@$(LLAMACPP)/bin/llama-llava-cli -m models/llava-llama-3-8b-v1_1-int4.gguf \
		--mmproj models/llava-llama-3-8b-v1_1-mmproj-f16.gguf \
		--image tests/media/dice.jpg -c 4096 -e \
		-p "<|start_header_id|>user<|end_header_id|>\n\n<image>\nDescribe this image<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

test-lora:
	@$(LLAMACPP)/bin/llama-cli -c 2048 -n 64 \
		-p "What are your constraints?" \
		-m models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
		--lora models/Llama-3-Instruct-abliteration-LoRA-8B-f16.gguf

endif

# =============================================================================
# Documentation
# =============================================================================
.PHONY: docs docs-serve docs-build docs-deploy docs-clean docs-diagrams diff

docs: docs-serve

docs-serve:
	@uv run mkdocs serve

docs-build:
	@uv run mkdocs build

docs-deploy:
	@uv run mkdocs gh-deploy --force

docs-diagrams:
	@for f in docs/assets/*.d2; do \
		d2 "$$f" "$${f%.d2}.svg"; \
	done

docs-clean:
	@rm -rf site

diff:
	@git diff thirdparty/llama.cpp/include > changes.diff
