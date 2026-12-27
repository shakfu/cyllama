cmake_minimum_required(VERSION 3.26...3.30)
project(cyllama LANGUAGES C CXX)

# -----------------------------------------------------------------------------
# Options
# -----------------------------------------------------------------------------

option(WITH_WHISPER "Build whisper.cpp wrapper" ON)
option(WITH_STABLEDIFFUSION "Build stable-diffusion.cpp wrapper" ON)
option(WITH_DYLIB "Use dynamic libraries instead of static" OFF)
# SD_USE_VENDORED_GGML is the only switch for stable-diffusion.cpp's ggml.
# scripts/manage.py derives SD's SD_USE_UPSTREAM_GGML and SD_GGML_SOURCE_DIR
# from it; see docs/build_backends.md.
option(SD_USE_VENDORED_GGML "Link stable-diffusion against its own vendored ggml" OFF)
option(CYLLAMA_ABI3 "Build extensions against the CPython stable ABI (abi3, >= 3.12)" OFF)

# When WITH_DYLIB=ON, point this to a directory containing pre-built dylibs
# (e.g., from a llama.cpp release tarball). Defaults to thirdparty/llama.cpp/lib.
set(LLAMACPP_DYLIB_DIR "" CACHE PATH "Path to pre-built llama.cpp shared libraries")

# Backend options - set defaults based on platform
if(APPLE)
    set(_default_metal ON)
else()
    set(_default_metal OFF)
endif()

option(GGML_METAL "Enable Metal backend (macOS)" ${_default_metal})
option(GGML_CUDA "Enable CUDA backend" OFF)
option(GGML_VULKAN "Enable Vulkan backend" OFF)
option(GGML_SYCL "Enable SYCL backend" OFF)
option(GGML_HIP "Enable HIP/ROCm backend" OFF)
option(GGML_OPENCL "Enable OpenCL backend" OFF)
option(GGML_BLAS "Enable BLAS backend (always on for macOS)" OFF)

# Read from environment - override defaults. Values parse as scripts/manage.py
# getenv() does: ON/TRUE/YES/Y or a non-zero integer is on; OFF/FALSE/NO/N or 0
# is off. Only "1"/"0" were honoured, so GGML_CUDA=ON built CUDA deps but a CPU extension.
function(cyllama_env_bool env_name out_var)
    set(${out_var} "" PARENT_SCOPE)
    if(NOT DEFINED ENV{${env_name}})
        return()
    endif()
    string(STRIP "$ENV{${env_name}}" _value)
    string(TOUPPER "${_value}" _value)
    if(_value MATCHES "^(ON|TRUE|YES|Y)$")
        set(${out_var} ON PARENT_SCOPE)
    elseif(_value MATCHES "^(OFF|FALSE|NO|N)$")
        set(${out_var} OFF PARENT_SCOPE)
    elseif(_value MATCHES "^[+-]?[0-9]+$")
        if(_value EQUAL 0)
            set(${out_var} OFF PARENT_SCOPE)
        else()
            set(${out_var} ON PARENT_SCOPE)
        endif()
    else()
        message(WARNING "Ignoring ${env_name}='$ENV{${env_name}}': expected 1/0 or ON/OFF")
    endif()
endfunction()

cyllama_env_bool(WITH_WHISPER _env)
if(NOT _env STREQUAL "")
    set(WITH_WHISPER ${_env})
endif()
cyllama_env_bool(WITH_STABLEDIFFUSION _env)
if(NOT _env STREQUAL "")
    set(WITH_STABLEDIFFUSION ${_env})
endif()

foreach(_backend METAL CUDA VULKAN HIP SYCL OPENCL BLAS)
    cyllama_env_bool(GGML_${_backend} _env)
    if(NOT _env STREQUAL "")
        get_property(_doc CACHE GGML_${_backend} PROPERTY HELPSTRING)
        set(GGML_${_backend} ${_env} CACHE BOOL "${_doc}" FORCE)
    endif()
endforeach()
if(APPLE)
    set(GGML_BLAS ON CACHE BOOL "Enable BLAS backend (always on for macOS)" FORCE)
endif()

cyllama_env_bool(WITH_DYLIB _env)
if(NOT _env STREQUAL "")
    set(WITH_DYLIB ${_env} CACHE BOOL "Use dynamic libraries instead of static" FORCE)
endif()
cyllama_env_bool(SD_USE_VENDORED_GGML _env)
if(NOT _env STREQUAL "")
    set(SD_USE_VENDORED_GGML ${_env} CACHE BOOL "Link stable-diffusion against its own vendored ggml" FORCE)
endif()

# stable-diffusion.cpp raises GGML_MAX_NAME for its long tensor names. When SD
# shares llama.cpp's ggml, every translation unit that sees a ggml_tensor must
# use the same value: `name` is an inline char[GGML_MAX_NAME] inside the struct,
# so a mismatch moves `extra` (the field right after it, and the last one) past
# the end of the real struct -- writes to it land on the following ggml_object
# header and corrupt the arena, with no compile or link error to warn you.
# Keep this in step with StableDiffusionCppBuilder.GGML_MAX_NAME in
# scripts/manage.py, which propagates the same value to the llama.cpp build and
# verifies it against upstream's CMakeLists.txt on every build.
# Must run *after* the SD_USE_VENDORED_GGML env-var check above, or this define
# is skipped when the env var is the only source of OFF.
if(NOT SD_USE_VENDORED_GGML)
    add_definitions(-DGGML_MAX_NAME=160)
endif()

if(DEFINED ENV{LLAMACPP_DYLIB_DIR})
    set(LLAMACPP_DYLIB_DIR "$ENV{LLAMACPP_DYLIB_DIR}" CACHE PATH "Path to pre-built llama.cpp shared libraries" FORCE)
endif()

# -----------------------------------------------------------------------------
# Find dependencies
# -----------------------------------------------------------------------------

# use ccache if available (skip if a compiler launcher is already configured,
# e.g. via CMAKE_C_COMPILER_LAUNCHER in CI — otherwise ccache gets invoked
# recursively: `ccache ccache gcc`).
if(NOT CMAKE_C_COMPILER_LAUNCHER AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(CCACHE_PROGRAM ccache)
    if(CCACHE_PROGRAM)
        message(STATUS "Found ccache in ${CCACHE_PROGRAM}")
        set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_PROGRAM}")
    endif()
endif()

if(CYLLAMA_ABI3)
    find_package(Python COMPONENTS Interpreter Development.Module Development.SABIModule REQUIRED)
    message(STATUS "CYLLAMA_ABI3: ON (targeting CPython stable ABI >= 3.12)")
else()
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
endif()

# Add cmake module path for cython-cmake
list(APPEND CMAKE_MODULE_PATH "${CMAKE_SOURCE_DIR}/scripts/cmake")

find_package(Cython MODULE REQUIRED VERSION 3.0)
include(UseCython)

# -----------------------------------------------------------------------------
# Platform detection
# -----------------------------------------------------------------------------

if(APPLE)
    set(IS_MACOS TRUE)
    set(STATIC_LIB_PREFIX "lib")
    set(STATIC_LIB_SUFFIX ".a")
elseif(WIN32)
    set(IS_WINDOWS TRUE)
    set(STATIC_LIB_PREFIX "")
    set(STATIC_LIB_SUFFIX ".lib")
else()
    set(IS_LINUX TRUE)
    set(STATIC_LIB_PREFIX "lib")
    set(STATIC_LIB_SUFFIX ".a")
endif()

# Print configuration
message(STATUS "Platform: ${CMAKE_SYSTEM_NAME}")
message(STATUS "WITH_WHISPER: ${WITH_WHISPER}")
message(STATUS "WITH_STABLEDIFFUSION: ${WITH_STABLEDIFFUSION}")
message(STATUS "GGML_METAL: ${GGML_METAL}")
message(STATUS "GGML_CUDA: ${GGML_CUDA}")
message(STATUS "GGML_VULKAN: ${GGML_VULKAN}")
message(STATUS "GGML_HIP: ${GGML_HIP}")
message(STATUS "GGML_SYCL: ${GGML_SYCL}")
message(STATUS "GGML_OPENCL: ${GGML_OPENCL}")
message(STATUS "GGML_BLAS: ${GGML_BLAS}")

# -----------------------------------------------------------------------------
# Library paths
# -----------------------------------------------------------------------------

set(LLAMACPP_DIR "${CMAKE_SOURCE_DIR}/thirdparty/llama.cpp")
set(LLAMACPP_INCLUDE "${LLAMACPP_DIR}/include")
set(LLAMACPP_LIB "${LLAMACPP_DIR}/lib")

set(WHISPERCPP_DIR "${CMAKE_SOURCE_DIR}/thirdparty/whisper.cpp")
set(WHISPERCPP_INCLUDE "${WHISPERCPP_DIR}/include")
set(WHISPERCPP_LIB "${WHISPERCPP_DIR}/lib")

set(SDCPP_DIR "${CMAKE_SOURCE_DIR}/thirdparty/stable-diffusion.cpp")
set(SDCPP_INCLUDE "${SDCPP_DIR}/include")
set(SDCPP_LIB "${SDCPP_DIR}/lib")

# Helper function to get static library path
function(static_lib result lib_dir name)
    set(${result} "${lib_dir}/${STATIC_LIB_PREFIX}${name}${STATIC_LIB_SUFFIX}" PARENT_SCOPE)
endfunction()

# -----------------------------------------------------------------------------
# Common settings
# -----------------------------------------------------------------------------

set(COMMON_INCLUDE_DIRS
    "${CMAKE_SOURCE_DIR}/src/cyllama"
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama"
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/helpers"
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/server"
    "${LLAMACPP_INCLUDE}"
    "${CMAKE_SOURCE_DIR}/include"
)

set(COMMON_LINK_DIRS
    "${LLAMACPP_LIB}"
)

if(WITH_WHISPER)
    list(APPEND COMMON_LINK_DIRS "${WHISPERCPP_LIB}")
endif()

if(WITH_STABLEDIFFUSION)
    list(APPEND COMMON_LINK_DIRS "${SDCPP_LIB}")
endif()

# =============================================================================
# Library collection (static or dynamic)
# =============================================================================

set(STATIC_LIBS "")
set(DYLIBS "")       # shared libraries to link (WITH_DYLIB mode)
set(DYLIB_FILES "")  # shared library files to copy alongside extensions

if(WITH_DYLIB)
    # -------------------------------------------------------------------------
    # Dynamic linking: link against pre-built shared libraries
    # -------------------------------------------------------------------------
    if(NOT LLAMACPP_DYLIB_DIR)
        set(LLAMACPP_DYLIB_DIR "${LLAMACPP_DIR}/dynamic")
    endif()
    if(NOT EXISTS "${LLAMACPP_DYLIB_DIR}")
        message(FATAL_ERROR
            "WITH_DYLIB=ON but LLAMACPP_DYLIB_DIR does not exist: ${LLAMACPP_DYLIB_DIR}\n"
            "Either build shared libs first (make build-shared) or set LLAMACPP_DYLIB_DIR "
            "to a directory containing pre-built llama.cpp shared libraries.")
    endif()
    file(GLOB _dylib_contents "${LLAMACPP_DYLIB_DIR}/*")
    if(NOT _dylib_contents)
        message(FATAL_ERROR
            "WITH_DYLIB=ON but LLAMACPP_DYLIB_DIR is empty: ${LLAMACPP_DYLIB_DIR}\n"
            "The directory exists but contains no files. Build shared libs first or "
            "provide a directory with pre-built llama.cpp shared libraries.")
    endif()
    message(STATUS "WITH_DYLIB: ON (dylib dir: ${LLAMACPP_DYLIB_DIR})")

    # Find shared libraries in the dylib directory
    # macOS: libfoo.dylib, Linux: libfoo.so, Windows: foo.dll (+ foo.lib import)
    if(APPLE)
        set(_dylib_ext "dylib")
        set(_dylib_prefix "lib")
    elseif(WIN32)
        set(_dylib_ext "dll")
        set(_dylib_prefix "")
    else()
        set(_dylib_ext "so")
        set(_dylib_prefix "lib")
    endif()

    # Core llama.cpp shared libraries (available in release tarballs)
    set(_DYLIB_NAMES llama ggml ggml-base mtmd)
    # Optional core libraries (not always present in release tarballs or self-builds)
    set(_OPTIONAL_DYLIB_NAMES ggml-rpc)
    # On macOS, GGML auto-links Accelerate and emits libggml-blas regardless
    # of the primary backend, so libllama/libggml/libmtmd carry a runtime
    # dep on @rpath/libggml-blas.0.dylib. It must ship in the wheel even on
    # non-Metal backends (e.g. Vulkan). Accelerate itself is system-provided.
    # Skip when GGML_METAL is ON — it's already listed as a required
    # backend dylib below.
    if(APPLE AND NOT GGML_METAL)
        list(APPEND _OPTIONAL_DYLIB_NAMES ggml-blas)
    endif()

    # ggml-cpu: with GGML_BACKEND_DL=ON and GGML_NATIVE=OFF, llama.cpp
    # may produce arch-specific variants (e.g. libggml-cpu-haswell.so,
    # libggml-cpu-x64.dylib) instead of a base libggml-cpu. This happens
    # on both Linux (release tarballs) and macOS (Vulkan/non-Metal builds).
    # All variants are installed for ggml's runtime dispatch, but we must
    # link against the most portable one for symbol resolution.
    file(GLOB _cpu_variants "${LLAMACPP_DYLIB_DIR}/${_dylib_prefix}ggml-cpu-*.${_dylib_ext}")
    if(_cpu_variants)
        # Install all CPU variants for runtime dispatch
        list(APPEND DYLIB_FILES ${_cpu_variants})
        # Link against the most portable variant for symbol resolution.
        # Preference order: base ggml-cpu > x64 > sse42 > first available.
        set(_cpu_link_lib "")
        find_library(_cpu_base ggml-cpu PATHS "${LLAMACPP_DYLIB_DIR}" NO_DEFAULT_PATH)
        if(_cpu_base)
            set(_cpu_link_lib "${_cpu_base}")
        else()
            foreach(_candidate x64 sse42)
                find_library(_cpu_portable ggml-cpu-${_candidate}
                    PATHS "${LLAMACPP_DYLIB_DIR}" NO_DEFAULT_PATH)
                if(_cpu_portable)
                    set(_cpu_link_lib "${_cpu_portable}")
                    break()
                endif()
                unset(_cpu_portable CACHE)
            endforeach()
        endif()
        if(NOT _cpu_link_lib)
            # Last resort: pick the first variant (may crash on incompatible CPUs)
            list(GET _cpu_variants 0 _cpu_link_lib)
            message(WARNING "No portable CPU variant (x64/sse42) found, linking against ${_cpu_link_lib}")
        endif()
        list(APPEND DYLIBS "${_cpu_link_lib}")
        list(APPEND DYLIB_FILES "${_cpu_link_lib}")
        get_filename_component(_link_name "${_cpu_link_lib}" NAME)
        message(STATUS "  CPU link variant: ${_link_name}")
        foreach(_v ${_cpu_variants})
            get_filename_component(_vn ${_v} NAME)
            message(STATUS "  Found CPU variant: ${_vn}")
        endforeach()
    else()
        # Fallback: try the base name (self-built with GGML_NATIVE=ON
        # or Metal-default builds typically produce libggml-cpu directly)
        list(APPEND _DYLIB_NAMES ggml-cpu)
    endif()

    # Backend-specific shared libraries (required when their backend is enabled)
    set(_BACKEND_DYLIB_NAMES "")
    if(GGML_METAL)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-blas ggml-metal)
    endif()
    if(GGML_CUDA)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-cuda)
    endif()
    if(GGML_VULKAN)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-vulkan)
    endif()
    if(GGML_SYCL)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-sycl)
    endif()
    if(GGML_HIP)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-hip)
    endif()
    if(GGML_OPENCL)
        list(APPEND _BACKEND_DYLIB_NAMES ggml-opencl)
    endif()

    # Helper macro: find a shared lib, append to DYLIBS/DYLIB_FILES, or handle missing
    macro(_find_dylib _name _is_required)
        find_library(_found_${_name}
            NAMES ${_name}
            PATHS "${LLAMACPP_DYLIB_DIR}"
            NO_DEFAULT_PATH
        )
        if(_found_${_name})
            list(APPEND DYLIBS "${_found_${_name}}")
            # Install the soname file -- that's what @rpath / $ORIGIN references at runtime
            # macOS soname format: libllama.0.dylib
            # Linux soname format: libllama.so.0
            # Windows: no soname scheme -- DLLs aren't versioned this way
            set(_soname "")
            if(APPLE)
                file(GLOB _soname "${LLAMACPP_DYLIB_DIR}/lib${_name}.[0-9].${_dylib_ext}")
            elseif(NOT WIN32)
                file(GLOB _soname "${LLAMACPP_DYLIB_DIR}/lib${_name}.${_dylib_ext}.[0-9]")
            endif()
            if(_soname)
                list(APPEND DYLIB_FILES ${_soname})
            else()
                list(APPEND DYLIB_FILES "${_found_${_name}}")
            endif()
            message(STATUS "  Found shared lib: ${_found_${_name}}")
        else()
            if(${_is_required})
                message(FATAL_ERROR "  Required shared lib not found: ${_dylib_prefix}${_name}.${_dylib_ext} in ${LLAMACPP_DYLIB_DIR}")
            else()
                message(WARNING "  Optional shared lib not found: ${_dylib_prefix}${_name}.${_dylib_ext} in ${LLAMACPP_DYLIB_DIR}")
            endif()
        endif()
    endmacro()

    # Find core libraries (FATAL_ERROR if missing)
    foreach(_name ${_DYLIB_NAMES})
        _find_dylib(${_name} TRUE)
    endforeach()

    # Find optional core libraries (WARNING if missing)
    foreach(_name ${_OPTIONAL_DYLIB_NAMES})
        _find_dylib(${_name} FALSE)
    endforeach()

    # Find backend libraries (FATAL_ERROR if missing — they were explicitly enabled)
    # The extensions call no backend symbols, so a toolchain defaulting to --as-needed
    # (Ubuntu GCC) drops them from NEEDED; then auditwheel does not bundle them.
    if(UNIX AND NOT APPLE)
        list(APPEND DYLIBS "-Wl,--push-state,--no-as-needed")
    endif()
    foreach(_name ${_BACKEND_DYLIB_NAMES})
        _find_dylib(${_name} TRUE)
    endforeach()
    if(UNIX AND NOT APPLE)
        list(APPEND DYLIBS "-Wl,--pop-state")
    endif()

    # libcpp-httplib: not linked. The embedded server compiles httplib.cpp
    # itself without OpenSSL; the prebuilt library pulls in SSLClient symbols.

    # Add dylib directory to link search path
    list(APPEND COMMON_LINK_DIRS "${LLAMACPP_DYLIB_DIR}")

else()
    # -------------------------------------------------------------------------
    # Static linking: original behavior
    # -------------------------------------------------------------------------
    message(STATUS "WITH_DYLIB: OFF (static linking)")

    static_lib(LIB_LLAMA "${LLAMACPP_LIB}" "llama")
    static_lib(LIB_GGML "${LLAMACPP_LIB}" "ggml")
    static_lib(LIB_GGML_BASE "${LLAMACPP_LIB}" "ggml-base")
    static_lib(LIB_GGML_CPU "${LLAMACPP_LIB}" "ggml-cpu")
    static_lib(LIB_MTMD "${LLAMACPP_LIB}" "mtmd")
    # vendor/hash (sha256/sha1/xxhash), linked PRIVATE into mtmd upstream since
    # llama.cpp v0.3.0 — mtmd-helper.cpp calls hash_sha256_hex(). It must follow
    # LIB_MTMD in the link line for GNU ld to resolve that symbol.
    static_lib(LIB_VENDOR_HASH "${LLAMACPP_LIB}" "vendor-hash")
    # vendor/wuffs (image decoding), also PRIVATE to mtmd; same ordering rule.
    static_lib(LIB_VENDOR_WUFFS "${LLAMACPP_LIB}" "vendor-wuffs")

    list(APPEND STATIC_LIBS
        "${LIB_LLAMA}"
        "${LIB_GGML}"
        "${LIB_GGML_BASE}"
        "${LIB_GGML_CPU}"
        "${LIB_MTMD}"
        "${LIB_VENDOR_HASH}"
        "${LIB_VENDOR_WUFFS}"
    )

    # cpp-httplib: intentionally NOT linked. cyllama does not link llama-common
    # (only llama, mtmd, ggml) and neither llama nor mtmd reference httplib.
    # Linking it only dragged in its OpenSSL SSLClient symbols as dead weight.

    # Backend-specific static libraries
    if(GGML_BLAS)
        static_lib(LIB_GGML_BLAS "${LLAMACPP_LIB}" "ggml-blas")
        list(APPEND STATIC_LIBS "${LIB_GGML_BLAS}")
    endif()
    if(GGML_METAL)
        static_lib(LIB_GGML_METAL "${LLAMACPP_LIB}" "ggml-metal")
        list(APPEND STATIC_LIBS "${LIB_GGML_METAL}")
    endif()

    if(GGML_CUDA)
        static_lib(LIB_GGML_CUDA "${LLAMACPP_LIB}" "ggml-cuda")
        list(APPEND STATIC_LIBS "${LIB_GGML_CUDA}")
    endif()

    if(GGML_VULKAN)
        static_lib(LIB_GGML_VULKAN "${LLAMACPP_LIB}" "ggml-vulkan")
        # Shaderc, PRIVATE to ggml-vulkan upstream; must follow it in the link line.
        static_lib(LIB_SHADERC "${LLAMACPP_LIB}" "shaderc_combined")
        list(APPEND STATIC_LIBS "${LIB_GGML_VULKAN}" "${LIB_SHADERC}")
    endif()

    if(GGML_SYCL)
        static_lib(LIB_GGML_SYCL "${LLAMACPP_LIB}" "ggml-sycl")
        list(APPEND STATIC_LIBS "${LIB_GGML_SYCL}")
    endif()

    if(GGML_HIP)
        static_lib(LIB_GGML_HIP "${LLAMACPP_LIB}" "ggml-hip")
        list(APPEND STATIC_LIBS "${LIB_GGML_HIP}")
    endif()

    if(GGML_OPENCL)
        static_lib(LIB_GGML_OPENCL "${LLAMACPP_LIB}" "ggml-opencl")
        list(APPEND STATIC_LIBS "${LIB_GGML_OPENCL}")
    endif()
endif()

# Whisper: static libs are always needed, but ggml comes from dylibs when available
if(WITH_WHISPER)
    static_lib(LIB_WHISPER_COMMON "${WHISPERCPP_LIB}" "common")
    static_lib(LIB_WHISPER "${WHISPERCPP_LIB}" "whisper")
    if(NOT WITH_DYLIB)
        # Static build: add whisper libs globally (linked into every extension)
        list(APPEND STATIC_LIBS "${LIB_WHISPER_COMMON}" "${LIB_WHISPER}")
    endif()
endif()

if(WITH_STABLEDIFFUSION)
    static_lib(LIB_SD "${SDCPP_LIB}" "stable-diffusion")
endif()

# System libraries
set(SYSTEM_LIBS "")

if(NOT WIN32)
    list(APPEND SYSTEM_LIBS pthread)
endif()

if(WIN32)
    list(APPEND SYSTEM_LIBS kernel32 user32 advapi32)
endif()

if(APPLE)
    find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
    list(APPEND SYSTEM_LIBS ${ACCELERATE_FRAMEWORK})
endif()

# Find the library ggml-blas was compiled against. Shared ggml libs carry it themselves.
if(GGML_BLAS AND (NOT WITH_DYLIB OR SD_USE_VENDORED_GGML))
    set(BLA_VENDOR "$ENV{GGML_BLAS_VENDOR}")
    if(BLA_VENDOR STREQUAL "")
        # ggml's defaults
        if(APPLE)
            set(BLA_VENDOR "Apple")
        else()
            set(BLA_VENDOR "Generic")
        endif()
    endif()
    if(NOT BLA_VENDOR STREQUAL "Apple")  # Accelerate is linked above
        find_package(BLAS REQUIRED)
        list(APPEND SYSTEM_LIBS ${BLAS_LIBRARIES})
    endif()
endif()

if(GGML_METAL)
    find_library(FOUNDATION_FRAMEWORK Foundation REQUIRED)
    find_library(METAL_FRAMEWORK Metal REQUIRED)
    find_library(METALKIT_FRAMEWORK MetalKit REQUIRED)
    list(APPEND SYSTEM_LIBS
        ${FOUNDATION_FRAMEWORK}
        ${METAL_FRAMEWORK}
        ${METALKIT_FRAMEWORK}
    )
endif()

# OpenSSL: not needed. cpp-httplib (the only OpenSSL consumer) is not linked;
# see the notes where LIB_CPP_HTTPLIB discovery used to live above.

if(GGML_CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(APPEND SYSTEM_LIBS CUDA::cudart CUDA::cublas CUDA::cuda_driver)
endif()

if(GGML_VULKAN)
    find_package(Vulkan REQUIRED)
    list(APPEND SYSTEM_LIBS Vulkan::Vulkan)
endif()

if(GGML_HIP)
    # HIP/ROCm backend requires hip, hipblas, and rocblas
    # Note: Only link hip::host (runtime), NOT hip::device (which adds HIP compiler flags)
    # The actual HIP kernels are in libggml-hip.a which was compiled with hipcc
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(rocblas REQUIRED)
    # hip::host provides the HIP runtime without requiring HIP compilation
    # amdhip64 is the actual runtime library
    list(APPEND SYSTEM_LIBS hip::host roc::rocblas roc::hipblas)
endif()

if(GGML_SYCL)
    # SYCL backend - add -fsycl to link flags only (not compile flags).
    # Using IntelSYCL::SYCL_CXX adds -fsycl globally which forces C files
    # to be compiled as C++.
    # Instead, we add -fsycl only at link time to preserve SYCL device code
    # from libggml-sycl.a, and link libsycl.so for the runtime.
    find_library(_sycl_lib NAMES sycl
        PATHS "$ENV{CMPLR_ROOT}/lib" "/opt/intel/oneapi/compiler/latest/lib")
    if(_sycl_lib)
        list(APPEND SYSTEM_LIBS "${_sycl_lib}")
    endif()
    add_link_options(-fsycl)
    message(STATUS "SYCL backend: linking with -fsycl and ${_sycl_lib}")
endif()

if(GGML_OPENCL)
    # OpenCL backend
    find_package(OpenCL REQUIRED)
    list(APPEND SYSTEM_LIBS ${OpenCL_LIBRARIES})
endif()

if(IS_LINUX)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        list(APPEND SYSTEM_LIBS OpenMP::OpenMP_CXX)
        message(STATUS "OpenMP: found")
    else()
        # Not finding OpenMP is only survivable if nothing we link needs
        # it. When the prebuilt ggml archives were themselves compiled
        # with OpenMP (GGML_OPENMP=ON, the upstream default), staying
        # silent here produces extensions that link cleanly and then fail
        # at import with "undefined symbol: omp_get_thread_num" -- the
        # link leaves the omp_* / GOMP_* references undefined and adds no
        # DT_NEEDED for libgomp. Nothing downstream can repair that:
        # auditwheel rewrites existing DT_NEEDED entries but never adds a
        # missing one, so the wheel is broken too.
        #
        # So probe what we are about to link and fail now, with the cause,
        # rather than shipping an unimportable build. Only the static path
        # is affected: in WITH_DYLIB mode the prebuilt ggml shared libs
        # carry their own libgomp dependency and the extensions inherit it.
        set(_ggml_needs_openmp FALSE)
        if(NOT WITH_DYLIB AND LIB_GGML_CPU AND EXISTS "${LIB_GGML_CPU}")
            find_program(NM_EXECUTABLE NAMES ${CMAKE_NM} nm llvm-nm)
            if(NM_EXECUTABLE)
                execute_process(
                    COMMAND "${NM_EXECUTABLE}" -g --undefined-only "${LIB_GGML_CPU}"
                    OUTPUT_VARIABLE _ggml_cpu_undefined
                    ERROR_QUIET
                    RESULT_VARIABLE _nm_result
                )
                if(_nm_result EQUAL 0
                   AND _ggml_cpu_undefined MATCHES "(^|[ \t])(omp_|GOMP_)")
                    set(_ggml_needs_openmp TRUE)
                endif()
            endif()
        endif()

        if(_ggml_needs_openmp)
            get_filename_component(_cxx_name "${CMAKE_CXX_COMPILER}" NAME)
            message(FATAL_ERROR
                "OpenMP not found, but ${LIB_GGML_CPU} references OpenMP "
                "symbols.\n"
                "Linking would succeed and every entry point would then die at "
                "'import cyllama' with 'undefined symbol: omp_get_thread_num'.\n"
                "\n"
                "CMake selected ${_cxx_name} (${CMAKE_CXX_COMPILER}); its OpenMP "
                "runtime and headers are not installed. Either:\n"
                "  - install them for that compiler "
                "(clang: apt install libomp-dev; gcc: apt install libgomp1 and "
                "the matching gcc), or\n"
                "  - point CMake at a compiler that has them, e.g. "
                "-DCMAKE_CXX_COMPILER=g++, or\n"
                "  - rebuild the thirdparty libs without OpenMP "
                "(GGML_OPENMP=OFF) so nothing requires it.\n"
                "\n"
                "The archives under ${LLAMACPP_LIB} were built with OpenMP, so "
                "they and this extension must agree.")
        endif()
        message(STATUS "OpenMP: not found (nothing being linked requires it)")
    endif()
endif()

# -----------------------------------------------------------------------------
# Compile options
# -----------------------------------------------------------------------------

if(WIN32)
    set(CXX_COMPILE_OPTIONS /std:c++17 /EHsc /MD)
else()
    set(CXX_COMPILE_OPTIONS -std=c++17 -fvisibility=hidden -fvisibility-inlines-hidden)
endif()

# Hardening for the extensions on Linux; they parse model, image and audio files
# and embed an HTTP server. macOS and MSVC enable comparable defaults themselves.
set(HARDENING_LINK_OPTIONS "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND CXX_COMPILE_OPTIONS -fstack-protector-strong -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2)
    set(HARDENING_LINK_OPTIONS -Wl,-z,relro,-z,now)
endif()

# -----------------------------------------------------------------------------
# Cython include paths (for .pxd files)
# -----------------------------------------------------------------------------

set(CYTHON_INCLUDE_DIRS
    "${CMAKE_SOURCE_DIR}/src/cyllama"
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama"
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/server"
    "${CMAKE_SOURCE_DIR}/src/cyllama/whisper"
    "${CMAKE_SOURCE_DIR}/src/cyllama/sd"
)

# Build Cython include args
set(CYTHON_INCLUDE_ARGS "")
foreach(dir ${CYTHON_INCLUDE_DIRS})
    list(APPEND CYTHON_INCLUDE_ARGS "-I${dir}")
endforeach()

# When CYLLAMA_ABI3=ON, add USE_SABI to every python_add_library call.
# USE_SABI 3.12 defines Py_LIMITED_API=0x030c0000 at C compile time,
# links Python::SABIModule, and uses the .abi3.so / .pyd suffix. Cython
# adapts its generated code based on the Py_LIMITED_API macro — no
# Cython-level flag is required (Cython has no `limited_api` compiler
# directive; the mechanism is purely C-preprocessor driven).
if(CYLLAMA_ABI3)
    # Floor is 3.12:
    # - 3.10 fails: Py_buffer / PyBUF_* entered the stable ABI only in 3.11
    #   (PEP 688), and Cython's memoryview boilerplate references them.
    # - 3.11 works but misses vectorcall: the fast-call protocol entered
    #   the limited API in 3.12, which Cython uses to reduce call overhead
    #   for hot paths. See
    #   https://cython.readthedocs.io/en/latest/src/userguide/limited_api.html
    set(_SABI_ARGS USE_SABI 3.12)
else()
    set(_SABI_ARGS "")
endif()

# -----------------------------------------------------------------------------
# Helper function to create Cython extension
# -----------------------------------------------------------------------------

function(add_cython_extension target_name pyx_file)
    cmake_parse_arguments(ARG "" "DESTINATION" "SOURCES;INCLUDE_DIRS;COMPILE_OPTIONS" ${ARGN})

    # Transpile Cython to C++
    cython_transpile(${pyx_file} LANGUAGE CXX OUTPUT_VARIABLE cython_cpp
        CYTHON_ARGS ${CYTHON_INCLUDE_ARGS}
    )

    # Create the module
    python_add_library(${target_name} MODULE WITH_SOABI ${_SABI_ARGS}
        ${cython_cpp}
        ${ARG_SOURCES}
    )

    # Set include directories
    target_include_directories(${target_name} PRIVATE
        ${COMMON_INCLUDE_DIRS}
        ${ARG_INCLUDE_DIRS}
    )

    # Link directories
    target_link_directories(${target_name} PRIVATE ${COMMON_LINK_DIRS})

    # Link libraries
    if(WITH_DYLIB)
        # Dynamic linking: shared libs + any remaining static libs
        target_link_libraries(${target_name} PRIVATE
            ${DYLIBS}
            ${STATIC_LIBS}
            ${SYSTEM_LIBS}
        )
    elseif(UNIX AND NOT APPLE)
        # Static linking on Linux: use whole-archive for ggml libs
        set(_GGML_LIBS ${LIB_GGML} ${LIB_GGML_BASE} ${LIB_GGML_CPU})
        if(GGML_BLAS)
            list(APPEND _GGML_LIBS ${LIB_GGML_BLAS})
        endif()
        if(GGML_CUDA)
            list(APPEND _GGML_LIBS ${LIB_GGML_CUDA})
        endif()
        if(GGML_VULKAN)
            list(APPEND _GGML_LIBS ${LIB_GGML_VULKAN})
        endif()
        if(GGML_SYCL)
            list(APPEND _GGML_LIBS ${LIB_GGML_SYCL})
        endif()
        if(GGML_HIP)
            list(APPEND _GGML_LIBS ${LIB_GGML_HIP})
        endif()
        if(GGML_OPENCL)
            list(APPEND _GGML_LIBS ${LIB_GGML_OPENCL})
        endif()

        set(_OTHER_LIBS ${LIB_LLAMA} ${LIB_MTMD} ${LIB_VENDOR_HASH} ${LIB_VENDOR_WUFFS} ${LIB_SHADERC})
        if(WITH_WHISPER)
            list(APPEND _OTHER_LIBS ${LIB_WHISPER_COMMON} ${LIB_WHISPER})
        endif()

        set(_WHOLE_ARCHIVE_LIBS ${_GGML_LIBS})

        target_link_libraries(${target_name} PRIVATE
            -Wl,--whole-archive ${_WHOLE_ARCHIVE_LIBS} -Wl,--no-whole-archive
            ${_OTHER_LIBS}
            ${SYSTEM_LIBS}
        )
    else()
        # Static linking on macOS/Windows
        target_link_libraries(${target_name} PRIVATE ${STATIC_LIBS} ${SYSTEM_LIBS})
    endif()

    # Compile options
    if(ARG_COMPILE_OPTIONS)
        target_compile_options(${target_name} PRIVATE ${ARG_COMPILE_OPTIONS})
    else()
        target_compile_options(${target_name} PRIVATE ${CXX_COMPILE_OPTIONS})
    endif()

    # Set C++ standard
    set_target_properties(${target_name} PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )

    # RPATH settings
    set(_build_rpath "${LLAMACPP_LIB};${WHISPERCPP_LIB};${SDCPP_LIB}")
    if(WITH_DYLIB AND LLAMACPP_DYLIB_DIR)
        set(_build_rpath "${LLAMACPP_DYLIB_DIR};${_build_rpath}")
    endif()

    # BUILD_RPATH and INSTALL_RPATH both point at the absolute build-tree
    # lib dirs. This lets delocate (macOS) / auditwheel (Linux) resolve
    # @rpath/libllama.0.dylib during wheel repair via the extension's
    # LC_RPATH; the repair tool then copies the libs into cyllama/.dylibs/
    # (macOS) or cyllama.libs/ (Linux), rewrites the extension's
    # LC_LOAD_DYLIB to @loader_path/../.dylibs/... or
    # $ORIGIN/../cyllama.libs/..., and sanitises the absolute paths
    # out of the final wheel. Editable installs also work because the
    # build-tree paths are valid on the dev host.
    #
    # Static builds link everything in and need no rpath. Repair tools leave a
    # static wheel's binaries untouched, so these build-tree paths shipped in the
    # macOS CPU wheels (/Users/runner/work/...); set them for dynamic builds only.
    if(WITH_DYLIB)
        set_target_properties(${target_name} PROPERTIES
            BUILD_RPATH "${_build_rpath}"
            INSTALL_RPATH "${_build_rpath}"
        )
    endif()

    # Install
    if(ARG_DESTINATION)
        install(TARGETS ${target_name} DESTINATION ${ARG_DESTINATION})
    else()
        install(TARGETS ${target_name} DESTINATION cyllama)
    endif()
endfunction()

# -----------------------------------------------------------------------------
# Build extensions
# -----------------------------------------------------------------------------

# llama_cpp extension
# JSON schema -> GBNF grammar conversion is now handled by pure Python
# (src/cyllama/json_schema_to_grammar.py), eliminating the need for
# json-schema-to-grammar.cpp, json-partial.cpp, and json_schema.cpp.
set(_LLAMA_CPP_SOURCES
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/helpers/tts.cpp"
)

add_cython_extension(llama_cpp
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/llama_cpp.pyx"
    SOURCES ${_LLAMA_CPP_SOURCES}
    DESTINATION "cyllama/llama"
)

# embedded server extension: cpp-httplib (MIT), staged from llama.cpp's vendor/
# tree by scripts/manage.py. It calls no llama/ggml symbols directly, so it
# links none of them.
set(_HTTPLIB_DIR "${LLAMACPP_INCLUDE}/cpp-httplib")
if(NOT EXISTS "${_HTTPLIB_DIR}/httplib.cpp")
    message(FATAL_ERROR "cpp-httplib not found in ${_HTTPLIB_DIR}; rebuild llama.cpp deps with scripts/manage.py")
endif()

cython_transpile("${CMAKE_SOURCE_DIR}/src/cyllama/llama/server/embedded.pyx"
    LANGUAGE CXX
    OUTPUT_VARIABLE embedded_cpp
    CYTHON_ARGS ${CYTHON_INCLUDE_ARGS}
)

python_add_library(embedded MODULE WITH_SOABI ${_SABI_ARGS}
    ${embedded_cpp}
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/server/http_shim.cpp"
    "${_HTTPLIB_DIR}/httplib.cpp"
)

target_include_directories(embedded PRIVATE
    "${_HTTPLIB_DIR}"
    "${CMAKE_SOURCE_DIR}/src/cyllama/llama/server"
)
find_package(Threads REQUIRED)
target_link_libraries(embedded PRIVATE Threads::Threads)
if(WIN32)
    target_link_libraries(embedded PRIVATE ws2_32)
endif()
set_target_properties(embedded PROPERTIES
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

install(TARGETS embedded DESTINATION "cyllama/llama/server")

# whisper_cpp extension
if(WITH_WHISPER)
    if(WITH_DYLIB)
        # Dynamic: link whisper-specific code statically, reuse llama.cpp's ggml dylibs
        cython_transpile("${CMAKE_SOURCE_DIR}/src/cyllama/whisper/whisper_cpp.pyx"
            LANGUAGE CXX
            OUTPUT_VARIABLE whisper_cpp_src
            CYTHON_ARGS ${CYTHON_INCLUDE_ARGS}
        )

        python_add_library(whisper_cpp MODULE WITH_SOABI ${_SABI_ARGS} ${whisper_cpp_src})

        # Whisper needs its own include dir + llama.cpp's (for shared ggml headers).
        # Do NOT add sd include dirs — their duplicate ggml headers conflict
        # via #pragma once (path-based guard).
        target_include_directories(whisper_cpp PRIVATE
            "${CMAKE_SOURCE_DIR}/src/cyllama"
            "${CMAKE_SOURCE_DIR}/src/cyllama/llama"
            "${LLAMACPP_INCLUDE}"
            "${WHISPERCPP_INCLUDE}"
            "${CMAKE_SOURCE_DIR}/include"
        )
        target_link_directories(whisper_cpp PRIVATE ${COMMON_LINK_DIRS})

        target_link_libraries(whisper_cpp PRIVATE
            ${LIB_WHISPER}
            ${LIB_WHISPER_COMMON}
            ${DYLIBS}
            ${SYSTEM_LIBS}
        )

        target_compile_options(whisper_cpp PRIVATE ${CXX_COMPILE_OPTIONS})
        set_target_properties(whisper_cpp PROPERTIES
            CXX_STANDARD 17
            CXX_STANDARD_REQUIRED ON
        )

        set_target_properties(whisper_cpp PROPERTIES
            BUILD_RPATH "${LLAMACPP_DYLIB_DIR};${WHISPERCPP_LIB}"
            INSTALL_RPATH "${LLAMACPP_DYLIB_DIR};${WHISPERCPP_LIB}"
        )

        install(TARGETS whisper_cpp DESTINATION "cyllama/whisper")
    else()
        add_cython_extension(whisper_cpp
            "${CMAKE_SOURCE_DIR}/src/cyllama/whisper/whisper_cpp.pyx"
            INCLUDE_DIRS "${WHISPERCPP_INCLUDE}"
            DESTINATION "cyllama/whisper"
        )
    endif()
endif()

# stable_diffusion extension
if(WITH_STABLEDIFFUSION)
    cython_transpile("${CMAKE_SOURCE_DIR}/src/cyllama/sd/stable_diffusion.pyx"
        LANGUAGE CXX
        OUTPUT_VARIABLE sd_cpp
        CYTHON_ARGS ${CYTHON_INCLUDE_ARGS}
    )

    python_add_library(stable_diffusion MODULE WITH_SOABI ${_SABI_ARGS}
        ${sd_cpp}
        "${CMAKE_SOURCE_DIR}/src/cyllama/sd/stb_impl.cpp"
    )

    # SD needs its own include dir + llama.cpp's (for shared ggml headers).
    # Do NOT add whisper include dirs — their duplicate ggml headers conflict
    # via #pragma once (path-based guard).
    target_include_directories(stable_diffusion PRIVATE
        "${CMAKE_SOURCE_DIR}/src/cyllama"
        "${CMAKE_SOURCE_DIR}/src/cyllama/llama"
        "${LLAMACPP_INCLUDE}"
        "${SDCPP_INCLUDE}"
        "${CMAKE_SOURCE_DIR}/include"
    )

    target_compile_options(stable_diffusion PRIVATE ${CXX_COMPILE_OPTIONS})
    set_target_properties(stable_diffusion PROPERTIES
        CXX_STANDARD 17
        CXX_STANDARD_REQUIRED ON
    )

    if(WITH_DYLIB AND NOT SD_USE_VENDORED_GGML)
        # Dynamic: link libstable-diffusion.a statically, reuse llama.cpp's ggml dylibs
        target_link_directories(stable_diffusion PRIVATE "${SDCPP_LIB}" ${COMMON_LINK_DIRS})
        target_link_libraries(stable_diffusion PRIVATE
            "${LIB_SD}"
            ${DYLIBS}
            ${SYSTEM_LIBS}
        )

        set_target_properties(stable_diffusion PROPERTIES
            BUILD_RPATH "${LLAMACPP_DYLIB_DIR};${SDCPP_LIB}"
            INSTALL_RPATH "${LLAMACPP_DYLIB_DIR};${SDCPP_LIB}"
        )
    else()
        # Static (or dynamic + SD_USE_VENDORED_GGML): choose ggml source
        target_link_directories(stable_diffusion PRIVATE "${SDCPP_LIB}" ${COMMON_LINK_DIRS})

        if(SD_USE_VENDORED_GGML)
            # Use stable-diffusion.cpp's own vendored ggml libs
            set(SD_GGML_LIB_DIR "${SDCPP_LIB}")
        else()
            # Default: use llama.cpp's ggml (unified across all backends)
            set(SD_GGML_LIB_DIR "${LLAMACPP_LIB}")
        endif()

        static_lib(SD_LIB_GGML "${SD_GGML_LIB_DIR}" "ggml")
        static_lib(SD_LIB_GGML_BASE "${SD_GGML_LIB_DIR}" "ggml-base")
        static_lib(SD_LIB_GGML_CPU "${SD_GGML_LIB_DIR}" "ggml-cpu")
        set(SD_GGML_LIBS ${SD_LIB_GGML} ${SD_LIB_GGML_BASE} ${SD_LIB_GGML_CPU})
        if(GGML_BLAS)
            static_lib(SD_LIB_GGML_BLAS "${SD_GGML_LIB_DIR}" "ggml-blas")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_BLAS})
        endif()
        if(GGML_METAL)
            static_lib(SD_LIB_GGML_METAL "${SD_GGML_LIB_DIR}" "ggml-metal")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_METAL})
        endif()
        if(GGML_CUDA)
            static_lib(SD_LIB_GGML_CUDA "${SD_GGML_LIB_DIR}" "ggml-cuda")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_CUDA})
        endif()
        if(GGML_VULKAN)
            static_lib(SD_LIB_GGML_VULKAN "${SD_GGML_LIB_DIR}" "ggml-vulkan")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_VULKAN})
            if(NOT SD_USE_VENDORED_GGML)
                # SD's vendored ggml compiles its shaders at build time with glslc.
                static_lib(SD_LIB_SHADERC "${SD_GGML_LIB_DIR}" "shaderc_combined")
            endif()
        endif()
        if(GGML_HIP)
            static_lib(SD_LIB_GGML_HIP "${SD_GGML_LIB_DIR}" "ggml-hip")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_HIP})
        endif()
        if(GGML_SYCL)
            static_lib(SD_LIB_GGML_SYCL "${SD_GGML_LIB_DIR}" "ggml-sycl")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_SYCL})
        endif()
        if(GGML_OPENCL)
            static_lib(SD_LIB_GGML_OPENCL "${SD_GGML_LIB_DIR}" "ggml-opencl")
            list(APPEND SD_GGML_LIBS ${SD_LIB_GGML_OPENCL})
        endif()

        if(UNIX AND NOT APPLE)
            target_link_libraries(stable_diffusion PRIVATE
                -Wl,--whole-archive ${SD_GGML_LIBS} -Wl,--no-whole-archive
                "${LIB_SD}" ${SD_LIB_SHADERC}
                ${SYSTEM_LIBS}
            )
        else()
            target_link_libraries(stable_diffusion PRIVATE
                "${LIB_SD}" ${SD_GGML_LIBS} ${SD_LIB_SHADERC} ${SYSTEM_LIBS}
            )
        endif()

        # All static: no rpath, so no build-tree path in the wheel (see add_cython_extension).
    endif()

    install(TARGETS stable_diffusion DESTINATION "cyllama/sd")
endif()

# -----------------------------------------------------------------------------
# sqlite-vector extension (vendored source, built as shared library)
# -----------------------------------------------------------------------------

set(_VECTOR_SRC_DIR "${CMAKE_SOURCE_DIR}/thirdparty/sqlite-vector")
set(_VECTOR_SOURCES
    "${_VECTOR_SRC_DIR}/sqlite-vector.c"
    "${_VECTOR_SRC_DIR}/distance-cpu.c"
    "${_VECTOR_SRC_DIR}/distance-avx2.c"
    "${_VECTOR_SRC_DIR}/distance-avx512.c"
    "${_VECTOR_SRC_DIR}/distance-sse2.c"
    "${_VECTOR_SRC_DIR}/distance-neon.c"
    "${_VECTOR_SRC_DIR}/distance-rvv.c"
)

add_library(vector SHARED ${_VECTOR_SOURCES})
target_include_directories(vector PRIVATE "${_VECTOR_SRC_DIR}")

# The AVX2 / AVX-512 kernels are guarded by __AVX2__ / __AVX512F__, so without these
# per-file flags they compile to nothing and x86 runs the scalar kernels. Upstream's
# Makefile does the same; the runtime CPU check still picks which set is used. The
# probes fail, leaving the flags off, on non-x86 and multi-arch (universal2) builds.
if(MSVC)
    if(CMAKE_C_COMPILER_ARCHITECTURE_ID STREQUAL "x64")
        set_source_files_properties("${_VECTOR_SRC_DIR}/distance-avx2.c" PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        set_source_files_properties("${_VECTOR_SRC_DIR}/distance-avx512.c" PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
else()
    include(CheckCCompilerFlag)
    check_c_compiler_flag("-mavx2 -mfma" CYLLAMA_VECTOR_HAS_AVX2)
    check_c_compiler_flag("-mavx512f -mavx512bw -mavx512vl -mavx512dq" CYLLAMA_VECTOR_HAS_AVX512)
    if(CYLLAMA_VECTOR_HAS_AVX2)
        set_source_files_properties("${_VECTOR_SRC_DIR}/distance-avx2.c" PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    endif()
    if(CYLLAMA_VECTOR_HAS_AVX512)
        set_source_files_properties("${_VECTOR_SRC_DIR}/distance-avx512.c"
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq")
    endif()
endif()
if(MSVC)
    target_compile_options(vector PRIVATE /O2 /W3)
else()
    target_compile_options(vector PRIVATE -O3 -fPIC -Wall -Wextra -Wno-unused-parameter)
endif()

# No lib prefix — output is vector.so / vector.dylib / vector.dll
set_target_properties(vector PROPERTIES
    PREFIX ""
    C_STANDARD 11
)

if(APPLE)
    set_target_properties(vector PROPERTIES
        SUFFIX ".dylib"
        LINK_FLAGS "-dynamiclib -undefined dynamic_lookup"
    )
elseif(WIN32)
    set_target_properties(vector PROPERTIES SUFFIX ".dll")
else()
    set_target_properties(vector PROPERTIES SUFFIX ".so")
endif()

install(TARGETS vector DESTINATION "cyllama/rag")

# -----------------------------------------------------------------------------
# Install build_config.json
# -----------------------------------------------------------------------------

# Written by scripts/manage.py at build time. Listed in .gitignore, so
# scikit-build-core's wheel.packages collector (which filters with gitignore)
# skips it. Install via CMake so it lands in the wheel regardless.
install(
    FILES "${CMAKE_SOURCE_DIR}/src/cyllama/build_config.json"
    DESTINATION "cyllama"
    OPTIONAL
)

# -----------------------------------------------------------------------------
# Install Python files
# -----------------------------------------------------------------------------

# The wheel.packages setting in pyproject.toml handles the Python files

# Linux link hardening for every extension module, including those built
# without add_cython_extension (see HARDENING_LINK_OPTIONS).
if(HARDENING_LINK_OPTIONS)
    foreach(_ext llama_cpp embedded whisper_cpp stable_diffusion)
        if(TARGET ${_ext})
            target_link_options(${_ext} PRIVATE ${HARDENING_LINK_OPTIONS})
        endif()
    endforeach()
endif()
