# distutils: language = c++
# cython: language_level=3

"""
Cython wrapper for stable-diffusion.cpp.

Provides Python bindings for image generation using Stable Diffusion models.
"""

import os
import logging
import threading
import traceback
from collections import namedtuple
from typing import Optional, List, Callable, Tuple, Union
from enum import IntEnum

_logger = logging.getLogger(__name__)

cimport cython
from libc.stdlib cimport malloc, free
from libc.string cimport memcpy, memset
from libc.stdint cimport uint8_t, uint32_t, int64_t
from libcpp cimport bool as cpp_bool

from .stable_diffusion cimport *

# stb_image declarations
cdef extern from "stb_image.h":
    unsigned char* stbi_load(const char* filename, int* x, int* y, int* channels_in_file, int desired_channels)
    void stbi_image_free(void* retval_from_stbi_load)

cdef extern from "stb_image_write.h":
    int stbi_write_png(const char* filename, int w, int h, int comp, const void* data, int stride_in_bytes)
    int stbi_write_bmp(const char* filename, int w, int h, int comp, const void* data)
    int stbi_write_jpg(const char* filename, int w, int h, int comp, const void* data, int quality)

# Try to import numpy - optional but recommended
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Try to import PIL - optional
try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


# =============================================================================
# Python Enums (mirror C enums)
# =============================================================================

class RngType(IntEnum):
    """Random number generator types."""
    STD_DEFAULT = STD_DEFAULT_RNG
    CUDA = CUDA_RNG
    CPU = CPU_RNG
    COUNT = RNG_TYPE_COUNT


class SampleMethod(IntEnum):
    """Sampling methods for diffusion."""
    EULER = EULER_SAMPLE_METHOD
    EULER_A = EULER_A_SAMPLE_METHOD
    HEUN = HEUN_SAMPLE_METHOD
    DPM2 = DPM2_SAMPLE_METHOD
    DPMPP2S_A = DPMPP2S_A_SAMPLE_METHOD
    DPMPP2M = DPMPP2M_SAMPLE_METHOD
    DPMPP2Mv2 = DPMPP2Mv2_SAMPLE_METHOD
    IPNDM = IPNDM_SAMPLE_METHOD
    IPNDM_V = IPNDM_V_SAMPLE_METHOD
    LCM = LCM_SAMPLE_METHOD
    DDIM_TRAILING = DDIM_TRAILING_SAMPLE_METHOD
    TCD = TCD_SAMPLE_METHOD
    RES_MULTISTEP = RES_MULTISTEP_SAMPLE_METHOD
    RES_2S = RES_2S_SAMPLE_METHOD
    ER_SDE = ER_SDE_SAMPLE_METHOD
    EULER_CFG_PP = EULER_CFG_PP_SAMPLE_METHOD
    EULER_A_CFG_PP = EULER_A_CFG_PP_SAMPLE_METHOD
    EULER_GE = EULER_GE_SAMPLE_METHOD
    DPMPP2M_SDE = DPMPP2M_SDE_SAMPLE_METHOD
    DPMPP2M_SDE_BT = DPMPP2M_SDE_BT_SAMPLE_METHOD
    LMS = LMS_SAMPLE_METHOD
    COUNT = SAMPLE_METHOD_COUNT


class Scheduler(IntEnum):
    """Noise schedulers."""
    DISCRETE = DISCRETE_SCHEDULER
    KARRAS = KARRAS_SCHEDULER
    EXPONENTIAL = EXPONENTIAL_SCHEDULER
    AYS = AYS_SCHEDULER
    GITS = GITS_SCHEDULER
    SGM_UNIFORM = SGM_UNIFORM_SCHEDULER
    SIMPLE = SIMPLE_SCHEDULER
    SMOOTHSTEP = SMOOTHSTEP_SCHEDULER
    KL_OPTIMAL = KL_OPTIMAL_SCHEDULER
    LCM = LCM_SCHEDULER
    BONG_TANGENT = BONG_TANGENT_SCHEDULER
    LTX2 = LTX2_SCHEDULER
    LOGIT_NORMAL = LOGIT_NORMAL_SCHEDULER
    FLUX2 = FLUX2_SCHEDULER
    FLUX = FLUX_SCHEDULER
    BETA = BETA_SCHEDULER
    LLADA_IMAGE = LLADA_IMAGE_SCHEDULER
    COUNT = SCHEDULER_COUNT


class Prediction(IntEnum):
    """Prediction types."""
    EPS = EPS_PRED
    V = V_PRED
    EDM_V = EDM_V_PRED
    FLOW = FLOW_PRED
    FLUX_FLOW = FLUX_FLOW_PRED
    SEFI_FLOW = SEFI_FLOW_PRED
    MINIT2I_FLOW = MINIT2I_FLOW_PRED
    SENSENOVA_U1_FLOW = SENSENOVA_U1_FLOW_PRED
    FLUX3_FLOW = FLUX3_FLOW_PRED
    H3_AV_FLOW = H3_AV_FLOW_PRED
    MING_IMAGE_FLOW = MING_IMAGE_FLOW_PRED
    COUNT = PREDICTION_COUNT


class CancelMode(IntEnum):
    """Cancellation modes for SDContext.cancel()."""
    # Stop the current generation as soon as possible.
    ALL = SD_CANCEL_ALL
    # Finish the current image sample, then skip remaining batch latents
    # and return the completed images.
    NEW_LATENTS = SD_CANCEL_NEW_LATENTS
    # Clear a pending cancellation request.
    RESET = SD_CANCEL_RESET


class SDType(IntEnum):
    """Data types for model weights."""
    F32 = SD_TYPE_F32
    F16 = SD_TYPE_F16
    Q4_0 = SD_TYPE_Q4_0
    Q4_1 = SD_TYPE_Q4_1
    Q5_0 = SD_TYPE_Q5_0
    Q5_1 = SD_TYPE_Q5_1
    Q8_0 = SD_TYPE_Q8_0
    Q8_1 = SD_TYPE_Q8_1
    Q2_K = SD_TYPE_Q2_K
    Q3_K = SD_TYPE_Q3_K
    Q4_K = SD_TYPE_Q4_K
    Q5_K = SD_TYPE_Q5_K
    Q6_K = SD_TYPE_Q6_K
    Q8_K = SD_TYPE_Q8_K
    IQ2_XXS = SD_TYPE_IQ2_XXS
    IQ2_XS = SD_TYPE_IQ2_XS
    IQ3_XXS = SD_TYPE_IQ3_XXS
    IQ1_S = SD_TYPE_IQ1_S
    IQ4_NL = SD_TYPE_IQ4_NL
    IQ3_S = SD_TYPE_IQ3_S
    IQ2_S = SD_TYPE_IQ2_S
    IQ4_XS = SD_TYPE_IQ4_XS
    I8 = SD_TYPE_I8
    I16 = SD_TYPE_I16
    I32 = SD_TYPE_I32
    I64 = SD_TYPE_I64
    F64 = SD_TYPE_F64
    IQ1_M = SD_TYPE_IQ1_M
    BF16 = SD_TYPE_BF16
    TQ1_0 = SD_TYPE_TQ1_0
    TQ2_0 = SD_TYPE_TQ2_0
    MXFP4 = SD_TYPE_MXFP4
    NVFP4 = SD_TYPE_NVFP4
    Q1_0 = SD_TYPE_Q1_0
    Q2_0 = SD_TYPE_Q2_0
    F8_E4M3 = SD_TYPE_F8_E4M3
    F8_E5M2 = SD_TYPE_F8_E5M2
    COUNT = SD_TYPE_COUNT


class LogLevel(IntEnum):
    """Log levels."""
    DEBUG = SD_LOG_DEBUG
    VERBOSE = SD_LOG_VERBOSE
    INFO = SD_LOG_INFO
    WARN = SD_LOG_WARN
    ERROR = SD_LOG_ERROR


class PreviewMode(IntEnum):
    """Preview modes during generation."""
    NONE = PREVIEW_NONE
    PROJ = PREVIEW_PROJ
    TAE = PREVIEW_TAE
    VAE = PREVIEW_VAE


class LoraApplyMode(IntEnum):
    """LoRA application modes."""
    AUTO = LORA_APPLY_AUTO
    IMMEDIATELY = LORA_APPLY_IMMEDIATELY
    AT_RUNTIME = LORA_APPLY_AT_RUNTIME


class VaeFormat(IntEnum):
    """VAE format selection (AUTO = auto-detect from the model)."""
    AUTO = SD_VAE_FORMAT_AUTO
    FLUX = SD_VAE_FORMAT_FLUX
    SD3 = SD_VAE_FORMAT_SD3
    FLUX2 = SD_VAE_FORMAT_FLUX2
    WAN = SD_VAE_FORMAT_WAN


class HiresUpscaler(IntEnum):
    """Hires-fix upscaler modes."""
    NONE = SD_HIRES_UPSCALER_NONE
    LATENT = SD_HIRES_UPSCALER_LATENT
    LATENT_NEAREST = SD_HIRES_UPSCALER_LATENT_NEAREST
    LATENT_NEAREST_EXACT = SD_HIRES_UPSCALER_LATENT_NEAREST_EXACT
    LATENT_ANTIALIASED = SD_HIRES_UPSCALER_LATENT_ANTIALIASED
    LATENT_BICUBIC = SD_HIRES_UPSCALER_LATENT_BICUBIC
    LATENT_BICUBIC_ANTIALIASED = SD_HIRES_UPSCALER_LATENT_BICUBIC_ANTIALIASED
    LANCZOS = SD_HIRES_UPSCALER_LANCZOS
    NEAREST = SD_HIRES_UPSCALER_NEAREST
    MODEL = SD_HIRES_UPSCALER_MODEL


# =============================================================================
# Utility functions
# =============================================================================

def ggml_backend_load_all():
    """Load all available ggml backends (CUDA, Metal, Vulkan, etc.).

    Call before querying system info so that GPU backends are registered.
    """
    import os
    from .._internal.backend_dl import libs_to_load
    _dir = os.path.dirname(os.path.abspath(__file__))
    # In dynamic builds the backend libs live alongside the llama extension
    _llama_dir = os.path.join(os.path.dirname(_dir), "llama")
    if os.path.isdir(_llama_dir):
        ggml_backend_load_all_from_path(_llama_dir.encode())
    else:
        ggml_backend_load_all_from_path(_dir.encode())
    # Wheel repair tools (auditwheel/delvewheel) place backend libs in a
    # cyllama_<variant>.libs/ directory and rename them with content hashes.
    # ggml's built-in discovery breaks on renamed files, so we load each
    # candidate individually — ggml_backend_load() silently skips files
    # that are not valid backends.
    _site = os.path.dirname(os.path.dirname(_dir))  # site-packages/
    for _path in libs_to_load(_site):
        ggml_backend_load(_path)


def get_num_cores() -> int:
    """Get the number of physical CPU cores."""
    return sd_get_num_physical_cores()


def get_system_info() -> str:
    """Get system information string."""
    cdef const char* info = sd_get_system_info()
    return info.decode('utf-8') if info else ""


def type_name(sd_type: SDType) -> str:
    """Get the name of an SD type."""
    cdef const char* name = sd_type_name(<sd_type_t>sd_type)
    return name.decode('utf-8') if name else ""


def sample_method_name(method: SampleMethod) -> str:
    """Get the name of a sample method."""
    cdef const char* name = sd_sample_method_name(<sample_method_t>method)
    return name.decode('utf-8') if name else ""


def scheduler_name(sched: Scheduler) -> str:
    """Get the name of a scheduler."""
    cdef const char* name = sd_scheduler_name(<scheduler_t>sched)
    return name.decode('utf-8') if name else ""


# =============================================================================
# Callback management
# =============================================================================

# Global callback storage (prevent garbage collection)
cdef object _log_callback = None
cdef object _progress_callback = None


cdef void _c_log_callback(sd_log_level_t level, const char* text, void* data) noexcept with gil:
    """C callback that forwards to Python log callback.

    Catches BaseException so KeyboardInterrupt / SystemExit can't leak
    across the C boundary, matching the llama and whisper trampolines.
    """
    global _log_callback
    if _log_callback is not None:
        try:
            py_text = text.decode('utf-8') if text else ""
            _log_callback(LogLevel(level), py_text)
        except BaseException:
            traceback.print_exc()


cdef void _c_progress_callback(int step, int steps, float time, void* data) noexcept with gil:
    """C callback that forwards to Python progress callback.

    Catches BaseException; see ``_c_log_callback`` for rationale.
    """
    global _progress_callback
    if _progress_callback is not None:
        try:
            _progress_callback(step, steps, time)
        except BaseException:
            traceback.print_exc()


def set_log_callback(callback: Optional[Callable[[LogLevel, str], None]]):
    """
    Set the logging callback function.

    Args:
        callback: Function that receives (level, message) or None to disable
    """
    global _log_callback
    _log_callback = callback
    if callback is not None:
        sd_set_log_callback(_c_log_callback, NULL)
    else:
        sd_set_log_callback(NULL, NULL)


def set_progress_callback(callback: Optional[Callable[[int, int, float], None]]):
    """
    Set the progress callback function.

    Args:
        callback: Function that receives (step, total_steps, time) or None to disable
    """
    global _progress_callback
    _progress_callback = callback
    if callback is not None:
        sd_set_progress_callback(_c_progress_callback, NULL)
    else:
        sd_set_progress_callback(NULL, NULL)


SDGenerationProgress = namedtuple(
    "SDGenerationProgress", ["stage", "detail", "unit", "sample_pass", "completed", "total"])
SDGenerationProgress.__doc__ = """One generation progress event (see SDContext.set_generation_progress_callback).

``total == 0`` means unknown. ``sample_pass`` counts from 1 since registration.
String fields are ``None`` when upstream leaves them unset.
"""


cdef inline object _opt_str(const char* s):
    return s.decode("utf-8", "replace") if s != NULL else None


cdef void _c_generation_progress_callback(const sd_generation_progress_t* p, void* data) noexcept with gil:
    """Forward a context-local progress event to the Python callable in ``data``.

    Catches BaseException; see ``_c_log_callback`` for rationale.
    """
    try:
        (<object>data)(SDGenerationProgress(
            _opt_str(p.stage), _opt_str(p.detail), _opt_str(p.unit),
            p.sample_pass, p.completed, p.total))
    except BaseException:
        traceback.print_exc()


# =============================================================================
# SDImage class
# =============================================================================

cdef class SDImage:
    """
    Wrapper for sd_image_t representing an image.

    Provides conversion to/from numpy arrays and PIL Images.
    """
    cdef sd_image_t _image
    cdef bint _owns_data
    cdef object _generation_info

    def __cinit__(self):
        memset(&self._image, 0, sizeof(sd_image_t))
        self._owns_data = False
        self._generation_info = None

    @property
    def generation_info(self) -> Optional[str]:
        """Generation metadata as JSON (``sdcpp.generation/v1``), or None.

        Copied from upstream results (generation, upscaling, adetailing) when
        upstream supplies it; None otherwise, e.g. for images built in Python.
        """
        return self._generation_info

    def __dealloc__(self):
        if self._owns_data and self._image.data != NULL:
            free(self._image.data)
            self._image.data = NULL

    @property
    def width(self) -> int:
        """Image width in pixels."""
        return self._image.width

    @property
    def height(self) -> int:
        """Image height in pixels."""
        return self._image.height

    @property
    def channels(self) -> int:
        """Number of color channels (typically 3 for RGB)."""
        return self._image.channel

    @property
    def shape(self) -> tuple:
        """Image shape as (height, width, channels)."""
        return (self._image.height, self._image.width, self._image.channel)

    @property
    def size(self) -> int:
        """Total size in bytes."""
        return self._image.width * self._image.height * self._image.channel

    @property
    def is_valid(self) -> bool:
        """Check if image has valid data."""
        return self._image.data != NULL and self._image.width > 0 and self._image.height > 0

    def to_numpy(self):
        """
        Convert to numpy array.

        Returns:
            numpy.ndarray: Image data as (H, W, C) uint8 array

        Raises:
            ImportError: If numpy is not installed
            ValueError: If image has no data
        """
        if not HAS_NUMPY:
            raise ImportError("numpy is required for to_numpy()")
        if not self.is_valid:
            raise ValueError("Image has no valid data")

        cdef size_t size = self._image.width * self._image.height * self._image.channel
        arr = np.empty((self._image.height, self._image.width, self._image.channel), dtype=np.uint8)
        cdef uint8_t[:, :, :] arr_view = arr
        memcpy(&arr_view[0, 0, 0], self._image.data, size)
        return arr

    def to_pil(self):
        """
        Convert to PIL Image.

        Returns:
            PIL.Image: Image object

        Raises:
            ImportError: If PIL/Pillow is not installed
            ValueError: If image has no data
        """
        if not HAS_PIL:
            raise ImportError("PIL/Pillow is required for to_pil()")
        arr = self.to_numpy()
        if self._image.channel == 3:
            return PILImage.fromarray(arr, mode='RGB')
        elif self._image.channel == 4:
            return PILImage.fromarray(arr, mode='RGBA')
        elif self._image.channel == 1:
            return PILImage.fromarray(arr[:, :, 0], mode='L')
        else:
            return PILImage.fromarray(arr)

    def save_ppm(self, path: str):
        """
        Save image as PPM (Portable Pixmap) format.

        PPM is a simple uncompressed format that requires no dependencies.
        Most image viewers can open PPM files.

        Args:
            path: Output file path (should end with .ppm)
        """
        if not self.is_valid:
            raise ValueError("Image has no valid data")

        cdef uint32_t w = self._image.width
        cdef uint32_t h = self._image.height
        cdef uint32_t c = self._image.channel
        cdef size_t size = w * h * c
        cdef bytes raw_data

        # Get raw bytes from image data
        raw_data = <bytes>self._image.data[:size]

        with open(path, 'wb') as f:
            # PPM header: P6 for binary RGB
            header = f"P6\n{w} {h}\n255\n".encode('ascii')
            f.write(header)

            if c == 3:
                # RGB - write directly
                f.write(raw_data)
            elif c == 4:
                # RGBA - strip alpha channel
                rgb_data = bytearray(w * h * 3)
                for i in range(w * h):
                    rgb_data[i * 3] = raw_data[i * 4]
                    rgb_data[i * 3 + 1] = raw_data[i * 4 + 1]
                    rgb_data[i * 3 + 2] = raw_data[i * 4 + 2]
                f.write(bytes(rgb_data))
            elif c == 1:
                # Grayscale - expand to RGB
                rgb_data = bytearray(w * h * 3)
                for i in range(w * h):
                    rgb_data[i * 3] = raw_data[i]
                    rgb_data[i * 3 + 1] = raw_data[i]
                    rgb_data[i * 3 + 2] = raw_data[i]
                f.write(bytes(rgb_data))
            else:
                raise ValueError(f"Unsupported channel count: {c}")

    def save_bmp(self, path: str):
        """
        Save image as a 24-bit BMP (Bitmap) with stb_image_write.

        Alpha is dropped. The Python writer this replaces made one write()
        call per pixel (1,048,576 at 1024x1024).

        Args:
            path: Output file path (should end with .bmp)
        """
        if not self.is_valid:
            raise ValueError("Image has no valid data")

        cdef int w = self._image.width
        cdef int h = self._image.height
        cdef int c = self._image.channel
        cdef bytes path_bytes = path.encode('utf-8')
        cdef const uint8_t* src = self._image.data
        cdef uint8_t* rgb = NULL
        cdef size_t i, n = <size_t>w * h
        cdef int result
        if c == 2 or c == 4:
            # stb writes 32-bit BMP for 4 channels; keep the 24-bit output this method always produced
            rgb = <uint8_t*>malloc(n * 3)
            if rgb == NULL:
                raise MemoryError("Failed to allocate BMP buffer")
            for i in range(n):
                if c == 4:
                    rgb[3 * i] = src[4 * i]
                    rgb[3 * i + 1] = src[4 * i + 1]
                    rgb[3 * i + 2] = src[4 * i + 2]
                else:  # gray + alpha
                    rgb[3 * i] = rgb[3 * i + 1] = rgb[3 * i + 2] = src[2 * i]
            src = rgb
            c = 3
        try:
            result = stbi_write_bmp(path_bytes, w, h, c, src)
        finally:
            free(rgb)
        if result == 0:
            raise IOError(f"Failed to write BMP file: {path}")

    def save_png(self, path: str):
        """
        Save image as PNG format using stb_image_write.

        No external dependencies required. Uses the bundled stb library.

        Args:
            path: Output file path (should end with .png)
        """
        if not self.is_valid:
            raise ValueError("Image has no valid data")

        cdef bytes path_bytes = path.encode('utf-8')
        cdef int result = stbi_write_png(
            path_bytes,
            self._image.width,
            self._image.height,
            self._image.channel,
            self._image.data,
            self._image.width * self._image.channel  # stride
        )
        if result == 0:
            raise IOError(f"Failed to write PNG file: {path}")

    def save_jpg(self, path: str, quality: int = 90):
        """
        Save image as JPEG format using stb_image_write.

        No external dependencies required. Uses the bundled stb library.

        Args:
            path: Output file path (should end with .jpg or .jpeg)
            quality: JPEG quality (1-100, default 90)
        """
        if not self.is_valid:
            raise ValueError("Image has no valid data")

        cdef bytes path_bytes = path.encode('utf-8')
        cdef int result = stbi_write_jpg(
            path_bytes,
            self._image.width,
            self._image.height,
            self._image.channel,
            self._image.data,
            quality
        )
        if result == 0:
            raise IOError(f"Failed to write JPEG file: {path}")

    def save(self, path: str, quality: int = 90):
        """
        Save image to file.

        Uses stb_image_write for PNG, JPEG, and BMP formats (no dependencies).
        Falls back to PIL for other formats if available.

        Args:
            path: Output file path. Format determined by extension.
            quality: JPEG quality (1-100, only used for .jpg/.jpeg)
        """
        ext = path.lower().rsplit('.', 1)[-1] if '.' in path else ''

        # Use stb for common formats (no dependencies)
        if ext == 'png':
            self.save_png(path)
            return
        if ext in ('jpg', 'jpeg'):
            self.save_jpg(path, quality)
            return
        if ext == 'bmp':
            self.save_bmp(path)
            return
        if ext == 'ppm':
            self.save_ppm(path)
            return

        # Try PIL for other formats (gif, tiff, webp, etc.)
        if HAS_PIL:
            img = self.to_pil()
            img.save(path)
        else:
            # Unknown extension without PIL - default to PNG
            if ext in ('gif', 'tiff', 'webp'):
                png_path = path.rsplit('.', 1)[0] + '.png'
                self.save_png(png_path)
                raise ImportError(
                    f"PIL/Pillow required for {ext.upper()} format. "
                    f"Image saved as PNG instead: {png_path}"
                )
            else:
                # Unknown extension - save as PNG
                self.save_png(path)

    @staticmethod
    def from_numpy(arr) -> SDImage:
        """
        Create SDImage from numpy array.

        Args:
            arr: numpy array of shape (H, W, C) or (H, W) with dtype uint8

        Returns:
            SDImage: New image object
        """
        if not HAS_NUMPY:
            raise ImportError("numpy is required for from_numpy()")

        arr = np.asarray(arr)
        # A float image in [0, 1] cast to uint8 became all 0s and 1s.
        if arr.dtype != np.uint8:
            if not np.issubdtype(arr.dtype, np.integer):
                raise TypeError(f"from_numpy needs integer pixels in [0, 255], got dtype {arr.dtype}; "
                                "for floats in [0, 1] pass (arr * 255).round().astype(np.uint8)")
            if arr.size and (arr.min() < 0 or arr.max() > 255):
                raise ValueError("from_numpy pixel values must be in [0, 255]")
        if arr.ndim not in (2, 3):
            raise ValueError(f"from_numpy needs shape (H, W) or (H, W, C), got {arr.shape}")
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        if arr.ndim == 2:
            arr = arr[:, :, np.newaxis]

        cdef SDImage img = SDImage()
        img._image.height = arr.shape[0]
        img._image.width = arr.shape[1]
        img._image.channel = arr.shape[2]

        cdef size_t h = arr.shape[0]
        cdef size_t w = arr.shape[1]
        cdef size_t c = arr.shape[2]
        if h > 0 and w > (<size_t>-1) // h:
            raise OverflowError(f"Image dimensions too large: {h} x {w} x {c}")
        if h * w > 0 and c > (<size_t>-1) // (h * w):
            raise OverflowError(f"Image dimensions too large: {h} x {w} x {c}")
        cdef size_t size = h * w * c
        img._image.data = <uint8_t*>malloc(size)
        if img._image.data == NULL:
            raise MemoryError("Failed to allocate image data")

        cdef uint8_t[:, :, :] arr_view = arr
        memcpy(img._image.data, &arr_view[0, 0, 0], size)
        img._owns_data = True
        return img

    @staticmethod
    def from_pil(pil_image) -> SDImage:
        """
        Create SDImage from PIL Image.

        Args:
            pil_image: PIL Image object

        Returns:
            SDImage: New image object
        """
        if not HAS_PIL:
            raise ImportError("PIL/Pillow is required for from_pil()")
        if not HAS_NUMPY:
            raise ImportError("numpy is required for from_pil()")

        # Convert to RGB if necessary
        if pil_image.mode not in ('RGB', 'RGBA', 'L'):
            pil_image = pil_image.convert('RGB')

        arr = np.array(pil_image)
        return SDImage.from_numpy(arr)

    @staticmethod
    def load_ppm(path: str) -> SDImage:
        """
        Load image from PPM (Portable Pixmap) file.

        Supports binary PPM (P6) format. No dependencies required.

        Args:
            path: Input file path

        Returns:
            SDImage: Loaded image
        """
        with open(path, 'rb') as f:
            # Read magic number
            magic = f.readline().strip()
            if magic != b'P6':
                raise ValueError(f"Unsupported PPM format: {magic}. Only P6 (binary RGB) supported.")

            # Skip comments
            line = f.readline()
            while line.startswith(b'#'):
                line = f.readline()

            # Read dimensions
            parts = line.strip().split()
            if len(parts) == 2:
                w, h = int(parts[0]), int(parts[1])
            else:
                # Dimensions might be on separate lines
                w = int(parts[0])
                h = int(f.readline().strip())

            # Read max value
            max_val = int(f.readline().strip())
            if max_val != 255:
                raise ValueError(f"Unsupported max value: {max_val}. Only 255 supported.")

            if w <= 0 or h <= 0:
                raise ValueError(f"Invalid PPM dimensions: {w}x{h}")

            # Read pixel data
            pixel_data = f.read(w * h * 3)
            if len(pixel_data) != w * h * 3:
                raise ValueError(
                    f"Truncated PPM: {w}x{h} needs {w * h * 3} bytes of pixel data, got {len(pixel_data)}"
                )

        # Create SDImage
        cdef SDImage img = SDImage()
        img._image.width = w
        img._image.height = h
        img._image.channel = 3

        cdef size_t size = w * h * 3
        img._image.data = <uint8_t*>malloc(size)
        if img._image.data == NULL:
            raise MemoryError("Failed to allocate image data")

        memcpy(img._image.data, <const char*>pixel_data, size)
        img._owns_data = True
        return img

    @staticmethod
    def load_bmp(path: str) -> SDImage:
        """
        Load image from BMP (Bitmap) file.

        Supports uncompressed 24-bit BMP. No dependencies required.

        Args:
            path: Input file path

        Returns:
            SDImage: Loaded image
        """
        import struct

        with open(path, 'rb') as f:
            # BMP file header
            sig = f.read(2)
            if sig != b'BM':
                raise ValueError(f"Not a BMP file: {sig}")

            file_size = struct.unpack('<I', f.read(4))[0]
            f.read(4)  # Reserved
            pixel_offset = struct.unpack('<I', f.read(4))[0]

            # DIB header
            header_size = struct.unpack('<I', f.read(4))[0]
            w = struct.unpack('<i', f.read(4))[0]
            h = struct.unpack('<i', f.read(4))[0]

            # Handle negative height (top-down bitmap)
            top_down = h < 0
            h = abs(h)

            planes = struct.unpack('<H', f.read(2))[0]
            bpp = struct.unpack('<H', f.read(2))[0]
            compression = struct.unpack('<I', f.read(4))[0]

            if bpp != 24:
                raise ValueError(f"Unsupported BMP bit depth: {bpp}. Only 24-bit supported.")
            if compression != 0:
                raise ValueError(f"Compressed BMP not supported.")

            # Seek to pixel data
            f.seek(pixel_offset)

            # Calculate row padding
            row_size = w * 3
            padding = (4 - (row_size % 4)) % 4
            padded_row_size = row_size + padding

            # Read pixel data
            pixel_data = bytearray(w * h * 3)

            for y in range(h):
                row_y = y if top_down else (h - 1 - y)
                row_data = f.read(padded_row_size)
                for x in range(w):
                    idx = (row_y * w + x) * 3
                    src_idx = x * 3
                    # Convert BGR to RGB
                    pixel_data[idx] = row_data[src_idx + 2]
                    pixel_data[idx + 1] = row_data[src_idx + 1]
                    pixel_data[idx + 2] = row_data[src_idx]

        # Create SDImage
        cdef SDImage img = SDImage()
        img._image.width = w
        img._image.height = h
        img._image.channel = 3

        cdef size_t size = w * h * 3
        img._image.data = <uint8_t*>malloc(size)
        if img._image.data == NULL:
            raise MemoryError("Failed to allocate image data")

        cdef bytes pixel_bytes = bytes(pixel_data)
        memcpy(img._image.data, <const char*>pixel_bytes, size)
        img._owns_data = True
        return img

    @staticmethod
    def load(path: str, channels: int = 0) -> SDImage:
        """
        Load image from file using stb_image.

        Supports PNG, JPEG, BMP, TGA, GIF, PSD, HDR, PIC, PNM formats.
        No external dependencies required.

        Args:
            path: Input file path
            channels: Desired number of channels (0=auto, 1=gray, 3=RGB, 4=RGBA)

        Returns:
            SDImage: Loaded image
        """
        # Use built-in PPM loader for PPM files (stb doesn't support PPM well)
        ext = path.lower().rsplit('.', 1)[-1] if '.' in path else ''
        if ext == 'ppm':
            return SDImage.load_ppm(path)

        cdef bytes path_bytes = path.encode('utf-8')
        cdef int w, h, c
        cdef unsigned char* data = stbi_load(path_bytes, &w, &h, &c, channels)

        if data == NULL:
            raise IOError(f"Failed to load image: {path}")

        # Use requested channels if specified, otherwise use file's channels
        cdef int actual_channels = channels if channels > 0 else c

        # Create SDImage and copy data
        cdef SDImage img = SDImage()
        img._image.width = w
        img._image.height = h
        img._image.channel = actual_channels

        cdef size_t sw = <size_t>w
        cdef size_t sh = <size_t>h
        cdef size_t sc = <size_t>actual_channels
        if sh > 0 and sw > (<size_t>-1) // sh:
            stbi_image_free(data)
            raise OverflowError(f"Image dimensions too large: {w} x {h} x {actual_channels}")
        if sw * sh > 0 and sc > (<size_t>-1) // (sw * sh):
            stbi_image_free(data)
            raise OverflowError(f"Image dimensions too large: {w} x {h} x {actual_channels}")
        cdef size_t size = sw * sh * sc
        img._image.data = <uint8_t*>malloc(size)
        if img._image.data == NULL:
            stbi_image_free(data)
            raise MemoryError("Failed to allocate image data")

        memcpy(img._image.data, data, size)
        stbi_image_free(data)
        img._owns_data = True
        return img

    @staticmethod
    cdef SDImage _from_c_image(sd_image_t c_image, bint owns_data=True):
        """Create SDImage from C struct (internal use)."""
        cdef SDImage img = SDImage()
        img._image = c_image
        img._owns_data = owns_data
        return img


cdef list _take_image_result(sd_image_generation_result_t* res):
    """Move each result image into an owning SDImage, then free the result.

    Pixels moved to an SDImage are NULLed in ``res`` so the upstream free skips
    them; on an exception it frees the rest.
    """
    images = []
    cdef int i
    try:
        for i in range(res.count):
            img = SDImage._from_c_image(res.items[i].image, owns_data=True)
            res.items[i].image.data = NULL
            (<SDImage>img)._generation_info = _opt_str(res.items[i].generation_info)
            images.append(img)
    finally:
        free_sd_image_generation_result(res)
    return images


cdef list _take_video_result(sd_video_generation_result_t* res):
    """Move each frame into an owning SDImage, then free the result (audio included)."""
    frames = []
    cdef int i
    try:
        for i in range(res.frame_count):
            img = SDImage._from_c_image(res.frames[i], owns_data=True)
            res.frames[i].data = NULL
            frames.append(img)
    finally:
        free_sd_video_generation_result(res)
    return frames


# =============================================================================
# SDContextParams class
# =============================================================================

cdef class SDContextParams:
    """
    Parameters for creating an SDContext.

    Wraps sd_ctx_params_t with Python-friendly property access.
    """
    cdef sd_ctx_params_t _params

    # Store bytes objects to keep strings alive
    cdef bytes _model_path_bytes
    cdef bytes _clip_l_path_bytes
    cdef bytes _clip_g_path_bytes
    cdef bytes _clip_vision_path_bytes
    cdef bytes _t5xxl_path_bytes
    cdef bytes _llm_path_bytes
    cdef bytes _llm_vision_path_bytes
    cdef bytes _diffusion_model_path_bytes
    cdef bytes _high_noise_diffusion_model_path_bytes
    cdef bytes _uncond_diffusion_model_path_bytes
    cdef bytes _vae_path_bytes
    cdef bytes _taesd_path_bytes
    cdef bytes _control_net_path_bytes
    cdef bytes _ip_adapter_path_bytes
    cdef bytes _motion_module_path_bytes
    cdef bytes _photo_maker_path_bytes
    cdef bytes _pulid_weights_path_bytes
    cdef bytes _tensor_type_rules_bytes
    cdef bytes _max_vram_bytes
    cdef bytes _rpc_servers_bytes
    cdef bytes _split_mode_bytes
    cdef bytes _model_args_bytes
    cdef bytes _backend_bytes
    cdef bytes _params_backend_bytes
    cdef bytes _tokenizer_bytes

    def __cinit__(self):
        sd_ctx_params_init(&self._params)

    def __init__(self,
                 model_path: Optional[str] = None,
                 vae_path: Optional[str] = None,
                 clip_l_path: Optional[str] = None,
                 clip_g_path: Optional[str] = None,
                 t5xxl_path: Optional[str] = None,
                 diffusion_model_path: Optional[str] = None,
                 n_threads: int = -1,
                 wtype: SDType = SDType.COUNT):
        """
        Initialize context parameters.

        Args:
            model_path: Path to main model file (.safetensors, .ckpt, .gguf)
            vae_path: Path to VAE model file (optional)
            clip_l_path: Path to CLIP-L model (for SDXL/SD3)
            clip_g_path: Path to CLIP-G model (for SDXL/SD3)
            t5xxl_path: Path to T5-XXL model (for SD3/FLUX)
            diffusion_model_path: Path to diffusion model (for split models)
            n_threads: Number of threads (-1 for auto)
            wtype: Weight type for computation
        """
        if model_path:
            self.model_path = model_path
        if vae_path:
            self.vae_path = vae_path
        if clip_l_path:
            self.clip_l_path = clip_l_path
        if clip_g_path:
            self.clip_g_path = clip_g_path
        if t5xxl_path:
            self.t5xxl_path = t5xxl_path
        if diffusion_model_path:
            self.diffusion_model_path = diffusion_model_path
        if n_threads > 0:
            self.n_threads = n_threads
        self.wtype = wtype

    # --- Model paths ---

    @property
    def model_path(self) -> Optional[str]:
        """Path to main model file."""
        if self._params.model_path:
            return self._params.model_path.decode('utf-8')
        return None

    @model_path.setter
    def model_path(self, value: Optional[str]):
        if value:
            self._model_path_bytes = value.encode('utf-8')
            self._params.model_path = self._model_path_bytes
        else:
            self._params.model_path = NULL

    @property
    def vae_path(self) -> Optional[str]:
        """Path to VAE model file."""
        if self._params.vae_path:
            return self._params.vae_path.decode('utf-8')
        return None

    @vae_path.setter
    def vae_path(self, value: Optional[str]):
        if value:
            self._vae_path_bytes = value.encode('utf-8')
            self._params.vae_path = self._vae_path_bytes
        else:
            self._params.vae_path = NULL

    @property
    def clip_l_path(self) -> Optional[str]:
        """Path to CLIP-L model."""
        if self._params.clip_l_path:
            return self._params.clip_l_path.decode('utf-8')
        return None

    @clip_l_path.setter
    def clip_l_path(self, value: Optional[str]):
        if value:
            self._clip_l_path_bytes = value.encode('utf-8')
            self._params.clip_l_path = self._clip_l_path_bytes
        else:
            self._params.clip_l_path = NULL

    @property
    def clip_g_path(self) -> Optional[str]:
        """Path to CLIP-G model."""
        if self._params.clip_g_path:
            return self._params.clip_g_path.decode('utf-8')
        return None

    @clip_g_path.setter
    def clip_g_path(self, value: Optional[str]):
        if value:
            self._clip_g_path_bytes = value.encode('utf-8')
            self._params.clip_g_path = self._clip_g_path_bytes
        else:
            self._params.clip_g_path = NULL

    @property
    def t5xxl_path(self) -> Optional[str]:
        """Path to T5-XXL model."""
        if self._params.t5xxl_path:
            return self._params.t5xxl_path.decode('utf-8')
        return None

    @t5xxl_path.setter
    def t5xxl_path(self, value: Optional[str]):
        if value:
            self._t5xxl_path_bytes = value.encode('utf-8')
            self._params.t5xxl_path = self._t5xxl_path_bytes
        else:
            self._params.t5xxl_path = NULL

    @property
    def diffusion_model_path(self) -> Optional[str]:
        """Path to diffusion model."""
        if self._params.diffusion_model_path:
            return self._params.diffusion_model_path.decode('utf-8')
        return None

    @diffusion_model_path.setter
    def diffusion_model_path(self, value: Optional[str]):
        if value:
            self._diffusion_model_path_bytes = value.encode('utf-8')
            self._params.diffusion_model_path = self._diffusion_model_path_bytes
        else:
            self._params.diffusion_model_path = NULL

    # --- Numeric/enum parameters ---

    @property
    def n_threads(self) -> int:
        """Number of threads."""
        return self._params.n_threads

    @n_threads.setter
    def n_threads(self, value: int):
        self._params.n_threads = value

    @property
    def wtype(self) -> SDType:
        """Weight type."""
        return SDType(self._params.wtype)

    @wtype.setter
    def wtype(self, value: SDType):
        self._params.wtype = <sd_type_t>value

    @property
    def rng_type(self) -> RngType:
        """RNG type."""
        return RngType(self._params.rng_type)

    @rng_type.setter
    def rng_type(self, value: RngType):
        self._params.rng_type = <rng_type_t>value

    @property
    def flash_attn(self) -> bool:
        """Use flash attention."""
        return self._params.flash_attn

    @flash_attn.setter
    def flash_attn(self, value: bool):
        self._params.flash_attn = value

    @property
    def diffusion_flash_attn(self) -> bool:
        """Use flash attention in diffusion model."""
        return self._params.diffusion_flash_attn

    @diffusion_flash_attn.setter
    def diffusion_flash_attn(self, value: bool):
        self._params.diffusion_flash_attn = value

    @property
    def enable_mmap(self) -> bool:
        """Enable memory-mapped file loading."""
        return self._params.enable_mmap

    @enable_mmap.setter
    def enable_mmap(self, value: bool):
        self._params.enable_mmap = value

    # --- Additional model paths ---

    @property
    def clip_vision_path(self) -> Optional[str]:
        """Path to CLIP vision model."""
        if self._params.clip_vision_path:
            return self._params.clip_vision_path.decode('utf-8')
        return None

    @clip_vision_path.setter
    def clip_vision_path(self, value: Optional[str]):
        if value:
            self._clip_vision_path_bytes = value.encode('utf-8')
            self._params.clip_vision_path = self._clip_vision_path_bytes
        else:
            self._params.clip_vision_path = NULL

    @property
    def llm_path(self) -> Optional[str]:
        """Path to LLM text encoder (e.g., Qwen2VL for FLUX2)."""
        if self._params.llm_path:
            return self._params.llm_path.decode('utf-8')
        return None

    @llm_path.setter
    def llm_path(self, value: Optional[str]):
        if value:
            self._llm_path_bytes = value.encode('utf-8')
            self._params.llm_path = self._llm_path_bytes
        else:
            self._params.llm_path = NULL

    @property
    def llm_vision_path(self) -> Optional[str]:
        """Path to LLM vision encoder."""
        if self._params.llm_vision_path:
            return self._params.llm_vision_path.decode('utf-8')
        return None

    @llm_vision_path.setter
    def llm_vision_path(self, value: Optional[str]):
        if value:
            self._llm_vision_path_bytes = value.encode('utf-8')
            self._params.llm_vision_path = self._llm_vision_path_bytes
        else:
            self._params.llm_vision_path = NULL

    @property
    def high_noise_diffusion_model_path(self) -> Optional[str]:
        """Path to high-noise diffusion model (for Wan2.2 MoE)."""
        if self._params.high_noise_diffusion_model_path:
            return self._params.high_noise_diffusion_model_path.decode('utf-8')
        return None

    @high_noise_diffusion_model_path.setter
    def high_noise_diffusion_model_path(self, value: Optional[str]):
        if value:
            self._high_noise_diffusion_model_path_bytes = value.encode('utf-8')
            self._params.high_noise_diffusion_model_path = self._high_noise_diffusion_model_path_bytes
        else:
            self._params.high_noise_diffusion_model_path = NULL

    @property
    def uncond_diffusion_model_path(self) -> Optional[str]:
        """Path to unconditional diffusion model."""
        if self._params.uncond_diffusion_model_path:
            return self._params.uncond_diffusion_model_path.decode('utf-8')
        return None

    @uncond_diffusion_model_path.setter
    def uncond_diffusion_model_path(self, value: Optional[str]):
        if value:
            self._uncond_diffusion_model_path_bytes = value.encode('utf-8')
            self._params.uncond_diffusion_model_path = self._uncond_diffusion_model_path_bytes
        else:
            self._params.uncond_diffusion_model_path = NULL

    @property
    def taesd_path(self) -> Optional[str]:
        """Path to TAESD model for fast preview decoding."""
        if self._params.taesd_path:
            return self._params.taesd_path.decode('utf-8')
        return None

    @taesd_path.setter
    def taesd_path(self, value: Optional[str]):
        if value:
            self._taesd_path_bytes = value.encode('utf-8')
            self._params.taesd_path = self._taesd_path_bytes
        else:
            self._params.taesd_path = NULL

    @property
    def control_net_path(self) -> Optional[str]:
        """Path to ControlNet model."""
        if self._params.control_net_path:
            return self._params.control_net_path.decode('utf-8')
        return None

    @control_net_path.setter
    def control_net_path(self, value: Optional[str]):
        if value:
            self._control_net_path_bytes = value.encode('utf-8')
            self._params.control_net_path = self._control_net_path_bytes
        else:
            self._params.control_net_path = NULL

    @property
    def ip_adapter_path(self) -> Optional[str]:
        """Path to IP-Adapter model."""
        if self._params.ip_adapter_path:
            return self._params.ip_adapter_path.decode('utf-8')
        return None

    @ip_adapter_path.setter
    def ip_adapter_path(self, value: Optional[str]):
        if value:
            self._ip_adapter_path_bytes = value.encode('utf-8')
            self._params.ip_adapter_path = self._ip_adapter_path_bytes
        else:
            self._params.ip_adapter_path = NULL

    @property
    def motion_module_path(self) -> Optional[str]:
        """Path to motion module model."""
        if self._params.motion_module_path:
            return self._params.motion_module_path.decode('utf-8')
        return None

    @motion_module_path.setter
    def motion_module_path(self, value: Optional[str]):
        if value:
            self._motion_module_path_bytes = value.encode('utf-8')
            self._params.motion_module_path = self._motion_module_path_bytes
        else:
            self._params.motion_module_path = NULL

    @property
    def photo_maker_path(self) -> Optional[str]:
        """Path to PhotoMaker model."""
        if self._params.photo_maker_path:
            return self._params.photo_maker_path.decode('utf-8')
        return None

    @photo_maker_path.setter
    def photo_maker_path(self, value: Optional[str]):
        if value:
            self._photo_maker_path_bytes = value.encode('utf-8')
            self._params.photo_maker_path = self._photo_maker_path_bytes
        else:
            self._params.photo_maker_path = NULL

    @property
    def tensor_type_rules(self) -> Optional[str]:
        """Tensor type rules for mixed precision (e.g., '^vae\\.=f16,model\\.=q8_0')."""
        if self._params.tensor_type_rules:
            return self._params.tensor_type_rules.decode('utf-8')
        return None

    @tensor_type_rules.setter
    def tensor_type_rules(self, value: Optional[str]):
        if value:
            self._tensor_type_rules_bytes = value.encode('utf-8')
            self._params.tensor_type_rules = self._tensor_type_rules_bytes
        else:
            self._params.tensor_type_rules = NULL

    # --- Additional boolean/enum parameters ---

    @property
    def sampler_rng_type(self) -> RngType:
        """RNG type for the sampler; RngType.COUNT (the default) uses rng_type."""
        return RngType(self._params.sampler_rng_type)

    @sampler_rng_type.setter
    def sampler_rng_type(self, value: RngType):
        self._params.sampler_rng_type = <rng_type_t>value

    @property
    def prediction(self) -> Prediction:
        """Prediction type override."""
        return Prediction(self._params.prediction)

    @prediction.setter
    def prediction(self, value: Prediction):
        self._params.prediction = <prediction_t>value

    @property
    def lora_apply_mode(self) -> LoraApplyMode:
        """LoRA application mode."""
        return LoraApplyMode(self._params.lora_apply_mode)

    @lora_apply_mode.setter
    def lora_apply_mode(self, value: LoraApplyMode):
        self._params.lora_apply_mode = <lora_apply_mode_t>value

    @property
    def tae_preview_only(self) -> bool:
        """Use TAESD only for preview, not final decode."""
        return self._params.tae_preview_only

    @tae_preview_only.setter
    def tae_preview_only(self, value: bool):
        self._params.tae_preview_only = value

    @property
    def diffusion_conv_direct(self) -> bool:
        """Use direct convolution in diffusion model."""
        return self._params.diffusion_conv_direct

    @diffusion_conv_direct.setter
    def diffusion_conv_direct(self, value: bool):
        self._params.diffusion_conv_direct = value

    @property
    def vae_conv_direct(self) -> bool:
        """Use direct convolution in VAE."""
        return self._params.vae_conv_direct

    @vae_conv_direct.setter
    def vae_conv_direct(self, value: bool):
        self._params.vae_conv_direct = value

    @property
    def force_sdxl_vae_conv_scale(self) -> bool:
        """Force conv scale on SDXL VAE."""
        return self._params.force_sdxl_vae_conv_scale

    @force_sdxl_vae_conv_scale.setter
    def force_sdxl_vae_conv_scale(self, value: bool):
        self._params.force_sdxl_vae_conv_scale = value

    @property
    def auto_fit(self) -> bool:
        """Place modules on the GPU, RAM, another GPU, or disk by available
        memory. Default True. A non-empty `params_backend` disables it."""
        return self._params.auto_fit

    @auto_fit.setter
    def auto_fit(self, value: bool):
        self._params.auto_fit = value

    @property
    def model_args(self) -> Optional[str]:
        """Extra model args as a comma-separated key=value list (e.g.
        "chroma_use_dit_mask=0,chroma_t5_mask_pad=10,qwen_image_zero_cond_t=1").
        Consumed by the diffusion-model loader; keys accepted depend on the
        architecture (Chroma/Flux, Qwen-Image). None when unset."""
        if self._params.model_args:
            return self._params.model_args.decode('utf-8')
        return None

    @model_args.setter
    def model_args(self, value: Optional[str]):
        if value:
            self._model_args_bytes = value.encode('utf-8')
            self._params.model_args = self._model_args_bytes
        else:
            self._params.model_args = NULL

    @property
    def max_vram(self) -> Optional[str]:
        """Per-device GiB budget for weights and compute buffers. "N" caps at
        N GiB, "-N" leaves N GiB free, "0" or None uses live free VRAM.
        Per-device form: "cuda0=6,vulkan0=4". To force monolithic graphs, set
        `disable_segmented_compute`."""
        if self._params.max_vram:
            return self._params.max_vram.decode('utf-8')
        return None

    @max_vram.setter
    def max_vram(self, value):
        if value is None:
            self._max_vram_bytes = None
            self._params.max_vram = NULL
            return
        # Accept numeric values for backwards compatibility (e.g. -1, 4.0).
        if not isinstance(value, str):
            value = str(value)
        self._max_vram_bytes = value.encode('utf-8')
        self._params.max_vram = self._max_vram_bytes

    @property
    def vae_format(self) -> VaeFormat:
        """VAE format (AUTO = auto-detect from the model)."""
        return VaeFormat(<int>self._params.vae_format)

    @vae_format.setter
    def vae_format(self, value):
        cdef int iv = int(value)
        self._params.vae_format = <sd_vae_format_t>iv

    @property
    def disable_prefetch(self) -> bool:
        """Disable asynchronous prefetch of the next segment's weights."""
        return self._params.disable_prefetch

    @disable_prefetch.setter
    def disable_prefetch(self, value: bool):
        self._params.disable_prefetch = value

    @property
    def disable_segmented_compute(self) -> bool:
        """Force monolithic graph execution, even when graph cutting would fit
        memory better."""
        return self._params.disable_segmented_compute

    @disable_segmented_compute.setter
    def disable_segmented_compute(self, value: bool):
        self._params.disable_segmented_compute = value

    @property
    def batched_cfg(self) -> bool:
        """Run the conditional and unconditional CFG branches in one batched
        UNet forward when supported (default True).

        No effect on Metal: upstream disables batching there (sd.cpp #2149).
        """
        return self._params.batched_cfg

    @batched_cfg.setter
    def batched_cfg(self, value: bool):
        self._params.batched_cfg = value

    @property
    def conditioning_cache_size(self) -> int:
        """Maximum cached conditioning entries per context; 0 disables (default 4)."""
        return self._params.conditioning_cache_size

    @conditioning_cache_size.setter
    def conditioning_cache_size(self, int value):
        if value < 0:
            raise ValueError(f"conditioning_cache_size must be >= 0, got {value}")
        self._params.conditioning_cache_size = value

    @property
    def linear_scale(self) -> float:
        """Linear input scaling override (0 = model default)."""
        return self._params.linear_scale

    @linear_scale.setter
    def linear_scale(self, value: float):
        self._params.linear_scale = value

    @property
    def attn_scale(self) -> float:
        """Flash-attention K/V scaling override (0 = model default)."""
        return self._params.attn_scale

    @attn_scale.setter
    def attn_scale(self, value: float):
        self._params.attn_scale = value

    @property
    def tokenizer(self) -> Optional[str]:
        """tokenizer.json path, or "main=FILE,clip-l=FILE,clip-g=FILE"
        assignments. Required for PiD and Lens models. None when unset."""
        if self._params.tokenizer:
            return self._params.tokenizer.decode('utf-8')
        return None

    @tokenizer.setter
    def tokenizer(self, value: Optional[str]):
        if value:
            self._tokenizer_bytes = value.encode('utf-8')
            self._params.tokenizer = self._tokenizer_bytes
        else:
            self._params.tokenizer = NULL

    @property
    def eager_load(self) -> bool:
        """Load all params into the params backend at model-load time instead
        of lazily on first use."""
        return self._params.eager_load

    @eager_load.setter
    def eager_load(self, value: bool):
        self._params.eager_load = value

    @property
    def pulid_weights_path(self) -> Optional[str]:
        """Path to PuLID weights."""
        if self._params.pulid_weights_path:
            return self._params.pulid_weights_path.decode('utf-8')
        return None

    @pulid_weights_path.setter
    def pulid_weights_path(self, value: Optional[str]):
        if value:
            self._pulid_weights_path_bytes = value.encode('utf-8')
            self._params.pulid_weights_path = self._pulid_weights_path_bytes
        else:
            self._params.pulid_weights_path = NULL

    @property
    def rpc_servers(self) -> Optional[str]:
        """Comma-separated list of RPC server endpoints."""
        if self._params.rpc_servers:
            return self._params.rpc_servers.decode('utf-8')
        return None

    @rpc_servers.setter
    def rpc_servers(self, value: Optional[str]):
        if value:
            self._rpc_servers_bytes = value.encode('utf-8')
            self._params.rpc_servers = self._rpc_servers_bytes
        else:
            self._params.rpc_servers = NULL

    @property
    def backend(self) -> Optional[str]:
        """Compute-backend assignment spec. A bare device list applies to every
        module (e.g. "cuda0", "cuda0,cuda1"), or per-module assignments
        separated by commas, e.g. "diffusion=cuda0,te=cpu,vae=cpu". Module keys
        are 'diffusion' (aliases: model/unet/dit), 'te' (aliases:
        clip/text/conditioner/llm/t5) and 'vae' (aliases: firststage/tae).
        None (the default) lets stable-diffusion.cpp pick. See also
        `params_backend`, which places the *weights* rather than the compute."""
        if self._params.backend:
            return self._params.backend.decode('utf-8')
        return None

    @backend.setter
    def backend(self, value: Optional[str]):
        if value:
            self._backend_bytes = value.encode('utf-8')
            self._params.backend = self._backend_bytes
        else:
            self._params.backend = NULL

    @property
    def params_backend(self) -> Optional[str]:
        """Weight-residency assignment spec, same syntax as `backend` plus the
        'cpu' and 'disk' targets, e.g. "te=cpu,vae=cpu" keeps the text encoder
        and VAE weights in system RAM while they still compute on the GPU.
        This is the upstream replacement for the removed `keep_clip_on_cpu` /
        `keep_vae_on_cpu` / `offload_params_to_cpu` flags, and unlike `max_vram`
        it is a fixed placement rather than a budget. Setting it disables
        `auto_fit`. None when unset."""
        if self._params.params_backend:
            return self._params.params_backend.decode('utf-8')
        return None

    @params_backend.setter
    def params_backend(self, value: Optional[str]):
        if value:
            self._params_backend_bytes = value.encode('utf-8')
            self._params.params_backend = self._params_backend_bytes
        else:
            self._params.params_backend = NULL

    @property
    def split_mode(self) -> Optional[str]:
        """Weight distribution for multi-device modules: 'layer' (default) or
        'row', or per-module assignments e.g. 'diffusion=row'."""
        if self._params.split_mode:
            return self._params.split_mode.decode('utf-8')
        return None

    @split_mode.setter
    def split_mode(self, value: Optional[str]):
        if value:
            self._split_mode_bytes = value.encode('utf-8')
            self._params.split_mode = self._split_mode_bytes
        else:
            self._params.split_mode = NULL

    def __str__(self) -> str:
        """Get string representation of parameters."""
        cdef char* s = sd_ctx_params_to_str(&self._params)
        if s:
            result = s.decode('utf-8')
            free(s)
            return result
        return "SDContextParams()"


# =============================================================================
# SDSampleParams class
# =============================================================================

cdef class SDSampleParams:
    """
    Sampling parameters for image generation.
    """
    cdef sd_sample_params_t _params
    cdef int* _slg_layers
    cdef float* _custom_sigmas

    def __cinit__(self):
        sd_sample_params_init(&self._params)
        self._slg_layers = NULL
        self._custom_sigmas = NULL

    def __dealloc__(self):
        if self._slg_layers != NULL:
            free(self._slg_layers)
        if self._custom_sigmas != NULL:
            free(self._custom_sigmas)

    def __init__(self,
                 sample_method: SampleMethod = SampleMethod.COUNT,
                 scheduler: Scheduler = Scheduler.COUNT,
                 sample_steps: int = 20,
                 cfg_scale: float = 7.0,
                 eta: float = float('inf')):
        """
        Initialize sampling parameters.

        Args:
            sample_method: Sampling method (COUNT = auto-detect from model)
            scheduler: Noise scheduler (COUNT = auto-detect from model)
            sample_steps: Number of diffusion steps
            cfg_scale: Classifier-free guidance scale
            eta: Eta parameter for some samplers (inf = auto-resolve per method)
        """
        self.sample_method = sample_method
        self.scheduler = scheduler
        self.sample_steps = sample_steps
        self.cfg_scale = cfg_scale
        self.eta = eta

    @property
    def sample_method(self) -> SampleMethod:
        """Sampling method."""
        return SampleMethod(self._params.sample_method)

    @sample_method.setter
    def sample_method(self, value: SampleMethod):
        self._params.sample_method = <sample_method_t>value

    @property
    def scheduler(self) -> Scheduler:
        """Noise scheduler."""
        return Scheduler(self._params.scheduler)

    @scheduler.setter
    def scheduler(self, value: Scheduler):
        self._params.scheduler = <scheduler_t>value

    @property
    def sample_steps(self) -> int:
        """Number of sampling steps."""
        return self._params.sample_steps

    @sample_steps.setter
    def sample_steps(self, value: int):
        self._params.sample_steps = value

    @property
    def cfg_scale(self) -> float:
        """Classifier-free guidance scale."""
        return self._params.guidance.txt_cfg

    @cfg_scale.setter
    def cfg_scale(self, value: float):
        self._params.guidance.txt_cfg = value

    @property
    def eta(self) -> float:
        """Eta parameter."""
        return self._params.eta

    @eta.setter
    def eta(self, value: float):
        self._params.eta = value

    @property
    def shifted_timestep(self) -> int:
        """Shifted timestep for NitroFusion models."""
        return self._params.shifted_timestep

    @shifted_timestep.setter
    def shifted_timestep(self, value: int):
        self._params.shifted_timestep = value

    @property
    def flow_shift(self) -> float:
        """Flow shift value for SD3.x/Wan models."""
        return self._params.flow_shift

    @flow_shift.setter
    def flow_shift(self, value: float):
        self._params.flow_shift = value

    # --- Guidance parameters ---

    @property
    def img_cfg_scale(self) -> float:
        """Image guidance scale for inpaint/instruct-pix2pix models."""
        return self._params.guidance.img_cfg

    @img_cfg_scale.setter
    def img_cfg_scale(self, value: float):
        self._params.guidance.img_cfg = value

    @property
    def distilled_guidance(self) -> float:
        """Distilled guidance scale for models with guidance input (e.g., FLUX)."""
        return self._params.guidance.distilled_guidance

    @distilled_guidance.setter
    def distilled_guidance(self, value: float):
        self._params.guidance.distilled_guidance = value

    # --- Skip Layer Guidance (SLG) parameters ---

    @property
    def slg_scale(self) -> float:
        """Skip layer guidance scale (for DiT models, 0 = disabled)."""
        return self._params.guidance.slg.scale

    @slg_scale.setter
    def slg_scale(self, value: float):
        self._params.guidance.slg.scale = value

    @property
    def slg_layer_start(self) -> float:
        """SLG enabling point (0.0-1.0)."""
        return self._params.guidance.slg.layer_start

    @slg_layer_start.setter
    def slg_layer_start(self, value: float):
        self._params.guidance.slg.layer_start = value

    @property
    def slg_layer_end(self) -> float:
        """SLG disabling point (0.0-1.0)."""
        return self._params.guidance.slg.layer_end

    @slg_layer_end.setter
    def slg_layer_end(self, value: float):
        self._params.guidance.slg.layer_end = value

    @property
    def slg_layers(self) -> list:
        """Layer indices for skip-layer guidance."""
        result = []
        if self._params.guidance.slg.layers != NULL:
            for i in range(self._params.guidance.slg.layer_count):
                result.append(self._params.guidance.slg.layers[i])
        return result

    @slg_layers.setter
    def slg_layers(self, values: list):
        # Convert before freeing the old buffer: a bad element must leave it in place.
        cdef list ints = [int(v) for v in (values or [])]
        cdef int* buf = NULL
        if ints:
            buf = <int*>malloc(len(ints) * sizeof(int))
            if buf == NULL:
                raise MemoryError("Failed to allocate slg_layers")
            for i in range(len(ints)):
                buf[i] = <int>ints[i]
        free(self._slg_layers)
        self._slg_layers = buf
        self._params.guidance.slg.layers = buf
        self._params.guidance.slg.layer_count = len(ints)

    @property
    def custom_sigmas(self) -> list:
        """Custom noise schedule sigma values."""
        result = []
        if self._params.custom_sigmas != NULL:
            for i in range(self._params.custom_sigmas_count):
                result.append(self._params.custom_sigmas[i])
        return result

    @custom_sigmas.setter
    def custom_sigmas(self, values: list):
        cdef list floats = [float(v) for v in (values or [])]
        cdef float* buf = NULL
        if floats:
            buf = <float*>malloc(len(floats) * sizeof(float))
            if buf == NULL:
                raise MemoryError("Failed to allocate custom_sigmas")
            for i in range(len(floats)):
                buf[i] = <float>floats[i]
        free(self._custom_sigmas)
        self._custom_sigmas = buf
        self._params.custom_sigmas = buf
        self._params.custom_sigmas_count = len(floats)

    def __str__(self) -> str:
        """Get string representation."""
        cdef char* s = sd_sample_params_to_str(&self._params)
        if s:
            result = s.decode('utf-8')
            free(s)
            return result
        return "SDSampleParams()"


# =============================================================================
# SDImageGenParams class
# =============================================================================

cdef SDImage _promote_gray(SDImage image):
    """Gray to RGB, gray+alpha to RGBA, as sd-cli loads inputs.

    stable-diffusion.cpp GGML_ABORTs on a 1- or 2-channel init/ref image.
    """
    cdef uint32_t c = image._image.channel
    if image._image.data == NULL or (c != 1 and c != 2):
        return image
    cdef uint32_t oc = 3 if c == 1 else 4
    cdef size_t n = <size_t>image._image.width * image._image.height
    cdef SDImage out = SDImage()
    out._image.data = <uint8_t*>malloc(n * oc)
    if out._image.data == NULL:
        raise MemoryError("Failed to allocate image data")
    out._owns_data = True
    out._image.width = image._image.width
    out._image.height = image._image.height
    out._image.channel = oc
    cdef const uint8_t* src = image._image.data
    cdef uint8_t* dst = out._image.data
    cdef size_t i
    for i in range(n):
        dst[i * oc] = src[i * c]
        dst[i * oc + 1] = src[i * c]
        dst[i * oc + 2] = src[i * c]
        if c == 2:
            dst[i * oc + 3] = src[i * c + 1]
    return out


cdef list _sd_image_list(images):
    """Copy ``images`` into a new list, raising TypeError on a non-SDImage element."""
    if images is None:
        return []
    cdef list out = list(images)
    for i, img in enumerate(out):
        if not isinstance(img, SDImage):
            raise TypeError(f"images[{i}] is {type(img).__name__}, expected SDImage")
        out[i] = _promote_gray(img)
    return out


cdef sd_image_t* _sd_image_buf(list imgs) except? NULL:
    """malloc an sd_image_t array viewing ``imgs``; NULL for an empty list."""
    cdef Py_ssize_t n = len(imgs)
    if n == 0:
        return NULL
    cdef sd_image_t* buf = <sd_image_t*>malloc(n * sizeof(sd_image_t))
    if buf == NULL:
        raise MemoryError("Failed to allocate image array")
    for i in range(n):
        buf[i] = (<SDImage>imgs[i])._image
    return buf


cdef class SDImageGenParams:
    """
    Parameters for image generation.
    """
    cdef sd_img_gen_params_t _params
    cdef bytes _prompt_bytes
    cdef bytes _negative_prompt_bytes
    cdef bytes _pm_id_embed_path_bytes
    cdef bytes _pulid_id_embedding_path_bytes
    cdef bytes _scm_mask_bytes
    cdef bytes _hires_model_path_bytes
    cdef SDSampleParams _sample_params
    cdef SDImage _init_image
    cdef SDImage _mask_image
    cdef SDImage _control_image
    cdef SDImage _ip_adapter_image
    cdef bytes _ref_image_args_bytes
    cdef list _ref_images  # keep SDImage refs alive
    cdef sd_image_t* _ref_images_buf
    cdef list _lora_paths_bytes  # keep bytes refs alive for lora paths
    cdef sd_lora_t* _loras_buf
    cdef list _pm_id_images  # keep SDImage refs alive for photo maker
    cdef sd_image_t* _pm_id_images_buf

    def __cinit__(self):
        sd_img_gen_params_init(&self._params)
        self._sample_params = SDSampleParams()
        self._ref_images = None
        self._ref_images_buf = NULL
        self._lora_paths_bytes = None
        self._loras_buf = NULL
        self._pm_id_images = None
        self._pm_id_images_buf = NULL
        self._pm_id_embed_path_bytes = None
        self._pulid_id_embedding_path_bytes = None
        self._ref_image_args_bytes = None
        self._scm_mask_bytes = None
        self._hires_model_path_bytes = None

    def __dealloc__(self):
        if self._ref_images_buf != NULL:
            free(self._ref_images_buf)
        if self._loras_buf != NULL:
            free(self._loras_buf)
        if self._pm_id_images_buf != NULL:
            free(self._pm_id_images_buf)

    def __init__(self,
                 prompt: str = "",
                 negative_prompt: str = "",
                 width: int = 512,
                 height: int = 512,
                 seed: int = -1,
                 batch_count: int = 1,
                 sample_steps: int = 20,
                 cfg_scale: float = 7.0,
                 sample_method: SampleMethod = SampleMethod.COUNT,
                 scheduler: Scheduler = Scheduler.COUNT,
                 strength: float = 0.75,
                 clip_skip: int = -1):
        """
        Initialize image generation parameters.

        Args:
            prompt: Text prompt for generation
            negative_prompt: Negative prompt
            width: Output image width
            height: Output image height
            seed: Random seed (-1 for random)
            batch_count: Number of images to generate
            sample_steps: Number of diffusion steps
            cfg_scale: Classifier-free guidance scale
            sample_method: Sampling method (COUNT = auto-detect from model)
            scheduler: Noise scheduler (COUNT = auto-detect from model)
            strength: Strength for img2img (0.0-1.0)
            clip_skip: Number of CLIP layers to skip
        """
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.width = width
        self.height = height
        self.seed = seed
        self.batch_count = batch_count
        self.strength = strength
        self.clip_skip = clip_skip

        # Set sample params
        self._sample_params.sample_steps = sample_steps
        self._sample_params.cfg_scale = cfg_scale
        self._sample_params.sample_method = sample_method
        self._sample_params.scheduler = scheduler
        self._params.sample_params = self._sample_params._params

    @property
    def prompt(self) -> str:
        """Text prompt."""
        if self._params.prompt:
            return self._params.prompt.decode('utf-8')
        return ""

    @prompt.setter
    def prompt(self, value: str):
        self._prompt_bytes = value.encode('utf-8')
        self._params.prompt = self._prompt_bytes

    @property
    def negative_prompt(self) -> str:
        """Negative prompt."""
        if self._params.negative_prompt:
            return self._params.negative_prompt.decode('utf-8')
        return ""

    @negative_prompt.setter
    def negative_prompt(self, value: str):
        self._negative_prompt_bytes = value.encode('utf-8')
        self._params.negative_prompt = self._negative_prompt_bytes

    @property
    def width(self) -> int:
        """Output width."""
        return self._params.width

    @width.setter
    def width(self, value: int):
        self._params.width = value

    @property
    def height(self) -> int:
        """Output height."""
        return self._params.height

    @height.setter
    def height(self, value: int):
        self._params.height = value

    @property
    def seed(self) -> int:
        """Random seed."""
        return self._params.seed

    @seed.setter
    def seed(self, value: int):
        self._params.seed = value

    @property
    def batch_count(self) -> int:
        """Number of images to generate."""
        return self._params.batch_count

    @batch_count.setter
    def batch_count(self, value: int):
        self._params.batch_count = value

    @property
    def strength(self) -> float:
        """Img2img strength."""
        return self._params.strength

    @strength.setter
    def strength(self, value: float):
        self._params.strength = value

    @property
    def clip_skip(self) -> int:
        """CLIP skip layers."""
        return self._params.clip_skip

    @clip_skip.setter
    def clip_skip(self, value: int):
        self._params.clip_skip = value

    @property
    def qwen_image_layers(self) -> int:
        """Number of Qwen-Image transformer layers to run (0 = model default)."""
        return self._params.qwen_image_layers

    @qwen_image_layers.setter
    def qwen_image_layers(self, value: int):
        self._params.qwen_image_layers = value

    @property
    def circular_x(self) -> bool:
        """Enable circular padding in X dimension (tileable generation)."""
        return self._params.circular_x

    @circular_x.setter
    def circular_x(self, value: bool):
        self._params.circular_x = value

    @property
    def circular_y(self) -> bool:
        """Enable circular padding in Y dimension (tileable generation)."""
        return self._params.circular_y

    @circular_y.setter
    def circular_y(self, value: bool):
        self._params.circular_y = value

    @property
    def sample_params(self) -> SDSampleParams:
        """Sampling parameters."""
        return self._sample_params

    @sample_params.setter
    def sample_params(self, value: SDSampleParams):
        self._sample_params = value
        self._params.sample_params = value._params

    def set_init_image(self, image: SDImage):
        """Set the initial image for img2img. A gray image is expanded to RGB."""
        image = _promote_gray(image)
        self._init_image = image
        self._params.init_image = image._image

    def set_mask_image(self, image: SDImage):
        """Set the mask image for inpainting."""
        self._mask_image = image
        self._params.mask_image = image._image

    def set_control_image(self, image: SDImage, strength: float = 1.0):
        """Set the control image for ControlNet. A gray image is expanded to RGB, as sd-cli loads it."""
        image = _promote_gray(image)
        self._control_image = image
        self._params.control_image = image._image
        self._params.control_strength = strength

    @property
    def control_strength(self) -> float:
        """ControlNet strength (0.0-1.0+)."""
        return self._params.control_strength

    @control_strength.setter
    def control_strength(self, value: float):
        self._params.control_strength = value

    def set_ip_adapter_image(self, image: SDImage, strength: float = 1.0):
        """Set the reference image for the IP-Adapter."""
        self._ip_adapter_image = image
        self._params.ip_adapter_image = image._image
        self._params.ip_adapter_strength = strength

    @property
    def ip_adapter_strength(self) -> float:
        """IP-Adapter strength (0.0-1.0+)."""
        return self._params.ip_adapter_strength

    @ip_adapter_strength.setter
    def ip_adapter_strength(self, value: float):
        self._params.ip_adapter_strength = value

    # --- VAE Tiling parameters ---

    @property
    def vae_tiling_enabled(self) -> bool:
        """Enable VAE tiling for large images."""
        return self._params.vae_tiling_params.enabled

    @vae_tiling_enabled.setter
    def vae_tiling_enabled(self, value: bool):
        self._params.vae_tiling_params.enabled = value

    @property
    def vae_tile_size(self) -> tuple:
        """VAE tile size (width, height) in image pixels; 0 uses 256."""
        return (self._params.vae_tiling_params.tile_size_w,
                self._params.vae_tiling_params.tile_size_h)

    @vae_tile_size.setter
    def vae_tile_size(self, value: tuple):
        self._params.vae_tiling_params.tile_size_w = value[0]
        self._params.vae_tiling_params.tile_size_h = value[1]

    @property
    def vae_tile_overlap(self) -> float:
        """VAE tile overlap ratio (0.0-1.0)."""
        return self._params.vae_tiling_params.target_overlap

    @vae_tile_overlap.setter
    def vae_tile_overlap(self, value: float):
        self._params.vae_tiling_params.target_overlap = value

    # --- Cache parameters ---

    @property
    def cache_mode(self) -> int:
        """Cache mode (0=disabled, 1=easycache, 2=ucache, 3=dbcache, 4=taylorseer, 5=cache_dit)."""
        return <int>self._params.cache.mode

    @cache_mode.setter
    def cache_mode(self, value: int):
        self._params.cache.mode = <sd_cache_mode_t>value

    @property
    def cache_threshold(self) -> float:
        """Cache reuse threshold."""
        return self._params.cache.reuse_threshold

    @cache_threshold.setter
    def cache_threshold(self, value: float):
        self._params.cache.reuse_threshold = value

    @property
    def cache_range(self) -> tuple:
        """Cache start/end percentages."""
        return (self._params.cache.start_percent,
                self._params.cache.end_percent)

    @cache_range.setter
    def cache_range(self, value: tuple):
        self._params.cache.start_percent = value[0]
        self._params.cache.end_percent = value[1]

    # Backwards compatibility aliases
    @property
    def easycache_enabled(self) -> bool:
        """Enable EasyCache for faster generation (deprecated, use cache_mode)."""
        return self._params.cache.mode == SD_CACHE_EASYCACHE

    @easycache_enabled.setter
    def easycache_enabled(self, value: bool):
        self._params.cache.mode = SD_CACHE_EASYCACHE if value else SD_CACHE_DISABLED

    @property
    def easycache_threshold(self) -> float:
        """EasyCache reuse threshold (deprecated, use cache_threshold)."""
        return self._params.cache.reuse_threshold

    @easycache_threshold.setter
    def easycache_threshold(self, value: float):
        self._params.cache.reuse_threshold = value

    @property
    def easycache_range(self) -> tuple:
        """EasyCache start/end percentages (deprecated, use cache_range)."""
        return (self._params.cache.start_percent,
                self._params.cache.end_percent)

    @easycache_range.setter
    def easycache_range(self, value: tuple):
        self._params.cache.start_percent = value[0]
        self._params.cache.end_percent = value[1]

    # --- Reference image params ---

    @property
    def ref_image_args(self) -> str:
        """Reference image options as a comma-separated 'key=value' string.

        Recognized keys include 'preset', 'pass_to_vlm', 'pass_to_dit',
        'ref_index_mode' (fixed|increase|decrease), 'force_ref_timestep_zero',
        'resize_before_vae', 'vae_input_max_pixels', 'vlm_resize_mode'
        (longest_side|area|none), 'vlm_max_size', 'vlm_min_size' and 'vlm_size'.
        Unknown keys are ignored by the backend with a warning.
        """
        if self._params.ref_image_args:
            return self._params.ref_image_args.decode('utf-8')
        return ""

    @ref_image_args.setter
    def ref_image_args(self, value: str):
        self._ref_image_args_bytes = (value or "").encode('utf-8')
        self._params.ref_image_args = self._ref_image_args_bytes

    # --- LoRA parameters ---

    def set_loras(self, loras: list):
        """Set LoRA configurations.

        Args:
            loras: List of dicts with keys: 'path' (str), 'multiplier' (float, default 1.0),
                   'is_high_noise' (bool, default False).
        """
        # Validate every entry before freeing the old buffer, so a bad entry
        # leaves the previous LoRAs (and the bytes their paths point into) in place.
        cdef list entries = []
        for i, entry in enumerate(loras or []):
            if 'path' not in entry:
                raise KeyError(f"loras[{i}] has no 'path'")
            entries.append((entry['path'].encode('utf-8'),
                            float(entry.get('multiplier', 1.0)),
                            bool(entry.get('is_high_noise', False))))
        cdef int n = len(entries)
        cdef sd_lora_t* buf = NULL
        if n:
            buf = <sd_lora_t*>malloc(n * sizeof(sd_lora_t))
            if buf == NULL:
                raise MemoryError("Failed to allocate LoRA array")
            for i in range(n):
                buf[i].path = <const char*>(<bytes>entries[i][0])
                buf[i].multiplier = <float>entries[i][1]
                buf[i].is_high_noise = <bint>entries[i][2]
        free(self._loras_buf)
        self._loras_buf = buf
        self._lora_paths_bytes = [e[0] for e in entries] or None  # keeps the path bytes alive
        self._params.loras = buf
        self._params.lora_count = n

    # --- Reference images ---

    def set_ref_images(self, images: list):
        """Set reference images for IP-Adapter or similar.

        Args:
            images: List of SDImage objects.
        """
        # Validate and build the new buffer before releasing the old one, so a
        # bad element leaves the previous images in place.
        cdef list imgs = _sd_image_list(images)
        cdef sd_image_t* buf = _sd_image_buf(imgs)
        free(self._ref_images_buf)
        self._ref_images_buf = buf
        self._ref_images = imgs or None  # a copy: the caller's list may change
        self._params.ref_images = buf
        self._params.ref_images_count = len(imgs)

    # --- Photo Maker parameters ---

    def set_pm_id_images(self, images: list):
        """Set Photo Maker identity images.

        Args:
            images: List of SDImage objects.
        """
        cdef list imgs = _sd_image_list(images)
        cdef sd_image_t* buf = _sd_image_buf(imgs)
        free(self._pm_id_images_buf)
        self._pm_id_images_buf = buf
        self._pm_id_images = imgs or None
        self._params.pm_params.id_images = buf
        self._params.pm_params.id_images_count = len(imgs)

    @property
    def pm_id_embed_path(self) -> str:
        """Photo Maker embedding path."""
        if self._params.pm_params.id_embed_path == NULL:
            return None
        return self._params.pm_params.id_embed_path.decode('utf-8')

    @pm_id_embed_path.setter
    def pm_id_embed_path(self, value):
        if value is None:
            self._params.pm_params.id_embed_path = NULL
            self._pm_id_embed_path_bytes = None
        else:
            self._pm_id_embed_path_bytes = value.encode('utf-8')
            self._params.pm_params.id_embed_path = <const char*>self._pm_id_embed_path_bytes

    @property
    def pm_style_strength(self) -> float:
        """Photo Maker style strength."""
        return self._params.pm_params.style_strength

    @pm_style_strength.setter
    def pm_style_strength(self, value: float):
        self._params.pm_params.style_strength = value

    # --- PuLID parameters ---
    #
    # PuLID is an identity-customization method (like Photo Maker) that
    # conditions generation on a precomputed face/identity embedding. It
    # requires PuLID weights loaded via SDContextParams.pulid_weights_path;
    # these per-generation params point at the embedding and set its weight.

    @property
    def pulid_id_embedding_path(self) -> Optional[str]:
        """Path to the precomputed PuLID identity embedding."""
        if self._params.pulid_params.id_embedding_path == NULL:
            return None
        return self._params.pulid_params.id_embedding_path.decode('utf-8')

    @pulid_id_embedding_path.setter
    def pulid_id_embedding_path(self, value: Optional[str]):
        if value is None:
            self._params.pulid_params.id_embedding_path = NULL
            self._pulid_id_embedding_path_bytes = None
        else:
            self._pulid_id_embedding_path_bytes = value.encode('utf-8')
            self._params.pulid_params.id_embedding_path = <const char*>self._pulid_id_embedding_path_bytes

    @property
    def pulid_id_weight(self) -> float:
        """Weight applied to the PuLID identity embedding."""
        return self._params.pulid_params.id_weight

    @pulid_id_weight.setter
    def pulid_id_weight(self, value: float):
        self._params.pulid_params.id_weight = value

    # --- VAE Tiling relative size ---

    @property
    def vae_tile_rel_size(self) -> tuple:
        """VAE relative tile size (width, height); > 0 overrides vae_tile_size.

        <= 1 is a fraction of the dimension, > 1 a target tile count.
        """
        return (self._params.vae_tiling_params.rel_size_w,
                self._params.vae_tiling_params.rel_size_h)

    @vae_tile_rel_size.setter
    def vae_tile_rel_size(self, value: tuple):
        self._params.vae_tiling_params.rel_size_w = value[0]
        self._params.vae_tiling_params.rel_size_h = value[1]

    # --- Extended cache parameters ---

    @property
    def cache_error_decay_rate(self) -> float:
        return self._params.cache.error_decay_rate

    @cache_error_decay_rate.setter
    def cache_error_decay_rate(self, value: float):
        self._params.cache.error_decay_rate = value

    @property
    def cache_use_relative_threshold(self) -> bool:
        return self._params.cache.use_relative_threshold

    @cache_use_relative_threshold.setter
    def cache_use_relative_threshold(self, value: bool):
        self._params.cache.use_relative_threshold = value

    @property
    def cache_reset_error_on_compute(self) -> bool:
        return self._params.cache.reset_error_on_compute

    @cache_reset_error_on_compute.setter
    def cache_reset_error_on_compute(self, value: bool):
        self._params.cache.reset_error_on_compute = value

    @property
    def cache_fn_compute_blocks(self) -> int:
        return self._params.cache.Fn_compute_blocks

    @cache_fn_compute_blocks.setter
    def cache_fn_compute_blocks(self, value: int):
        self._params.cache.Fn_compute_blocks = value

    @property
    def cache_bn_compute_blocks(self) -> int:
        return self._params.cache.Bn_compute_blocks

    @cache_bn_compute_blocks.setter
    def cache_bn_compute_blocks(self, value: int):
        self._params.cache.Bn_compute_blocks = value

    @property
    def cache_residual_diff_threshold(self) -> float:
        return self._params.cache.residual_diff_threshold

    @cache_residual_diff_threshold.setter
    def cache_residual_diff_threshold(self, value: float):
        self._params.cache.residual_diff_threshold = value

    @property
    def cache_max_warmup_steps(self) -> int:
        return self._params.cache.max_warmup_steps

    @cache_max_warmup_steps.setter
    def cache_max_warmup_steps(self, value: int):
        self._params.cache.max_warmup_steps = value

    @property
    def cache_max_cached_steps(self) -> int:
        return self._params.cache.max_cached_steps

    @cache_max_cached_steps.setter
    def cache_max_cached_steps(self, value: int):
        self._params.cache.max_cached_steps = value

    @property
    def cache_max_continuous_cached_steps(self) -> int:
        return self._params.cache.max_continuous_cached_steps

    @cache_max_continuous_cached_steps.setter
    def cache_max_continuous_cached_steps(self, value: int):
        self._params.cache.max_continuous_cached_steps = value

    @property
    def cache_taylorseer_n_derivatives(self) -> int:
        return self._params.cache.taylorseer_n_derivatives

    @cache_taylorseer_n_derivatives.setter
    def cache_taylorseer_n_derivatives(self, value: int):
        self._params.cache.taylorseer_n_derivatives = value

    @property
    def cache_taylorseer_skip_interval(self) -> int:
        return self._params.cache.taylorseer_skip_interval

    @cache_taylorseer_skip_interval.setter
    def cache_taylorseer_skip_interval(self, value: int):
        self._params.cache.taylorseer_skip_interval = value

    @property
    def cache_scm_mask(self) -> str:
        """Spectrum cache mask path."""
        if self._params.cache.scm_mask == NULL:
            return None
        return self._params.cache.scm_mask.decode('utf-8')

    @cache_scm_mask.setter
    def cache_scm_mask(self, value):
        if value is None:
            self._params.cache.scm_mask = NULL
            self._scm_mask_bytes = None
        else:
            self._scm_mask_bytes = value.encode('utf-8')
            self._params.cache.scm_mask = <const char*>self._scm_mask_bytes

    @property
    def cache_scm_policy_dynamic(self) -> bool:
        return self._params.cache.scm_policy_dynamic

    @cache_scm_policy_dynamic.setter
    def cache_scm_policy_dynamic(self, value: bool):
        self._params.cache.scm_policy_dynamic = value

    @property
    def cache_spectrum_w(self) -> float:
        return self._params.cache.spectrum_w

    @cache_spectrum_w.setter
    def cache_spectrum_w(self, value: float):
        self._params.cache.spectrum_w = value

    @property
    def cache_spectrum_m(self) -> int:
        return self._params.cache.spectrum_m

    @cache_spectrum_m.setter
    def cache_spectrum_m(self, value: int):
        self._params.cache.spectrum_m = value

    @property
    def cache_spectrum_lam(self) -> float:
        return self._params.cache.spectrum_lam

    @cache_spectrum_lam.setter
    def cache_spectrum_lam(self, value: float):
        self._params.cache.spectrum_lam = value

    @property
    def cache_spectrum_window_size(self) -> int:
        return self._params.cache.spectrum_window_size

    @cache_spectrum_window_size.setter
    def cache_spectrum_window_size(self, value: int):
        self._params.cache.spectrum_window_size = value

    @property
    def cache_spectrum_flex_window(self) -> float:
        return self._params.cache.spectrum_flex_window

    @cache_spectrum_flex_window.setter
    def cache_spectrum_flex_window(self, value: float):
        self._params.cache.spectrum_flex_window = value

    @property
    def cache_spectrum_warmup_steps(self) -> int:
        return self._params.cache.spectrum_warmup_steps

    @cache_spectrum_warmup_steps.setter
    def cache_spectrum_warmup_steps(self, value: int):
        self._params.cache.spectrum_warmup_steps = value

    @property
    def cache_spectrum_stop_percent(self) -> float:
        return self._params.cache.spectrum_stop_percent

    @cache_spectrum_stop_percent.setter
    def cache_spectrum_stop_percent(self, value: float):
        self._params.cache.spectrum_stop_percent = value

    # --- Hires-fix parameters ---

    @property
    def hires_enabled(self) -> bool:
        """Enable hires-fix two-pass generation."""
        return self._params.hires.enabled

    @hires_enabled.setter
    def hires_enabled(self, value: bool):
        self._params.hires.enabled = value

    @property
    def hires_upscaler(self) -> int:
        """Hires-fix upscaler mode (see HiresUpscaler)."""
        return <int>self._params.hires.upscaler

    @hires_upscaler.setter
    def hires_upscaler(self, value):
        cdef int v = int(value)
        self._params.hires.upscaler = <sd_hires_upscaler_t>v

    @property
    def hires_model_path(self) -> Optional[str]:
        """Path to upscaler model (used when upscaler == MODEL)."""
        if self._params.hires.model_path == NULL:
            return None
        return self._params.hires.model_path.decode('utf-8')

    @hires_model_path.setter
    def hires_model_path(self, value):
        if value is None:
            self._params.hires.model_path = NULL
            self._hires_model_path_bytes = None
        else:
            self._hires_model_path_bytes = value.encode('utf-8')
            self._params.hires.model_path = <const char*>self._hires_model_path_bytes

    @property
    def hires_scale(self) -> float:
        """Hires-fix upscale factor (ignored if target_width/height are set)."""
        return self._params.hires.scale

    @hires_scale.setter
    def hires_scale(self, value: float):
        self._params.hires.scale = value

    @property
    def hires_target_size(self) -> tuple:
        """Hires-fix target (width, height); 0 means derive from scale."""
        return (self._params.hires.target_width,
                self._params.hires.target_height)

    @hires_target_size.setter
    def hires_target_size(self, value: tuple):
        self._params.hires.target_width = value[0]
        self._params.hires.target_height = value[1]

    @property
    def hires_steps(self) -> int:
        """Hires-fix second-pass step count (0 = use base sample_steps)."""
        return self._params.hires.steps

    @hires_steps.setter
    def hires_steps(self, value: int):
        self._params.hires.steps = value

    @property
    def hires_denoising_strength(self) -> float:
        """Hires-fix second-pass denoising strength (0.0-1.0)."""
        return self._params.hires.denoising_strength

    @hires_denoising_strength.setter
    def hires_denoising_strength(self, value: float):
        self._params.hires.denoising_strength = value

    @property
    def hires_tile_size(self) -> int:
        """Hires-fix upscaler tile size (used by model upscalers)."""
        return self._params.hires.upscale_tile_size

    @hires_tile_size.setter
    def hires_tile_size(self, value: int):
        self._params.hires.upscale_tile_size = value

    def set_hires_fix(self,
                     enabled: bool = True,
                     upscaler: Optional[int] = None,
                     scale: float = 2.0,
                     model_path: Optional[str] = None,
                     target_width: int = 0,
                     target_height: int = 0,
                     steps: int = 0,
                     denoising_strength: float = 0.7,
                     tile_size: int = 128):
        """Configure hires-fix two-pass generation in one call.

        Args:
            enabled: Enable hires-fix.
            upscaler: HiresUpscaler value (default LATENT). MODEL requires model_path.
            scale: Upscale factor (ignored if target_width/height > 0).
            model_path: Path to upscaler model (used when upscaler == MODEL).
            target_width: Absolute target width (0 = derive from scale).
            target_height: Absolute target height (0 = derive from scale).
            steps: Second-pass step count (0 = use base sample_steps).
            denoising_strength: Second-pass denoising strength (0.0-1.0).
            tile_size: Upscaler tile size (used by model upscalers).

        Raises:
            ValueError: invalid upscaler value, model upscaler without
                ``model_path``, negative dimensions, denoising strength
                outside [0.0, 1.0], non-positive scale when no absolute
                target is given, or negative steps/tile_size.
            FileNotFoundError: ``model_path`` is set but the file does not exist.
        """
        # Validate up-front so a misconfiguration fails here rather than
        # crashing the C library mid-generation. Only enforce when the
        # feature is enabled -- a disabled hires-fix block may carry
        # placeholder values the user plans to flip on later.
        if enabled:
            resolved_upscaler = (
                int(upscaler) if upscaler is not None
                else SD_HIRES_UPSCALER_LATENT
            )

            valid_upscalers = {int(v) for v in HiresUpscaler}
            if resolved_upscaler not in valid_upscalers:
                raise ValueError(
                    f"upscaler={resolved_upscaler} is not a valid HiresUpscaler "
                    f"value. Use one of: {sorted(valid_upscalers)}"
                )

            if resolved_upscaler == SD_HIRES_UPSCALER_MODEL:
                if not model_path:
                    raise ValueError(
                        "upscaler=HiresUpscaler.MODEL requires a non-empty "
                        "model_path. Either pass model_path=<path-to-upscaler> "
                        "or pick a built-in upscaler (e.g. HiresUpscaler.LATENT)."
                    )
                import os
                if not os.path.isfile(model_path):
                    raise FileNotFoundError(
                        f"hires-fix model_path does not exist: {model_path!r}"
                    )

            if target_width < 0 or target_height < 0:
                raise ValueError(
                    f"target_width/target_height must be >= 0, got "
                    f"({target_width}, {target_height}). Use 0 to derive "
                    f"from scale."
                )
            if target_width == 0 and target_height == 0 and scale <= 0:
                raise ValueError(
                    f"scale must be > 0 when no absolute target_width/"
                    f"target_height is set, got scale={scale}."
                )
            if not (0.0 <= denoising_strength <= 1.0):
                raise ValueError(
                    f"denoising_strength must be in [0.0, 1.0], "
                    f"got {denoising_strength}."
                )
            if steps < 0:
                raise ValueError(f"steps must be >= 0, got {steps}.")
            if tile_size < 0:
                raise ValueError(f"tile_size must be >= 0, got {tile_size}.")

        self.hires_enabled = enabled
        self.hires_upscaler = int(upscaler) if upscaler is not None else SD_HIRES_UPSCALER_LATENT
        self.hires_scale = scale
        self.hires_model_path = model_path
        self.hires_target_size = (target_width, target_height)
        self.hires_steps = steps
        self.hires_denoising_strength = denoising_strength
        self.hires_tile_size = tile_size

    def __str__(self) -> str:
        """Get string representation."""
        self._params.sample_params = self._sample_params._params  # as generate_with_params does
        cdef char* s = sd_img_gen_params_to_str(&self._params)
        if s:
            result = s.decode('utf-8')
            free(s)
            return result
        return "SDImageGenParams()"


# =============================================================================
# SDContext class
# =============================================================================

cdef class SDContext:
    """
    Main Stable Diffusion context for image generation.

    Example:
        params = SDContextParams(model_path="sd-v1-5.safetensors")
        ctx = SDContext(params)
        images = ctx.generate("a photo of a cat")
    """
    cdef sd_ctx_t* _ctx
    cdef SDContextParams _params
    cdef object _gen_progress_cb  # keeps the callable passed as C `data` alive
    # `readonly` so external code (notably the concurrency-guard
    # regression tests) can call `_busy_lock.acquire(blocking=False)` /
    # `release()` to simulate "another thread is in flight" without
    # needing to actually run a slow native sampling pass on a worker
    # thread. The lock is still set internally by __init__; readonly
    # only blocks Python-level rebinding (`ctx._busy_lock = ...`).
    cdef readonly object _busy_lock

    def __cinit__(self):
        self._ctx = NULL
        self._busy_lock = None

    def __dealloc__(self):
        if self._ctx != NULL:
            free_sd_ctx(self._ctx)
            self._ctx = NULL

    def _try_acquire_busy(self):
        """Acquire the busy-lock or raise on contention.

        sd_ctx_t is not thread-safe and generate() / generate_video() /
        generate_with_params() release the GIL during native sampling.
        Two threads racing on the same context corrupt internal state.
        Non-blocking: legitimate sequential ownership transfer between
        threads (asyncio.to_thread, ThreadPoolExecutor) keeps working,
        but real concurrent use raises a clear RuntimeError. __dealloc__
        is NOT guarded because gc may run it on any thread.
        """
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError(
                "SDContext is currently being used by another thread. "
                "stable-diffusion.cpp contexts are not thread-safe -- "
                "create one SDContext per thread instead of sharing a "
                "single instance across threads."
            )

    def __init__(self, params: SDContextParams):
        """
        Create a new Stable Diffusion context.

        Args:
            params: Context parameters including model paths

        Raises:
            FileNotFoundError: If a configured model path does not exist.
            IsADirectoryError: If a configured model path is a directory.
            PermissionError: If a configured model file is not readable.
            ValueError: If a configured model file is empty or otherwise invalid.
            RuntimeError: If context creation fails for any other reason.
        """
        from cyllama.utils.validation import validate_model_file

        # Validate every configured model path up front so we surface a
        # clear, typed error instead of a NULL pointer from new_sd_ctx().
        # SD supports several optional sub-models; we check whichever the
        # caller actually set.
        path_specs = (
            ("model_path", "Stable Diffusion model"),
            ("diffusion_model_path", "diffusion model"),
            ("vae_path", "VAE"),
            ("clip_l_path", "CLIP-L"),
            ("clip_g_path", "CLIP-G"),
            ("t5xxl_path", "T5-XXL"),
            ("control_net_path", "ControlNet"),
            ("ip_adapter_path", "IP-Adapter"),
            ("motion_module_path", "motion module"),
            ("taesd_path", "TAESD"),
            ("photo_maker_path", "PhotoMaker"),
            ("pulid_weights_path", "PuLID"),
            ("clip_vision_path", "CLIP vision"),
            ("llm_path", "LLM text encoder"),
            ("llm_vision_path", "LLM vision encoder"),
            ("high_noise_diffusion_model_path", "high-noise diffusion model"),
            ("uncond_diffusion_model_path", "unconditional diffusion model"),
        )
        for attr, label in path_specs:
            value = getattr(params, attr, None)
            if value:
                validate_model_file(value, kind=label)

        # Concurrent-use guard, created before the context so close() never
        # sees a live pointer with no lock. See _try_acquire_busy().
        import threading
        self._busy_lock = threading.Lock()

        self._params = params
        self._ctx = new_sd_ctx(&params._params)
        if self._ctx == NULL:
            raise RuntimeError(
                "Failed to create Stable Diffusion context. "
                "All configured paths exist and are readable, but stable-diffusion.cpp "
                "could not initialize. Possible causes: unsupported model format or "
                "version, mismatched companion files (VAE/CLIP/T5), insufficient memory, "
                "or invalid weight type. Check stderr for details from stable-diffusion.cpp."
            )

    @property
    def is_valid(self) -> bool:
        """Check if context is valid."""
        return self._ctx != NULL

    @property
    def supports_image_generation(self) -> bool:
        """Whether the loaded model can produce still images.

        Mirrors upstream ``sd_ctx_supports_image_generation``. Most
        diffusion checkpoints support image generation; video-only
        models (e.g. WAN) may not.
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        return sd_ctx_supports_image_generation(self._ctx)

    @property
    def supports_video_generation(self) -> bool:
        """Whether the loaded model can produce video frames.

        Mirrors upstream ``sd_ctx_supports_video_generation``. Standard
        SD/SDXL/FLUX checkpoints return False; WAN-style video models
        return True.
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        return sd_ctx_supports_video_generation(self._ctx)

    @property
    def has_control_net(self) -> bool:
        """Whether a ControlNet is currently loaded into this context.

        Mirrors upstream ``sd_ctx_has_control_net``.
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        return sd_ctx_has_control_net(self._ctx)

    def load_control_net(self, path: str) -> bool:
        """Hot-swap a ControlNet into this context from ``path``.

        Mirrors upstream ``sd_ctx_load_control_net``. Returns True on success.
        Not safe to call while a generation is in flight.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
            RuntimeError: If the context is not initialized.
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        if not os.path.exists(path):
            raise FileNotFoundError(f"control net not found: {path}")
        cdef bytes path_bytes = path.encode('utf-8')
        return sd_ctx_load_control_net(self._ctx, path_bytes)

    def unload_control_net(self) -> bool:
        """Unload the currently loaded ControlNet from this context.

        Mirrors upstream ``sd_ctx_unload_control_net``. Returns True on success.
        Not safe to call while a generation is in flight.
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        return sd_ctx_unload_control_net(self._ctx)

    def cancel(self, mode: CancelMode = CancelMode.ALL) -> None:
        """Request cancellation of an in-flight generation.

        Intended to be called from a different thread than the one running
        generate() / generate_video(): those release the GIL during native
        sampling, so this signals the native loop to stop. ``mode`` selects
        how aggressively to stop (see CancelMode). Pass CancelMode.RESET to
        clear a pending request. This deliberately does not take the busy
        lock, since the generating thread holds it.
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        cdef int mode_i = int(mode)
        sd_cancel_generation(self._ctx, <sd_cancel_mode_t>mode_i)

    def get_default_sample_method(self) -> SampleMethod:
        """Get the default sampling method for the loaded model."""
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        return SampleMethod(sd_get_default_sample_method(self._ctx))

    def get_default_scheduler(self, sample_method: Optional[SampleMethod] = None) -> Scheduler:
        """Get the default scheduler for the loaded model and sample method."""
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")
        cdef sample_method_t sm
        if sample_method is None:
            sm = sd_get_default_sample_method(self._ctx)
        else:
            sm = <sample_method_t>sample_method.value
        return Scheduler(sd_get_default_scheduler(self._ctx, sm))

    def generate(self,
                 prompt: str,
                 negative_prompt: str = "",
                 width: int = 512,
                 height: int = 512,
                 seed: int = -1,
                 batch_count: int = 1,
                 sample_steps: int = 20,
                 cfg_scale: float = 7.0,
                 sample_method: Optional[SampleMethod] = None,
                 scheduler: Optional[Scheduler] = None,
                 init_image: Optional[SDImage] = None,
                 mask_image: Optional[SDImage] = None,
                 control_image: Optional[SDImage] = None,
                 control_strength: float = 1.0,
                 strength: float = 0.75,
                 clip_skip: int = -1,
                 eta: float = float('inf'),
                 slg_scale: float = 0.0,
                 flow_shift: float = float('inf'),
                 vae_tiling: bool = False,
                 vae_tile_size: Optional[Tuple[int, int]] = None,
                 vae_tile_overlap: Optional[float] = None,
                 hires_fix: bool = False,
                 hires_scale: float = 2.0) -> List[SDImage]:
        """
        Generate images from a text prompt.

        Args:
            prompt: Text prompt for generation
            negative_prompt: Negative prompt
            width: Output image width
            height: Output image height
            seed: Random seed (-1 for random)
            batch_count: Number of images to generate
            sample_steps: Number of diffusion steps
            cfg_scale: Classifier-free guidance scale
            sample_method: Sampling method (None for model default)
            scheduler: Noise scheduler (None for model default)
            init_image: Initial image for img2img (None for txt2img)
            mask_image: Mask image for inpainting (white = inpaint)
            control_image: ControlNet control image
            control_strength: ControlNet strength (0.0-1.0+)
            strength: Img2img strength (0.0-1.0)
            clip_skip: Number of CLIP layers to skip
            eta: Eta for DDIM-like samplers
            slg_scale: Skip layer guidance scale (0 = disabled)
            flow_shift: Flow shift for SD3.x/Wan models
            vae_tiling: Enable VAE tiling for large images
            vae_tile_size: (width, height) tile size in pixels; None keeps the default (256)
            vae_tile_overlap: Tile overlap fraction; None keeps the default (0.5)
            hires_fix: Enable hires-fix two-pass generation (latent upscale)
            hires_scale: Hires-fix upscale factor (default 2.0)

        Returns:
            List of generated SDImage objects

        Raises:
            RuntimeError: If generation fails
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")

        # COUNT sentinels let the C library auto-detect from the loaded model
        if sample_method is None:
            sample_method = SampleMethod.COUNT
        if scheduler is None:
            scheduler = Scheduler.COUNT

        # Create generation parameters
        cdef SDImageGenParams gen_params = SDImageGenParams(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
            batch_count=batch_count,
            sample_steps=sample_steps,
            cfg_scale=cfg_scale,
            sample_method=sample_method,
            scheduler=scheduler,
            strength=strength,
            clip_skip=clip_skip
        )

        # Set advanced parameters
        gen_params.sample_params.eta = eta
        gen_params.sample_params.slg_scale = slg_scale
        gen_params.sample_params.flow_shift = flow_shift
        gen_params.vae_tiling_enabled = vae_tiling
        if vae_tile_size is not None:
            gen_params.vae_tile_size = vae_tile_size
        if vae_tile_overlap is not None:
            gen_params.vae_tile_overlap = vae_tile_overlap
        if hires_fix:
            gen_params.set_hires_fix(enabled=True, scale=hires_scale)

        # Set init image for img2img
        if init_image is not None:
            gen_params.set_init_image(init_image)

        # Set mask for inpainting
        if mask_image is not None:
            gen_params.set_mask_image(mask_image)

        # Set control image for ControlNet
        if control_image is not None:
            gen_params.set_control_image(control_image, control_strength)

        return self.generate_with_params(gen_params)

    def generate_with_params(self, params: SDImageGenParams) -> List[SDImage]:
        """
        Generate images with full parameter control.

        Args:
            params: Image generation parameters

        Returns:
            List of generated SDImage objects

        Raises:
            RuntimeError: If generation fails
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")

        # Ensure sample params are synced.
        #
        # CAUTION (lifetime invariant): this is a struct copy-by-value, but
        # `sd_sample_params_t` carries pointer fields that DO NOT get
        # deep-copied: `guidance.slg.layers` (int*), `guidance.slg.layer_count`,
        # and `custom_sigmas` (float*) all reference heap memory owned by
        # the `params._sample_params` Python object (its `_slg_layers` /
        # `_custom_sigmas` ctypes-style buffers). After this assignment,
        # `params._params.sample_params` aliases those buffers without
        # holding a reference of its own.
        #
        # The outer `params` (SDImageGenParams) keeps `_sample_params` alive
        # via attribute reference (set in __init__ and not rebound here), so
        # the buffers stay valid for the duration of `generate_image()` below.
        # If you ever change `_sample_params` to be a transient/local value,
        # or change this method to keep `params._params` alive past the
        # `_sample_params` Python object, the C call will read freed memory.
        # Don't break that chain without also deep-copying the pointer
        # fields onto `params` itself.
        params._params.sample_params = params._sample_params._params

        cdef sd_image_generation_result_t* result = NULL
        cdef bint ok = False
        cdef sd_ctx_t* ctx_ptr = NULL
        cdef sd_img_gen_params_t* params_ptr = &params._params
        self._try_acquire_busy()
        try:
            # read under the lock: a close() between the check above and here freed it
            if self._ctx == NULL:
                raise RuntimeError("Context not initialized")
            ctx_ptr = self._ctx
            with nogil:
                ok = generate_image(ctx_ptr, params_ptr, &result)
        finally:
            self._busy_lock.release()
        if result == NULL:
            raise RuntimeError("Image generation failed")
        images = _take_image_result(result)
        if not ok or not images:
            raise RuntimeError("Image generation failed")

        cdef int n_invalid = sum(1 for img in images if not img.is_valid)
        if n_invalid == len(images):
            raise RuntimeError(
                "Image generation failed: all images have invalid data. "
                "This usually means GPU memory allocation failed (out of memory). "
                "Try a smaller model quantization (e.g. Q4_K_M), reduced dimensions, "
                "or --offload-to-cpu (note: offloading may not work for all model "
                "architectures, e.g. z-image)."
            )
        elif n_invalid > 0:
            import warnings
            warnings.warn(
                f"{n_invalid}/{params.batch_count} images failed to generate "
                f"(likely GPU memory allocation failure)"
            )

        return images

    def set_generation_progress_callback(
            self, callback: Optional[Callable[[SDGenerationProgress], None]]) -> None:
        """Set this context's progress callback, or clear it with None.

        Unlike the process-wide :func:`set_progress_callback`, it applies only
        to this context and reports the stage (sampling, hires, VAE decode).
        Exceptions raised by ``callback`` are printed, not propagated.

        Raises:
            RuntimeError: The context is closed or in use by another thread.
        """
        if self._ctx == NULL:
            raise RuntimeError("SDContext is closed")
        # upstream: register or clear only while the context is idle
        self._try_acquire_busy()
        try:
            if callback is None:
                sd_set_generation_progress_callback(self._ctx, NULL, NULL)
            else:
                sd_set_generation_progress_callback(
                    self._ctx, _c_generation_progress_callback, <void*>callback)
            self._gen_progress_cb = callback
        finally:
            self._busy_lock.release()

    def close(self):
        """Release the underlying ``sd_ctx_t`` immediately. Idempotent.

        Equivalent to ``__exit__``: lets test code deterministically
        release Metal/CUDA working-set pressure between contexts without
        relying on GC timing (see ``docs/dev/test-cleanup.md``).

        Takes ``_busy_lock`` first: freeing while another thread is inside
        a GIL-released native sampling call would free a pointer that call
        still holds, so contention raises rather than frees. ``__dealloc__``
        needs no such guard -- an in-flight call's frame holds a reference,
        so refcounting already prevents it.

        Raises:
            RuntimeError: another thread is inside a guarded native call.
        """
        if self._ctx == NULL:
            return
        self._try_acquire_busy()
        try:
            if self._ctx != NULL:
                free_sd_ctx(self._ctx)
                self._ctx = NULL
        finally:
            self._busy_lock.release()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - cleanup.

        Propagates ``close()``'s contention RuntimeError rather than
        swallowing it: exiting the block while another thread is still
        sampling means the free is unsafe, and silently skipping it would
        leak the context instead.
        """
        self.close()
        return False

    def generate_video(self,
                       prompt: str,
                       negative_prompt: str = "",
                       width: int = 512,
                       height: int = 512,
                       seed: int = -1,
                       video_frames: int = 16,
                       sample_steps: int = 20,
                       cfg_scale: float = 7.0,
                       sample_method: Optional[SampleMethod] = None,
                       scheduler: Optional[Scheduler] = None,
                       init_image: Optional[SDImage] = None,
                       end_image: Optional[SDImage] = None,
                       strength: float = 0.75,
                       clip_skip: int = -1,
                       eta: float = float('inf'),
                       moe_boundary: float = 0.875,
                       vace_strength: float = 1.0,
                       flow_shift: float = float('inf')) -> List[SDImage]:
        """
        Generate video frames from a text prompt.

        Args:
            prompt: Text prompt for generation
            negative_prompt: Negative prompt
            width: Output frame width
            height: Output frame height
            seed: Random seed (-1 for random)
            video_frames: Number of video frames to generate
            sample_steps: Number of diffusion steps
            cfg_scale: Classifier-free guidance scale
            sample_method: Sampling method (None for model default)
            scheduler: Noise scheduler (None for model default)
            init_image: Initial image for video (optional)
            end_image: End image for video interpolation (optional)
            strength: Denoising strength (0.0-1.0)
            clip_skip: Number of CLIP layers to skip
            eta: Eta parameter for samplers (inf = auto-resolve per method)
            moe_boundary: Mixture of Experts boundary
            vace_strength: VACE strength parameter
            flow_shift: Flow shift for Wan models (inf = model default)

        Returns:
            List of SDImage objects representing video frames

        Raises:
            RuntimeError: If generation fails
        """
        if self._ctx == NULL:
            raise RuntimeError("Context not initialized")

        # COUNT sentinels let the C library auto-detect from the loaded model
        if sample_method is None:
            sample_method = SampleMethod.COUNT
        if scheduler is None:
            scheduler = Scheduler.COUNT

        # Initialize video generation parameters
        cdef sd_vid_gen_params_t vid_params
        sd_vid_gen_params_init(&vid_params)

        # Set prompt
        cdef bytes prompt_bytes = prompt.encode('utf-8')
        cdef bytes neg_prompt_bytes = negative_prompt.encode('utf-8')
        vid_params.prompt = prompt_bytes
        vid_params.negative_prompt = neg_prompt_bytes

        # Set dimensions and frames
        vid_params.width = width
        vid_params.height = height
        vid_params.video_frames = video_frames
        vid_params.clip_skip = clip_skip
        vid_params.strength = strength
        vid_params.seed = seed

        # Set sample params
        vid_params.sample_params.sample_method = <sample_method_t>sample_method
        vid_params.sample_params.scheduler = <scheduler_t>scheduler
        vid_params.sample_params.sample_steps = sample_steps
        vid_params.sample_params.guidance.txt_cfg = cfg_scale
        vid_params.sample_params.eta = eta
        vid_params.sample_params.flow_shift = flow_shift
        vid_params.moe_boundary = moe_boundary
        vid_params.vace_strength = vace_strength

        # Set init/end images if provided
        if init_image is not None:
            init_image = _promote_gray(init_image)  # the local keeps a promoted copy alive
            vid_params.init_image = (<SDImage>init_image)._image
        if end_image is not None:
            end_image = _promote_gray(end_image)
            vid_params.end_image = (<SDImage>end_image)._image

        # Generate video
        cdef sd_video_generation_result_t* result = NULL
        cdef bint ok = False
        cdef sd_ctx_t* ctx_ptr = NULL
        cdef sd_vid_gen_params_t* vid_params_ptr = &vid_params
        self._try_acquire_busy()
        try:
            if self._ctx == NULL:
                raise RuntimeError("Context not initialized")
            ctx_ptr = self._ctx
            with nogil:
                ok = generate_video(ctx_ptr, vid_params_ptr, &result)
        finally:
            self._busy_lock.release()
        if result == NULL:
            raise RuntimeError("Video generation failed")
        # Generated audio is not exposed; the result free releases it.
        frames = _take_video_result(result)
        if not ok:
            raise RuntimeError("Video generation failed")

        cdef int num_frames_out = len(frames)
        cdef int n_invalid = sum(1 for f in frames if not f.is_valid)
        if n_invalid == num_frames_out:
            raise RuntimeError(
                "Video generation failed: all frames have invalid data. "
                "This usually means GPU memory allocation failed (out of memory). "
                "Try a smaller model quantization (e.g. Q4_K_M), reduced dimensions, "
                "or --offload-to-cpu (note: offloading may not work for all model "
                "architectures, e.g. z-image)."
            )
        elif n_invalid > 0:
            import warnings
            warnings.warn(
                f"{n_invalid}/{num_frames_out} video frames failed to generate "
                f"(likely GPU memory allocation failure)"
            )

        return frames


# =============================================================================
# Upscaler class
# =============================================================================

cdef class Upscaler:
    """
    ESRGAN upscaler for image super-resolution.

    Example:
        upscaler = Upscaler("esrgan-x4.bin")
        upscaled = upscaler.upscale(image, factor=4)
    """
    cdef upscaler_ctx_t* _ctx
    cdef bytes _model_path_bytes
    cdef bytes _backend_bytes
    cdef bytes _params_backend_bytes
    # upscale() releases the GIL; close() from another thread freed the context under it
    cdef object _busy_lock

    def __cinit__(self):
        self._ctx = NULL
        self._busy_lock = threading.Lock()

    def __dealloc__(self):
        if self._ctx != NULL:
            free_upscaler_ctx(self._ctx)
            self._ctx = NULL

    def close(self):
        """Release the underlying upscaler context immediately. Idempotent; waits for an upscale in progress."""
        with self._busy_lock:
            if self._ctx != NULL:
                free_upscaler_ctx(self._ctx)
                self._ctx = NULL

    def __init__(self,
                 model_path: str,
                 n_threads: int = -1,
                 direct: bool = False,
                 tile_size: int = 0,
                 backend: Optional[str] = None,
                 params_backend: Optional[str] = None):
        """
        Create an upscaler context.

        Args:
            model_path: Path to ESRGAN model file
            n_threads: Number of threads (-1 for auto)
            direct: Use direct convolution
            tile_size: Tile size for processing (0 for default)
            backend: Backend name (e.g. "metal", "cuda"); None = auto
            params_backend: Backend used to hold parameters; None = auto
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")

        self._model_path_bytes = model_path.encode('utf-8')

        if n_threads < 0:
            n_threads = sd_get_num_physical_cores()

        cdef const char* backend_c = NULL
        cdef const char* params_backend_c = NULL
        if backend is not None:
            self._backend_bytes = backend.encode('utf-8')
            backend_c = self._backend_bytes
        if params_backend is not None:
            self._params_backend_bytes = params_backend.encode('utf-8')
            params_backend_c = self._params_backend_bytes

        self._ctx = new_upscaler_ctx(
            self._model_path_bytes,
            direct,
            n_threads,
            tile_size,
            backend_c,
            params_backend_c
        )

        if self._ctx == NULL:
            raise RuntimeError(f"Failed to load upscaler model: {model_path}")

    @property
    def is_valid(self) -> bool:
        """Check if upscaler is valid."""
        return self._ctx != NULL

    @property
    def upscale_factor(self) -> int:
        """Get the upscale factor for this model."""
        if self._ctx == NULL:
            return 0
        return get_upscale_factor(self._ctx)

    def upscale(self, image: SDImage, factor: int = 0) -> SDImage:
        """
        Upscale an image.

        Args:
            image: Input image to upscale
            factor: Upscale factor (0 to use model's default)

        Returns:
            Upscaled SDImage

        Raises:
            RuntimeError: If upscaling fails
        """
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("Upscaler is in use by another thread")
        try:
            return self._upscale_locked(image, factor)
        finally:
            self._busy_lock.release()

    def _upscale_locked(self, SDImage image, int factor):
        if self._ctx == NULL:
            raise RuntimeError("Upscaler not initialized")
        if not image.is_valid:
            raise ValueError("Image has no valid data")

        if factor == 0:
            factor = self.upscale_factor

        cdef upscaler_ctx_t* ctx_ptr = self._ctx
        cdef sd_image_t input_img = image._image
        cdef uint32_t factor_c = <uint32_t>factor
        cdef sd_image_generation_result_t* out = NULL
        cdef bint ok = False
        with nogil:
            ok = upscale(ctx_ptr, input_img, factor_c, &out)
        if out == NULL:
            raise RuntimeError("Upscaling failed")
        images = _take_image_result(out)
        if not ok or not images or not (<SDImage>images[0])._image.data:
            raise RuntimeError("Upscaling failed")
        return images[0]

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


cdef class Adetailer:
    """After-detailer: detect regions and re-generate them at full resolution.

    A detection model (typically a YOLO face/hand detector) locates regions
    in an image, and each is inpainted through an existing :class:`SDContext`
    using a dedicated prompt. This is the standard fix for the small, mushy
    faces that appear when a subject occupies only a fraction of the frame,
    since the inpaint pass gives each region the model's full resolution.

    Example:
        with Adetailer("yolov8n-face.gguf") as ad:
            fixed = ad.detail(sd_ctx, image, prompt="detailed face")
    """
    cdef adetailer_ctx_t* _ctx
    cdef bytes _detector_path_bytes
    cdef bytes _backend_bytes
    cdef bytes _params_backend_bytes
    cdef object _busy_lock  # detail() releases the GIL; see Upscaler

    def __cinit__(self):
        self._ctx = NULL
        self._busy_lock = threading.Lock()

    def __dealloc__(self):
        if self._ctx != NULL:
            free_adetailer_ctx(self._ctx)
            self._ctx = NULL

    def close(self):
        """Release the underlying adetailer context immediately. Idempotent; waits for a detail() in progress."""
        with self._busy_lock:
            if self._ctx != NULL:
                free_adetailer_ctx(self._ctx)
                self._ctx = NULL

    def __init__(self,
                 detector_path: str,
                 n_threads: int = -1,
                 backend: Optional[str] = None,
                 params_backend: Optional[str] = None):
        """
        Create an adetailer context.

        Args:
            detector_path: Path to the detection model (e.g. a YOLO face detector)
            n_threads: Number of threads (-1 for auto)
            backend: Backend name (e.g. "metal", "cuda"); None = auto
            params_backend: Backend used to hold parameters; None = auto
        """
        if not os.path.exists(detector_path):
            raise FileNotFoundError(f"Detector model not found: {detector_path}")

        self._detector_path_bytes = detector_path.encode('utf-8')

        if n_threads < 0:
            n_threads = sd_get_num_physical_cores()

        cdef const char* backend_c = NULL
        cdef const char* params_backend_c = NULL
        if backend is not None:
            self._backend_bytes = backend.encode('utf-8')
            backend_c = self._backend_bytes
        if params_backend is not None:
            self._params_backend_bytes = params_backend.encode('utf-8')
            params_backend_c = self._params_backend_bytes

        self._ctx = new_adetailer_ctx(
            self._detector_path_bytes,
            n_threads,
            backend_c,
            params_backend_c
        )

        if self._ctx == NULL:
            raise RuntimeError(f"Failed to load detector model: {detector_path}")

    @property
    def is_valid(self) -> bool:
        """Check if the adetailer context is valid."""
        return self._ctx != NULL

    def detail(self,
               SDContext sd_ctx,
               image: SDImage,
               prompt: str = "",
               negative_prompt: str = "",
               extra_args: str = "",
               SDImageGenParams inpaint_params=None) -> list:
        """
        Detect regions in an image and re-generate each one.

        Args:
            sd_ctx: Diffusion context used for the inpaint passes
            image: Input image to refine
            prompt: Prompt applied to each detected region
            negative_prompt: Negative prompt for the region passes
            extra_args: Extra detector arguments, passed through verbatim
            inpaint_params: Generation parameters for the inpaint passes;
                defaults are used when None

        Returns:
            List of SDImage results. Empty when the detector found nothing.

        Raises:
            RuntimeError: If the context is uninitialized or the pass fails
        """
        if self._ctx == NULL:
            raise RuntimeError("Adetailer not initialized")
        if sd_ctx is None:
            raise ValueError("sd_ctx is required")

        if inpaint_params is None:
            inpaint_params = SDImageGenParams()

        cdef bytes prompt_bytes = prompt.encode('utf-8')
        cdef bytes neg_bytes = negative_prompt.encode('utf-8')
        cdef bytes extra_bytes = extra_args.encode('utf-8')

        cdef sd_adetailer_params_t ad_params
        ad_params.prompt = <const char*>prompt_bytes
        ad_params.negative_prompt = <const char*>neg_bytes
        ad_params.extra_ad_args = <const char*>extra_bytes

        # Only generate_with_params copied the sample params in; without this,
        # detail() ran with the values from construction, and a stale slg_layers
        # pointer after reassignment.
        inpaint_params._params.sample_params = inpaint_params._sample_params._params

        cdef adetailer_ctx_t* ad_ptr = self._ctx
        cdef sd_ctx_t* sd_ptr = sd_ctx._ctx
        cdef sd_image_t input_img = image._image
        cdef sd_img_gen_params_t* gen_ptr = &inpaint_params._params
        cdef sd_image_generation_result_t* out = NULL
        cdef bint ok = False

        # adetail_image drives the diffusion context through several inpaint
        # passes with the GIL released, so it must take the same
        # single-user guard as SDContext.generate().
        if not self._busy_lock.acquire(blocking=False):
            raise RuntimeError("Adetailer is in use by another thread")
        try:
            if self._ctx == NULL:
                raise RuntimeError("Adetailer is closed")
            ad_ptr = self._ctx
            sd_ctx._try_acquire_busy()
            try:
                if sd_ctx._ctx == NULL:
                    raise RuntimeError("SDContext is closed")
                sd_ptr = sd_ctx._ctx
                with nogil:
                    ok = adetail_image(ad_ptr, sd_ptr, input_img, &ad_params,
                                       gen_ptr, &out)
            finally:
                sd_ctx._busy_lock.release()
        finally:
            self._busy_lock.release()

        results = _take_image_result(out) if out != NULL else []
        if not ok:
            raise RuntimeError("Adetailer pass failed")
        # An empty list (no detections) is a legitimate outcome, not an error.
        return results

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False


# =============================================================================
# Version information
# =============================================================================

def version() -> str:
    """Version string of the vendored stable-diffusion.cpp."""
    cdef const char* v = sd_version()
    if v == NULL:
        return ""
    return v.decode('utf-8')


def commit() -> str:
    """Git commit hash of the vendored stable-diffusion.cpp.

    Useful in bug reports, since the vendored revision is otherwise not
    visible from Python.
    """
    cdef const char* c = sd_commit()
    if c == NULL:
        return ""
    return c.decode('utf-8')


# =============================================================================
# Model conversion function
# =============================================================================

def convert_model(
    input_path: str,
    output_path: str,
    output_type: SDType = SDType.F16,
    vae_path: Optional[str] = None,
    tensor_type_rules: Optional[str] = None,
    convert_name: bool = False
) -> bool:
    """
    Convert a model to a different format/quantization.

    Args:
        input_path: Path to input model
        output_path: Path for output model
        output_type: Output quantization type
        vae_path: Path to VAE model (optional)
        tensor_type_rules: Custom tensor type rules (optional)
        convert_name: Convert tensor names (optional)

    Returns:
        True if conversion successful

    Raises:
        FileNotFoundError: If input model not found
        RuntimeError: If conversion fails
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input model not found: {input_path}")

    cdef bytes input_bytes = input_path.encode('utf-8')
    cdef bytes output_bytes = output_path.encode('utf-8')
    cdef bytes vae_bytes
    cdef bytes rules_bytes
    cdef const char* vae_ptr = NULL
    cdef const char* rules_ptr = b""  # sd.cpp builds a std::string from it; NULL segfaults

    if vae_path:
        vae_bytes = vae_path.encode('utf-8')
        vae_ptr = vae_bytes

    if tensor_type_rules:
        rules_bytes = tensor_type_rules.encode('utf-8')
        rules_ptr = rules_bytes

    cdef bint success = convert(
        input_bytes,
        vae_ptr,
        output_bytes,
        <sd_type_t>output_type,
        rules_ptr,
        convert_name
    )

    if not success:
        raise RuntimeError(f"Model conversion failed: {input_path} -> {output_path}")

    return True


def convert_model_with_components(
    output_path: str,
    output_type: SDType = SDType.F16,
    model_path: Optional[str] = None,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    diffusion_model_path: Optional[str] = None,
    vae_path: Optional[str] = None,
    tensor_type_rules: Optional[str] = None,
    convert_name: bool = False,
    n_threads: int = -1
) -> bool:
    """
    Convert a model to a different format/quantization from separate component
    files (diffusion model, text encoders, VAE) rather than a single checkpoint.

    At least one component path must be provided. Any component left as None is
    passed through as NULL and skipped by the converter.

    Args:
        output_path: Path for output model
        output_type: Output quantization type
        model_path: Path to a combined model checkpoint (optional)
        clip_l_path: Path to CLIP-L text encoder (optional)
        clip_g_path: Path to CLIP-G text encoder (optional)
        t5xxl_path: Path to T5-XXL text encoder (optional)
        diffusion_model_path: Path to the diffusion model (optional)
        vae_path: Path to VAE model (optional)
        tensor_type_rules: Custom tensor type rules (optional)
        convert_name: Convert tensor names (optional)
        n_threads: Number of threads for conversion (-1 for auto)

    Returns:
        True if conversion successful

    Raises:
        ValueError: If no component path is provided
        FileNotFoundError: If a provided component path does not exist
        RuntimeError: If conversion fails
    """
    components = {
        "model_path": model_path,
        "clip_l_path": clip_l_path,
        "clip_g_path": clip_g_path,
        "t5xxl_path": t5xxl_path,
        "diffusion_model_path": diffusion_model_path,
        "vae_path": vae_path,
    }
    if not any(components.values()):
        raise ValueError(
            "convert_model_with_components requires at least one component path "
            "(model_path, clip_l_path, clip_g_path, t5xxl_path, "
            "diffusion_model_path, or vae_path)."
        )
    for name, path in components.items():
        if path and not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found: {path}")

    cdef bytes output_bytes = output_path.encode('utf-8')
    cdef bytes model_bytes
    cdef bytes clip_l_bytes
    cdef bytes clip_g_bytes
    cdef bytes t5xxl_bytes
    cdef bytes diffusion_bytes
    cdef bytes vae_bytes
    cdef bytes rules_bytes
    cdef const char* model_ptr = NULL
    cdef const char* clip_l_ptr = NULL
    cdef const char* clip_g_ptr = NULL
    cdef const char* t5xxl_ptr = NULL
    cdef const char* diffusion_ptr = NULL
    cdef const char* vae_ptr = NULL
    cdef const char* rules_ptr = b""  # sd.cpp builds a std::string from it; NULL segfaults

    if model_path:
        model_bytes = model_path.encode('utf-8')
        model_ptr = model_bytes
    if clip_l_path:
        clip_l_bytes = clip_l_path.encode('utf-8')
        clip_l_ptr = clip_l_bytes
    if clip_g_path:
        clip_g_bytes = clip_g_path.encode('utf-8')
        clip_g_ptr = clip_g_bytes
    if t5xxl_path:
        t5xxl_bytes = t5xxl_path.encode('utf-8')
        t5xxl_ptr = t5xxl_bytes
    if diffusion_model_path:
        diffusion_bytes = diffusion_model_path.encode('utf-8')
        diffusion_ptr = diffusion_bytes
    if vae_path:
        vae_bytes = vae_path.encode('utf-8')
        vae_ptr = vae_bytes
    if tensor_type_rules:
        rules_bytes = tensor_type_rules.encode('utf-8')
        rules_ptr = rules_bytes

    if n_threads < 0:
        n_threads = sd_get_num_physical_cores()

    cdef bint success = convert_with_components(
        model_ptr,
        clip_l_ptr,
        clip_g_ptr,
        t5xxl_ptr,
        diffusion_ptr,
        vae_ptr,
        output_bytes,
        <sd_type_t>output_type,
        rules_ptr,
        convert_name,
        n_threads,
        NULL,
        0
    )

    if not success:
        raise RuntimeError(f"Model conversion failed -> {output_path}")

    return True


# =============================================================================
# Importance matrix (imatrix) collection
# =============================================================================

def load_imatrix(imatrix_path: str) -> bool:
    """Load an importance matrix from disk for use during quantization.

    Returns True if the file was loaded successfully.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The file's lengths are inconsistent; sd.cpp does not check them.
    """
    from cyllama.utils.validation import validate_imatrix_file

    validate_imatrix_file(imatrix_path)
    cdef bytes path_bytes = imatrix_path.encode('utf-8')
    return c_load_imatrix(path_bytes)


def save_imatrix(imatrix_path: str) -> None:
    """Save the currently collected importance matrix to disk.

    Raises:
        OSError: The path cannot be written; sd.cpp ignores write errors.
    """
    open(imatrix_path, "ab").close()  # append mode: surfaces errors without truncating
    cdef bytes path_bytes = imatrix_path.encode('utf-8')
    c_save_imatrix(path_bytes)


def enable_imatrix_collection() -> None:
    """Start collecting importance-matrix statistics during generation."""
    c_enable_imatrix_collection()


def disable_imatrix_collection() -> None:
    """Stop collecting importance-matrix statistics."""
    c_disable_imatrix_collection()


# =============================================================================
# Backend device enumeration
# =============================================================================

def list_devices() -> list[tuple[str, str]]:
    """List available ggml backend devices.

    Returns a list of ``(name, description)`` tuples. The ``name`` values are
    the device names accepted by the ``backend`` / ``params_backend`` context
    parameters (and the ``split_mode`` per-module assignment specs).
    """
    cdef size_t needed = sd_list_devices(NULL, 0)
    if needed == 0:
        return []
    # +1 for the NUL terminator, which sd_list_devices excludes from the count.
    cdef size_t buf_size = needed + 1
    cdef char* buf = <char*>malloc(buf_size)
    if buf == NULL:
        raise MemoryError("Failed to allocate buffer for device list")
    try:
        sd_list_devices(buf, buf_size)
        raw = buf[:needed].decode('utf-8')
    finally:
        free(buf)

    devices = []
    for line in raw.splitlines():
        if not line:
            continue
        name, _, description = line.partition('\t')
        devices.append((name, description))
    return devices


# =============================================================================
# Preprocessing functions
# =============================================================================

def canny_preprocess(
    image: SDImage,
    high_threshold: float = 0.8,
    low_threshold: float = 0.1,
    weak: float = 0.5,
    strong: float = 1.0,
    inverse: bool = False
) -> bool:
    """
    Apply Canny edge detection preprocessing to an image.

    This is useful for ControlNet conditioning.

    Args:
        image: Input image (modified in-place)
        high_threshold: High threshold for edge detection
        low_threshold: Low threshold for edge detection
        weak: Weak edge value
        strong: Strong edge value
        inverse: Invert the result

    Returns:
        True if preprocessing successful
    """
    if not image.is_valid:
        # upstream GGML_ASSERTs on an empty image
        raise ValueError("Image has no valid data")
    cdef bint success = preprocess_canny(
        image._image,
        high_threshold,
        low_threshold,
        weak,
        strong,
        inverse
    )
    return success


# =============================================================================
# Preview callback support
# =============================================================================

cdef object _preview_callback = None

cdef void _preview_callback_wrapper(int step, int frame_count, sd_image_t* frames, cpp_bool is_noisy, void* data) noexcept with gil:
    """Internal wrapper for preview callback.

    LIFETIME WARNING (do not retain): the `frames` pointer and every byte it
    references are owned by stable-diffusion.cpp's preview path and remain
    valid ONLY for the duration of this callback invocation. The next
    diffusion step reuses the same buffer; a later invocation after
    generation completes frees it. The `SDImage` wrappers built below are
    constructed with `owns_data=False` and alias the buffer directly --
    they read fine inside the user callback but become use-after-free the
    moment this function returns.

    Consequence for downstream callers: if the user callback stores a
    reference (e.g. `self._last_frame = frames[0]`, or appends to a list
    that outlives the callback), any subsequent attribute access on that
    SDImage reads freed/recycled memory. The user-callback contract is:
    consume immediately, or copy via `img.to_numpy().copy()` / `img.save(path)`
    before returning. After it returns, the wrappers are invalidated
    (`is_valid` is False) so a kept frame raises instead of reading freed memory.

    Exceptions from the user callback are swallowed (passed silently)
    because raising across the C boundary is undefined behaviour even
    under `noexcept with gil`.
    """
    global _preview_callback
    cdef int i
    if _preview_callback is not None:
        try:
            # Convert frames to Python list. owns_data=False is critical:
            # see the lifetime warning above. We do NOT copy the bytes here
            # because the typical preview workflow (display, save) is
            # synchronous within the callback body.
            frame_list = []
            for i in range(frame_count):
                img = SDImage._from_c_image(frames[i], owns_data=False)
                frame_list.append(img)
            try:
                _preview_callback(step, frame_list, bool(is_noisy))
            finally:
                # The buffer is reused or freed after this returns; a frame the
                # callback kept would read it. Clearing data makes every
                # accessor raise instead (is_valid is False).
                for img in frame_list:
                    (<SDImage>img)._image.data = NULL
        except BaseException:
            traceback.print_exc()


def set_preview_callback(
    callback: Optional[Callable[[int, List[SDImage], bool], None]],
    mode: PreviewMode = PreviewMode.NONE,
    interval: int = 1,
    denoised: bool = True,
    noisy: bool = False
) -> None:
    """
    Set a callback for generation previews.

    The callback receives:
    - step: Current step number
    - frames: List of preview images
    - is_noisy: Whether the preview is noisy (not denoised)

    Args:
        callback: Callback function or None to disable
        mode: Preview mode (NONE, PROJ, TAE, VAE)
        interval: How often to call the callback (every N steps)
        denoised: Include denoised previews
        noisy: Include noisy previews

    .. warning::
        The ``SDImage`` instances passed in ``frames`` alias buffers owned
        by stable-diffusion.cpp and are valid **only for the duration of
        this callback**. The next diffusion step reuses the same buffer.
        A frame kept past the callback is invalidated (``is_valid`` is
        False; accessors raise). To keep one, copy it inside the callback
        (``img.save(path)`` or ``img.to_numpy().copy()``). Exceptions raised
        inside the callback are printed and swallowed.
    """
    global _preview_callback
    _preview_callback = callback

    if callback is None:
        sd_set_preview_callback(NULL, PREVIEW_NONE, 1, False, False, NULL)
    else:
        sd_set_preview_callback(
            _preview_callback_wrapper,
            <preview_t>mode,
            interval,
            denoised,
            noisy,
            NULL
        )


# =============================================================================
# Convenience functions
# =============================================================================

def text_to_images(
    model_path: str,
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    batch_count: int = 1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    taesd_path: Optional[str] = None,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    control_net_path: Optional[str] = None,
    clip_skip: int = -1,
    eta: float = float('inf'),
    slg_scale: float = 0.0,
    vae_tiling: bool = False,
    hires_fix: bool = False,
    hires_scale: float = 2.0,
    diffusion_flash_attn: bool = False,
    backend: Optional[str] = None,
    params_backend: Optional[str] = None
) -> List[SDImage]:
    """
    Generate a batch of image variants from a text prompt (convenience function).

    Each image in the batch uses an incremented seed, producing different
    variants of the same prompt. This creates a context, generates images,
    and cleans up automatically. For generating multiple images with the
    same model, use SDContext directly.

    Args:
        model_path: Path to model file
        prompt: Text prompt
        negative_prompt: Negative prompt
        width: Output width
        height: Output height
        seed: Random seed (-1 for random)
        batch_count: Number of image variants to generate
        sample_steps: Diffusion steps
        cfg_scale: CFG scale
        sample_method: Sampling method
        scheduler: Noise scheduler
        n_threads: Number of threads
        vae_path: Path to VAE (optional)
        taesd_path: Path to TAESD for fast previews
        clip_l_path: Path to CLIP-L (for SDXL/SD3)
        clip_g_path: Path to CLIP-G (for SDXL/SD3)
        t5xxl_path: Path to T5-XXL (for SD3/FLUX)
        control_net_path: Path to ControlNet model
        clip_skip: CLIP skip layers
        eta: Eta for DDIM-like samplers
        slg_scale: Skip layer guidance scale (0 = disabled)
        vae_tiling: Enable VAE tiling for large images
        hires_fix: Enable hires-fix two-pass generation (latent upscale)
        hires_scale: Hires-fix upscale factor (default 2.0)
        diffusion_flash_attn: Use flash attention
        backend: Compute-backend assignment spec (e.g. "cuda0", "te=cpu")
        params_backend: Weight-residency assignment spec (e.g. "te=cpu,vae=cpu");
            the replacement for the removed keep_clip_on_cpu / keep_vae_on_cpu flags

    Returns:
        List of generated SDImage objects
    """
    params = SDContextParams(
        model_path=model_path,
        vae_path=vae_path,
        clip_l_path=clip_l_path,
        clip_g_path=clip_g_path,
        t5xxl_path=t5xxl_path,
        n_threads=n_threads
    )

    # Set additional context params
    if taesd_path:
        params.taesd_path = taesd_path
    if control_net_path:
        params.control_net_path = control_net_path
    if backend:
        params.backend = backend
    if params_backend:
        params.params_backend = params_backend
    params.diffusion_flash_attn = diffusion_flash_attn

    with SDContext(params) as ctx:
        return ctx.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            seed=seed,
            batch_count=batch_count,
            sample_steps=sample_steps,
            cfg_scale=cfg_scale,
            sample_method=sample_method,
            scheduler=scheduler,
            eta=eta,
            slg_scale=slg_scale,
            vae_tiling=vae_tiling,
            hires_fix=hires_fix,
            hires_scale=hires_scale,
            clip_skip=clip_skip
        )


def text_to_image(
    model_path: str,
    prompt: str,
    negative_prompt: str = "",
    width: int = 512,
    height: int = 512,
    seed: int = -1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    taesd_path: Optional[str] = None,
    clip_l_path: Optional[str] = None,
    clip_g_path: Optional[str] = None,
    t5xxl_path: Optional[str] = None,
    control_net_path: Optional[str] = None,
    clip_skip: int = -1,
    eta: float = float('inf'),
    slg_scale: float = 0.0,
    vae_tiling: bool = False,
    hires_fix: bool = False,
    hires_scale: float = 2.0,
    diffusion_flash_attn: bool = False,
    backend: Optional[str] = None,
    params_backend: Optional[str] = None
) -> SDImage:
    """
    Generate a single image from a text prompt (convenience function).

    This creates a context, generates one image, and cleans up automatically.
    For generating multiple image variants, use text_to_images() instead.

    Args:
        model_path: Path to model file
        prompt: Text prompt
        negative_prompt: Negative prompt
        width: Output width
        height: Output height
        seed: Random seed (-1 for random)
        sample_steps: Diffusion steps
        cfg_scale: CFG scale
        sample_method: Sampling method
        scheduler: Noise scheduler
        n_threads: Number of threads
        vae_path: Path to VAE (optional)
        taesd_path: Path to TAESD for fast previews
        clip_l_path: Path to CLIP-L (for SDXL/SD3)
        clip_g_path: Path to CLIP-G (for SDXL/SD3)
        t5xxl_path: Path to T5-XXL (for SD3/FLUX)
        control_net_path: Path to ControlNet model
        clip_skip: CLIP skip layers
        eta: Eta for DDIM-like samplers
        slg_scale: Skip layer guidance scale (0 = disabled)
        vae_tiling: Enable VAE tiling for large images
        hires_fix: Enable hires-fix two-pass generation (latent upscale)
        hires_scale: Hires-fix upscale factor (default 2.0)
        diffusion_flash_attn: Use flash attention
        backend: Compute-backend assignment spec (e.g. "cuda0", "te=cpu")
        params_backend: Weight-residency assignment spec (e.g. "te=cpu,vae=cpu");
            the replacement for the removed keep_clip_on_cpu / keep_vae_on_cpu flags

    Returns:
        A single generated SDImage object
    """
    return text_to_images(
        model_path=model_path,
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        seed=seed,
        batch_count=1,
        sample_steps=sample_steps,
        cfg_scale=cfg_scale,
        sample_method=sample_method,
        scheduler=scheduler,
        n_threads=n_threads,
        vae_path=vae_path,
        taesd_path=taesd_path,
        clip_l_path=clip_l_path,
        clip_g_path=clip_g_path,
        t5xxl_path=t5xxl_path,
        control_net_path=control_net_path,
        clip_skip=clip_skip,
        eta=eta,
        slg_scale=slg_scale,
        vae_tiling=vae_tiling,
        hires_fix=hires_fix,
        hires_scale=hires_scale,
        diffusion_flash_attn=diffusion_flash_attn,
        backend=backend,
        params_backend=params_backend,
    )[0]


def image_to_image(
    model_path: str,
    init_image: Union[SDImage, str],
    prompt: str,
    negative_prompt: str = "",
    strength: float = 0.75,
    seed: int = -1,
    sample_steps: int = 20,
    cfg_scale: float = 7.0,
    sample_method: SampleMethod = SampleMethod.COUNT,
    scheduler: Scheduler = Scheduler.COUNT,
    n_threads: int = -1,
    vae_path: Optional[str] = None,
    clip_skip: int = -1
) -> List[SDImage]:
    """
    Generate images from an initial image (img2img).

    Args:
        model_path: Path to model file
        init_image: Initial image (SDImage or path to image file)
        prompt: Text prompt
        negative_prompt: Negative prompt
        strength: Denoising strength (0.0-1.0)
        seed: Random seed
        sample_steps: Diffusion steps
        cfg_scale: CFG scale
        sample_method: Sampling method
        scheduler: Noise scheduler
        n_threads: Number of threads
        vae_path: Path to VAE
        clip_skip: CLIP skip layers

    Returns:
        List of generated SDImage objects
    """
    # Load image if path provided
    if isinstance(init_image, str):
        init_image = SDImage.load(init_image)

    params = SDContextParams(
        model_path=model_path,
        vae_path=vae_path,
        n_threads=n_threads,
    )

    with SDContext(params) as ctx:
        return ctx.generate(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=init_image.width,
            height=init_image.height,
            seed=seed,
            sample_steps=sample_steps,
            cfg_scale=cfg_scale,
            sample_method=sample_method,
            scheduler=scheduler,
            init_image=init_image,
            strength=strength,
            clip_skip=clip_skip
        )
