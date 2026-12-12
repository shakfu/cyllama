"""
Pytest configuration and shared fixtures for cyllama tests.

This module provides:
- Model path fixture (already heavily used)
- LLM instances with proper resource cleanup
- Generation config presets
- Custom pytest markers
"""

import faulthandler
import os
import sys
from pathlib import Path

import pytest

# Anchor every path to this file rather than the cwd. The suite is invoked from
# the repo root, from tests/ and from cibuildwheel's container, and a
# cwd-relative anchor makes whole files skip themselves depending on which --
# silently, since a missing asset is a skip rather than an error. It also made
# the two whisper fixtures unsatisfiable together: the model resolved only from
# the repo root and the audio only from tests/, so any test wanting both always
# skipped, whichever directory pytest ran in.
TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
MODELS_DIR = Path(os.environ.get("CYLLAMA_MODELS_DIR", ROOT / "models"))
SAMPLES_DIR = TESTS_DIR / "samples"

# Default model path constant (for use in subprocesses where fixtures aren't available)
DEFAULT_MODEL = str(MODELS_DIR / "Llama-3.2-1B-Instruct-Q8_0.gguf")

# gemma-4 vision model: the first quant present, else the Q4 name so skip reasons stay stable
GEMMA4_MODEL = next(
    (p for q in ("Q4_K_M", "Q5_K_M") if (p := MODELS_DIR / f"gemma-4-E4B-it-{q}.gguf").exists()),
    MODELS_DIR / "gemma-4-E4B-it-Q4_K_M.gguf",
)
GEMMA4_MMPROJ = MODELS_DIR / "mmproj-gemma-4-E4B-it-BF16.gguf"


# =============================================================================
# Core Fixtures
# =============================================================================


@pytest.fixture(scope="session", autouse=True)
def _load_ggml_backends():
    """Register ggml backends once, as an application must in a GGML_BACKEND_DL build.

    Dynamic Linux builds (and wheels) start with no backend; tests that call the
    low-level API directly would otherwise fail with "no backends are loaded".
    """
    from cyllama.llama.llama_cpp import ggml_backend_load_all

    ggml_backend_load_all()


@pytest.fixture(scope="module")
def model_path() -> str:
    """
    Provide the path to the default test model.

    This fixture is module-scoped to avoid repeated path construction.
    Heavily used across test files.

    Returns:
        Absolute path to the test model file.
    """
    return DEFAULT_MODEL


@pytest.fixture(scope="module")
def model_exists(model_path: str) -> bool:
    """Check if the test model exists."""
    return Path(model_path).exists()


@pytest.fixture
def whisper_model_path() -> str:
    """Path to the whisper test model, or skip if it is not downloaded."""
    model_path = MODELS_DIR / "ggml-base.en.bin"
    if not model_path.exists():
        pytest.skip(f"Whisper model not found at {model_path}")
    return str(model_path)


@pytest.fixture
def sample_audio_path() -> str:
    """Path to the bundled jfk.wav sample, or skip if it is missing."""
    audio_path = SAMPLES_DIR / "jfk.wav"
    if not audio_path.exists():
        pytest.skip(f"Sample audio not found at {audio_path}")
    return str(audio_path)


# =============================================================================
# LLM Instance Fixtures with Cleanup
# =============================================================================


@pytest.fixture(scope="function")
def llm(model_path: str):
    """
    Provide an LLM instance with automatic cleanup.

    Creates a new LLM instance for each test function and ensures
    proper cleanup of resources (GPU memory, contexts) after the
    test completes.

    Yields:
        An LLM instance configured for testing (low max_tokens for speed).

    Example:
        def test_generation(llm):
            response = llm("What is 2+2?")
            assert "4" in response.text
    """
    from cyllama import LLM, GenerationConfig

    config = GenerationConfig(max_tokens=64, temperature=0.7)
    gen = LLM(model_path, config=config)
    yield gen
    gen.close()


@pytest.fixture(scope="function")
def llm_deterministic(model_path: str):
    """
    Provide an LLM instance with deterministic settings.

    Uses temperature=0 for greedy sampling - useful for tests
    that need reproducible output.

    Yields:
        An LLM instance with greedy sampling.
    """
    from cyllama import LLM, GenerationConfig

    config = GenerationConfig(
        max_tokens=64,
        temperature=0.0,
    )
    gen = LLM(model_path, config=config)
    yield gen
    gen.close()


@pytest.fixture(scope="module")
def llm_shared(model_path: str):
    """
    Provide a shared LLM instance for module-level reuse.

    Loads the model once per test module, improving performance
    when multiple tests need the same model. Use when tests don't
    need isolated LLM state.

    Yields:
        A shared LLM instance.
    """
    from cyllama import LLM, GenerationConfig

    config = GenerationConfig(max_tokens=128, temperature=0.7)
    gen = LLM(model_path, config=config)
    yield gen
    gen.close()


# =============================================================================
# SD Context Fixtures with Cleanup
# =============================================================================


@pytest.fixture
def sd_ctx_factory():
    """
    Factory fixture that constructs SDContext instances with automatic cleanup.

    SDContext holds ~4-6GB of Metal/ggml state per instance. Letting multiple
    instances survive simultaneously in the same test process crashes macOS
    Metal after ~5 cycles because cumulative Metal working-set pressure
    exceeds the GPU's recommended working set. The crash manifests as either
    a clean RuntimeError("Image generation failed") from the v0.2.3 validation
    guardrail, or a hard Fatal Python error abort from native code, depending
    on which failure path fires first.

    This fixture centralizes the forced-cleanup pattern. Tests that use it
    get automatic `del + gc.collect()` at teardown and do not need to
    remember the manual pattern in their test body.

    Usage:
        def test_something(sd_ctx_factory):
            from cyllama.sd import SDContext, SDContextParams

            params = SDContextParams()
            params.model_path = "models/sd_xl_turbo_1.0.q8_0.gguf"
            ctx = sd_ctx_factory(params)
            assert ctx.is_valid
            # No manual cleanup needed; teardown releases ctx + gc.collect()

    The fixture is function-scoped so every test gets a fresh cleanup cycle.
    If a test needs multiple contexts (e.g. to exercise a regression that
    requires two), call the factory multiple times -- all of them will be
    released on teardown.

    See docs/dev/test-cleanup.md for the full diagnosis and the 5-cycle
    reproducer that motivated this fixture.

    Yields:
        A callable `make(params) -> SDContext` that constructs and tracks
        SDContext instances for automatic teardown.
    """
    import gc

    created: list = []

    def make(params):
        from cyllama.sd import SDContext

        ctx = SDContext(params)
        created.append(ctx)
        return ctx

    yield make

    # Drop the factory's references, then force a collection cycle so
    # native cleanup runs deterministically before the next test starts.
    # Order matters: clear() first so the only remaining refs (if any) are
    # in the test frame, which pytest releases on return; gc.collect() then
    # finalizes everything.
    created.clear()
    gc.collect()


# =============================================================================
# Generation Config Fixtures
# =============================================================================


@pytest.fixture
def fast_config():
    """GenerationConfig optimized for fast testing (low max_tokens)."""
    from cyllama import GenerationConfig

    return GenerationConfig(max_tokens=32, temperature=0.7, n_gpu_layers=99)


@pytest.fixture
def deterministic_config():
    """GenerationConfig for deterministic output (temperature=0)."""
    from cyllama import GenerationConfig

    return GenerationConfig(max_tokens=64, temperature=0.0)


# =============================================================================
# Helper Fixtures
# =============================================================================


@pytest.fixture
def chat_messages():
    """Sample chat messages for testing chat() function."""
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2+2?"},
    ]


@pytest.fixture
def multi_turn_messages():
    """Multi-turn chat messages for conversation testing."""
    return [
        {"role": "system", "content": "You are a math tutor."},
        {"role": "user", "content": "What is 5 + 3?"},
        {"role": "assistant", "content": "5 + 3 equals 8."},
        {"role": "user", "content": "And if I add 2 more?"},
    ]


# =============================================================================
# Pytest Markers and Hooks
# =============================================================================


# faulthandler_timeout (pyproject.toml) covers tests only. A hang during
# collection dumps stacks and exits after this many seconds.
COLLECTION_TIMEOUT = 900
_collection_timer_fd: int | None = None


def pytest_configure(config):
    """Register custom markers and start the collection timer."""
    config.addinivalue_line("markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "requires_model: marks tests that require the test model")
    config.addinivalue_line("markers", "gpu: marks tests that require GPU acceleration")

    # Started here, not at import: conftest is imported while pytest captures
    # fd 2, and exit=True would discard a dump written into the capture.
    global _collection_timer_fd
    _collection_timer_fd = os.dup(sys.stderr.fileno())
    faulthandler.dump_traceback_later(COLLECTION_TIMEOUT, exit=True, file=_collection_timer_fd)


def pytest_collection_finish(session):
    global _collection_timer_fd
    if _collection_timer_fd is not None:
        faulthandler.cancel_dump_traceback_later()
        os.close(_collection_timer_fd)
        _collection_timer_fd = None


def pytest_collection_modifyitems(config, items):
    """Auto-skip tests that require the model if it doesn't exist.

    This automatically detects tests using model-related fixtures:
    - model_path
    - llm
    - llm_deterministic
    - llm_shared

    Tests can also be explicitly marked with @pytest.mark.requires_model.
    """
    model_file = Path(DEFAULT_MODEL)

    # Fixtures that require the model to exist
    model_fixtures = {"model_path", "llm", "llm_deterministic", "llm_shared"}

    # CI sets this where the model is provisioned, so a missing model fails the
    # run instead of silently skipping every model test.
    if not model_file.exists() and os.environ.get("CYLLAMA_REQUIRE_MODELS") == "1":
        raise pytest.UsageError(f"CYLLAMA_REQUIRE_MODELS=1 but test model is missing: {model_file}")

    if not model_file.exists():
        skip_no_model = pytest.mark.skip(reason="Model file not found")
        for item in items:
            # Skip if explicitly marked
            if "requires_model" in item.keywords:
                item.add_marker(skip_no_model)
                continue

            # Skip if test uses any model-related fixture
            if hasattr(item, "fixturenames"):
                if model_fixtures & set(item.fixturenames):
                    item.add_marker(skip_no_model)
