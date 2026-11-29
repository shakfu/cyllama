"""Regression tests for stable-diffusion fixes from the pre-1.0 media review."""

import os

import pytest

np = pytest.importorskip("numpy")
sd = pytest.importorskip("cyllama.sd.stable_diffusion")

from conftest import MODELS_DIR  # noqa: E402

SD15 = MODELS_DIR / "v1-5-pruned-emaonly.q8_0.gguf"


def test_canny_on_empty_image_raises():
    # upstream GGML_ASSERTed and aborted the process
    with pytest.raises(ValueError):
        sd.canny_preprocess(sd.SDImage())


@pytest.mark.skipif(not SD15.exists(), reason=f"model not found: {SD15}")
@pytest.mark.parametrize("shape", [(64, 64), (64, 64, 2)])
def test_gray_init_image_generates(shape):
    # ensure_image_tensor_channels GGML_ABORTs on a 1- or 2-channel init image; sd-cli promotes at load
    p = sd.SDContextParams(model_path=str(SD15))
    p.n_threads = os.cpu_count() or 4
    with sd.SDContext(p) as ctx:
        init = sd.SDImage.from_numpy(np.full(shape, 128, np.uint8))
        imgs = ctx.generate(prompt="x", width=64, height=64, sample_steps=1, init_image=init, strength=0.5)
    assert imgs[0].shape == (64, 64, 3)


def _run_cli(monkeypatch, argv):
    import cyllama.sd.__main__ as cli

    calls = {}

    class FakeImage:
        width, height = 64, 64

        @staticmethod
        def load(path, channels=0):
            calls.setdefault("load", []).append((path, channels))
            return FakeImage()

        def save(self, path):
            pass

    class FakeCtx:
        def __init__(self, params):
            pass

        def generate_video(self, **kw):
            calls["video"] = kw
            return []

        def generate(self, **kw):
            calls["generate"] = kw
            return []

    monkeypatch.setattr(sd, "SDContext", FakeCtx)
    monkeypatch.setattr(sd, "SDImage", FakeImage)
    monkeypatch.setattr(cli, "save_video_frames", lambda *a, **k: None)
    monkeypatch.setenv("CYLLAMA_SD_NO_ISOLATE", "1")
    monkeypatch.setattr("sys.argv", ["sd", *argv])
    cli.main()
    return calls


def test_inpaint_passes_slg_scale_and_loads_mask_as_one_channel(monkeypatch):
    calls = _run_cli(
        monkeypatch, ["inpaint", "-m", "m.gguf", "-p", "x", "-i", "a.png", "--mask", "m.png", "--slg-scale", "2.5"]
    )
    assert calls["generate"]["slg_scale"] == 2.5
    assert ("m.png", 1) in calls["load"]


def test_video_passes_flow_shift(monkeypatch):
    calls = _run_cli(monkeypatch, ["video", "-m", "m.gguf", "-p", "x", "--flow-shift", "3.0"])
    assert calls["video"]["flow_shift"] == 3.0
