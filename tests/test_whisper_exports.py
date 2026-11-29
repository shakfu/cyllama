"""cyllama.whisper exports the WAV loader and resampler used in the README."""

import wave
from array import array

from cyllama.whisper import load_wav_file, resample_audio


def test_load_and_resample_stereo_wav(tmp_path):
    path = tmp_path / "a.wav"
    frames = array("h", [16384, -16384] * 8000)  # 1 s of 2-channel 16-bit at 8 kHz
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(frames.tobytes())

    samples, rate = load_wav_file(str(path))
    assert rate == 8000
    assert len(samples) == 8000
    assert all(s == 0.0 for s in samples)  # channels averaged to mono

    out = resample_audio(samples, rate)
    assert isinstance(out, array) and out.typecode == "f"
    assert abs(len(out) - 16000) <= 1
