#!/usr/bin/env python3
"""
Whisper CLI - Python wrapper for whisper.cpp CLI functionality.

This module provides a command-line interface equivalent to the whisper.cpp CLI,
using the cyllama Whisper wrapper for transcription functionality.
"""

import argparse
import sys
import os
import json
import wave
from array import array
from collections.abc import Sequence
from pathlib import Path

from ..utils.platform import resolve_n_threads
from typing import Any, List, Optional, Tuple

# Import the whisper module (use: python -m cyllama.whisper.cli).
# whisper_cpp is a Cython-compiled extension; the runtime import works
# but mypy can't see the .so as a package attribute. Bind the module
# through importlib + an Any annotation so attribute access (e.g.
# wh.WhisperContext) typechecks as Any rather than failing static
# analysis at every reference.
import importlib

wh: Any = importlib.import_module(".whisper_cpp", package=__package__)


class WhisperParams:
    """Parameters for Whisper CLI, equivalent to whisper_params struct."""

    def __init__(self) -> None:
        # Basic parameters
        # Physical cores; threading.active_count() counted Python threads, usually 1.
        self.n_threads = resolve_n_threads(-1)
        self.n_processors = 1
        self.offset_t_ms = 0
        self.offset_n = 0
        self.duration_ms = 0
        self.progress_step = 5
        self.max_context = -1
        self.max_len = 0
        self.best_of = 5  # Default from whisper
        self.beam_size = 5  # Default from whisper
        self.audio_ctx = 0

        # Thresholds
        self.word_thold = 0.01
        self.entropy_thold = 2.40
        self.logprob_thold = -1.00
        self.no_speech_thold = 0.6
        self.grammar_penalty = 100.0
        self.temperature = 0.0
        self.temperature_inc = 0.2

        # Boolean flags
        self.debug_mode = False
        self.translate = False
        self.detect_language = False
        self.diarize = False
        self.tinydiarize = False
        self.split_on_word = False
        self.no_fallback = False
        self.output_txt = False
        self.output_vtt = False
        self.output_srt = False
        self.output_wts = False
        self.output_csv = False
        self.output_jsn = False
        self.output_jsn_full = False
        self.output_lrc = False
        self.no_prints = False
        self.print_special = False
        self.print_colors = False
        self.print_confidence = False
        self.print_progress = False
        self.no_timestamps = False
        self.log_score = False
        self.use_gpu = True
        self.flash_attn = True
        self.suppress_nst = False
        self.verbose = False

        # String parameters
        self.language = "en"
        self.prompt = ""
        self.model = "models/ggml-base.en.bin"
        self.grammar = ""
        self.grammar_rule = ""
        self.tdrz_speaker_turn = " [SPEAKER_TURN]"
        self.suppress_regex = ""
        self.openvino_encode_device = "CPU"
        self.dtw = ""

        # File lists
        self.fname_inp: List[str] = []
        self.fname_out: List[str] = []

        # VAD parameters
        self.vad = False
        self.vad_model = ""
        self.vad_threshold = 0.5
        self.vad_min_speech_duration_ms = 250
        self.vad_min_silence_duration_ms = 100
        self.vad_max_speech_duration_s = float("inf")
        self.vad_speech_pad_ms = 30
        self.vad_samples_overlap = 0.1


def load_wav_file(filepath: str) -> Tuple["array[float]", int]:
    """Load a WAV file and return samples as a float32 array and sample rate.

    Returns a stdlib ``array('f')`` rather than a numpy array: it is already
    the float32, C-contiguous, buffer-protocol layout ``WhisperContext.full``
    wants, and it keeps this module -- and so the ``cyllama transcribe``
    entry point -- free of any third-party import.
    """
    with wave.open(filepath, "rb") as wav_file:
        frames = wav_file.readframes(-1)
        sound_info = wav_file.getparams()

    # Decode into a typed array: a list of Python floats is ~32 bytes per
    # sample (57.6M objects for an hour at 16 kHz) before the float32 copy.
    width = sound_info.sampwidth
    raw: Any
    if width == 1:
        raw, offset, scale = array("B", frames), 128, 1 / 128.0
    elif width == 2:
        raw, offset, scale = array("h"), 0, 1 / 32768.0
        raw.frombytes(frames)
    elif width == 3:
        # no 24-bit array type; widen to 32 bits with the sample in the high bytes
        raw, offset, scale = array("i"), 0, 1 / 2147483648.0
        raw.frombytes(b"".join(b"\x00" + frames[i : i + 3] for i in range(0, len(frames) - 2, 3)))
    elif width == 4:
        raw, offset, scale = array("i"), 0, 1 / 2147483648.0
        raw.frombytes(frames)
    else:
        raise ValueError(f"Unsupported sample width: {width}")
    if width > 1 and sys.byteorder == "big":
        raw.byteswap()  # WAV data is little-endian

    # Samples are interleaved per frame; whisper takes mono, so average the channels.
    n_ch = sound_info.nchannels
    if n_ch > 1:
        n_frames = len(raw) // n_ch
        samples = array("f", ((sum(raw[f * n_ch : (f + 1) * n_ch]) / n_ch - offset) * scale for f in range(n_frames)))
    else:
        samples = array("f", ((x - offset) * scale for x in raw))
    return samples, sound_info.framerate


def resample_audio(samples: Sequence[float], orig_sr: int, target_sr: int = 16000) -> "array[float]":
    """Simple resampling using linear interpolation.

    Accepts any float sequence (a numpy array included) and always returns a
    stdlib ``array('f')``. This is the hand-rolled equivalent of the former
    ``np.interp`` over ``linspace(0, n - 1, new_length)``: sample j reads at
    ``j * (n - 1) / (new_length - 1)`` and blends its two neighbours.
    """
    if orig_sr == target_sr:
        if isinstance(samples, array) and samples.typecode == "f":
            return samples
        return array("f", samples)

    n = len(samples)
    if n == 0:
        return array("f")

    # Calculate the ratio
    ratio = orig_sr / target_sr
    new_length = int(n / ratio)
    if new_length <= 0:
        return array("f")
    if new_length == 1 or n == 1:
        return array("f", [float(samples[0])])

    resampled = array("f", bytes(4 * new_length))
    step = (n - 1) / (new_length - 1)
    for j in range(new_length):
        x = j * step
        i = int(x)
        if i >= n - 1:
            resampled[j] = float(samples[n - 1])
        else:
            left = float(samples[i])
            resampled[j] = left + (x - i) * (float(samples[i + 1]) - left)
    return resampled


def escape_string_json(text: str) -> str:
    """Escape string for JSON output."""
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def escape_string_csv(text: str) -> str:
    """Escape string for CSV output."""
    return text.replace('"', '""')


def format_timestamp(t: int, always_include_hours: bool = False, decimal_marker: str = ",") -> str:
    """Format timestamp in HH:MM:SS,mmm format."""
    msec = t * 10
    hr = msec // (1000 * 60 * 60)
    msec -= hr * (1000 * 60 * 60)
    min = msec // (1000 * 60)
    msec -= min * (1000 * 60)
    sec = msec // 1000
    msec -= sec * 1000

    if always_include_hours or hr > 0:
        return f"{hr:02d}:{min:02d}:{sec:02d}{decimal_marker}{msec:03d}"
    else:
        return f"{min:02d}:{sec:02d}{decimal_marker}{msec:03d}"


def output_txt(ctx: wh.WhisperContext, params: WhisperParams, output_file: Any) -> None:
    """Output transcription as plain text."""
    n_segments = ctx.full_n_segments()

    for i in range(n_segments):
        text = ctx.full_get_segment_text(i)
        if params.no_timestamps:
            print(text.strip(), file=output_file)
        else:
            t0 = ctx.full_get_segment_t0(i)
            t1 = ctx.full_get_segment_t1(i)
            print(f"[{format_timestamp(t0)} --> {format_timestamp(t1)}] {text.strip()}", file=output_file)


def output_vtt(ctx: wh.WhisperContext, params: WhisperParams, output_file: Any) -> None:
    """Output transcription in WebVTT format."""
    print("WEBVTT", file=output_file)
    print("", file=output_file)

    n_segments = ctx.full_n_segments()

    for i in range(n_segments):
        text = ctx.full_get_segment_text(i).strip()
        t0 = ctx.full_get_segment_t0(i)
        t1 = ctx.full_get_segment_t1(i)

        print(
            f"{format_timestamp(t0, decimal_marker='.')} --> {format_timestamp(t1, decimal_marker='.')}",
            file=output_file,
        )
        print(text, file=output_file)
        print("", file=output_file)


def output_srt(ctx: wh.WhisperContext, params: WhisperParams, output_file: Any) -> None:
    """Output transcription in SRT format."""
    n_segments = ctx.full_n_segments()

    for i in range(n_segments):
        text = ctx.full_get_segment_text(i).strip()
        t0 = ctx.full_get_segment_t0(i)
        t1 = ctx.full_get_segment_t1(i)

        print(f"{i + 1}", file=output_file)
        print(f"{format_timestamp(t0)} --> {format_timestamp(t1)}", file=output_file)
        print(text, file=output_file)
        print("", file=output_file)


def output_csv(ctx: wh.WhisperContext, params: WhisperParams, output_file: Any) -> None:
    """Output transcription in CSV format."""
    print("start,end,text", file=output_file)

    n_segments = ctx.full_n_segments()

    for i in range(n_segments):
        text = ctx.full_get_segment_text(i).strip()
        text_escaped = escape_string_csv(text)
        t0 = ctx.full_get_segment_t0(i)
        t1 = ctx.full_get_segment_t1(i)

        # Convert to milliseconds
        t0_ms = t0 * 10
        t1_ms = t1 * 10

        print(f'{t0_ms},{t1_ms},"{text_escaped}"', file=output_file)


# whisper-cli's --dtw names; each maps to WhisperAheadsPreset.<NAME upper, dots as underscores>.
DTW_PRESETS = [
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large.v1",
    "large.v2",
    "large.v3",
    "large.v3.turbo",
]


def create_context_params(params: WhisperParams) -> Any:
    """Build WhisperContextParams from the GPU, flash-attention and DTW options."""
    cparams = wh.WhisperContextParams()
    cparams.use_gpu = params.use_gpu
    cparams.flash_attn = params.flash_attn
    if params.dtw:
        cparams.dtw_token_timestamps = True
        cparams.dtw_aheads_preset = getattr(wh.WhisperAheadsPreset, params.dtw.upper().replace(".", "_"))
    return cparams


def output_json(ctx: wh.WhisperContext, params: WhisperParams, output_file: Any, full: bool = False) -> None:
    """Output transcription in JSON format."""
    result: dict[str, Any] = {"text": "", "segments": []}

    n_segments = ctx.full_n_segments()

    # Build full text
    full_text = ""
    for i in range(n_segments):
        text = ctx.full_get_segment_text(i)
        full_text += text

    result["text"] = full_text.strip()

    # Build segments
    for i in range(n_segments):
        text = ctx.full_get_segment_text(i).strip()
        t0 = ctx.full_get_segment_t0(i)
        t1 = ctx.full_get_segment_t1(i)

        # Convert to seconds
        t0_s = t0 * 0.01
        t1_s = t1 * 0.01

        segment = {
            "id": i,
            "seek": 0,  # Not implemented in basic version
            "start": t0_s,
            "end": t1_s,
            "text": text,
            "tokens": [],
            "temperature": params.temperature,
            "avg_logprob": 0.0,  # Not implemented in basic version
            "compression_ratio": 0.0,  # Not implemented in basic version
            "no_speech_prob": ctx.full_get_segment_no_speech_prob(i)
            if hasattr(ctx, "full_get_segment_no_speech_prob")
            else 0.0,
        }

        if full:
            # Add token-level information
            n_tokens = ctx.full_n_tokens(i)
            tokens = []
            for j in range(n_tokens):
                token_text = ctx.full_get_token_text(i, j)
                token_id = ctx.full_get_token_id(i, j)
                token_p = ctx.full_get_token_p(i, j)

                token = {"text": token_text, "id": token_id, "probability": token_p}
                if params.dtw:
                    t_dtw = ctx.full_get_token_data(i, j).t_dtw
                    token["t_dtw"] = t_dtw * 0.01 if t_dtw >= 0 else None  # -1: special tokens
                tokens.append(token)

            segment["tokens"] = tokens

        result["segments"].append(segment)

    json.dump(result, output_file, indent=2, ensure_ascii=False)


def output_lrc(ctx: wh.WhisperContext, params: WhisperParams, output_file: Any) -> None:
    """Output transcription in LRC format."""
    n_segments = ctx.full_n_segments()

    for i in range(n_segments):
        text = ctx.full_get_segment_text(i).strip()
        t0 = ctx.full_get_segment_t0(i)

        # Convert to MM:SS.ss format
        t0_ms = t0 * 10
        minutes = t0_ms // (1000 * 60)
        t0_ms -= minutes * (1000 * 60)
        seconds = t0_ms / 1000.0

        print(f"[{minutes:02d}:{seconds:05.2f}]{text}", file=output_file)


def create_whisper_params_from_args(params: WhisperParams) -> wh.WhisperFullParams:
    """Convert CLI parameters to WhisperFullParams."""
    whisper_params = wh.WhisperFullParams()

    # Set basic parameters
    whisper_params.n_threads = params.n_threads
    whisper_params.offset_ms = params.offset_t_ms
    whisper_params.duration_ms = params.duration_ms
    whisper_params.translate = params.translate
    # upstream default; with one context reused across inputs, False fed each file's text to the next as prompt
    whisper_params.no_context = True
    whisper_params.no_timestamps = params.no_timestamps
    whisper_params.single_segment = False  # Default
    whisper_params.print_special = params.print_special
    whisper_params.print_progress = params.print_progress
    whisper_params.print_realtime = False  # Default
    whisper_params.print_timestamps = not params.no_timestamps
    # whisper.cpp applies max_len only with token timestamps; upstream enables them for -ml
    whisper_params.token_timestamps = not params.no_timestamps or params.max_len > 0
    whisper_params.temperature = params.temperature

    # Decoding and threshold flags, as upstream whisper-cli applies them; these
    # were parsed and dropped. beam_size > 1 selects beam search there too.
    whisper_params.strategy = (
        wh.WhisperSamplingStrategy.BEAM_SEARCH if params.beam_size > 1 else wh.WhisperSamplingStrategy.GREEDY
    )
    whisper_params.beam_size = params.beam_size
    whisper_params.greedy_best_of = params.best_of
    if params.max_context >= 0:
        whisper_params.n_max_text_ctx = params.max_context
    whisper_params.max_len = params.max_len
    whisper_params.split_on_word = params.split_on_word
    whisper_params.thold_pt = params.word_thold
    whisper_params.entropy_thold = params.entropy_thold
    whisper_params.logprob_thold = params.logprob_thold
    whisper_params.no_speech_thold = params.no_speech_thold
    whisper_params.temperature_inc = 0.0 if params.no_fallback else params.temperature_inc
    whisper_params.detect_language = params.detect_language
    whisper_params.audio_ctx = params.audio_ctx
    whisper_params.tdrz_enable = params.tinydiarize
    whisper_params.suppress_nst = params.suppress_nst
    whisper_params.debug_mode = params.debug_mode
    if params.prompt:
        whisper_params.initial_prompt = params.prompt
    if params.suppress_regex:
        whisper_params.suppress_regex = params.suppress_regex

    # Set language if specified
    if params.language:
        whisper_params.language = params.language

    return whisper_params


def warn_unsupported(params: WhisperParams) -> None:
    """Say which parsed flags this CLI does not implement, instead of ignoring them silently."""
    unsupported = {
        "--processors": params.n_processors != 1,
        "--offset-n": params.offset_n != 0,
        "--output-words": params.output_wts,
        "--print-colors": params.print_colors,
    }
    for flag, used in unsupported.items():
        if used:
            print(f"Warning: {flag} is not supported by this CLI and is ignored", file=sys.stderr)


def load_context(params: WhisperParams) -> Any:
    """Load the Whisper model; print the error and return None if that fails."""
    if not params.verbose:
        wh.disable_logging()
    wh.ggml_backend_load_all()
    try:
        ctx = wh.WhisperContext(params.model, create_context_params(params))
    except Exception as e:
        print(f"Error loading model {params.model}: {e}", file=sys.stderr)
        return None
    if not params.no_prints:
        print(f"Model loaded: {params.model}")
    return ctx


def process_file(input_file: str, params: WhisperParams, ctx: Any = None, output_base: Optional[str] = None) -> None:
    """Process a single audio file.

    ``ctx`` is a loaded WhisperContext to reuse; one is loaded when it is None.
    Output files are ``output_base`` (from ``-o``) plus the format's suffix,
    defaulting to the input's stem in the working directory.
    """
    if not params.no_prints:
        print(f"Processing: {input_file}")

    # Load audio file
    try:
        samples, sample_rate = load_wav_file(input_file)
    except Exception as e:
        print(f"Error loading audio file {input_file}: {e}", file=sys.stderr)
        return

    # Resample to 16kHz if needed
    if sample_rate != wh.WHISPER.SAMPLE_RATE:
        if not params.no_prints:
            print(f"Resampling from {sample_rate}Hz to {wh.WHISPER.SAMPLE_RATE}Hz")
        samples = resample_audio(samples, sample_rate, wh.WHISPER.SAMPLE_RATE)

    if ctx is None:
        ctx = load_context(params)
        if ctx is None:
            return

    # Create whisper parameters
    whisper_params = create_whisper_params_from_args(params)

    # Process audio - we need to enable the full method first
    try:
        # This will need to be uncommented in whisper_cpp.pyx
        result = ctx.full(samples, whisper_params)
        if result != 0:
            print(f"Whisper processing failed with error {result}", file=sys.stderr)
            return
    except Exception as e:
        print(f"Error during transcription: {e}", file=sys.stderr)
        return

    if not params.no_prints:
        print("Transcription completed")

    # Generate output files
    base_name = output_base or Path(input_file).stem

    if params.output_txt:
        output_path = f"{base_name}.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            output_txt(ctx, params, f)
        if not params.no_prints:
            print(f"Text output saved to: {output_path}")

    if params.output_vtt:
        output_path = f"{base_name}.vtt"
        with open(output_path, "w", encoding="utf-8") as f:
            output_vtt(ctx, params, f)
        if not params.no_prints:
            print(f"VTT output saved to: {output_path}")

    if params.output_srt:
        output_path = f"{base_name}.srt"
        with open(output_path, "w", encoding="utf-8") as f:
            output_srt(ctx, params, f)
        if not params.no_prints:
            print(f"SRT output saved to: {output_path}")

    if params.output_csv:
        output_path = f"{base_name}.csv"
        with open(output_path, "w", encoding="utf-8") as f:
            output_csv(ctx, params, f)
        if not params.no_prints:
            print(f"CSV output saved to: {output_path}")

    if params.output_jsn:
        output_path = f"{base_name}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            output_json(ctx, params, f, full=False)
        if not params.no_prints:
            print(f"JSON output saved to: {output_path}")

    if params.output_jsn_full:
        output_path = f"{base_name}_full.json"
        with open(output_path, "w", encoding="utf-8") as f:
            output_json(ctx, params, f, full=True)
        if not params.no_prints:
            print(f"Full JSON output saved to: {output_path}")

    if params.output_lrc:
        output_path = f"{base_name}.lrc"
        with open(output_path, "w", encoding="utf-8") as f:
            output_lrc(ctx, params, f)
        if not params.no_prints:
            print(f"LRC output saved to: {output_path}")

    # Default output to console if no specific output format requested
    if not any(
        [
            params.output_txt,
            params.output_vtt,
            params.output_srt,
            params.output_csv,
            params.output_jsn,
            params.output_jsn_full,
            params.output_lrc,
        ]
    ):
        output_txt(ctx, params, sys.stdout)


def parse_arguments() -> WhisperParams:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Whisper CLI - Speech-to-text transcription",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m cyllama.whisper.cli -f audio.wav
  python -m cyllama.whisper.cli -f audio.wav --output-srt --output-vtt
  python -m cyllama.whisper.cli -m models/ggml-medium.en.bin -f audio.wav --translate
        """,
    )

    params = WhisperParams()

    # Input/output files
    parser.add_argument("-f", "--file", dest="fname_inp", action="append", help="Input audio file path")
    parser.add_argument(
        "-o", "-of", "--output", "--output-file", dest="fname_out", action="append", help="Output file path"
    )

    # Model parameters
    parser.add_argument("-m", "--model", default=params.model, help="Model path (default: %(default)s)")

    # Processing parameters
    parser.add_argument(
        "-t", "--threads", type=int, default=params.n_threads, help="Number of threads (default: %(default)s)"
    )
    parser.add_argument(
        "-p", "--processors", type=int, default=params.n_processors, help="Number of processors (default: %(default)s)"
    )
    parser.add_argument(
        "-ot",
        "--offset-t",
        type=int,
        default=params.offset_t_ms,
        help="Time offset in milliseconds (default: %(default)s)",
    )
    parser.add_argument(
        "-on", "--offset-n", type=int, default=params.offset_n, help="Segment offset (default: %(default)s)"
    )
    parser.add_argument(
        "-d", "--duration", type=int, default=params.duration_ms, help="Duration in milliseconds (default: %(default)s)"
    )
    parser.add_argument(
        "-mc", "--max-context", type=int, default=params.max_context, help="Maximum context (default: %(default)s)"
    )
    parser.add_argument(
        "-ml", "--max-len", type=int, default=params.max_len, help="Maximum length (default: %(default)s)"
    )

    # Decoding parameters
    parser.add_argument(
        "-bo", "--best-of", type=int, default=params.best_of, help="Best of N samples (default: %(default)s)"
    )
    parser.add_argument(
        "-bs", "--beam-size", type=int, default=params.beam_size, help="Beam search size (default: %(default)s)"
    )
    parser.add_argument(
        "-wt",
        "--word-thold",
        type=float,
        default=params.word_thold,
        help="Word probability threshold (default: %(default)s)",
    )
    parser.add_argument(
        "-et",
        "--entropy-thold",
        type=float,
        default=params.entropy_thold,
        help="Entropy threshold (default: %(default)s)",
    )
    parser.add_argument(
        "-lpt",
        "--logprob-thold",
        type=float,
        default=params.logprob_thold,
        help="Log probability threshold (default: %(default)s)",
    )
    parser.add_argument(
        "-tp", "--temperature", type=float, default=params.temperature, help="Temperature (default: %(default)s)"
    )
    parser.add_argument(
        "-tpi",
        "--temperature-inc",
        type=float,
        default=params.temperature_inc,
        help="Temperature increment (default: %(default)s)",
    )
    parser.add_argument(
        "-nth",
        "--no-speech-thold",
        type=float,
        default=params.no_speech_thold,
        help="No-speech threshold (default: %(default)s)",
    )
    parser.add_argument(
        "-ac",
        "--audio-ctx",
        type=int,
        default=params.audio_ctx,
        help="Audio context size, 0 = all (default: %(default)s)",
    )
    parser.add_argument("-nf", "--no-fallback", action="store_true", help="Do not use temperature fallback")
    parser.add_argument("-sow", "--split-on-word", action="store_true", help="Split on word rather than on token")
    parser.add_argument("-tdrz", "--tinydiarize", action="store_true", help="Enable tinydiarize (needs a tdrz model)")
    parser.add_argument("-sns", "--suppress-nst", action="store_true", help="Suppress non-speech tokens")
    parser.add_argument("-debug", "--debug-mode", action="store_true", help="Enable debug mode")
    parser.add_argument("--prompt", default=params.prompt, help="Initial prompt")
    parser.add_argument(
        "--suppress-regex", default=params.suppress_regex, help="Regular expression of tokens to suppress"
    )

    # Language and translation
    parser.add_argument("-l", "--language", default=params.language, help="Language code (default: %(default)s)")
    parser.add_argument("-tr", "--translate", action="store_true", help="Translate to English")
    parser.add_argument("-dl", "--detect-language", action="store_true", help="Detect language")

    # Output formats
    parser.add_argument("-otxt", "--output-txt", action="store_true", help="Output plain text")
    parser.add_argument("-ovtt", "--output-vtt", action="store_true", help="Output WebVTT")
    parser.add_argument("-osrt", "--output-srt", action="store_true", help="Output SRT")
    parser.add_argument(
        "-owts", "--output-words", "--output-wts", dest="output_wts", action="store_true", help="Output word timestamps"
    )
    parser.add_argument("-ocsv", "--output-csv", action="store_true", help="Output CSV")
    parser.add_argument("-oj", "--output-json", dest="output_jsn", action="store_true", help="Output JSON")
    parser.add_argument(
        "-ojf", "--output-json-full", dest="output_jsn_full", action="store_true", help="Output full JSON"
    )
    parser.add_argument("-olrc", "--output-lrc", action="store_true", help="Output LRC")

    # Display options
    parser.add_argument("-np", "--no-prints", action="store_true", help="No prints")
    parser.add_argument("-ps", "--print-special", action="store_true", help="Print special tokens")
    parser.add_argument("-pc", "--print-colors", action="store_true", help="Print with colors")
    parser.add_argument("-pp", "--print-progress", action="store_true", help="Print progress")
    parser.add_argument("-nt", "--no-timestamps", action="store_true", help="Do not print timestamps")
    parser.add_argument("-ng", "--no-gpu", action="store_true", help="Disable GPU")
    parser.add_argument(
        "-fa",
        "--flash-attn",
        dest="flash_attn",
        action="store_const",
        const=True,
        default=None,
        help="Enable flash attention (default, unless --dtw)",
    )
    parser.add_argument(
        "-nfa", "--no-flash-attn", dest="flash_attn", action="store_const", const=False, help="Disable flash attention"
    )
    parser.add_argument(
        "-dtw",
        "--dtw",
        choices=DTW_PRESETS,
        default="",
        metavar="MODEL",
        help="DTW token timestamps with the alignment heads of MODEL (%(choices)s); disables flash attention. "
        "-ojf adds t_dtw (seconds) per token",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Show C-level log output from whisper.cpp/ggml")

    args = parser.parse_args()

    # Map arguments to parameters
    if args.fname_inp:
        params.fname_inp = args.fname_inp
    if args.fname_out:
        params.fname_out = args.fname_out

    params.model = args.model
    params.n_threads = args.threads
    params.n_processors = args.processors
    params.offset_t_ms = args.offset_t
    params.offset_n = args.offset_n
    params.duration_ms = args.duration
    params.max_context = args.max_context
    params.max_len = args.max_len

    params.best_of = args.best_of
    params.beam_size = args.beam_size
    params.word_thold = args.word_thold
    params.entropy_thold = args.entropy_thold
    params.logprob_thold = args.logprob_thold
    params.temperature = args.temperature
    params.temperature_inc = args.temperature_inc
    params.no_speech_thold = args.no_speech_thold
    params.audio_ctx = args.audio_ctx
    params.no_fallback = args.no_fallback
    params.split_on_word = args.split_on_word
    params.tinydiarize = args.tinydiarize
    params.suppress_nst = args.suppress_nst
    params.debug_mode = args.debug_mode
    params.prompt = args.prompt
    params.suppress_regex = args.suppress_regex

    params.language = args.language.lower()  # whisper language ids are lowercase; upstream lowercases too
    params.translate = args.translate
    params.detect_language = args.detect_language

    params.output_txt = args.output_txt
    params.output_vtt = args.output_vtt
    params.output_srt = args.output_srt
    params.output_wts = args.output_wts
    params.output_csv = args.output_csv
    params.output_jsn = args.output_jsn
    params.output_jsn_full = args.output_jsn_full
    params.output_lrc = args.output_lrc

    params.no_prints = args.no_prints
    params.print_special = args.print_special
    params.print_colors = args.print_colors
    params.print_progress = args.print_progress
    params.no_timestamps = args.no_timestamps
    params.use_gpu = not args.no_gpu
    if args.dtw and args.flash_attn:
        parser.error("--dtw cannot be combined with --flash-attn")
    params.dtw = args.dtw
    params.flash_attn = not args.dtw if args.flash_attn is None else args.flash_attn
    params.verbose = args.verbose

    return params


def main() -> None:
    """Main entry point."""
    params = parse_arguments()

    # Validate input files
    if not params.fname_inp:
        print("Error: No input files specified. Use -f or --file to specify input files.", file=sys.stderr)
        sys.exit(1)

    # Check model exists
    if not os.path.exists(params.model):
        print(f"Error: Model file not found: {params.model}", file=sys.stderr)
        sys.exit(1)

    if "-" in params.fname_inp:
        print("Error: reading audio from stdin ('-') is not supported; pass a WAV file", file=sys.stderr)
        sys.exit(1)
    warn_unsupported(params)

    # Default outputs are <stem>.<ext> in the working directory, so a/x.wav and
    # b/x.wav would overwrite each other; -o names them apart.
    stems = [Path(f).stem for i, f in enumerate(params.fname_inp) if i >= len(params.fname_out)]
    clashes = sorted({s for s in stems if stems.count(s) > 1})
    if clashes:
        print(f"Error: inputs share the output name {', '.join(clashes)}; give each an -o", file=sys.stderr)
        sys.exit(1)

    # Load the model once for all inputs; it was reloaded for every file.
    ctx = load_context(params)
    if ctx is None:
        sys.exit(1)

    # Process each input file
    for i, input_file in enumerate(params.fname_inp):
        if not os.path.exists(input_file):
            print(f"Error: Input file not found: {input_file}", file=sys.stderr)
            continue

        try:
            out = params.fname_out[i] if i < len(params.fname_out) else None
            process_file(input_file, params, ctx=ctx, output_base=out)
        except KeyboardInterrupt:
            print("\nInterrupted by user", file=sys.stderr)
            sys.exit(1)
        except Exception as e:
            print(f"Error processing {input_file}: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
