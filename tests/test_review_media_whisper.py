"""Regression tests for whisper fixes from the pre-1.0 media review."""

import sys

import pytest

from cyllama.whisper import cli


@pytest.fixture
def ctx(whisper_model_path):
    from cyllama.whisper import whisper_cpp as wh

    wh.disable_logging()
    with wh.WhisperContext(whisper_model_path) as c:
        yield c


def test_token_to_str_out_of_range_raises(ctx):
    # whisper.cpp's id_to_token.at() threw std::out_of_range and aborted the process
    with pytest.raises(IndexError):
        ctx.token_to_str(ctx.n_vocab())
    with pytest.raises(IndexError):
        ctx.token_to_str(-1)


def test_token_to_str_partial_utf8_does_not_raise(ctx):
    # byte-level tokens (e.g. id 94 in base.en) are not valid UTF-8 on their own
    texts = [ctx.token_to_str(t) for t in range(300)]
    assert any("�" in t for t in texts)


def _parse(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["whisper", "-f", "a.wav", *argv])
    return cli.parse_arguments()


def test_no_context_is_upstream_default(monkeypatch):
    # the context is reused across inputs; no_context=False fed one file's text to the next
    assert cli.create_whisper_params_from_args(_parse(monkeypatch)).no_context is True


def test_max_len_enables_token_timestamps_with_no_timestamps(monkeypatch):
    # whisper.cpp only splits on max_len when token_timestamps is set
    wp = cli.create_whisper_params_from_args(_parse(monkeypatch, "-nt", "-ml", "8"))
    assert wp.token_timestamps is True and wp.max_len == 8


def test_flags_the_changelog_lists_are_parsed_and_applied(monkeypatch):
    p = _parse(
        monkeypatch,
        "--prompt", "hello",
        "--suppress-regex", "^x$",
        "-nf",
        "-sow",
        "-nth", "0.25",
        "-ac", "768",
        "-sns",
        "-debug",
        "-l", "EN",
    )  # fmt: skip
    wp = cli.create_whisper_params_from_args(p)
    assert wp.initial_prompt == "hello"
    assert wp.suppress_regex == "^x$"
    assert wp.temperature_inc == 0.0
    assert wp.split_on_word is True
    assert wp.no_speech_thold == pytest.approx(0.25)
    assert wp.audio_ctx == 768
    assert wp.suppress_nst is True
    assert wp.debug_mode is True
    assert wp.language == "en"


def test_upstream_output_flag_spellings(monkeypatch):
    p = _parse(monkeypatch, "-of", "out", "--output-words")
    assert p.fname_out == ["out"] and p.output_wts is True


def test_max_len_splits_segments_with_no_timestamps(whisper_model_path, sample_audio_path, monkeypatch, capsys):
    # end to end: -nt -ml 8 printed the whole jfk clip as one line
    monkeypatch.setattr(
        sys,
        "argv",
        ["whisper", "-m", whisper_model_path, "-f", sample_audio_path, "-np", "-nt", "-ml", "8", "-bs", "1"],
    )
    cli.main()
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) > 3
