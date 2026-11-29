"""Regressions for the llama CLI interactive mode."""

import subprocess
import sys
from pathlib import Path

import pytest

from conftest import DEFAULT_MODEL

pytestmark = pytest.mark.skipif(not Path(DEFAULT_MODEL).exists(), reason="Model not found")


def _run(args, stdin):
    # the old loop spun forever after the first turn, so a hang fails as TimeoutExpired
    return subprocess.run(
        [sys.executable, "-m", "cyllama.llama.cli", "-m", DEFAULT_MODEL, "-ngl", "0", "-n", "4", "-c", "512", *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_interactive_first_takes_several_turns():
    # After the first reply is_interacting stayed False and the loop spun
    # forever; the second turn also restarted at position 0 on a full sequence.
    r = _run(["-i", "--interactive-first"], "Hello there\nWhat is 2+2?\n")
    assert r.returncode == 0, r.stderr
    # one "> " prompt per turn, plus the one that reads EOF
    assert r.stdout.count("\n> ") == 3
    assert "EOF by user" in r.stdout


def test_interactive_answers_prompt_first():
    # -i without --interactive-first never generated from -p and never read input.
    r = _run(["-i", "-p", "Once upon a time"], "And then?\n")
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("\n> ") == 2
    assert "EOF by user" in r.stdout
